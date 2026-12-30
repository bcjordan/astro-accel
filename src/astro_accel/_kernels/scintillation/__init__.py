"""Cubic wavelength interpolation and centered secondary spectra."""

from pathlib import Path

import numpy as np
from scipy.fft import fft2
from scipy.interpolate import BSpline
from scipy.sparse.linalg import splu

from ..._common import real
from .._arrays import accelerator, host_args, module, scalar
from ..build import native_library

C = 299792458.0


def _vector(x):
    v = np.ascontiguousarray(x, dtype=np.float64)
    if v.ndim != 1 or not len(v) or not np.all(np.isfinite(v)):
        raise ValueError("Expected finite, nonempty axis")
    return v


def wavelength(f):
    """scintools scale_dyn spacing='auto', MHz to descending m."""
    f = _vector(f)
    lam = C / (f * 1e6)
    step = np.ptp(lam) / len(f)
    grid = np.arange(min(lam) + 1e-10, max(lam) - 1e-10, step)[::-1].copy()
    if not len(grid):
        raise ValueError("unresolvable wavelength span")
    q = np.clip(np.round(C / grid / 1e6, 6), min(f), max(f))
    return grid, q


def _response(lu, reverse):
    # Each tile has independent initial state (a,b). Propagate its two basis
    # vectors through the same FP64 recurrence as the particular solution.
    n = len(lu)
    shape = ((n + 31) // 32, 32, 2)
    coeff = np.zeros(shape)
    a, b = np.broadcast_to(np.eye(2)[:, None, :], (2, shape[0], 2))
    rows = lu[::-1] if reverse else lu
    for j in range(32):
        v = rows[j::32]
        h = len(v)
        if reverse:
            y = (-v[:, 3, None] * a[:h] - v[:, 4, None] * b[:h]) / v[:, 2, None]
        else:
            y = -v[:, 0, None] * b[:h] - v[:, 1, None] * a[:h]
        coeff[:h, j] = y
        b, a = a, y
    out = coeff.reshape(-1, 2)[:n]
    return np.ascontiguousarray(out[::-1] if reverse else out)


class ScintillationPlan:
    """Reusable cubic interpolation plan for one ordered MHz axis and device."""

    def __init__(self, f, *, backend="auto"):
        self.gpu = accelerator(backend) == "cuda"
        if self.gpu:
            import cupy as cp

            self.xp = cp
            self.device = cp.cuda.Device().id
            self.lib = module(Path(__file__).with_name("spline.cu"))
        else:
            self.xp = np
            self.lib = native_library(__file__, "spline.cu", flags=("-x", "c++"))
        f = _vector(f)
        if (
            len(f) < 4
            or f.min() <= 0
            or not (np.all(np.diff(f) > 0) or np.all(np.diff(f) < 0))
        ):
            raise ValueError(
                "Cubic interpolation needs four distinct ordered positive frequencies"
            )
        self.n = len(f)
        self.desc = f[0] > f[-1]
        x = f[::-1] if self.desc else f
        self.lam, self.q = wavelength(x)
        knots = np.r_[[x[0]] * 4, x[2:-2], [x[-1]] * 4]
        matrix = BSpline.design_matrix(x, knots, 3).tocsc()
        fac = splu(matrix, permc_spec="NATURAL", diag_pivot_thresh=0.0)
        if not np.array_equal(fac.perm_r, np.arange(len(x))):
            raise ArithmeticError("Pivoting required")
        lu = np.zeros((self.n, 5))
        for k in range(-2, 3):
            a = fac.L if k < 0 else fac.U
            vals = a.diagonal(k)
            i = max(0, -k)
            lu[i : i + len(vals), k + 2] = vals
        ev = BSpline.design_matrix(self.q, knots, 3)
        self.lu = self.xp.asarray(lu)
        self.tiled = self.gpu and self.n > 32
        if self.tiled:
            self.forward = self.xp.asarray(_response(lu, False))
            self.backward = self.xp.asarray(_response(lu, True))
        self.off = self.xp.asarray(ev.indices[::4].astype(np.int32))
        self.w = self.xp.asarray(ev.data)

    def _interpolate(self, data):
        xp = self.xp
        z = xp.asarray(data[::-1] if self.desc else data, dtype=xp.float64, order="C")
        if z.ndim != 2 or len(z) != self.n or not z.shape[1]:
            raise ValueError(z.shape)
        n, t = z.shape
        coeff = xp.empty_like(z)
        out = xp.empty((len(self.q), t), dtype=xp.float64)
        call = self._call
        if self.tiled:
            tiles = (n + 31) // 32
            carry = xp.empty((tiles * 2, t))
            partial = xp.empty_like(z)
            call(
                "tile_solve",
                tiles * t,
                z,
                self.lu,
                self.forward,
                carry,
                partial,
                n,
                t,
                0,
            )
            call("tile_carry", t, partial, self.forward, carry, n, t, 0)
            call(
                "tile_solve",
                tiles * t,
                partial,
                self.lu,
                self.forward,
                carry,
                coeff,
                n,
                t,
                1,
            )
            call("tile_carry", t, coeff, self.backward, carry, n, t, 1)
            call("tile_correct", n * t, coeff, self.backward, carry, n, t)
        else:
            call("spline", t, z, self.lu, coeff, n, t)
        self._call("evaluate", out.size, coeff, self.off, self.w, out, len(out), t)
        return out

    def _call(self, name, size, *args):
        if self.gpu:
            self.lib.get_function(name)(
                ((size + 127) // 128,),
                (128,),
                tuple(scalar(a) if isinstance(a, int) else a for a in args),
            )
        else:
            fn = getattr(self.lib, name)
            fn.restype = None
            fn(*host_args(args))

    def __call__(self, data, *, secondary=False, window=None):
        """Return the resampled image, or centered power after optional tapering."""
        xp = self.xp
        if self.gpu and xp.cuda.Device().id != self.device:
            raise RuntimeError("plan belongs to a different CUDA device")
        data = real(data, 2)
        if max(data.size, len(self.q) * data.shape[1], 5 * self.n) >= 2**31 - 128:
            raise ValueError("input too large")
        if window is not None and not secondary:
            raise ValueError("window requires secondary=True")
        z = self._interpolate(data)
        if secondary:
            z = z - z.mean()
            if window is not None:
                win = real(window, 2)
                if win.shape != z.shape:
                    raise ValueError("window must match the resampled image")
                z *= xp.asarray(win)
                z -= z.mean()
            fft = xp.fft.fft2 if self.gpu else fft2
            z = xp.fft.fftshift(xp.abs(fft(z) / z.size) ** 2)
        return z.get() if self.gpu else z


def pulsar_scintillation_resample(
    frequency_mhz, data, *, secondary=False, window=None, backend="auto"
):
    """Return (descending wavelengths in meters, image or normalized secondary power).

    Data has shape (frequency, time). With secondary=True, center before
    the 2D FFT, then return shifted squared amplitudes divided by N squared.
    """
    plan = ScintillationPlan(frequency_mhz, backend=backend)
    return plan.lam, plan(data, secondary=secondary, window=window)
