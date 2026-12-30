"""FP64 batch halo statistics on a common mass grid with separable growth.

Plan accepts any positive q quadrature and dlnq weights. Supply dimensionless
Delta^2(k,0)=k^3 P(k,0)/(2 pi^2) on k=q*(Omega_m/0.3)^(1/3).
Returned array axes are (cosmology times amplitude, z, field, mass) in C order.
N is number density through the final edge. Multiply by survey volume for counts.
"""

import ctypes as ct
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock
from weakref import finalize

import numpy as np

from ..._dispatch import avx2_flag

FIELDS = (
    "sigma2",
    "slope",
    "dn_ps",
    "dn_st",
    "dn_t08",
    "bias_ps",
    "bias_st",
    "bias_t10",
    "N_ps",
    "N_st",
    "N_t08",
)
ROOT = Path(__file__).resolve().parent
RHO = 2.77536627e11
PTR = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))


@lru_cache(None)
def compile_backend(backend):
    if backend == "cpu":
        args = ["g++", "-fopenmp", avx2_flag(), "-mfma", "-fPIC", "native.cpp"]
    elif backend == "cuda":
        args = ["nvcc", "-arch=sm_89", "-Xcompiler=-fPIC", "device.cu", "-lcublas"]
    else:
        raise ValueError("backend must be cpu or cuda")
    with tempfile.TemporaryDirectory() as work:
        dll = Path(work) / "halo.so"
        subprocess.run(
            args + ["-std=c++17", "-O3", "-shared", "-o", str(dll)],
            cwd=ROOT,
            check=True,
        )
        lib = ct.CDLL(str(dll))
    lib.windows.argtypes = [ct.c_int] + [PTR] * 3
    if backend == "cuda":
        lib.create.restype = ct.c_void_p
        lib.destroy.argtypes = [ct.c_void_p]
        lib.destroy.restype = None
        lib.pin.argtypes = [PTR, ct.c_size_t]
        lib.unpin.argtypes = [PTR]
    lib.evaluate.argtypes = [ct.c_void_p] + [ct.c_int] * 5 + [PTR] * 9
    return lib


def windows(x, backend="cpu"):
    """Return (W, -x W'/3), including their limits at x=0."""
    x = np.require(x, dtype=np.float64, requirements=["C", "A"])
    if x.size == 0 or x.size >= 2**31 or not np.isfinite(x).all():
        raise ValueError("invalid window arguments")
    w, j = np.empty_like(x), np.empty_like(x)
    status = compile_backend(backend).windows(x.size, x, w, j)
    if status:
        raise RuntimeError(f"native windows failed ({status})")
    return w, j


def _array(a, ndim=1, allow_zero=False):
    a = np.require(a, dtype=np.float64, requirements=["C", "A"])
    if (
        a.ndim != ndim
        or not a.size
        or not np.isfinite(a).all()
        or a.min() < 0
        or (not allow_zero and a.min() == 0)
    ):
        raise ValueError("invalid dimensions or nonpositive/nonfinite input")
    return a


class Plan:
    def __init__(self, mass, z, q, dlnq, backend="cpu"):
        self.lib = compile_backend(backend)
        self._work = None
        self._lock = Lock()
        if backend == "cuda":
            self._work = self.lib.create()
            self._release = finalize(self, self.lib.destroy, self._work)
        self.mass = m = _array(mass).copy()
        self.z = z = _array(z, allow_zero=True).copy()
        self.q = q = _array(q).copy()
        w = _array(dlnq)
        if (
            len(m) < 2
            or np.any(np.diff(m) <= 0)
            or w.shape != q.shape
            or 2 * m.size * q.size >= 2**31
        ):
            raise ValueError("check mass order and quadrature dimensions")
        self.dl = np.diff(np.log(m)) * 0.5
        radius = np.cbrt(3 * m / (4 * np.pi * 0.3 * RHO))
        top, j = windows(q[:, None] * radius, backend)
        self.bank = np.concatenate([top * top, top * j], axis=1) * w[:, None]
        y = np.log10(200.0)
        term = np.exp(-((4 / y) ** 4))
        alpha = 10 ** (-((0.75 / np.log10(200 / 75)) ** 1.2))
        a = 0.44 * y - 0.88
        self.param = np.empty((len(z), 7))
        self.param[:, 0] = 0.186 * (1 + z) ** -0.14
        self.param[:, 1] = 1.47 * (1 + z) ** -0.06
        self.param[:, 2] = 2.57 * (1 + z) ** -alpha
        self.param[:, 3:] = [
            1 + 0.24 * y * term,
            a,
            1.68647**a,
            0.019 + 0.107 * y + 0.19 * term,
        ]
        for arr in (self.q, self.mass, self.z):
            arr.flags.writeable = False

    @contextmanager
    def pinned(self, *arrays):
        """Temporarily page-lock disjoint contiguous FP64 buffers for repeated CUDA transfers."""
        if not self._work:
            raise ValueError("requires CUDA")
        with ExitStack() as stack:
            for arr in arrays:
                status = self.lib.pin(arr, arr.nbytes)
                if status:
                    raise RuntimeError(f"cudaHostRegister failed ({status})")
                stack.callback(self.lib.unpin, arr)
            yield

    def __call__(self, delta2, omega_m, growth, amplitude=(1.0,), out=None):
        """Apply each amplitude to every shape, fastest varying amplitude first."""
        p = _array(delta2, 2, True)
        om = _array(omega_m)
        g = _array(growth, 2)
        amp = _array(amplitude)
        c, k, n, nz, na = map(len, (om, self.q, self.mass, self.z, amp))
        if p.shape != (c, k) or g.shape != (c, nz) or np.any(p.max(axis=1) == 0):
            raise ValueError("expected positive spectra (C,K), growth (C,Z)")
        if max(c * k, 128 * c * n, c * na * nz * 11 * n) >= 2**31:
            raise ValueError("split batch to stay within index limits")
        shape = (c * na, nz, len(FIELDS), n)
        if out is None:
            out = np.empty(shape)
        if (
            out.shape != shape
            or out.dtype != np.float64
            or not out.flags.c_contiguous
            or not out.flags.writeable
            or any(
                np.may_share_memory(out, x)
                for x in (p, om, g, amp, self.bank, self.dl, self.param, self.mass)
            )
        ):
            raise ValueError(
                "need separate writable contiguous float64 output of correct shape"
            )
        with self._lock:
            status = self.lib.evaluate(
                self._work,
                c,
                k,
                n,
                nz,
                na,
                p,
                self.bank,
                self.mass,
                self.dl,
                self.param,
                om * RHO,
                g,
                amp,
                out,
            )
        if status:
            raise RuntimeError(f"native evaluation failed ({status})")
        return out


def halomf_sigma(
    mass, z, q, dlnq, delta2, omega_m, growth, *, backend="cpu", amplitude=(1.0,)
):
    """Convenience call. Cache a Plan to amortize setup for repeated grids."""
    return Plan(mass, z, q, dlnq, backend)(delta2, omega_m, growth, amplitude)
