"""Reusable cubic interpolation and discrete stellar-extinction kernels."""

import ctypes as ct
import functools
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from ..._dispatch import avx2_flag

ROOT = Path(__file__).resolve().parent


def distance_kpc():
    """Fixed FP64 distance knots for the supplied 31-bin benchmark model."""
    import json

    q = Path(__file__).with_name("distance.json")
    return np.array([float.fromhex(x) for x in json.loads(q.read_text())])


@functools.lru_cache(None)
def _cpu():
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "kernels.so"
        subprocess.run(
            [
                "g++",
                "-x",
                "c++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                avx2_flag(),
                "-fopenmp",
                "-ffp-contract=off",
                "-fno-math-errno",
                str(ROOT / "kernels.cu"),
                "-o",
                str(obj),
            ],
            check=True,
        )
        lib = ct.CDLL(str(obj))
    for name in ("interp", "grid", "gibbs"):
        getattr(lib, name).restype = None
    return lib


@functools.lru_cache(None)
def _cuda():
    import cupy as cp

    return cp.RawModule(
        code=(ROOT / "kernels.cu").read_text(), options=("--std=c++17", "--fmad=false")
    )


def _call(name, blocks, threads, *args):

    _cuda().get_function(name)(
        (blocks,),
        (threads,),
        tuple(np.int32(x) if isinstance(x, int) else x for x in args),
    )


def _call_cpu(name, *args):
    def arg(x):
        if isinstance(x, np.ndarray):
            return ct.c_void_p(x.ctypes.data)
        if isinstance(x, int):
            return ct.c_int(x)
        return ct.c_double(x)

    getattr(_cpu(), name)(*map(arg, args))


def coefficients(values, kind="natural"):
    """Return cell-major tensor coefficients in descending power order.

    Input axes have unit spacing. Catmull-Rom includes one external knot on
    each side. Natural boundary conditions apply at the two supplied ends.
    """
    a = np.asarray(values, float)
    if (
        kind not in ("natural", "catmull")
        or a.ndim not in (2, 3)
        or min(a.shape) < 4
        or not np.isfinite(a).all()
    ):
        raise ValueError("expected finite regular 2D/3D grid with >=4 knots per axis")
    for axis in range(a.ndim):
        t = np.moveaxis(a, axis, 0)
        if kind == "natural":
            p = CubicSpline(np.arange(len(t)), t, bc_type="natural").c
        else:
            l, u, v, r = t[:-3], t[1:-2], t[2:-1], t[3:]
            p = np.stack(
                [
                    0.5 * (-l + 3 * u - 3 * v + r),
                    0.5 * (2 * l - 5 * u + 4 * v - r),
                    0.5 * (v - l),
                    u,
                ]
            )
        a = np.moveaxis(p, (0, 1), (-1, axis))
    return np.ascontiguousarray(a)


def _reference(c, x):
    """Independent array polynomial contraction with differentiated coefficients."""
    d = x.shape[1]
    out = np.empty((len(x), d + 1))
    for start in range(0, len(x), 8192):
        q = x[start : start + 8192]
        idx = np.minimum(q.astype(int), np.array(c.shape[:d]) - 1)
        p = c[tuple(idx.T)]
        for col in range(d + 1):
            a = p
            for j, t in enumerate((q - idx).T):
                b = np.moveaxis(a, 1, 0)
                if col == j + 1:
                    b = np.stack([3 * b[0], 2 * b[1], b[2]])
                a = np.polynomial.polynomial.polyval(
                    t.reshape((-1,) + (1,) * (b.ndim - 2)), b[::-1], tensor=False
                )
            out[start : start + len(q), col] = a
    return out


def cubic_interp_nd(c, points, backend="cpu", origin=None, spacing=None):
    """Evaluate coefficients() at physical coordinates. Returns [value, gradient...].

    origin is the first *valid* knot (second input knot for Catmull-Rom).
    Both endpoints are included. No extrapolation.
    """
    d = c.ndim // 2
    if d not in (2, 3) or c.shape[d:] != (4,) * d or min(c.shape) == 0:
        raise ValueError("invalid coefficient shape")
    x = np.asarray(points, float)
    h = np.broadcast_to(np.asarray(1.0 if spacing is None else spacing, float), (d,))
    if x.ndim != 2 or x.shape[1] != d or not np.isfinite(h).all() or np.any(h <= 0):
        raise ValueError("invalid points or spacing")
    x = np.ascontiguousarray(
        (x - (0 if origin is None else np.broadcast_to(origin, (d,)))) / h
    )
    n = len(x)
    if not np.isfinite(x).all() or (x < 0).any() or (x > c.shape[:d]).any():
        raise ValueError("query outside interpolation domain")
    c = np.ascontiguousarray(c, float)
    args = (n, d, c.shape[1], c.shape[2] if d == 3 else 1, c.shape[0])
    if backend == "reference":
        out = _reference(c, x)
    elif backend == "cpu":
        out = np.empty((n, d + 1))
        _call_cpu("interp", *args, c, x, out)
    elif backend == "cuda":
        import cupy as cp

        dest = cp.empty((n, d + 1), dtype=cp.float64)
        if n:
            _call(
                "interp",
                (n + 127) // 128,
                128,
                *args,
                cp.asarray(c),
                cp.asarray(x),
                dest,
            )
        out = dest.get()
    else:
        raise ValueError(backend)
    out[:, 1:] /= h
    return out


def sed_lookup(tables, nodes, backend):
    return np.stack([cubic_interp_nd(c, nodes, backend)[:, 0] for c in tables], axis=1)


def bayestar_los(
    phot, log_pi, scale, templates, mu, E, R, uniforms, jump, slope, backend="cpu"
):
    """Return all log likelihood cells and cumulative E chain indices.

    phot [stars,6] grouped by line, log_pi [stars,31], templates [16,6],
    scale = -0.5/sigma_mag**2, uniforms [lines,sweeps,stars_per_line+31].
    Transition log weight jump * I(increase) + slope * delta E.
    Requires an equally spaced grid E starting at 0 and 1..256 stars/line.
    """
    phot, pi, t, mu, E, R, u = [
        np.ascontiguousarray(a, float)
        for a in (phot, log_pi, templates, mu, E, R, uniforms)
    ]
    scale, jump, slope = map(float, (scale, jump, slope))
    l, it, k = u.shape
    n = len(phot)
    s = k - 31
    if not (
        l
        and it
        and 1 <= s <= 256
        and n == l * s
        and phot.shape == (n, 6)
        and pi.shape == (n, 31)
        and t.shape == (16, 6)
        and mu.shape == (31,)
        and E.shape == (91,)
        and R.shape == (6,)
        and E[0] == 0
        and E[1] > 0
        and np.allclose(np.diff(E), E[1], rtol=1e-13, atol=0)
        and scale < 0
        and np.all((u > 0) & (u < 1))
        and n * 91 * 31 < 2**31
        and u.size < 2**31
        and all(
            np.isfinite(a).all() for a in (phot, pi, t, mu, E, R, [scale, jump, slope])
        )
    ):
        raise ValueError("invalid LOS inputs")
    args = (phot, pi, t, mu, E, R)
    initial = pi.argmax(axis=1).astype(np.int32)
    shape = (n, 31, 91)
    path = (l, it, 31)
    if backend == "cpu":
        g = np.empty(shape)
        p = np.empty(path, np.int32)
        _call_cpu("grid", n, scale, *args, g)
        _call_cpu("gibbs", l, s, it, jump, slope * E[1], u, g, p, initial)
    elif backend == "cuda":
        import cupy as cp

        g = cp.empty(shape, cp.float64)
        p = cp.empty(path, cp.int32)
        # Stream finished star slabs back to the host during later grid work.
        from cupyx import empty_pinned

        dest = empty_pinned(shape, dtype=np.float64)
        copy = cp.cuda.Stream(non_blocking=True)
        y, par, *shared = map(cp.asarray, args)
        for start in range(0, n, 4096):
            span = slice(start, min(n, start + 4096))
            length = span.stop - start
            _call(
                "grid",
                length,
                128,
                length,
                np.float64(scale),
                y[span],
                par[span],
                *shared,
                g[span],
            )
            copy.wait_event(cp.cuda.get_current_stream().record())
            g[span].get(out=dest[span], stream=copy, blocking=False)
        _call(
            "gibbs",
            l,
            256,
            l,
            s,
            it,
            np.float64(jump),
            np.float64(slope * E[1]),
            cp.asarray(u),
            g,
            p,
            cp.asarray(initial),
        )
        p = p.get()
        copy.synchronize()
        g = dest
    else:
        raise ValueError(backend)
    return g, p
