"""Direct Plummer gravity. Coordinates and velocities are contiguous (3,N) arrays."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..build import build

root = Path(__file__).parent


@lru_cache(None)
def native():
    fn = build(__file__).grav
    fn.argtypes = [
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_double,
        ct.c_void_p,
        ct.c_int,
    ]
    fn.restype = None
    return fn


@lru_cache(None)
def cuda(mode):
    import cupy as cp

    opts = ["-DUNROLL=" + ("1" if mode == "gpu1" else "8")]
    opts += (
        ["-DREAL=float", "-DFMA=fmaf", "-DSQRT=sqrtf"]
        if mode == "float"
        else ["-DFMA=fma", "-DSQRT=sqrt"]
    )
    return cp.RawKernel(
        (root / "nbody_grav_kernel.cu").read_text(), "gravity", options=tuple(opts)
    )


def gravity(x, m, eps, mode="sqrt", G=4.30091e-3):
    typ = np.float32 if mode == "float" else np.float64
    x, m = [np.ascontiguousarray(z, dtype=typ) for z in (x, m)]
    n = m.size
    if not n or x.shape != (3, n) or m.shape != (n,) or not eps > 0:
        raise ValueError("invalid shape or softening")
    if mode in ("sqrt", "nr", "sym"):
        if mode != "sqrt" and (eps < 1e-18 or np.max(abs(x)) > 1e18 or eps > 1e18):
            raise ValueError("rescale for rsqrt seed")
        out = np.zeros((4, n))
        native()(
            n,
            x.ctypes.data,
            m.ctypes.data,
            eps**2,
            out.ctypes.data,
            ("sqrt", "nr", "sym").index(mode),
        )
    elif mode in ("gpu1", "gpu8", "float"):
        import cupy as cp

        a, b = cp.asarray(x), cp.asarray(m)
        out = cp.empty((4, n), dtype=typ)
        cuda(mode)(((n + 127) // 128,), (128,), (np.int32(n), a, b, typ(eps**2), out))
        out = out.get()
    else:
        raise ValueError(mode)
    return out * typ(G)


def classify(out, m, v):
    k = (np.asarray(v, dtype=out.dtype) ** 2).sum(axis=0) * out.dtype.type(0.5)
    E = k + out[3]
    T = float(m @ k)
    U = float(m @ out[3]) / 2
    return E, E < 0, T, U, 2 * T / abs(U)
