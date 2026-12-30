"""Batched 48x48 SIE image fits, with a user-supplied 5x5 PSF."""

import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np

from ..build import build

root = Path(__file__).resolve().parent


@cache
def cpu():
    f = build(__file__).evaluate
    f.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 4 + [ct.c_double, ct.c_void_p]
    f.restype = None
    return f


@cache
def gpu(kind):
    import cupy as cp

    name = f"trace<{kind}>"
    src = (
        (root / "ray.h").read_text()
        + "\n"
        + (root / "lens_raytrace_kernel.cu").read_text()
    )
    return cp.RawModule(
        code=src, options=("--std=c++17",), name_expressions=[name]
    ).get_function(name)


def evaluate(p, data, w, psf, offset=0.0, *, threads=4, block=None, single=False):
    """Return [chi², amplitude] rows. block=128 or 256 selects CUDA."""
    dtype = np.float32 if single else np.float64
    arrays = [np.ascontiguousarray(a, dtype) for a in (p, data, w, psf)]
    p, data, w, psf = arrays
    if (
        p.ndim != 2
        or p.shape[1] != 7
        or not len(p)
        or data.shape != w.shape
        or w.shape != (48, 48)
        or psf.shape != (5, 5)
    ):
        raise ValueError("invalid model, stamp or PSF shape")
    if (
        not all(np.isfinite(a).all() for a in arrays)
        or not np.isfinite(offset)
        or np.any((p[:, 1] <= 0) | (p[:, 1] > 1))
        or w.min() < 0
        or w.max() == 0
    ):
        raise ValueError("invalid weights, axis ratios or nonfinite input")
    if block is None:
        if single or threads < 1:
            raise ValueError("CPU needs FP64 and positive threads")
        out = np.empty((len(p), 2))
        cpu()(
            len(p), threads, *(a.ctypes.data for a in arrays), offset, out.ctypes.data
        )
    else:
        import cupy as cp

        if block not in (128, 256):
            raise ValueError("unsupported block size")
        args = tuple(cp.asarray(a) for a in arrays)
        result = cp.empty((len(p), 2), dtype)
        gpu("float" if single else "double")(
            (len(p),), (block,), args + (dtype(offset), result)
        )
        out = result.get()
    if not np.isfinite(out).all():
        raise ArithmeticError("degenerate model or overflow")
    return out
