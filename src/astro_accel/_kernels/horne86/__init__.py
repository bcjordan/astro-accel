import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..build import build

root = Path(__file__).resolve().parent


@lru_cache(None)
def kernels():
    import cupy as cp

    src = "\n".join(
        (root / name).read_text() for name in ("common.h", "horne86_kernel.cu")
    )
    mod = cp.RawModule(code=src, options=("--fmad=false", "--std=c++17"))
    return mod.get_function("fit"), mod.get_function("cols")


@lru_cache(None)
def cpu():
    fn = build(__file__).extract
    fn.argtypes = [ct.c_int] * 4 + [ct.c_double] + [ct.c_void_p] * 7
    fn.restype = None
    return fn


def extract(
    data, variance, valid, q=100.0, threads=4, gpu=False, block=128, reference=False
):
    """Return flux, variance, retained mask and profile. Width must divide into 32 lanes."""
    d, b = [np.ascontiguousarray(x, dtype=np.float64) for x in (data, variance)]
    m = np.array(valid, dtype=bool, order="C", copy=True)
    batch, rows, n = d.shape
    if (
        d.shape != b.shape
        or d.shape != m.shape
        or not d.size
        or n % 32
        or d.size >= 2**31
        or not np.isfinite(q)
        or q <= 0
        or threads < 1
        or not np.isfinite(d).all()
        or not np.isfinite(b).all()
        or (b <= 0).any()
    ):
        raise ValueError(
            "Require matching finite cubes, positive variance and gain, width multiple of 32"
        )
    if reference:
        from .reference import extract as spec

        return spec(d, b, m, q)
    t = np.linspace(-1, 1, n)
    xp = np
    if gpu:
        import cupy as xp

        fit, cols = kernels()
        d, b, m, t = map(xp.asarray, (d, b, m, t))
    p = xp.empty_like(d)
    f = xp.empty((batch, n))
    v = xp.empty_like(f)
    if gpu:
        coef = xp.empty((batch, rows, 2))
        for i in range(-1, 3):
            args = (*map(np.int32, (rows, n, i)), np.float64(q), d, b, m, p, f, t, coef)
            if i >= 0:
                fit((batch * rows,), (32,), args)
            cols(((n + block - 1) // block, batch), (block,), args + (v,))
        return tuple(map(xp.asnumpy, (f, v, m, p)))
    cpu()(batch, rows, n, threads, q, *(x.ctypes.data for x in (d, b, m, p, f, v, t)))
    return f, v, m, p
