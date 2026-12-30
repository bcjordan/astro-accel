import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..build import native_library
from .reference import grid

root = Path(__file__).resolve().parent


@lru_cache(None)
def kernel(name):
    import cupy as cp

    return cp.RawKernel(
        (root / "ray.h").read_text() + (root / "lens.cu").read_text(),
        name,
        options=("--std=c++17",),
    )


@lru_cache(None)
def cpu():
    f = native_library(__file__, "lens.cpp").evaluate
    f.argtypes = (
        [ct.c_int] * 2
        + [ct.c_void_p] * 5
        + [ct.c_int, ct.c_double, ct.c_double, ct.c_int, ct.c_int]
    )
    f.restype = None
    return f


def evaluate(
    p, data=None, *, xy=None, source=None, backend="cpu", threads=4, block=128
):
    """Return (N,4) per model for xy rays or summed squared errors for 24² data."""
    maps = data is None
    if (
        backend not in ("cpu", "cuda", "float")
        or block not in (128, 256)
        or threads < 1
    ):
        raise ValueError("invalid launch")
    if not maps and (xy is not None or source is not None or backend == "float"):
        raise ValueError("fixed likelihood grid")
    T = np.float32 if backend == "float" else np.float64
    p, x, y = [
        np.ascontiguousarray(a, dtype=T) for a in (p, *(grid() if xy is None else xy))
    ]
    if (
        p.ndim != 2
        or p.shape[1] != 7
        or not len(p)
        or x.shape != y.shape
        or x.ndim != 1
        or not x.size
    ):
        raise ValueError("bad shapes")
    if not (
        np.isfinite(p).all()
        and (p[:, 0] > 0).all()
        and ((p[:, 1] > 1.2) & (p[:, 1] < 2.8)).all()
        and ((p[:, 2] >= 0.25) & (p[:, 2] <= 1)).all()
        and (p[:, 6] >= 0).all()
    ):
        raise ValueError("outside model domain")
    if not np.isfinite([x, y]).all() or np.any((x == 0) & (y == 0)):
        raise ValueError("invalid ray")
    data = np.empty(0) if maps else np.ascontiguousarray(data, dtype=T).ravel()
    if not maps and (data.size != 576 or not np.isfinite(data).all()):
        raise ValueError("invalid stamp")
    shape = (len(p), len(x), 4) if maps else (len(p),)
    sx, sy = (0, 0) if source is None else source
    if backend == "cpu":
        out = np.empty(shape)
        cpu()(
            len(p),
            len(x),
            *[a.ctypes.data for a in (p, x, y, data, out)],
            maps,
            sx,
            sy,
            source is not None,
            threads,
        )
    else:
        import cupy as cp

        out = cp.empty(shape, dtype=T)
        args = tuple(cp.asarray(a) for a in (p, x, y))
        if maps:
            kernel("map32" if T == np.float32 else "map64")(
                (len(p),),
                (block,),
                args
                + (out, np.int32(len(x)), T(sx), T(sy), np.int32(source is not None)),
            )
        else:
            kernel("likelihood")((len(p),), (block,), args + (cp.asarray(data), out))
        out = out.get()
    if not np.isfinite(out).all():
        raise FloatingPointError("singular or nonfinite output")
    return out
