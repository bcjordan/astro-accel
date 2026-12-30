"""One hypothesis per call. Inputs are prepared as in reference.prepare."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..build import native_library

HERE = Path(__file__).resolve().parent


@lru_cache(None)
def cpu():
    fn = native_library(__file__, "link.cpp").solve
    fn.restype = ct.c_ulonglong
    fn.argtypes = (
        [ct.c_int]
        + [ct.c_void_p] * 4
        + [ct.c_double] * 2
        + [ct.c_int] * 2
        + [ct.c_void_p, ct.c_int]
    )
    return fn


@lru_cache(None)
def gpu():
    import cupy as cp

    code = (
        (HERE / "link.cu")
        .read_text()
        .replace('#include "core.h"', (HERE / "core.h").read_text())
    )
    mod = cp.RawModule(code=code, options=("--std=c++17", "--fmad=false"))
    return mod.get_function("build"), mod.get_function("search")


def solve(x, h, g, r, backend="cpu", threads=4, block=128, capacity=None):
    """Use h=None for projected (n,4) inputs. Otherwise x is (n,2,7).
    Return FP64 states and sorted i*n+j pairs. Short arcs, external sphere
    and small-z domain only. Reject dense output overflow.
    """
    x = np.ascontiguousarray(x, "d")
    g = np.ascontiguousarray(g, "i")
    n = len(x)
    project = h is not None
    if not (
        0 < n <= 100000
        and g.shape == (n,)
        and x.shape == ((n, 2, 7) if project else (n, 4))
        and np.isfinite(x).all()
        and np.isfinite(r)
        and r > 0
    ):
        raise ValueError("invalid input")
    h = np.ascontiguousarray(h if project else [0] * 3, "d")
    if h.shape != (3,) or not np.isfinite(h).all():
        raise ValueError("invalid hypothesis")
    scale = 2.0 ** (-int(np.ceil(np.log2(4 * r))))
    mask = (1 << (2 * n - 1).bit_length()) - 1
    cap = capacity or 16 * n
    if not (0 < cap < 2**31 and 1 <= threads <= 256):
        raise ValueError("invalid capacity/thread count")
    if backend == "cpu":
        y = np.empty((n, 4)) if project else x
        out = np.empty(cap, "int64")
        size = cpu()(
            n,
            x.ctypes.data if project else None,
            h.ctypes.data,
            y.ctypes.data,
            g.ctypes.data,
            r,
            scale,
            mask,
            cap,
            out.ctypes.data,
            threads,
        )
        result = out[:size]
    elif backend == "cuda":
        import cupy as cp

        build, search = gpu()
        dx, dh, dg = map(cp.asarray, (x, h, g))
        dy = cp.empty((n, 4), "d") if project else dx
        head = cp.full(mask + 1, -1, "i")
        nxt = cp.empty(n, "i")
        out = cp.empty(cap, "int64")
        count = cp.zeros(1, "uint64")
        launch = (((n + block - 1) // block,), (block,))
        I = np.int32
        build(
            *launch,
            (I(n), dx, dh, dy, dg, np.float64(scale), I(mask), head, nxt, I(project)),
        )
        search(
            *launch,
            (
                I(n),
                dy,
                dg,
                np.float64(r),
                np.float64(scale),
                I(mask),
                head,
                nxt,
                I(cap),
                out,
                count,
            ),
        )
        size = int(count.get()[0])
        y = dy.get()
        result = out[:size].get()
    else:
        raise ValueError(backend)
    if size > cap:
        raise OverflowError(size)
    if not np.isfinite(y).all() or np.max(abs(y)) * scale >= 2**31 - 2:
        raise ValueError("state outside hash domain")
    return y, np.sort(result)
