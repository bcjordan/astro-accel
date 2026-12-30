import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist

from ..build import build

degrees = np.geomspace(0.005, 0.5, 16)
chord = 2 * np.sin(np.deg2rad(degrees) / 2)
edges = chord * chord
k = len(edges)


def dense(a, b):
    def hist(x, y):
        h = np.zeros(k, np.int64)

        def add(d):
            h[:] += np.bincount(edges.searchsorted(d[d <= edges[-1]]), minlength=k)

        for i in range(0, len(x), 256):
            block = x[i : i + 256]
            if x is y:
                add(pdist(block, "sqeuclidean"))
                add(cdist(block, y[i + 256 :], "sqeuclidean"))
            else:
                add(cdist(block, y, "sqeuclidean"))
        return h

    return np.stack((hist(a, a), hist(a, b), hist(b, b)))


@cache
def kernels():
    import cupy as cp

    mod = cp.RawModule(
        code=Path(__file__).with_name("tile.cu").read_text(), options=("--fmad=false",)
    )
    return mod.get_function("screen"), mod.get_function("count")


def native(a, c, gpu):
    lib = build(__file__)
    P = np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS")
    I = ct.c_int
    if not gpu:
        h = np.zeros((3, k), np.int64)
        lib.count3.argtypes = [P, I, P, I, ct.c_void_p, I, ct.c_void_p]
        lib.count3.restype = None
        lib.count3(a, len(a), c, len(c), edges.ctypes.data, k, h.ctypes.data)
        return h
    import cupy as cp

    screen, count = kernels()
    lib.reorder.argtypes = [P, I, P, P, P]
    lib.reorder.restype = None
    n, m = len(a), len(c)
    if not (
        0 < n <= 131072
        and 0 < m <= 131072
        and a.shape == (n, 3)
        and c.shape == (m, 3)
        and np.isfinite(a).all()
        and np.isfinite(c).all()
    ):
        raise ValueError
    cut = (n + 63) // 64
    t = cut + (m + 63) // 64
    storage = np.empty((t * 66, 3))
    p, lo, hi = storage[: 64 * t], storage[64 * t : 65 * t], storage[65 * t :]
    lib.reorder(a, n, p, lo, hi)
    lib.reorder(c, m, p[cut * 64 :], lo[cut:], hi[cut:])
    dev = cp.asarray(storage)
    out = cp.zeros((3, 16), cp.int64)
    device_edges = cp.asarray(edges)
    queue = cp.empty((t * (t + 1) // 2, 2), cp.int32)
    size = cp.zeros(1, cp.int32)
    screen(
        ((t + 127) // 128, t),
        (128,),
        (dev[64 * t : 65 * t], dev[65 * t :], device_edges, np.int32(t), queue, size),
    )
    count(
        (min(2048, t * (t + 1) // 2),),
        (256,),
        (dev, queue, size, device_edges, np.int32(n), np.int32(m), np.int32(cut), out),
    )
    return out.get()
