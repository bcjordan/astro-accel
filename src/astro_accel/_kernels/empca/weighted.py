import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np

from ..build import native_library


@cache
def prepare(mode):
    if mode in ("cpu", "cached"):
        lib = native_library(__file__, "weighted.cpp", flags=("-mfma",))
        for f in [lib.project, lib.update, lib.cached]:
            f.restype = None
            f.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 4
        return lib
    if mode == "gpu":
        import cupy as cp

        return cp.RawKernel(
            Path(__file__).with_name("weighted.cu").read_text(),
            "sweep",
            options=("--std=c++17",),
        )


def step(x, w, q, mode, m=False):
    n, p = x.shape
    if mode == "gpu":
        import cupy as cp

        y = cp.empty((n, 10))
        prepare(mode)(
            (n,), (128,), (np.int32(p), x, w, cp.ascontiguousarray(q.T), y, np.int32(m))
        )
        return y
    if mode in ("cpu", "cached"):
        y = np.empty((10, p) if m else (n, 10))
        d = np.ascontiguousarray(q if m else np.vstack([q.T, products(q)]))
        lib = prepare(mode)
        ((lib.cached if mode == "cached" else lib.update) if m else lib.project)(
            n, p, *[a.ctypes.data for a in (x, w, d, y)]
        )
        return y.T if m else y
    raise ValueError("expected cached or gpu")


def products(q):
    i, j = np.triu_indices(10)
    return q.T[i] * q.T[j]


def fit(x, w, mode, iterations=20, basis=None):
    """Rank ten. Zero weights mask missing entries. Pass a basis and zero iterations for projection."""
    xp = np
    if mode == "gpu":
        import cupy as xp
    dtype = np.float64
    x, w = [xp.asarray(a, dtype=dtype, order="C") for a in (x, w)]
    if (
        x.ndim != 2
        or w.shape != x.shape
        or min(x.shape) < 10
        or not xp.isfinite(w).all()
        or (w < 0).any()
    ):
        raise ValueError("shape or weights")
    x = xp.where(w > 0, x, 0)
    if not xp.isfinite(x).all():
        raise ValueError("flux")
    if basis is None:
        basis = np.linalg.qr(np.random.default_rng(29).normal(size=(x.shape[1], 10)))[0]
    if basis.shape != (x.shape[1], 10):
        raise ValueError("basis")
    q = xp.asarray(basis, dtype=dtype)
    xt, wt = (
        (xp.ascontiguousarray(a.T) for a in (x, w))
        if mode == "gpu" and iterations
        else (x, w)
    )
    for _ in range(iterations):
        c = step(x, w, q, mode)
        q = xp.linalg.qr(step(xt, wt, c, mode, True))[0]
    c = step(x, w, q, mode)
    if mode == "gpu":
        q, c = q.get(), c.get()
    if not np.isfinite(c).all():
        raise ArithmeticError("singular")
    return q, c
