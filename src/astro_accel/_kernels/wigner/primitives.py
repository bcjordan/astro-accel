"""Integer Wigner symbols and scalar MASTER."""

import ctypes as ct
from functools import lru_cache
from operator import index
from pathlib import Path

import numpy as np

from ..build import native_library

root = Path(__file__).parent


@lru_cache(None)
def lib():
    dll = native_library(__file__, "kernels.cpp")
    p = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    dll.master.argtypes = [ct.c_int, p, p, ct.c_int]
    dll.symbols.argtypes = [ct.c_int] * 4 + [p, ct.c_int]
    dll.master.restype = dll.symbols.restype = None
    return dll


def series(a, b, x, y, mode=0):
    """All (a,b,j;x,y,-x-y), starting at max(abs(a-b),abs(x+y))."""
    a, b, x, y = map(index, (a, b, x, y))
    if a < abs(x) or b < abs(y) or a + b > 100000:
        raise ValueError("invalid multipoles")
    out = np.empty(a + b - max(abs(a - b), abs(x + y)) + 1)
    lib().symbols(a, b, x, y, out, mode)
    return out


def wigner3j(a, b, j, x=0, y=0, z=0):
    a, b, j, x, y, z = map(index, (a, b, j, x, y, z))
    if (
        x + y + z
        or abs(x) > a
        or abs(y) > b
        or j < max(abs(a - b), abs(z))
        or j > a + b
    ):
        return 0.0
    return series(a, b, x, y)[j - max(abs(a - b), abs(z))]


@lru_cache(None)
def gpu_kernel():
    import cupy as cp

    return cp.RawKernel((root / "matrix.cu").read_text(), "coupling")


def master(w, L, threads=4, gpu=False, tile=(32, 8)):
    """W_l through 2L. Always return a host matrix."""
    n = index(L) + 1
    w = np.ascontiguousarray(w, dtype=float)
    if (
        not 1 <= n <= 32768
        or w.ndim != 1
        or len(w) < 2 * n - 1
        or not 1 <= threads <= 256
    ):
        raise ValueError("bad dimensions")
    if gpu:
        import cupy as cp

        i = np.arange(2 * n - 1, dtype=float)
        t = np.r_[1.0, np.cumprod(1 - 0.5 / i[1:])]
        out = cp.empty((n, n), dtype=float)
        gpu_kernel()(
            tuple((n + k - 1) // k for k in tile),
            tile,
            (
                np.int32(n),
                cp.asarray(t),
                cp.asarray(1 / ((2 * i + 1) * t)),
                cp.asarray(w[: len(i)] * (2 * i + 1) / (4 * np.pi)),
                out,
            ),
        )
        return out.get()
    out = np.empty((n, n))
    lib().master(n, w, out, threads)
    return out


def bins(L, width):
    ell = np.arange(2, L + 1)
    idx = (ell - 2) // width
    if len(idx) > 1 and idx[-1] != idx[-2]:
        idx[-1] -= 1
    H = np.eye(idx.max() + 1)[idx]
    f = ell * (ell + 1) / (2 * np.pi)
    P = np.pad((H * f[:, None] / H.sum(0)).T, ((0, 0), (2, 0)))
    Q = np.pad(H / f[:, None], ((2, 0), (0, 0)))
    return P, Q, ell @ H / H.sum(0)


def deconvolve(M, pseudo, width=32):
    P, Q, _ = bins(len(M) - 1, width)
    return np.linalg.solve(P @ M @ Q, P @ np.asarray(pseudo).T).T
