"""Full SNR cube in (DM, width, start) order. Invalid trailing cells are zero."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..build import build

ROOT = Path(__file__).resolve().parent


def delays(freq, dm, dt):
    f = np.asarray(freq, dtype=float)
    return np.rint(
        4.148808e3 * np.asarray(dm)[:, None] * (f**-2 - f.max() ** -2) / dt
    ).astype(np.int32)


def prepare(x, d, w):
    x = np.ascontiguousarray(x, dtype=np.float64)
    d = np.ascontiguousarray(d, dtype=np.int32)
    w = np.ascontiguousarray(w, dtype=np.int32)
    C, T = x.shape
    if (
        d.ndim != 2
        or d.shape[1] != C
        or w.ndim != 1
        or not C
        or not len(d)
        or not len(w)
    ):
        raise ValueError("shape")
    origin = min(0, int(d.min()))
    d = d - origin
    N = T - int(d.max())
    if w.min() < 1 or w.max() > N or d.min() < 0:
        raise ValueError("no valid window")
    return x, d, w, 1 / np.sqrt(C * w.astype(float)), N


def numpy_search(plan, vector=False):
    x, d, w, s, n = plan
    C = len(x)
    if vector:
        windows = np.lib.stride_tricks.sliding_window_view(x, n, axis=1)
        y = np.empty((len(d), n))
        for i in range(0, len(d), 16):
            y[i : i + 16] = windows[np.arange(C), d[i : i + 16]].sum(axis=1)
    else:
        y = np.zeros((len(d), n))
        for row, shifts in zip(y, d):
            for a, k in zip(x, shifts):
                row += a[k : k + n]
    p = np.empty((len(d), n + 1))
    p[:, 0] = 0
    y.cumsum(axis=1, out=p[:, 1:])
    out = np.zeros((len(d), len(w), n))
    for j, b in enumerate(w):
        out[:, j, : n - b + 1] = (p[:, b:] - p[:, :-b]) * s[j]
    return out


@lru_cache
def native():
    f = build(__file__).search
    f.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 7
    f.restype = None
    return f


def cpu(plan, threads=4, blocked=False):
    x, d, w, s, n = plan
    out = np.empty((len(d), len(w), n))
    native()(
        *(a.ctypes.data for a in (x, d, w, s, out)),
        *x.shape,
        len(d),
        n,
        len(w),
        threads,
        blocked,
    )
    return out


@lru_cache
def cuda(single):
    if single:
        raise ValueError("only FP64 dedispersion is supported")
    f = build(__file__, True).launch
    f.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 7
    f.restype = ct.c_int
    return f


def gpu(plan, single=False, scan=True, tiled=False):
    x, d, w, s, n = plan
    C, T = x.shape
    dtype = np.float32 if single else np.float64
    if (n + 1) * np.dtype(dtype).itemsize > 49152 or max(
        C * T, d.size, len(d) * len(w) * n
    ) >= 2**31:
        raise ValueError("tile limit")
    x = np.ascontiguousarray(x.T if tiled else x, dtype=dtype)
    s = s.astype(dtype, copy=False)
    out = np.empty((len(d), len(w), n), dtype)
    rc = cuda(single)(
        *(a.ctypes.data for a in (x, d, w, s, out)),
        C,
        T,
        len(d),
        n,
        len(w),
        scan,
        tiled,
    )
    if rc:
        raise RuntimeError(f"CUDA status {rc}")
    return out
