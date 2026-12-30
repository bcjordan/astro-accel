"""Nonperiodic Euclidean FoF and tenth-neighbor distances for Cartesian triples."""

import ctypes as ct
from functools import cache

import numpy as np

from ..build import build


@cache
def lib(name):
    return build(__file__, name == "gpu")


def solve(x, b, width=8, threads=4, backend="solve"):
    """Return minimum input index per component and r10. 'single' is diagnostic only."""
    if backend not in ("solve", "single", "gpu"):
        raise ValueError(backend)
    a = np.ascontiguousarray(x, dtype=np.float32 if backend == "single" else np.float64)
    n = len(a)
    if a.shape != (n, 3) or not 11 <= n < 2**29 or not np.isfinite(a).all():
        raise ValueError("expected finite (n,3), 11 <= n < 2^29")
    if not (
        0 < b < 1e150
        and 0 < width < 1e150
        and 1 <= threads <= 256
        and np.max(np.abs(a)) < min(width * 2**62, 1e150)
    ):
        raise ValueError("invalid numeric range or thread count")
    p = np.empty(n, np.int32)
    c = np.empty(n, a.dtype)
    f = getattr(lib("gpu" if backend == "gpu" else "cpu"), backend)
    err = f(
        ct.c_void_p(a.ctypes.data),
        n,
        ct.c_double(b),
        ct.c_double(width),
        threads,
        ct.c_void_p(p.ctypes.data),
        ct.c_void_p(c.ctypes.data),
    )
    if err:
        raise RuntimeError(err)
    return p, c


def union(n, edges):
    e = np.ascontiguousarray(edges, dtype=np.int64)
    p = np.empty(n, np.int32)
    lib("cpu").reference(
        n, ct.c_longlong(len(e)), ct.c_void_p(e.ctypes.data), ct.c_void_p(p.ctypes.data)
    )
    return p
