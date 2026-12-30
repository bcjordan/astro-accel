"""Exact Euclidean HDBSCAN for 5D and 6D."""

import ctypes as ct
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from ..build import native_library


class Result(NamedTuple):
    labels: np.ndarray
    core: np.ndarray
    ids: np.ndarray
    mst: np.ndarray
    linkage: np.ndarray
    condensed: np.ndarray
    stats: np.ndarray


@lru_cache(None)
def _native(backend):
    if backend not in ("cpu", "cuda"):
        raise ValueError("expected cpu or cuda")
    fit = native_library(
        __file__,
        "boruvka.cpp",
        backend == "cuda",
        ("-x", "cu", "-Xcompiler=-fopenmp,-ffp-contract=off")
        if backend == "cuda"
        else (),
    ).fit
    fit.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_int, ct.c_int] + [
        ct.c_void_p
    ] * 6
    fit.restype = ct.c_int
    return fit


def hdbscan_boruvka(x, min_samples=5, min_cluster_size=50, *, ids=None, backend="cpu"):
    """min_samples includes self. Supply immutable unique IDs for permutation invariance.

    Labels (-1 noise) and core distances align to input. All tree leaves index
    the returned sorted ids. Linkage columns are left, right, distance, size.
    Condensed columns are parent, child, lambda, size. Node numbers start at n.
    Stats are seconds for build+core, MST, sort+extract and the round count.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] not in (5, 6) or not 2 <= len(x) < 2**27:
        raise ValueError("expected n by 5 or 6")
    if not np.isfinite(x).all() or np.abs(x).max() > 1e152:
        raise ValueError("coordinates must be finite and safe for squared distance")
    n, d = x.shape
    from ..._dispatch import auto_backend

    backend = auto_backend(backend, small=n <= 25_000)
    k, m = min_samples, min_cluster_size
    if not all(isinstance(z, (int, np.integer)) for z in (k, m)) or not (
        2 <= k <= min(n, 32) and 2 <= m <= n
    ):
        raise ValueError("require 2 <= k <= min(32,n), 2 <= m <= n")
    ids = np.arange(n) if ids is None else np.asarray(ids)
    if ids.shape != (n,) or ids.dtype.kind not in "iu":
        raise ValueError("expected one integer ID per point")
    order = ids.argsort()
    ids = ids[order]
    if np.any(ids[1:] == ids[:-1]):
        raise ValueError("duplicate IDs")
    x = np.ascontiguousarray(x[order])
    y = np.empty(n, np.int32)
    c = np.empty(n)
    edges = np.empty(n - 1, dtype=[("w", "f8"), ("a", "i4"), ("b", "i4")])
    z = np.empty((n - 1, 4))
    arcs = np.empty((2 * n, 4))
    stats = np.empty(4)
    count = _native(backend)(
        d,
        n,
        x.ctypes.data,
        int(k),
        int(m),
        *(v.ctypes.data for v in (y, c, edges, z, arcs, stats)),
    )
    if count < 0:
        raise RuntimeError(f"native fit failed ({count})")
    labels = np.empty_like(y)
    core = np.empty_like(c)
    labels[order] = y
    core[order] = c
    return Result(labels, core, ids, edges, z, arcs[:count], stats)
