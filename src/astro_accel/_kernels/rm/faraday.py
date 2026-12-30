"""Batched complex RM synthesis and Högbom restoration for shared channel weights."""

import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np

from ..build import native_library

here = Path(__file__).parent


@cache
def kernel(gpu):
    if gpu:
        import cupy as cp

        return cp.RawKernel(
            (here / "clean.cu").read_text(), "clean", options=("--fmad=false",)
        )
    fn = native_library(__file__, "clean.cpp").clean
    fn.argtypes = [ct.c_int] * 3 + [ct.c_double] + [ct.c_void_p] * 6
    fn.restype = None
    return fn


def plan(l2, phi, w=None):
    l2 = np.asarray(l2, float)
    phi = np.asarray(phi, float)
    w = np.ones_like(l2) if w is None else np.asarray(w, float)
    if (
        l2.ndim != 1
        or l2.shape != w.shape
        or not np.isfinite(l2 + w).all()
        or (w < 0).any()
        or w.sum() <= 0
        or np.ptp(l2[w > 0]) <= 0
    ):
        raise ValueError("invalid channel grid or weights")
    if (
        phi.ndim != 1
        or len(phi) < 2
        or not np.isfinite(phi).all()
        or phi[1] <= phi[0]
        or not np.allclose(np.diff(phi), phi[1] - phi[0], rtol=1e-12, atol=1e-13)
    ):
        raise ValueError("uniform increasing depth grid required")
    w = w / w.sum()
    d = l2 - w @ l2
    lag = np.arange(1 - len(phi), len(phi)) * (phi[1] - phi[0])
    beam = np.exp(-4 * np.log(2) * (lag * np.ptp(l2[w > 0]) / (2 * np.sqrt(3))) ** 2)
    rms = w @ np.exp(-2j * np.outer(d, lag))
    return np.exp(-2j * np.outer(d, phi)) * w[:, None], rms, beam


def solve(p, prepared, cut, backend="cpu", gain=0.1, limit=64):
    """Return dirty, residual-added restored FDF, iteration counts. Drop flagged channels before planning."""
    e, r, b = prepared
    if (
        e.ndim != 2
        or not 2 <= e.shape[1] < 2**29
        or any(
            a.shape != (2 * e.shape[1] - 1,)
            or a.dtype != dtype
            or not a.flags.c_contiguous
            for a, dtype in ((r, np.complex128), (b, np.float64))
        )
        or e.dtype != np.complex128
    ):
        raise ValueError("invalid synthesis plan")
    p = np.ascontiguousarray(p, np.complex128)
    if p.ndim != 2 or len(p) == 0 or p.shape[1] != len(e) or not np.isfinite(p).all():
        raise ValueError("expected finite rows x channels")
    m, n = len(p), e.shape[1]
    c = np.broadcast_to(np.asarray(cut, float), (m,)).copy()
    if (
        not np.isfinite(c).all()
        or (c < 0).any()
        or not 0 < gain <= 1
        or not isinstance(limit, int)
        or not 0 <= limit < 2**31
    ):
        raise ValueError("bad CLEAN parameters")
    if backend == "cuda":
        import cupy as cp

        if n > 2800:
            raise ValueError("shared-memory limit")
        dirty = cp.asarray(p) @ cp.asarray(e)
        out = cp.empty_like(dirty)
        count = cp.empty(m, cp.int32)
        kernel(True)(
            (m,),
            (256,),
            (
                np.int32(n),
                np.int32(limit),
                np.float64(gain),
                cp.asarray(c),
                cp.asarray(r),
                cp.asarray(b),
                dirty,
                out,
                count,
            ),
            shared_mem=n * 16,
        )
        return dirty.get(), out.get(), count.get()
    if backend != "cpu":
        raise ValueError(backend)
    dirty = p @ e
    res = dirty.copy()
    out = np.zeros_like(res)
    count = np.empty(m, np.int32)
    kernel(False)(
        m, n, limit, gain, *(x.ctypes.data for x in (c, r, b, res, out, count))
    )
    return dirty, out, count
