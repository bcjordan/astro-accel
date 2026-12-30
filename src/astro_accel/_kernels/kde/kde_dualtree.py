"""FP64 Gaussian KDE in Euclidean coordinates, dimensions 1 through 8.

logpdf(x) evaluates Silverman on the training set. Pass adaptive=True for
Abramson or bandwidth= for supplied scalar/per-source widths. Prewhiten
the data externally when a covariance metric is wanted. eps=0 is exact
FP64 mode. Bounded mode uses an exact pilot. Requires g++, glibc libmvec,
AVX2/FMA and OpenMP. CUDA additionally uses CuPy and NVRTC.
"""

import ctypes as C
import math
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag

ROOT = Path(__file__).resolve().parent
P, I, F = C.c_void_p, C.c_int, C.c_double


@lru_cache(None)
def _native():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "libkde.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                avx2_flag(),
                "-mfma",
                "-fopenmp",
                str(ROOT / "kernel.cpp"),
                "-o",
                str(lib),
                "-lmvec",
                "-lm",
            ],
            check=True,
        )
        obj = C.CDLL(str(lib))
    obj.tree.argtypes = [P, P, P, I, I, I, P, P]
    obj.tree.restype = I
    obj.evaluate.argtypes = [P, P, P, P, P, I, I, I, I, F, P, P]
    obj.evaluate.restype = C.c_longlong
    obj.symmetric5.argtypes = [P, P, P, I, I, F, P, P]
    obj.symmetric5.restype = C.c_longlong
    return obj


def _tree(x, inv, w, leaf):
    n, d = x.shape
    p = np.empty(n, np.int32)
    nodes = np.zeros((4 * ((n + leaf - 1) // leaf), 21))
    size = _native().tree(
        x.ctypes.data,
        inv.ctypes.data,
        w.ctypes.data,
        n,
        d,
        leaf,
        p.ctypes.data,
        nodes.ctypes.data,
    )
    return p, nodes[:size]


def _frontier(nodes, limit):
    idx = nodes.view(np.int32)[:, 38:]
    a = 0
    result = []
    while a < len(idx):
        b, e, end, leaf = idx[a]
        if leaf or e - b <= limit:
            result.append(a)
            a = end
        else:
            a += 1
    return np.asarray(result, np.int32)


@lru_cache(None)
def _module(d):
    import cupy as cp

    code = "\n".join(
        (ROOT / name).read_text() for name in ("node.h", "p3.cuh", "kernel.cu")
    )
    return cp.RawModule(code=code, options=("-std=c++17", f"-DDIM={d}"))


def _gpu(x, q, s, t, cut):
    import cupy as cp

    d, m = q.shape
    n = x.shape[1]
    mod = _module(d)
    sq = _frontier(s, max(2048, (n + 63) // 64))
    qq = _frontier(t, 64)
    nj = len(qq)
    chunks = len(sq)
    X, Q, S, T, A, B = map(cp.asarray, [x, q, s, t, sq, qq])
    parts = cp.zeros((chunks, m), cp.float64)
    count = cp.empty((chunks, nj), cp.int64)
    y = cp.empty(m, cp.float64)
    mod.get_function("dual")(
        ((nj + 3) // 4, chunks),
        (128,),
        (
            X,
            Q,
            S,
            T,
            A,
            B,
            np.int32(nj),
            np.int32(n),
            np.int32(m),
            np.float64(cut),
            parts,
            count,
        ),
    )
    mod.get_function("finish")(
        ((m + 127) // 128,),
        (128,),
        (X, Q, np.int32(n), np.int32(m), np.int32(chunks), parts, y),
    )
    return y.get(), int(count.get().sum())


def _symmetric(a, s, cut, backend):
    n = a.shape[1]
    if backend == "cpu":
        jobs = _frontier(s, 32)
        parts = np.zeros((min(len(jobs), 32), n))
        r = np.empty(n)
        pairs = _native().symmetric5(
            a.ctypes.data,
            s.ctypes.data,
            jobs.ctypes.data,
            len(jobs),
            n,
            cut,
            parts.ctypes.data,
            r.ctypes.data,
        )
        return r, pairs
    import cupy as cp

    mod = _module(a.shape[0] - 2)
    sq = _frontier(s, 512)
    qq = _frontier(s, 64)
    nj = len(qq)
    chunks = (n + 31) // 32
    X, S, A, B = map(cp.asarray, [a, s, sq, qq])
    parts = cp.zeros((chunks, n), cp.float64)
    count = cp.empty((len(sq), nj), cp.int64)
    y = cp.empty(n, cp.float64)
    mod.get_function("sym")(
        ((nj + 3) // 4, len(sq)),
        (128,),
        (X, S, A, B, np.int32(nj), np.int32(n), np.float64(cut), parts, count),
    )
    mod.get_function("finish")(
        ((n + 127) // 128,),
        (128,),
        (X, X, np.int32(n), np.int32(n), np.int32(chunks), parts, y),
    )
    return y.get(), int(count.get().sum())


def _evaluate(x, query, h, backend, eps):
    n, d = x.shape
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        inv = 0.5 / (h * h)
    if not np.isfinite(inv).all() or np.any(inv <= 0):
        raise ValueError("rescale data and bandwidths for FP64 inverse variances")
    w = -d * np.log(h)
    shift = w.max()
    w -= shift
    symmetric = query is None and d == 5 and n <= 110000 and np.all(h == h[0])
    p, s = _tree(x, inv, w, 32 if symmetric else 128)
    a = np.ascontiguousarray(np.vstack((x[p].T, inv[p], w[p])))
    if query is None:
        query = x
        lower = w
        scale = inv
    else:
        # Any one Gaussian bounds the total from below. Choose a wide
        # anchor in canonical tree order and round its log mass down.
        j = p[inv[p].argmin()]
        lower = w[j] - inv[j] * ((query - x[j]) ** 2).sum(1) * (1.0 + 1.0e-13)
        scale = np.ones(len(query))
    m = len(query)
    if not symmetric:
        order, t = _tree(query, scale, lower, 32)
        q = np.ascontiguousarray(query[order].T)
    cut = math.log(eps / 4 / n) if eps else -760.0 - math.log(n)
    if symmetric:
        order = p
        r, pairs = _symmetric(a, s, cut, backend)
    elif backend == "cuda":
        r, pairs = _gpu(a, q, s, t, cut)
    else:
        jobs = _frontier(t, 256)
        r = np.zeros(m)
        c = np.zeros(m)
        pairs = _native().evaluate(
            a.ctypes.data,
            q.ctypes.data,
            s.ctypes.data,
            t.ctypes.data,
            jobs.ctypes.data,
            len(jobs),
            n,
            m,
            d,
            cut,
            r.ctypes.data,
            c.ctypes.data,
        )
    result = np.empty(m)
    result[order] = (r + shift) - (math.log(n) + d / 2 * math.log(2 * math.pi))
    if not np.isfinite(result).all():
        raise FloatingPointError(
            "rescale input to represent squared distances and log densities"
        )
    return result, dict(
        symmetric=bool(symmetric),
        tree_pairs=pairs,
        pruned_fraction=1 - pairs / (m * n),
        omission_bound=eps / 4,
    )


def logpdf(
    x,
    query=None,
    *,
    adaptive=False,
    bandwidth=None,
    eps=0.0,
    backend="cpu",
    return_stats=False,
):
    """Return log densities, optionally with per-pass traversal diagnostics.

    eps in [1e-12, 1] budgets truncation relative to the exact KDE using
    these widths. It does not bound floating-point roundoff. Natural logs.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    if (
        x.ndim != 2
        or not 1 <= x.shape[1] <= 8
        or not len(x)
        or not np.isfinite(x).all()
    ):
        raise ValueError("finite nonempty (n,1..8) required")
    n, d = x.shape
    if query is not None:
        query = np.ascontiguousarray(query, dtype=np.float64)
        if (
            query.ndim != 2
            or query.shape[1] != d
            or not len(query)
            or not np.isfinite(query).all()
        ):
            raise ValueError("invalid query")
    if backend not in ("cpu", "cuda") or (eps != 0 and not 1e-12 <= eps <= 1):
        raise ValueError("backend or eps")
    # Native and CUDA kernels use 32-bit indexing, including partial sums.
    if (
        n > 100_000_000
        or (query is not None and len(query) > 15_000_000)
        or (backend == "cuda" and query is None and n > 15_000_000)
    ):
        raise ValueError("input exceeds native indexing limits")
    if bandwidth is None:
        bandwidth = (4 / (n * (d + 2))) ** (1 / (d + 4))
    if adaptive and np.ndim(bandwidth):
        raise ValueError("adaptive requires scalar pilot width")
    h = np.broadcast_to(np.asarray(bandwidth, float), (n,)).copy()
    if not np.isfinite(h).all() or (h <= 0).any():
        raise ValueError("positive finite bandwidth required")
    info = {}
    if adaptive:
        pilot, info["pilot"] = _evaluate(x, None, h, backend, 0.0)
        h *= np.exp(0.5 * (math.fsum(pilot) / n - pilot))
    y, info["score"] = _evaluate(x, query, h, backend, eps)
    return (y, info) if return_stats else y


# Registry name without shadowing the Python standard library's statistics module.
PRIMITIVE = "statistics.kde_dualtree"
kde_dualtree = logpdf
