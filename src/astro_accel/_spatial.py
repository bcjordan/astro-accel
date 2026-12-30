import tempfile
from pathlib import Path
from threading import RLock

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ._dispatch import dispatch
from ._kernels import fof_knn as halo
from ._kernels import pairs


@dispatch
def angular_pairs(data, random, *, backend="auto"):
    """DD, DR and RR chord counts in 16 right-closed angular bins."""
    a, b = [np.ascontiguousarray(v, float) for v in (data, random)]
    if any(
        x.shape != (len(x), 3) or not 0 < len(x) <= 131072 or not np.isfinite(x).all()
        for x in (a, b)
    ):
        raise ValueError("expected finite Cartesian unit vectors")
    return (
        pairs.dense(a, b)
        if backend == "numpy"
        else pairs.native(a, b, backend == "cuda")
    )


@dispatch
def fof_knn(x, b, width=16, *, backend="auto"):
    """Minimum component index and exact tenth-neighbor distance in Cartesian space."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 11 or b <= 0 or width <= 0:
        raise ValueError(
            "expected at least eleven Cartesian triples and positive lengths"
        )
    if backend != "numpy":
        return halo.solve(
            x,
            b,
            width,
            threads=128 if backend == "cuda" else 4,
            backend="gpu" if backend == "cuda" else "solve",
        )
    tree = cKDTree(x)
    i, j = tree.query_pairs(b, output_type="ndarray").T
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(x), len(x)))
    n, labels = connected_components(graph, directed=False)
    ids = np.full(n, len(x), np.int32)
    np.minimum.at(ids, labels, np.arange(len(x)))
    return ids[labels], tree.query(x, k=11)[0][:, -1]


__all__ = ["angular_pairs", "fof_knn"]


def _gather_cpu(points, q, h):
    from scipy.spatial import cKDTree

    # Inflate the candidate search, then apply the same ordered FP64 predicate as the device.
    candidates = cKDTree(points).query_ball_point(q, h + 2e-15)
    parts = []
    for p, r, ids in zip(q, h, candidates):
        idx = np.asarray(ids, np.int32)
        x, y, z = (points[idx] - p).T
        parts.append(idx[x * x + y * y + z * z <= r * r])
    offsets = np.cumsum([0] + list(map(len, parts)), dtype=np.int64)
    if offsets[-1] >= 2**31:
        raise OverflowError("CSR exceeds int32")
    return offsets.astype(np.int32), np.concatenate(parts)


_pipelines = {}
_pipeline_lock = RLock()


def _context(cp):
    cp.cuda.runtime.free(0)
    return cp.cuda.runtime.getDevice(), cp.cuda.driver.ctxGetCurrent()


def clear_optix_cache():
    """Release the current CUDA context's pipeline and scratch space."""
    import cupy as cp

    with _pipeline_lock:
        pipeline = _pipelines.pop(_context(cp), None)
        if pipeline is not None:
            pipeline.close()


def _gather_gpu(points, q, h, backend, token=None):
    import cupy as cp

    from ._kernels.transport import rt_mcrt_bvh as rt

    if backend == "cuda":
        return rt.neighbors(points, q, h, "bvh")
    # The native build and launch use stream zero. Keep the entire two-pass
    # gather serialized so no other query can overwrite the live handle.
    with _pipeline_lock, cp.cuda.Stream.null:
        key = _context(cp)
        if key not in _pipelines:
            with tempfile.TemporaryDirectory() as tmp:
                _pipelines[key] = rt.Optix("gather.cu", Path(tmp))
        return rt.neighbors(points, q, h, "optix", _pipelines[key], token)


def _points(points):
    p = np.ascontiguousarray(points, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not 0 < len(p) < 2**29
        or not np.isfinite(p).all()
        or p.min() < -0.5
        or p.max() > 0.5
    ):
        raise ValueError("expected finite unit-cube points")
    return p


def _queries(q, h):
    q = _points(q)
    h = np.ascontiguousarray(h, float)
    if h.shape != (len(q),) or not np.isfinite(h).all() or h.min() < 0 or h.max() > 2:
        raise ValueError("expected one finite radius in [0,2] per query")
    return q, h


class OptixGatherPlan:
    """Snapshot fixed query centers and radii. Call plan(points) on fresh clouds.

    The first call builds query boxes. Consecutive calls reuse them. Switching
    plans or clearing the cache safely triggers a rebuild on next use.
    """

    def __init__(self, q, h):
        q, h = _queries(q, h)
        self._q, self._h = q.copy(), h.copy()
        self._token = object()

    def __call__(self, points):
        return _gather_gpu(_points(points), self._q, self._h, "optix", self._token)


def optix_neighbors(points, q, h, *, backend="auto", return_backend=False):
    """Variable-radius inclusive CSR gather in [-.5,.5]³. IDs within each row are unordered."""
    import subprocess

    from ._dispatch import cuda_available

    p = _points(points)
    q, h = _queries(q, h)
    if backend not in ("auto", "cpu", "cuda", "optix"):
        raise ValueError("unknown gather backend")
    choices = (
        ("optix", "cuda", "cpu")
        if backend == "auto" and cuda_available()
        else ("cpu" if backend == "auto" else backend,)
    )
    for name in choices:
        try:
            result = (
                _gather_cpu(p, q, h) if name == "cpu" else _gather_gpu(p, q, h, name)
            )
        except (OSError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
            if backend != "auto" or name == "cpu":
                raise
            import warnings

            warnings.warn(f"{name} gather unavailable: {exc}", RuntimeWarning)
            continue
        return (*result, name) if return_backend else result


__all__ += ["OptixGatherPlan", "clear_optix_cache", "optix_neighbors"]
