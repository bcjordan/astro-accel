"""Monte Carlo transport on the nonuniform four-band disk grid."""

import ctypes as ct
import operator
import time

import numpy as np

from ._dispatch import cuda_available, use_gpu
from ._kernels.build import native_library
from ._kernels.transport import rt_mcrt_bvh as rt


def mcrt_dda(depth, n, *, backend="auto"):
    """Trace a positive multiple of four packets. Return diagnostics and 4×128×128 peel-off maps."""
    n = operator.index(n)
    if not 0 < n < 2**29 or n % 4 or not 0 < depth < np.inf:
        raise ValueError("invalid optical depth or packet count")
    if backend == "auto":
        backend = "cuda" if cuda_available() else "cpu"
    if use_gpu(backend):
        return rt.transfer(depth, n)
    fn = native_library(rt.__file__, "disk.cu", flags=("-x", "c++")).cpuRun
    ptr = ct.c_void_p
    fn.argtypes = [ptr, ptr, ct.c_double, ct.c_int, ptr, ptr]
    fn.restype = None
    start = time.perf_counter()
    edges, rho = rt.disk_grid()
    stats = np.empty((n, 6))
    image = np.zeros((4, 128, 128))
    t = time.perf_counter()
    fn(
        edges.ctypes.data,
        rho.ctypes.data,
        depth,
        n,
        stats.ctypes.data,
        image.ctypes.data,
    )
    totals = stats.reshape(-1, 4, 6).sum(0)
    end = time.perf_counter()
    return rt.summary(totals, n, end - t, end - start), image * (4 / n)
