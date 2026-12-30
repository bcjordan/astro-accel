"""Equal-degree harmonic DDD. Input rows are x,y,z,weight in Mpc/h."""

import ctypes as ct
import math

import numpy as np

from ..build import native_library

L, M = np.tril_indices(9)
B, D = np.tril_indices(10)
norm = np.array(
    [
        (2 * l + 1)
        / (4 * np.pi)
        * (1 + (m > 0).item())
        * math.factorial(l - m)
        / math.factorial(l + m)
        for l, m in zip(L, M)
    ]
)


def isotropic(a):
    return np.add.reduceat(a, np.flatnonzero(M == 0), axis=0)


class ThreePCF:
    def __init__(self, gpu=False):
        self.run = native_library(
            __file__, "three.cu" if gpu else "three.cpp", gpu
        ).compute
        self.run.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int]
        self.run.restype = ct.c_int

    def __call__(self, data, threads=1):
        p = np.ascontiguousarray(data, dtype=np.float64)
        if (
            p.ndim != 2
            or p.shape[1] != 4
            or not 0 < len(p) < 2**28
            or not np.isfinite(p).all()
            or np.max(abs(p[:, :3])) > 1e10
            or not 1 <= threads <= 256
        ):
            raise ValueError(
                "expected finite nonempty Nx4 catalog, bounded coordinates and 1..256 threads"
            )
        packed = np.zeros((55, 45))
        status = self.run(len(p), p.ctypes.data, packed.ctypes.data, threads)
        if status:
            raise RuntimeError(f"CUDA error {status}")
        a = np.empty((45, 10, 10))
        a[:, B, D] = a[:, D, B] = (packed * norm).T
        return a
