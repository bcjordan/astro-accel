import ctypes as ct

import numpy as np

from ..build import native_library
from .reference import vector


class Scanner:
    def __init__(self, backend):
        self.lib = native_library(
            __file__,
            "orbit.cu" if backend == "cuda" else "orbit.cpp",
            backend == "cuda",
            () if backend == "cuda" else ("-mfma",),
        )
        self.fn = self.lib.scan
        self.fn.argtypes = [ct.c_int, ct.c_int] + [
            np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        ] * 3
        self.fn.restype = ct.c_int

    def __call__(self, star, grid, *, audit=False):
        t, D, b, r = star
        grid = np.ascontiguousarray(grid, dtype=float)
        if (
            grid.ndim != 2
            or grid.shape[1] != 3
            or not np.isfinite(grid).all()
            or np.any(grid[:, 0] <= 0)
            or np.any((grid[:, 1] < 0) | (grid[:, 1] >= 1))
        ):
            raise ValueError("expected elliptic P,e,Tp")
        if not len(grid):
            return np.empty(0), 0
        if len(t) > 96:
            return vector(star, grid), len(grid)
        H = D.copy()
        V = np.zeros_like(H)
        u = r.copy()
        for j in range(5):
            v = H[j:, j].copy()
            v[0] += np.copysign(np.linalg.norm(v), v[0])
            v /= np.linalg.norm(v)
            V[j:, j] = v
            H[j:, j:] -= 2 * np.outer(v, v @ H[j:, j:])
            u[j:] -= 2 * v * (v @ u[j:])
        data = np.ascontiguousarray(np.vstack([t, D[:, :2].T, u, V.T]))
        out = np.empty(len(grid))
        err = self.fn(len(t), len(grid), data, grid, out)
        if err:
            raise RuntimeError(err)
        bad = (grid[:, 0] > np.ptp(t)) | (grid[:, 1] > 0.9) | ~np.isfinite(out)
        if audit:
            return out, 0
        if bad.any():
            out[bad] = vector(star, grid[bad])
        return out, int(bad.sum())
