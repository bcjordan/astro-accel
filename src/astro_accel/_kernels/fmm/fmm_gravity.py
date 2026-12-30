"""Plummer-softened Cartesian FMM. Uses the (3,N) convention of astro_accel.nbody."""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag

ROOT = Path(__file__).resolve().parent


@lru_cache(None)
def _lib(gpu):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "fmm.so"
        if gpu:
            cmd = ["nvcc", "-arch=native", "-Xcompiler=-fPIC", "kernel.cu"]
        else:
            cmd = [
                "g++",
                avx2_flag(),
                "-mfma",
                "-fopenmp",
                "-fno-math-errno",
                "-fPIC",
                "kernel.cpp",
            ]
        subprocess.run(
            cmd + ["-std=c++17", "-O3", "-shared", "-o", str(path)],
            check=True,
            cwd=ROOT,
        )
        lib = ct.CDLL(str(path))
    if not gpu:
        i, v = ct.c_int, ct.c_void_p
        lib.solve.argtypes = [i, v, v, ct.c_double, i, i, v, v, v]
        lib.solve.restype = i
    return lib


def fmm_gravity(
    x, m, eps, G=4.30091e-3, *, p=8, backend="cpu", return_stats=False, mixed=False
):
    """Return (ax,ay,az,phi) as (4,N) float64. Inputs must use consistent units.

    p is the total Taylor degree of the potential. eps is positive. The
    CUDA path offloads M2L and P2P and requires nvcc and SM >= 6.0.
    Both paths require x86 AVX2/FMA, g++ and OpenMP. mixed=True is the
    CPU-only diagnostic with FP32 M2L and L2P. Use return_stats for counts.
    """
    x, m = (
        np.ascontiguousarray(x, dtype=np.float64),
        np.ascontiguousarray(m, dtype=np.float64),
    )
    if m.ndim != 1 or not 0 < m.size < 2**26 or x.shape != (3, m.size):
        raise ValueError("expected x (3,N), m (N,), 0 < N < 2**26")
    if (
        not np.isfinite(x).all()
        or not np.isfinite(m).all()
        or not np.isfinite([eps, G]).all()
        or eps <= 0
    ):
        raise ValueError("expected finite inputs and positive softening")
    if (
        backend not in ("cpu", "cuda")
        or (mixed and backend != "cpu")
        or p not in (4, 6, 8, 10)
    ):
        raise ValueError("invalid backend, diagnostic mode or order")
    output = np.empty((4, m.size))
    stats = np.empty(5, dtype=np.int64)
    device = _lib(True).launch if backend == "cuda" else None
    err = _lib(False).solve(
        m.size,
        x.ctypes.data,
        m.ctypes.data,
        eps * eps,
        int(p),
        int(mixed),
        device,
        output.ctypes.data,
        stats.ctypes.data,
    )
    if err:
        raise RuntimeError(
            f"FMM error {err} (-1 allocation, -2 pair coverage, positive CUDA status)"
        )
    output *= G
    if return_stats:
        return output, dict(
            zip(("cells", "leaves", "m2l", "p2p", "represented_far"), map(int, stats))
        )
    return output
