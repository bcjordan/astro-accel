"""FP64 eight-observation Gauss/BK batch solver in a rotated barycentric frame."""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag


@lru_cache(None)
def _kernel(gpu):
    src = Path(__file__).with_name("kernel.cuh")
    if gpu:
        import cupy as cp

        return cp.RawKernel(
            src.read_text(),
            "batch",
            options=(
                "--std=c++17",
                "--fmad=false",
                "--prec-div=true",
                "--prec-sqrt=true",
            ),
        )
    with tempfile.TemporaryDirectory() as tmp:
        lib = tmp + "/orbit.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                avx2_flag(),
                "-fopenmp",
                "-fPIC",
                "-shared",
                "-x",
                "c++",
                str(src),
                "-o",
                lib,
            ],
            check=True,
        )
        fn = ct.CDLL(lib).batch
        fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p]
        fn.restype = None
        return fn


def fit(x, backend="cpu"):
    """Input shape (n,59). Eight (dt,obs_xyz,xi,eta) rows, Sun xyz/vxyz,
    forecast dt and observer xyz, TAN 1-sigma. Units AU, TDB day, radians.
    Epoch is observation index 3. Output sky covariance in arcsec^2.
    Invalid rows must be discarded via valid.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    if backend not in ("cpu", "cuda") or x.ndim != 2 or x.shape[1] != 59 or not len(x):
        raise ValueError("provide a nonempty (n,59) batch and cpu or cuda")
    if (
        not np.isfinite(x).all()
        or np.any(x[:, 58] <= 0)
        or np.any(x[:, 18] != 0)
        or np.any(np.diff(x[:, :48:6], axis=1) <= 0)
    ):
        raise ValueError("need finite sorted rows with dt[3]=0 and positive sigma")
    n = len(x)
    if backend == "cuda":
        import cupy as cp

        buf = cp.zeros((n, 95), dtype=cp.float64)
        _kernel(True)(((n + 63) // 64,), (64,), (np.int32(n), cp.asarray(x), buf))
        y = buf.get()
    else:
        y = np.zeros((n, 95))
        _kernel(False)(n, x.ctypes.data, y.ctypes.data)
    return dict(
        gauss=y[:, 0].astype(bool),
        valid=(y[:, 1] > 0) & np.isfinite(y).all(1),
        chi=y[:, 2],
        p=y[:, 3:9],
        state=y[:, 9:15],
        cov=y[:, 15:51].reshape(-1, 6, 6),
        u=y[:, 51:54],
        sky=y[:, 54:58].reshape(-1, 2, 2),
        tau=y[:, 58],
        stm=y[:, 59:].reshape(-1, 6, 6),
    )


def vet(y):
    """99% chi-square cut, 16 measurements minus 6 fitted parameters."""
    return y["valid"] & (y["chi"] <= 23.209251158954356)


def ellipse(y):
    """Principal one-sigma axes (major,minor), PA radians east of local north."""
    a = y["sky"]
    w, v = np.linalg.eigh((a + a.transpose(0, 2, 1)) * 0.5)
    return np.sqrt(w[:, ::-1]), np.arctan2(v[:, 0, 1], v[:, 1, 1]) % np.pi
