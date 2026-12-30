"""Batched symmetric ICCF with host FR/RSS and CPU or CUDA correlation."""

import subprocess
from ctypes import CDLL, c_char_p, c_int, c_void_p
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..._dispatch import avx2_flag
from .fixtures import LAGS, draws


@lru_cache(maxsize=2)
def build(backend):
    """Build once per process. The GPU target is NVIDIA Ada (sm_89)."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be cpu or cuda")
    root = Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:

        def load(source, cmd):
            dest = Path(tmp) / (source + ".so")
            subprocess.run(
                [
                    *cmd,
                    "-O3",
                    "-std=c++17",
                    "-shared",
                    str(root / source),
                    "-o",
                    str(dest),
                ],
                check=True,
            )
            return CDLL(str(dest))

        host = load(
            "native.cpp", ["g++", "-fPIC", avx2_flag(), "-ffp-contract=off", "-fopenmp"]
        )
        host.pack.argtypes = [c_int] * 2 + [c_void_p] * 5
        host.pack.restype = None
        host.extract.argtypes = [c_int] * 2 + [c_void_p] * 3
        host.extract.restype = None
        if backend == "cuda":
            device = load(
                "device.cu", ["nvcc", "-arch=sm_89", "-Xcompiler=-fPIC", "--fmad=false"]
            )
            kernel = device.gpu
            kernel.restype = c_char_p
        else:
            kernel = host.cpu
            kernel.restype = None
        kernel.argtypes = [c_int] * 4 + [c_void_p] * 6
        return host, kernel


def iccf_reverberation(
    first, second, *, n_mc=10000, seed=0, backend="cpu", lags=LAGS, realizations=None
):
    """Pass (N,3) arrays with strictly increasing times, fluxes and errors.

    Returns (r, stats). Row zero is the original, subsequent rows are draws.
    Columns of stats: raw peak lag, centroid (0 when invalid), interior peak
    passing r>0.8, joint success. Use only joint successes for distributions.
    To reuse randomness, pass two (counts, standard_normals) tuples, with
    arrays of shape (n_mc, N) per band. Use n_mc=0 for just the original.
    """
    lags = np.ascontiguousarray(lags, dtype=np.float64)
    if (
        lags.ndim != 1
        or len(lags) < 3
        or not np.isfinite(lags).all()
        or (np.diff(lags) <= 0).any()
    ):
        raise ValueError("Need at least three increasing finite lags")
    if not isinstance(n_mc, (int, np.integer)) or not 0 <= n_mc < 2**31 - 1:
        raise ValueError("Invalid number of realizations")
    if realizations is not None and len(realizations) != 2:
        raise ValueError("Need one draw set per band")
    host, kernel = build(backend)
    rng = np.random.default_rng(seed)
    rows = n_mc + 1
    packed = []
    for j, band in enumerate((first, second)):
        p = np.ascontiguousarray(band, dtype=np.float64)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or len(p) < 2
            or not np.isfinite(p).all()
            or (np.diff(p[:, 0]) <= 0).any()
            or (p[:, 2] < 0).any()
        ):
            raise ValueError("Invalid time, flux or error")
        n = len(p)
        c, z = draws(n, n_mc, rng) if realizations is None else realizations[j]
        c = np.asarray(c)
        z = np.ascontiguousarray(z, dtype=np.float64)
        if (
            c.shape != (n_mc, n)
            or z.shape != c.shape
            or c.dtype.kind not in "iu"
            or (c < 0).any()
            or (c > n).any()
            or (c.sum(axis=1) != n).any()
            or not np.isfinite(z).all()
        ):
            raise ValueError("Invalid FR/RSS arrays")
        c = np.ascontiguousarray(c, dtype=np.int32)
        data = np.zeros((rows, 3, n))
        sizes = np.empty(rows, dtype=np.int32)
        host.pack(
            n_mc,
            n,
            p.ctypes.data,
            c.ctypes.data,
            z.ctypes.data,
            data.ctypes.data,
            sizes.ctypes.data,
        )
        packed.extend((data, sizes))
    r = np.empty((rows, len(lags)))
    stats = np.empty((rows, 4))
    error = kernel(
        rows,
        len(first),
        len(second),
        len(lags),
        *(v.ctypes.data for v in (*packed, lags, r)),
    )
    if error:
        raise RuntimeError(error.decode())
    host.extract(rows, len(lags), lags.ctypes.data, r.ctypes.data, stats.ctypes.data)
    return r, stats
