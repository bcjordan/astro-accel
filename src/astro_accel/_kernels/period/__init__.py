import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag
from .reference import prep

root = Path(__file__).resolve().parent


@lru_cache(None)
def native():
    with tempfile.TemporaryDirectory() as d:
        so = d + "/scan.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                avx2_flag(),
                "-ffp-contract=off",
                "-fopenmp",
                "-fPIC",
                "-shared",
                str(root / "pdm_aov_kernel.cpp"),
                "-o",
                so,
            ],
            timeout=90,
            check=True,
        )
        fn = ct.CDLL(so).scan
        fn.argtypes = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")] * 4 + [
            ct.c_int,
            ct.c_int,
            ct.c_double,
            ct.c_int,
            ct.c_int,
        ]
        fn.restype = None
        return fn


@lru_cache(None)
def cuda():
    import cupy as cp

    return cp.RawKernel(
        (root / "pdm_aov_kernel.cu").read_text(), "warp_scan", options=("--fmad=false",)
    )


def scan(t, y, f, threads=1, simd=True, gpu=False, warps=4):
    t, y, f, total = prep(t, y, f)
    n, m = len(t), len(f)
    if not (1 <= threads <= 256 and 1 <= warps <= 32 and max(m, n) < 2**29):
        raise ValueError("invalid dimensions")
    if gpu:
        import cupy as cp

        out = cp.empty((m, 2), dtype="d")
        cuda()(
            ((m + warps - 1) // warps,),
            (warps * 32,),
            (
                cp.asarray(t),
                cp.asarray(y),
                cp.asarray(f),
                out,
                np.int32(n),
                np.int32(m),
                total,
            ),
        )
        return out.get()
    out = np.empty((m, 2))
    native()(t, y, f, out, n, m, total, threads, int(simd))
    return out


def repair(out, t, y, f, full=False):
    # Very large F or negative F can signal cancellation in cover zero.
    bad = np.flatnonzero(
        (out[:, 0] < 1e-7) | (out[:, 1] < 0) | (out[:, 1] > 1e8) | np.isinf(out[:, 1])
    )
    # Recheck the complete numerical tie set around either extremum.
    for scores, extreme in [(out[:, 0], np.nanmin), (out[:, 1], np.nanmax)]:
        if not np.isnan(scores).all():
            near = np.flatnonzero(
                np.isclose(scores, extreme(scores), rtol=1e-10, atol=1e-10)
            )
            if len(near) > 1:
                bad = np.union1d(bad, near)
    if full:
        bad = np.arange(len(f))
    if len(bad):
        t, y, g, total = prep(t, y, np.asarray(f)[bad])
        n = len(y)
        for i, freq in zip(bad, g):
            v = t * freq
            cell = ((v - np.floor(v)) * 64).astype(int) % 64
            w = 0.0
            df = 0
            for shift in [0, 1]:
                idx = ((cell - shift) % 64) // 2
                counts = np.bincount(idx, minlength=32)
                k = np.count_nonzero(counts)
                means = np.bincount(idx, y, minlength=32) / np.maximum(counts, 1)
                ss = np.sum((y - means[idx]) ** 2)
                w += ss
                df += n - k
                if not shift:
                    out[i, 1] = (
                        (total - ss) * (n - k) / ((k - 1) * ss) if k > 1 else np.nan
                    )
            out[i, 0] = w * (n - 1) / (df * total)
    return len(bad)


def stable_scan(t, y, f, **options):
    out = scan(t, y, f, **options)
    repair(out, t, y, f)
    return out
