"""Zero-mean GP. X[star, (time,residual,noise variance), sample].
P[trial,term,:] = (a,c,b,w) for exp(-c h)(a cos(w h)+b sin(w h)).
Use (a,c,a,-1) for exact Matérn-3/2, (a,c,0,0) for OU.
Caller is responsible for PSD mixture parameters. Invalid pivots return NaN.
"""

import ctypes as ct
import functools
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag

root = Path(__file__).parent


@functools.lru_cache(None)
def strict_build(gpu):
    src = root / "strict.cu"
    if gpu:
        import cupy as cp

        return cp.RawKernel(src.read_text(), "strict", options=("--fmad=false",))
    with tempfile.TemporaryDirectory() as d:
        so = d + "/strict.so"
        subprocess.run(
            [
                "g++",
                "-x",
                "c++",
                "-std=c++17",
                "-O3",
                avx2_flag(),
                "-ffp-contract=off",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                so,
            ],
            check=True,
        )
        fn = ct.CDLL(so).strict
        fn.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 7
        fn.restype = None
        return fn


def _transitions(h, cw, rate, gpu):
    phase = h[:, None] * cw[:, 1]
    e = np.exp(-h[:, None] * cw[:, 0])
    # Neighboring GPU threads traverse rates at a common cadence. A CPU
    # thread advances one rate at a time, so keep its two values adjacent.
    j, k = e * np.cos(phase), e * np.sin(phase)
    if gpu:
        table = np.stack([j, k], axis=1)
    else:
        table = np.empty((len(cw), len(h), 2))
        table[:, :, 0], table[:, :, 1] = j.T, k.T
    return table, np.exp(-h * rate)


@functools.lru_cache(maxsize=1)
def _cached_transitions(steps, frequencies, rate, gpu):
    # Cache exact spacings and rates only. Amplitudes, data and their
    # ordering are independent of the table and are always read afresh.
    return _transitions(
        np.frombuffer(steps), np.frombuffer(frequencies).reshape(-1, 2), rate, gpu
    )


def symmetric(x, p, gpu=False):
    """Strict rank-three SHO + OU with shared exact-step tables, batched over stars and trials."""
    x, p = [np.require(a, dtype="d", requirements=["C", "A"]) for a in (x, p)]
    m = len(p)
    if (
        x.ndim != 3
        or x.shape[1] != 3
        or p.shape != (m, 2, 4)
        or not (
            0 < m < 2**28
            and 1 <= x.shape[2] < 2**30
            and len(x) > 0
            and np.isfinite(x).all()
            and np.isfinite(p).all()
            and (x[:, 2] >= 0).all()
            and (np.diff(x[:, 0]) >= 0).all()
            and (p[:, 0, 3] >= 0).all()
            and not p[:, 1, 2:].any()
            and (p[:, 1, 1] == p[0, 1, 1]).all()
        )
    ):
        raise ValueError("requires SHO + shared-rate OU")
    cw, idx = np.unique(p[:, 0, 1::2], axis=0, return_inverse=True)
    idx = idx.astype("i").ravel()
    n = x.shape[2]
    # Bound the worst-case table across unrelated, irregular time grids.
    # A single star still needs its exact transitions, even above this limit.
    batch = min(65535, max(1, (256 << 20) // (16 * n * len(cw))))
    fn = strict_build(gpu)
    if gpu:
        import cupy as cp

        models, frequencies = cp.asarray(p), cp.asarray(idx)
    result = np.empty((len(x), m))
    for start in range(0, len(x), batch):
        stars = x[start : start + batch]
        h, dt = np.unique(np.diff(stars[:, 0]), return_inverse=True)
        if 2 * h.nbytes + cw.nbytes + 16 * len(h) * len(cw) <= 160 << 20:
            table, decay = _cached_transitions(
                h.tobytes(), cw.tobytes(), p[0, 1, 1], gpu
            )
        else:
            table, decay = _transitions(h, cw, p[0, 1, 1], gpu)
        dt = dt.astype("i").ravel()
        sizes = (n, m, len(cw) if gpu else len(h), len(stars))
        out = result[start : start + len(stars)]
        if gpu:
            y = cp.empty(out.shape, dtype="d")
            fn(
                ((m + 31) // 32, len(stars)),
                (32,),
                (
                    *map(np.int32, sizes),
                    cp.asarray(stars),
                    models,
                    cp.asarray(dt),
                    frequencies,
                    cp.asarray(table),
                    cp.asarray(decay),
                    y,
                ),
            )
            y.get(out=out)
        else:
            args = (stars, p, dt, idx, table, decay, out)
            fn(*sizes, *(v.ctypes.data for v in args))
    return result
