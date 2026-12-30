"""Trace-regularized FP64 flexible multiband Lomb–Scargle power."""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag

_ROOT = Path(__file__).resolve().parent


@lru_cache(None)
def _cpu():
    with tempfile.TemporaryDirectory() as tmp:
        path = tmp + "/native.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                avx2_flag(),
                "-mfma",
                "-ffp-contract=off",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(_ROOT / "native.cpp"),
                "-o",
                path,
            ],
            check=True,
            timeout=60,
        )
        fn = ct.CDLL(path).scan_cpu
    fn.argtypes = (
        [ct.c_int] * 3 + [ct.c_void_p] * 5 + [ct.c_double] * 3 + [ct.c_int, ct.c_void_p]
    )
    fn.restype = None
    return fn


@lru_cache(None)
def _gpu(device):
    import cupy as cp

    src = "\n".join((_ROOT / name).read_text() for name in ("normal.h", "device.cu"))
    return cp.RawModule(
        code=src,
        options=("--std=c++17",),
        name_expressions=[f"scan_gpu<{d}>" for d in (3, 5, 7)],
    )


def _ordered_power(t, b, d, yw, omega, labels, h, reg):
    """Original-order FP64 normal solve for sensitive higher-order bins."""
    phase = omega * t
    first = np.stack((np.ones_like(t), np.sin(phase), np.cos(phase)))
    base = [first]
    for j in range(2, h + 1):
        angle = (j * omega) * t
        base.append(np.stack((np.sin(angle), np.cos(angle))))
    blocks = [np.where(b == label, first, 0.0) for label in labels]
    xt = np.vstack(base + blocks) / d
    M = xt @ xt.T
    M.ravel()[:: len(M) + 1][2 * h + 1 :] += np.trace(M) * reg
    rhs = xt @ yw
    try:
        theta = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        theta = np.linalg.lstsq(M, rhs, rcond=None)[0]
    return (rhs @ theta) / (yw @ yw)


def multiband_ls(
    t,
    y,
    bands,
    frequency,
    dy=None,
    *,
    nterms_base=1,
    nterms_band=1,
    reg_band=1e-6,
    backend="cpu",
    threads=4,
    diagnostics=None,
):
    """Standard flexible power for vector inputs in consistent time units.

    Center each band with inverse variance weights. Shared orders 1..3 and
    residual order 1 only. Times are used as supplied. Prefer a nearby epoch.
    Backend 'cpu' needs GCC with AVX2/FMA/OpenMP, 'cuda' needs CuPy + NVRTC.
    Weak higher-order pivots trigger an original-order
    dense NumPy solve on the host. Pass a dict as diagnostics for counts.
    Nonfinite results raise FloatingPointError. No power clipping.
    """
    if nterms_base not in (1, 2, 3) or nterms_band != 1 or not (0 < reg_band < np.inf):
        raise ValueError(
            "expected 1..3 base harmonics, one band harmonic and positive regularization"
        )
    if (
        not isinstance(threads, int)
        or not 1 <= threads <= 256
        or backend not in ("cpu", "cuda")
    ):
        raise ValueError("invalid threads or backend")
    h = int(nterms_base)
    t, y, f = (np.asarray(v, dtype=np.float64) for v in (t, y, frequency))
    d = np.ones_like(t) if dy is None else np.asarray(dy, dtype=np.float64)
    b = np.asarray(bands)
    if (
        any(
            v.ndim != 1 or not 0 < v.size < 2**30 or not np.isfinite(v).all()
            for v in (t, y, f, d)
        )
        or not (t.shape == y.shape == b.shape == d.shape)
        or np.any(d <= 0)
        or np.any(f <= 0)
    ):
        raise ValueError(
            "expected finite 1-D series, matching shapes and positive errors and frequencies"
        )
    if b.dtype.kind in "fc" and not np.isfinite(b).all():
        raise ValueError("nonfinite band")
    labels, idx, counts = np.unique(b, return_inverse=True, return_counts=True)
    edges = np.r_[0, counts.cumsum()].astype(np.int32)
    order = idx.argsort(kind="stable")
    input_t, input_d = t, d
    t, y, d = t[order], y[order], d[order]
    w = 1 / d**2
    variable = False
    for l, r in zip(edges[:-1], edges[1:]):
        z = y[l:r]
        variable |= bool(np.ptp(z))
        z -= np.average(z, weights=w[l:r])
    yw = y / d
    norm = yw @ yw
    if not variable or not 0 < norm < np.inf:
        raise ValueError("no finite within-band variance")
    inv = 1 / d
    ridge = reg_band * (h + 3) * w.sum()
    omega = np.ascontiguousarray((2 * np.pi) * f)
    n, k = f.size, len(labels)
    if backend == "cpu":
        step = 0.0
        if n >= 4:
            trial = (omega[-1] - omega[0]) / (n - 1)
            # Bound both the neglected second-order phase correction and drift.
            maxt = np.max(np.abs(t))
            if (
                abs(trial) * maxt <= 2
                and np.max(np.abs(np.diff(omega) - trial)) * maxt < 1e-10
            ):
                step = trial
        if n % 4:
            omega = np.pad(omega, (0, 4 - n % 4), mode="edge")
            # Padded lanes are discarded. Duplicate the last value only there.
        out = np.empty((1 + int(h > 1), len(omega)))
        _cpu()(
            h,
            n,
            k,
            *(v.ctypes.data for v in (edges, t, inv, yw, omega)),
            ridge,
            norm,
            step,
            threads,
            out.ctypes.data,
        )
        p = out[0, :n]
    else:
        import cupy as cp

        fn = _gpu(cp.cuda.Device().id).get_function(f"scan_gpu<{2 * h + 1}>")
        result = cp.empty((1 + int(h > 1), n), dtype=cp.float64)
        fn(
            ((n + 127) // 128,),
            (128,),
            (
                np.int32(n),
                np.int32(k),
                cp.asarray(edges),
                cp.asarray(np.stack((t, inv, yw))),
                cp.asarray(omega),
                np.float64(ridge),
                np.float64(norm),
                result,
            ),
        )
        out = result.get()
        p = out[0]
    count = 0
    if h > 1:
        weak = np.flatnonzero((out[1, :n] < 0.01 * w.sum()) | ~np.isfinite(p))
        count = len(weak)
        if count:
            original = np.empty_like(yw)
            original[order] = yw
            for j in weak:
                p[j] = _ordered_power(
                    input_t, b, input_d, original, omega[j], labels, h, reg_band
                )
    if diagnostics is not None:
        diagnostics["ordered_bins"] = count
    if not np.isfinite(p).all():
        raise FloatingPointError("singular or nonfinite multiband fit")
    return p
