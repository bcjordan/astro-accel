"""Exact dyadic FP64 Radon scores for square, power-of-two images.

Input axes are [y,x]. Variance <=0, nonfinite data and True mask mean zero
weight. A score cube has axes [block, slope, offset + length - 1]. Quadrant
conventions and support are in PROTOCOL.md. Each yielded cube is host memory.
"""

import ctypes as ct
import subprocess
import tempfile
from decimal import Decimal, localcontext
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag

ROOT = Path(__file__).resolve().parent


def weighted(image, variance=1.0, mask=False):
    data = np.asarray(image, dtype=float)
    if data.ndim != 2 or data.shape[0] != data.shape[1]:
        raise ValueError("square image required")
    var = np.broadcast_to(np.asarray(variance, dtype=float), data.shape)
    valid = (
        np.isfinite(data)
        & np.isfinite(var)
        & (var > 0)
        & ~np.broadcast_to(np.asarray(mask, bool), data.shape)
    )
    out = np.zeros((2, *data.shape))
    np.divide(1.0, var, out=out[1], where=valid)
    np.multiply(data, out[1], out=out[0], where=valid)
    return out


@lru_cache(None)
def _lib():
    with tempfile.TemporaryDirectory() as tmp:
        name = tmp + "/libfrt.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                avx2_flag(),
                "-fopenmp",
                "-ffp-contract=off",
                "-fno-math-errno",
                "-shared",
                "-fPIC",
                str(ROOT / "frt.cpp"),
                "-o",
                name,
            ],
            check=True,
        )
        lib = ct.CDLL(name)
    i, p = ct.c_int, ct.c_void_p
    for f, args in [
        (lib.filter_rows, [i, p, p, p]),
        (lib.combine, [i, i, p, p]),
        (lib.normalize, [i, p, p]),
        (lib.direct, [i, p, p, i]),
    ]:
        f.restype = None
        f.argtypes = args
    return lib


@lru_cache(None)
def _gpu():
    import cupy as cp

    mod = cp.RawModule(code=(ROOT / "frt.cu").read_text(), options=("--fmad=false",))
    return (cp, *(mod.get_function(x) for x in ("filter_rows", "combine", "normalize")))


def _view(x, q):
    if q in (0, 3):
        x = x.swapaxes(1, 2)
    return x[:, :, ::-1] if q >= 2 else x


def _filter(x, taps):
    n = x.shape[-1]
    a = np.zeros_like(x, order="C")
    for t in range(-4, 5):
        start, end = max(0, -t), n - max(0, t)
        a[:, :, start:end] += x[:, :, start + t : end + t] * taps[:, t + 4, None, None]
    return a


def _level(a, m):
    _, n, w = a.shape
    h = m // 2
    out = np.zeros((2, n, w + h), dtype=a.dtype)
    for s in range(m):
        k = s // 2
        z = (s + 1) // 2
        dst = out[:, s::m]
        dst[:, :, h:] = a[:, k::m]
        dst[:, :, h - z : h - z + w] += a[:, k + h :: m]
    return out


def _norm(a):
    return np.divide(a[0], np.sqrt(a[1]), where=a[1] > 0, out=np.zeros_like(a[0]))


def _brute(a):
    # Direct O(N^3) NumPy line integration. Derive all row offsets via
    # digit expansion, independent of the FRT's partial sums.
    _, n, _ = a.shape
    out = np.zeros((2, n, 2 * n - 1))
    i = np.arange(n)
    for s in range(n):
        delta = np.zeros(n, dtype=np.int32)
        for b in range(n.bit_length() - 1):
            delta += ((i & (n >> (b + 1))) != 0) * (((s >> b) + 1) // 2)
        for j, left in enumerate((n - 1 - delta).tolist()):
            out[:, s, left : left + n] += a[:, j]
    return out


def _psf(sigma):
    # NumPy exp can differ by one ulp between AVX2 and AVX-512. Round
    # the nine coefficients once from a common high-precision exponential.
    with localcontext() as ctx:
        ctx.prec = 50
        u = np.arange(-4, 5, dtype=np.float64) / float(sigma)
        return np.array(
            [float(Decimal.from_float(float(a)).exp()) for a in -0.5 * (u * u)]
        )


def transform(planes, *, backend="cpu", min_length=None, sigma=0.8, direct_threads=1):
    """Iterate (quadrant, length, scores) from weighted(). Default full only.

    cpu requires g++/OpenMP and AVX2, cuda uses CuPy. numpy is the exact
    reference. direct and direct_numpy compute only the full cubic transform.
    numpy32 is a deliberately lower precision diagnostic.
    """
    x = np.ascontiguousarray(
        planes, dtype=np.float32 if backend == "numpy32" else float
    )
    n = x.shape[-1]
    m0 = n if min_length is None else min_length
    if (
        x.shape != (2, n, n)
        or not 8 <= n <= 16384
        or n & (n - 1)
        or not 1 <= m0 <= n
        or m0 & (m0 - 1)
    ):
        raise ValueError("expected [2,N,N], N=8..16384, lengths powers of two")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("positive finite PSF sigma required")
    p = _psf(sigma)
    taps = np.stack([p, p * p]).astype(x.dtype)
    gpu = backend == "cuda"
    native = backend in ("cpu", "direct")
    if native:
        lib = _lib()
    elif gpu:
        cp, filt, combine, norm = _gpu()
        dx, dt = cp.asarray(x), cp.asarray(taps)
    elif backend not in ("numpy", "numpy32", "direct_numpy"):
        raise ValueError(backend)
    if backend.startswith("direct") and (m0 != n or not 1 <= direct_threads <= 128):
        raise ValueError("full scale and 1..128 threads required")
    for q in range(4):
        if native:
            src = np.ascontiguousarray(_view(x, q))
            a = np.empty_like(src)
            lib.filter_rows(n, src.ctypes.data, taps.ctypes.data, a.ctypes.data)
        elif gpu:
            a = cp.empty_like(dx)
            filt(
                ((n + 127) // 128, n, 2), (128,), (np.int32(n), np.int32(q), dx, dt, a)
            )
        else:
            a = _filter(_view(x, q), taps)
        m = 1
        if backend == "direct":
            b = np.empty((2, n, 2 * n - 1))
            lib.direct(n, a.ctypes.data, b.ctypes.data, direct_threads)
            a, m = b, n
        elif backend == "direct_numpy":
            a, m = _brute(a), n
        while True:
            w = n + m - 1
            if m >= m0:
                if native:
                    score = np.empty((n, w))
                    lib.normalize(n * w, a.ctypes.data, score.ctypes.data)
                elif gpu:
                    dev = cp.empty((n, w), dtype=cp.float64)
                    norm(((n * w + 255) // 256,), (256,), (np.int32(n * w), a, dev))
                    score = dev.get()
                else:
                    score = _norm(a)
                yield q, m, score.reshape(n // m, m, w)
            if m == n:
                break
            m *= 2
            if native:
                b = np.empty((2, n, n + m - 1))
                lib.combine(n, m, a.ctypes.data, b.ctypes.data)
                a = b
            elif gpu:
                b = cp.empty((2, n, n + m - 1), dtype=cp.float64)
                combine(
                    ((n + m - 1 + 127) // 128, 2 * n),
                    (128,),
                    (np.int32(n), np.int32(m), a, b),
                )
                a = b
            else:
                a = _level(a, m)


def radon_streak(image, variance=1.0, mask=False, **kwargs):
    """Return a dict keyed by (quadrant,length). For streaming use transform."""
    return {
        (q, m): s for q, m, s in transform(weighted(image, variance, mask), **kwargs)
    }
