"""Batched, host-in/host-out unbinned X-ray likelihood kernels."""

import ctypes
import math

import numpy as np

from .._backend import gpu, library, resolve
from . import _numpy

_SRC = "xray_events/kernels.cpp"


def _build(backend):
    return gpu(_SRC) if backend == "cuda" else library(_SRC)


def _call(name, backend, work, ints, inputs, *outputs, warp=False):
    backend = resolve(_SRC, backend)
    data = [np.ascontiguousarray(a) for a in inputs]
    if any(a.dtype not in (np.float64, np.int32) for a in data):
        raise TypeError("kernel ABI")
    if work <= 0 or work >= 2**30 or any(a.size >= 2**31 for a in data + list(outputs)):
        raise ValueError("split oversized batch")
    if backend == "numpy":
        return getattr(_numpy, name)(*data, *outputs)
    mod = _build(backend)
    if backend == "cuda":
        import cupy as cp

        o = [cp.zeros(a.shape, a.dtype) for a in outputs]
        fn = mod.get_function(name)
        fn(
            (min(65535, (work * (32 if warp else 1) + 127) // 128),),
            (128,),
            tuple([np.int32(i) for i in ints] + [cp.asarray(a) for a in data] + o),
        )
        for dest, src in zip(outputs, o):
            src.get(out=dest)
    else:
        fn = getattr(mod, name)
        fn.restype = None
        fn(
            *map(int, ints),
            *(ctypes.c_void_p(a.ctypes.data) for a in data + list(outputs)),
        )


def _array(x, nd):
    a = np.asarray(x, float)
    if a.ndim != nd or not a.size or not np.isfinite(a).all():
        raise ValueError("invalid or empty array")
    return a


def _gti(g):
    g = _array(g, 2)
    if g.shape[1] != 2 or np.any(g[:, 1] <= g[:, 0]) or np.any(g[1:, 0] < g[:-1, 1]):
        raise ValueError("require ordered disjoint GTIs")
    return g


def _cells(t, T, compat):
    r, n = t.shape
    if compat and n > 240:
        e = np.linspace(0, T, 241)
        cnt = np.stack([np.histogram(x, bins=e)[0] for x in t])
        return np.broadcast_to(e, (r, 241)), cnt, np.full(r, 240, np.int32)
    fresh = np.ones_like(t, bool)
    fresh[:, 1:] = t[:, 1:] != t[:, :-1]
    ids = np.cumsum(fresh, axis=1) - 1
    m = ids[:, -1] + 1
    ii, jj = np.where(fresh)
    u = np.zeros((r, n))
    u[ii, ids[ii, jj]] = t[ii, jj]
    one = m == 1
    first = t[:, 0]
    last = t[:, -1]
    pre = first > np.where(one, 1.0, 20.0)
    left = np.where(
        one,
        np.maximum(0.5, first - 0.5),
        np.maximum(1.0, first - np.minimum(10.0, 0.5 * (u[:, 1] - first))),
    )
    right = np.where(
        one,
        np.minimum(T, last + 0.5),
        np.minimum(
            T - 1.0, last + np.minimum(10.0, 0.5 * (last - u[np.arange(r), m - 2]))
        ),
    )
    post = np.where(one, right < T, T - last > 20.0)
    size = (m + pre + post).astype(np.int32)
    w = int(size.max())
    e = np.zeros((r, w + 1))
    e[pre, 1] = left[pre]
    sel = jj > 0
    i = ii[sel]
    j = jj[sel]
    e[i, ids[i, j] + pre[i]] = 0.5 * (t[i, j] + t[i, j - 1])
    e[post, size[post] - 1] = right[post]
    e[np.arange(r), size] = T
    key = ids + (np.arange(r) * w + pre)[:, None]
    return e, np.bincount(key.ravel(), minlength=r * w).reshape(r, w), size


def blocks(times, T, p0=1.0e-4, *, compat=False, backend="auto", trace=False):
    """Rows share active exposure T. Return list of edges and final penalized scores.
    compat=True applies the production 240-cell histogram for n>240.
    trace=True also returns all prefix scores and cell counts for diagnostics.
    """
    t = np.asarray(times, float)
    if (
        t.ndim != 2
        or not len(t)
        or not np.isfinite(t).all()
        or not np.isfinite(T)
        or not 0 < p0 < 1
    ):
        raise ValueError("invalid input")
    r, n = t.shape
    if n < 2 or T <= 0:
        trivial = ([np.array([0.0, max(1.0, T)]) for _ in range(r)], np.zeros(r))
        return trivial + (np.zeros((r, 1)), np.zeros(r, int)) if trace else trivial
    e, c, size = _cells(np.clip(np.sort(t, axis=1), 0, T), T, compat)
    w = e.shape[1]

    def prefix(a):
        x = np.zeros((r, w))
        np.cumsum(a, axis=1, out=x[:, 1:])
        return x

    dp = np.zeros((r, w))
    prev = np.zeros((r, w), np.int32)
    prior = np.full(r, 4.0 - math.log(73.53 * p0 * n ** (-0.478)))
    _call(
        "blocks",
        backend,
        r,
        [r, w],
        [prefix(c), prefix(np.maximum(1.0e-6, np.diff(e))), prior, size],
        dp,
        prev,
        warp=True,
    )
    edges = []
    for i, k in enumerate(size):
        cp = [e[i, k]]
        while k:
            k = prev[i, k]
            cp.append(e[i, k])
        edges.append(np.array(cp[::-1]))
    result = (edges, dp[np.arange(r), size])
    return result + (dp, size) if trace else result


def scan(
    times,
    gti,
    rate,
    scales=(10, 30, 100, 300, 1000, 3000, 10000, 30000),
    *,
    backend="auto",
):
    """All inclusive [t,t+w] windows, ordered in (row,scale,event) log10 P(X>=k)."""
    t = _array(times, 2)
    g = _gti(gti)
    dt = _array(scales, 1)
    r, n = t.shape
    rates = np.broadcast_to(np.asarray(rate, float), (r,))
    if (
        np.any(t[:, 1:] < t[:, :-1])
        or np.any(dt <= 0)
        or np.any(rates <= 0)
        or not np.isfinite(rates).all()
    ):
        raise ValueError("invalid sorted events, widths or rates")
    a, b = g.T
    j = np.searchsorted(a, t, side="right") - 1
    if (j < 0).any() or (t >= b[j]).any():
        raise ValueError("events outside half-open GTIs")
    out = np.empty((r, len(dt), n))
    _call(
        "scan",
        backend,
        out.size,
        [r, n, len(g), len(dt)],
        [
            t,
            a,
            b,
            np.r_[0.0, np.cumsum(b - a)],
            dt,
            rates,
            _logfactorials(n),
        ],
        out,
    )
    return out


def fold(a, b, gti, freq, h=2, *, backend="auto"):
    """Two camera streams with shared GTIs. Return harmonic cospectrum, cumulative
    Z² and H per camera, and complex window-corrected coefficients."""
    a, b, g, f = _array(a, 1), _array(b, 1), _gti(gti), _array(freq, 1)
    if not 1 <= h <= 20 or int(h) != h or np.any(f <= 0):
        raise ValueError("invalid harmonic/frequency")
    h = int(h)
    n = len(a) + len(b)
    backend = resolve(_SRC, backend)
    if backend == "numpy":
        return _numpy.fold(a, b, g, f, h)
    chunks = (
        max(1, min(1024, (max(len(a), len(b)) + 2047) // 2048))
        if backend == "cuda"
        else 1
    )
    nf = len(f)
    length = nf * h
    if 4 * length * chunks >= 2**31 or nf * (7 * h + 2) >= 2**31 or n >= 2**30:
        raise ValueError("split frequency batch")
    dims = [nf, n, len(a), chunks, h]
    out = np.empty(nf * (7 * h + 2))
    if backend == "cuda":
        import cupy as cp

        mod = _build(backend)
        partial = cp.empty(4 * length * chunks, dtype=cp.float64)
        buf = cp.empty(out.shape, dtype=cp.float64)
        freq = cp.asarray(f, order="C")
        args = tuple(np.int32(i) for i in dims)
        mod.get_function("fold")(
            (min(65535, (nf * chunks * 2 + 3) // 4),),
            (128,),
            (*args, cp.asarray(np.r_[a, b]), freq, partial),
        )
        mod.get_function("summarize")(
            (min(65535, (nf + 3) // 4),),
            (128,),
            (*args, np.int32(len(g)), freq, cp.asarray(g, order="C"), partial, buf),
        )
        buf.get(out=out)
    else:
        partial = np.empty(4 * length)
        _call("fold", backend, 2 * nf, dims, [np.r_[a, b], f], partial, warp=True)
        _call(
            "summarize", backend, nf, dims + [len(g)], [f, g, partial], out, warp=True
        )
    c = out[: 4 * length].view(np.complex128).reshape(2, nf, h)
    power = out[4 * length : 6 * length].reshape(2, nf, h)
    return (
        out[6 * length : 7 * length].reshape(nf, h),
        power,
        out[7 * length :].reshape(2, nf),
        c,
    )


def response(e, de, area, rmf, sig, nh=2.0, gamma=1.5, sigma=0.05, *, backend="auto"):
    """Fold a fixed-shape PL and three Gaussian alternatives. Area includes exposure.
    sig is the tbabs cross-section per unit nh, energies in keV."""
    e, de, area, sig = (_array(x, 1) for x in (e, de, area, sig))
    m = _array(rmf, 2)
    if (
        any(x.shape != e.shape for x in (area, de, sig))
        or m.shape[1] != len(e)
        or np.any(e <= 0)
        or np.any(de <= 0)
        or np.any(area < 0)
        or np.any(sig < 0)
        or np.any(m < 0)
        or not np.isfinite([nh, gamma, sigma]).all()
        or sigma <= 0
        or nh < 0
    ):
        raise ValueError("response grid")
    t = np.stack(
        [e ** (-gamma)]
        + [
            np.exp(-0.5 * ((e - x) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
            for x in (6.4, 6.7, 6.97)
        ]
    )
    t *= area * de * np.exp(-nh * sig)
    out = np.empty((4, len(m)))
    _call("response", backend, len(m), [len(m), len(e)], [m, t], out, warp=True)
    return out


def fit(on, off, alpha, templates, *, backend="auto"):
    """Rows of on/off counts; alpha=0 gives Cash. Result (rows,4,4) columns
    deviance, continuum counts, line counts, iterations (80 indicates failure).
    Alternatives are indexed as no line, 6.40, 6.70, 6.97 keV."""
    a, b, t = (_array(x, 2) for x in (on, off, templates))
    r, n = a.shape
    ratio = np.broadcast_to(np.asarray(alpha, float), (r,))
    if (
        b.shape != a.shape
        or t.shape != (4, n)
        or min(a.min(), b.min(), ratio.min(), t.min()) < 0
        or not np.isfinite(ratio).all()
        or np.any(t.sum(1) == 0)
    ):
        raise ValueError("invalid counts, templates or backscale")
    init = np.maximum(1.0, a.sum(1) - ratio * b.sum(1))
    out = np.empty((r, 4, 4))
    _call(
        "fit",
        backend,
        r * 4,
        [r, n],
        [a, b, t / t.sum(1, keepdims=True), init, ratio],
        out,
        warp=True,
    )
    return out


def _logfactorials(n):
    try:
        from scipy.special import gammaln
    except ImportError:
        return np.fromiter((math.lgamma(i + 1) for i in range(n + 1)), float)
    return gammaln(np.arange(n + 1, dtype=float) + 1)


def gaussian_blocks(
    times, values, errors, *, ncp_prior=8.0, trace=False, backend="auto"
):
    """Astropy 7.1 measures traceback. Sorted unique times, known Gaussian errors.
    C++ SIMD or NumPy. Trace returns (edges, winning starts, prefix scores).
    """
    if backend not in ("auto", "cpu", "numpy"):
        raise ValueError("Gaussian blocks supports auto, cpu or numpy")
    t, x, s = (_array(v, 1) for v in (times, values, errors))
    n = len(t)
    if (
        n >= 2**31 - 4
        or x.shape != t.shape
        or s.shape != t.shape
        or np.any(s <= 0)
        or np.any(t[1:] <= t[:-1])
        or not np.isfinite(ncp_prior)
    ):
        raise ValueError("expected matching sorted photometry with positive errors")
    v = s * s
    w, y = np.ascontiguousarray(1.0 / v), np.ascontiguousarray(x / v)
    best, last = np.empty(n), np.empty(n, np.int32)
    src = "xray_events/gaussian.cpp"
    if resolve(src, backend) == "cpu":
        solve = library(src).solve
        solve.restype = None
        solve.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        solve(
            n,
            w.ctypes.data,
            y.ctypes.data,
            ncp_prior,
            best.ctypes.data,
            last.ctypes.data,
        )
    else:
        for k in range(n):
            a = 0.5 * np.cumsum(w[k::-1])[::-1]
            b = np.cumsum(y[k::-1])[::-1]
            scores = b * b / (4 * a) - ncp_prior
            scores[1:] += best[:k]
            last[k] = np.argmax(scores)
            best[k] = scores[last[k]]
    # Mirror 7.1.0's length-n traceback buffer, including saturated cases.
    cp = np.empty(n, np.int32)
    i = j = n
    while i:
        i -= 1
        cp[i] = j
        if j == 0:
            break
        j = last[j - 1]
    if i == 0:
        cp[0] = 0
    edges = np.concatenate((t[:1], 0.5 * (t[1:] + t[:-1]), t[-1:]))[cp[i:]]
    return (edges, last, best) if trace else edges


# Keep the historical vector-log likelihood accessible through blocks.
from ..simd import xray_blocks as xray_blocks
