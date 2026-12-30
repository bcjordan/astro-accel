"""Batch HSM. Input (N,n,n), one shared unit-flux PSF. Coordinates zero-based."""

import ctypes
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from ..build import native_library


def scalar_fit(a, s):
    """Single-stamp oracle using explicit symmetric matrix contractions."""
    ((u, v, b, c, d),) = s
    y, x = np.indices(a.shape[1:], dtype=float)
    fail = np.full((1, 7), np.nan)
    for it in range(200):
        X = x - u
        Y = y - v
        h = (b + d - np.hypot(b - d, 2 * c)) / 2
        t = np.sqrt(h)
        if not it:
            start = t
        r = (d * X**2 - 2 * c * (X * Y) + b * Y**2) / (b * d - c * c)
        w = a[0] * np.exp(-r / 2)
        A = w.sum()
        if not A > 0:
            return fail
        D = np.clip(
            [
                2 * (w * X).sum() / (A * t),
                2 * (w * Y).sum() / (A * t),
                (4 * (w * X * X).sum() / A - 2 * b) / h,
                (4 * (w * X * Y).sum() / A - 2 * c) / h,
                (4 * (w * Y * Y).sum() / A - 2 * d) / h,
            ],
            -0.25,
            0.25,
        )
        u += D[0] * t
        v += D[1] * t
        b += D[2] * h
        c += D[3] * h
        d += D[4] * h
        if not (
            b > 0
            and b * d - c * c >= 1e-8
            and abs(u - s[0, 0]) <= 8
            and abs(v - s[0, 1]) <= 8
        ):
            return fail
        if abs(D).max() * max(1, start / t) <= 1e-10:
            return np.array([[u, v, b, c, d, A, (w * r * r).sum() / A]])
    return fail


def numpy_fit(a, s):
    out = np.full((len(a), 7), np.nan, dtype=a.dtype)
    ix = np.arange(len(a))
    y, x = np.indices(a.shape[1:], dtype=a.dtype)
    s = s.copy()
    for _ in range(200):
        u, v, b, c, d = s.T
        h = (b + d - np.hypot(b - d, 2 * c)) / 2
        t = np.sqrt(h)
        if _ == 0:
            start = t.copy()
            origin = s[:, :2].copy()
        X = x - u[:, None, None]
        Y = y - v[:, None, None]
        r = (
            d[:, None, None] * X * X
            - 2 * c[:, None, None] * X * Y
            + b[:, None, None] * Y * Y
        ) / (b * d - c * c)[:, None, None]
        w = a[ix] * np.exp(-0.5 * r)
        total = lambda f: f.sum((1, 2))
        A = total(w)
        dx = 2 * total(w * X) / (A * t)
        dy = 2 * total(w * Y) / (A * t)
        dm = np.stack(
            [
                4 * (total(w * z) / A - 0.5 * m) / h
                for m, z in [(b, X * X), (c, X * Y), (d, Y * Y)]
            ],
            1,
        )
        delta = np.clip(np.column_stack((dx, dy, dm)), -0.25, 0.25)
        done = np.max(abs(delta), axis=1) * np.maximum(1, start / t) <= (
            1e-10 if a.dtype == np.float64 else 2e-5
        )
        s = s + delta * np.column_stack((t, t, h, h, h))
        ok = (
            (A > 0)
            & (s[:, 2] > 0)
            & (s[:, 2] * s[:, 4] - s[:, 3] ** 2 >= 1e-8)
            & (abs(s[:, :2] - origin).max(1) <= 8)
        )
        take = done & ok
        out[ix[take]] = np.column_stack((s, A, total(w * r * r) / A))[take]
        keep = ok & ~done
        if not keep.any():
            break
        ix, s, start, origin = ix[keep], s[keep], start[keep], origin[keep]
    return out


def backend(name):
    if name == "cpu":
        lib = native_library(__file__, "fit.cpp", flags=("-lmvec",))
        fn = lib.batch
        fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2
        fn.restype = None

        def fit(a, s):
            out = np.full((len(a), 7), np.nan)
            fn(a.ctypes.data, s.ctypes.data, out.ctypes.data, len(a), a.shape[-1])
            return out

        return np, fit, fftconvolve
    if name.startswith("gpu"):
        import cupy as cp
        from cupyx.scipy.signal import fftconvolve as conv

        kernel = cp.RawKernel(
            Path(__file__).with_name("fit.cu").read_text(),
            "batch",
            options=("--fmad=false",),
        )

        def fit(a, s):
            out = cp.full((len(a), 7), cp.nan)
            if len(a):
                kernel((len(a),), (int(name[3:]),), (a, s, out, np.int32(a.shape[-1])))
            return out

        return cp, fit, conv
    if name == "scalar":
        return np, scalar_fit, fftconvolve
    if name in ("numpy", "float32"):
        return np, numpy_fit, fftconvolve
    raise ValueError(name)


def shapes(m, xp=np):
    b, c, d = m[:, 2:5].T
    return (
        xp.stack(((b - d) / (b + d), 2 * c / (b + d)), 1),
        (b * d - c * c) ** 0.25,
        b + d,
    )


def compose(a, b, xp):
    dot = (a * b).sum(1, keepdims=True)
    h = xp.sqrt(1 - (b * b).sum(1, keepdims=True))
    return (a * h + b * (1 + dot / (1 + h))) / (1 + dot)


def pipeline(data, psf, name="numpy", only=False):
    xp, fit, conv = backend(name)
    dtype = np.float32 if name == "float32" else np.float64
    n = data.shape[-1]
    if name == "cpu" and n % 4:
        raise ValueError("AVX2 requires a multiple of four")
    if name.startswith("gpu") and name not in ("gpu64", "gpu128", "gpu256"):
        raise ValueError(name)
    if data.ndim != 3 or data.shape[1] != n or psf.shape != (n, n) or not len(data):
        raise ValueError("expected square stamps and matching PSF")
    p = xp.asarray(psf, dtype=dtype, order="C")
    p = p / p.sum()
    k = (n - 1) / 2
    init = lambda count, w: xp.tile(
        xp.array([k, k, w * w, 0, w * w], dtype=dtype), (count, 1)
    )
    pm = fit(p[None], init(1, 1))
    if not bool(xp.isfinite(pm).all()):
        raise ValueError("PSF fit failed")

    def gaussian(x, y, m):
        u, v, b, c, d = m[:, :5].T[:, :, None, None]
        X = x - u
        Y = y - v
        return xp.exp(-0.5 * (d * X * X - 2 * c * X * Y + b * Y * Y) / (b * d - c * c))

    y, x = xp.indices(p.shape, dtype=dtype)
    ep, sp, tp = shapes(pm, xp)
    residual = gaussian(x, y, pm) / (2 * xp.pi * sp[:, None, None] ** 2) - p
    y, x = xp.indices((2 * n - 1,) * 2, dtype=dtype) - (n - 1)

    def chunk(a):
        m = fit(a, init(len(a), 2.5))
        if only:
            return m
        out = xp.full((len(a), 18), xp.nan, dtype=dtype)
        out[:, :7] = m
        i = xp.where(xp.isfinite(m[:, 0]))[0]
        if not len(i):
            return out
        q = m[i]
        f = q[:, :5] - pm[:, :5]
        b, c, d = f[:, 2:5].T
        theta = xp.arctan2(2 * c, b - d)
        tr = b + d
        dif = xp.hypot(b - d, 2 * c)
        hi = xp.maximum(0.25, (tr + dif) / 2)
        lo = xp.maximum(0.25, (tr - dif) / 2)
        f[:, 2] = (hi + lo + (hi - lo) * xp.cos(theta)) / 2
        f[:, 3] = (hi - lo) * xp.sin(theta) / 2
        f[:, 4] = (hi + lo - (hi - lo) * xp.cos(theta)) / 2
        g = gaussian(x, y, f)
        g *= ((q[:, 5] * q[:, 6]) / g.sum((1, 2)))[:, None, None]
        corr = conv(g, residual, mode="full", axes=(1, 2))[
            :, n - 1 : 2 * n - 1, n - 1 : 2 * n - 1
        ]
        z = fit(xp.ascontiguousarray(a[i] + corr), xp.ascontiguousarray(q[:, :5]))
        out[i, 7:14] = z
        e, s, t = shapes(z, xp)
        red = compose(e, -ep, xp)
        R = 1 - tp / t
        bj = 1 - (sp / s) ** 2 * z[:, 6] / (4 - z[:, 6]) * xp.sqrt(1 - (red**2).sum(1))
        ec = compose(red / bj[:, None], ep, xp)
        out[i, 14:16] = ec
        out[i, 16] = R
        out[i, 17] = (R > 0.3) & ((ec**2).sum(1) < 1) & xp.isfinite(ec).all(1)
        return out

    step = 1 if name == "scalar" else (1024 if xp != np else 128)
    a = xp.asarray(data, dtype=dtype, order="C")
    with np.errstate(all="ignore"):
        ans = xp.concatenate([chunk(a[j : j + step]) for j in range(0, len(a), step)])
    return xp.asnumpy(ans) if xp != np else ans
