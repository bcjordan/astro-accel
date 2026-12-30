"""CPU-only FP64 scans and independent NumPy references."""

import ctypes as ct
import operator

import numpy as np

from . import _backend

_LIMIT = 2**31 - 1


def _vector(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or not 0 < a.size <= _LIMIT or not np.isfinite(a).all():
        raise ValueError("expected a finite nonempty vector")
    return np.require(a, requirements=["C", "A"])


def _series(t, y, dy):
    t, y, dy = map(_vector, (t, y, dy))
    if not t.size == y.size == dy.size or np.any(dy <= 0):
        raise ValueError("matching lengths and positive errors required")
    return t, y, dy


def _call(source, symbol, *args, status=False):
    f = getattr(_backend.library(source), symbol)
    f.restype = ct.c_int if status else None
    params = [
        ct.c_void_p(x.ctypes.data) if isinstance(x, np.ndarray) else x for x in args
    ]
    if f(*params):
        raise ValueError("invalid or degenerate native scan")


def _checked(out):
    if not np.isfinite(out).all():
        raise FloatingPointError("nonfinite scan result")
    return out


def lomb_scargle_exact(t, y, dy, start, step, count, *, threads=1, backend="auto"):
    """Floating-mean standard power on start + step * arange(count)."""
    t, y, dy = _series(t, y, dy)
    count, threads = map(operator.index, (count, threads))
    start, step = float(start), float(step)
    if t.size < 4 or not (
        0 < count <= _LIMIT - 256
        and 1 <= threads <= 256
        and start > 0
        and step > 0
        and np.isfinite(start + step * count)
    ):
        raise ValueError("need four samples, positive regular grid and 1..256 threads")
    t = t - t[0]
    if np.ptp(y) == 0:
        raise ValueError("constant signal")
    out = np.empty(count)
    if _backend.resolve("gls.cpp", backend) == "cpu":
        from .simd import _cpu_kernel

        scan = _cpu_kernel("lomb_scargle_exact")
        if scan and count < 2**31 - 512:
            return _checked(scan(t, y, dy, start, step, count, threads=threads))
        _call(
            "gls.cpp",
            "scan",
            t.size,
            t,
            y,
            dy,
            count,
            ct.c_double(start),
            ct.c_double(step),
            threads,
            out,
            status=True,
        )
    else:
        w = dy**-2
        w /= w.sum()
        r = y - y[0]
        r -= w @ r
        yy = w @ (r * r)
        for i in range(0, count, 256):
            a = (
                2
                * np.pi
                * (start + step * np.arange(i, min(i + 256, count)))[:, None]
                * t
            )
            c, s = np.cos(a), np.sin(a)
            c -= (c @ w)[:, None]
            s -= (s @ w)[:, None]
            u, v, h = (c * c) @ w, (s * s) @ w, (c * s) @ w
            d = u * v - h * h
            if np.any(d <= 1e-12):
                raise ValueError("degenerate frequency")
            x, z = c @ (w * r), s @ (w * r)
            out[i : i + 256] = (v * x * x + u * z * z - 2 * h * x * z) / (d * yy)
    return _checked(out)


def rolling_sky_threshold(image, *, backend="auto"):
    """Return int16 quartiles, FP64 z and z >= 5 on valid 41x41 centers."""
    im = np.asarray(image)
    if (
        im.ndim != 2
        or im.dtype.kind != "i"
        or im.itemsize != 2
        or min(im.shape) < 41
        or im.size > _LIMIT // 3
    ):
        raise ValueError(
            "expected signed int16 image at least 41 by 41 within native index range"
        )
    im = np.require(im, dtype=np.int16, requirements=["C", "A"])
    h, w = im.shape
    shape = (h - 40, w - 40)
    q = np.empty((3, *shape), np.int16)
    if _backend.resolve("sky.cpp", backend) == "cpu":
        from .simd import _cpu_kernel

        sky = _cpu_kernel("rolling_sky_threshold")
        if sky and im.size < 2**29:
            return sky(im)
        z = np.empty(shape)
        flags = np.empty(shape, bool)
        _call("sky.cpp", "sky", im, h, w, q, z, flags)
    else:
        mask = np.ones((41, 41), bool)
        mask[16:25, 16:25] = False
        windows = np.lib.stride_tricks.sliding_window_view(im, (41, 41))
        ranks = [400, 800, 1200]
        for i, row in enumerate(windows):
            for j in range(0, len(row), 256):
                pixels = row[j : j + 256][:, mask].copy(order="C")
                pixels.partition(ranks, axis=1)
                q[:, i, j : j + 256] = pixels[:, ranks].T
        lo, med, hi = q.astype(float)
        z = (im[20:-20, 20:-20] - med) * 1.3489795003921634 / np.maximum(1, hi - lo)
        flags = z >= 5
    return q, z, flags


def drw_loglike_exact(t, y, dy, tau, amp, *, backend="auto"):
    """Zero-mean stationary OU log density on a timescale by RMS grid."""
    t, y, dy = _series(t, y, dy)
    tau, amp = map(_vector, (tau, amp))
    if (
        np.any(np.diff(t) < 0)
        or np.any(tau <= 0)
        or np.any(amp < 0)
        or tau.size > _LIMIT // 32
    ):
        raise ValueError("need sorted epochs, positive timescales and nonnegative RMS")
    out = np.empty((tau.size, amp.size))
    if _backend.resolve("ou.cpp", backend) == "cpu":
        for j in range(0, amp.size, 32):
            block = amp[j : j + 32]
            padded = np.pad(block, (0, 32 - block.size), mode="edge")
            buf = np.empty((tau.size, 32))
            _call(
                "ou.cpp",
                "grid",
                64,
                t.size,
                tau.size,
                32,
                t,
                y,
                dy,
                tau,
                padded,
                buf,
                status=True,
            )
            out[:, j : j + 32] = buf[:, : block.size]
    else:
        lag = np.abs(t[:, None] - t)
        for i, scale in enumerate(tau):
            corr = np.exp(-lag / scale)
            for j, a in enumerate(amp):
                cov = a * a * corr
                cov.flat[:: t.size + 1] += dy * dy
                L = np.linalg.cholesky(cov)
                r = np.linalg.solve(L, y)
                out[i, j] = (
                    -0.5 * (r @ r + t.size * np.log(2 * np.pi))
                    - np.log(L.diagonal()).sum()
                )
    return _checked(out)


def rv_delta_chi2(t, y, dy, orbits, a, b, *, backend="auto"):
    """Chi-square reduction vs constant RV, profiling the offset in both fits."""
    t, y, dy = _series(t, y, dy)
    a, b = map(_vector, (a, b))
    o = np.require(orbits, dtype=float, requirements=["C", "A"])
    if (
        a.size != b.size
        or o.ndim != 2
        or o.shape[1] != 3
        or not 0 < len(o) <= _LIMIT // max(3, a.size)
        or not np.isfinite(o).all()
        or np.any(o[:, 0] <= 0)
        or np.any((o[:, 1] < 0) | (o[:, 1] > 0.85))
    ):
        raise ValueError(
            "expected (period>0, 0<=e<=0.85, phase) rows and paired coefficients"
        )
    w = dy**-2
    out = np.empty((len(o), a.size))
    if _backend.resolve("rv.cpp", backend) == "cpu":
        _call("rv.cpp", "rv64", t.size, len(o), a.size, t, y, w, o, a, b, out)
    else:
        r = y - np.average(y, weights=w)
        for i, (p, e, phase) in enumerate(o):
            m = (2 * np.pi * t / p + phase + np.pi) % (2 * np.pi) - np.pi
            lo, hi = m - e, m + e
            for _ in range(60):
                E = (lo + hi) / 2
                left = E - e * np.sin(E) < m
                lo, hi = np.where(left, E, lo), np.where(left, hi, E)
            theta = np.arctan2(np.sqrt(1 - e * e) * np.sin(E), np.cos(E) - e)
            model = a[:, None] * np.cos(theta) + b[:, None] * np.sin(theta)
            model -= np.average(model, axis=1, weights=w)[:, None]
            out[i] = (r * r) @ w - ((r - model) ** 2) @ w
    return _checked(out)
