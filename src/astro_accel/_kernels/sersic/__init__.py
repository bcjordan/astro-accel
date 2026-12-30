"""Single-band 25x25 Sersic LM. Coordinates in pixels, PA radians."""

import ctypes as ct
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import convolve2d
from scipy.special import digamma, expit, gammaincinv, logit

from ..build import build

Y, X = np.indices((25, 25))
PSF = np.exp(-((X - 12) ** 2 + (Y - 12) ** 2)[10:15, 10:15] / (2 * 0.85**2))
PSF /= PSF.sum()
core = np.flatnonzero(((abs(X - 12) <= 2) & (abs(Y - 12) <= 2)).ravel())
outer = np.delete(np.arange(625), core)
ix = np.r_[outer, core]
sx, sy = [
    np.r_[
        a.ravel()[outer],
        np.repeat(a.ravel()[core], 64) + np.tile((d.ravel() + 0.5) / 8 - 0.5, 25),
    ]
    for a, d in zip((X, Y), np.indices((8, 8))[::-1])
]
low = np.array([0, 0.3, 0.3, 10, 10, 0.08])
span = np.array([1e5, 40, 10, 14, 14, 1]) - low


def encode(p):
    z = p.copy()
    z[..., :6] = logit((p[..., :6] - low) / span)
    return z


def decode(z):
    p = z.copy()
    d = np.ones_like(z)
    a = expit(z[..., :6])
    p[..., :6] = low + span * a
    d[..., :6] = span * a * (1 - a)
    return p, d


def constants(n):
    # P(a,b) = exp(-b)b^a/Gamma(a+1) sum_k b^k/(a+1)_k
    a = 2 * n
    b = gammaincinv(a, 0.5)
    term = total = 1.0
    harmonic = deriv = 0.0
    for k in range(1, 100):
        term = term * b / (a + k)
        harmonic = harmonic + 1 / (a + k)
        total = total + term
        deriv = deriv - term * harmonic
        if (term < 1e-18).all():
            break
    return b, -2 * b / a * ((np.log(b) - digamma(a + 1)) * total + deriv)


@lru_cache
def library():
    l = build(__file__)
    l.convolution.argtypes = [ct.c_void_p] * 3
    l.convolution.restype = None
    return l


def planes(p, mode, psf=PSF):
    """Return [model, d/dIe, d/dre, d/dn, d/dx, d/dy, d/dq, d/dPA] per pixel."""
    if psf is not PSF:
        psf = np.ascontiguousarray(psf, dtype=float)
        if psf.shape != (5, 5):
            raise ValueError("expected 5x5 PSF")
    I, re, n, x, y, q, pa = p
    if mode not in ("avx", "reference"):
        raise ValueError("invalid Sersic backend")
    b, db = constants(n)
    dx, dy = sx - x, sy - y
    c, s = np.cos(pa), np.sin(pa)
    u, v = c * dx + s * dy, c * dy - s * dx
    w = v / (q * q)
    r = u * u + v * w
    l = np.log(np.sqrt(np.where(r == 0, 1, r)) / re) / n
    t = np.where(r == 0, 0, np.exp(l))
    h = np.exp(b * (1 - t))
    f = I * h
    g = f * b * t / n
    d = g / np.where(r == 0, 1, r)
    a = np.stack(
        [
            f,
            h,
            g / re,
            f * db * (1 - t) + g * l,
            d * (c * u - s * w),
            d * (s * u + c * w),
            d * v * w / q,
            d * u * (w - v),
        ],
        axis=1,
    )
    z = np.empty((625, 8), dtype=a.dtype)
    z[outer] = a[:600]
    z[core] = a[600:].reshape(25, 64, 8).mean(1)
    if mode == "avx":
        out = np.empty_like(z)
        library().convolution(z.ctypes.data, psf.ctypes.data, out.ctypes.data)
        return out
    z = z.reshape(25, 25, 8)
    return np.stack(
        [convolve2d(v, psf, mode="same") for v in z.transpose(2, 0, 1)], axis=-1
    ).reshape(625, 8)


def fit(data, start, mask=None, mode="avx", psf=PSF, max_nfev=100):
    """Return physical parameters, SciPy status, nfev and half squared error.

    True mask entries are excluded. Supply a normalized, centered 5x5 PSF.
    Check status > 0 before interpreting the fit.
    """
    data = np.asarray(data, float)
    start = np.asarray(start, float)
    if data.shape != (25, 25) or start.shape != (7,):
        raise ValueError("expected 25x25 data and seven start parameters")
    if (
        not np.isfinite(start).all()
        or not ((start[:6] > low) & (start[:6] < low + span)).all()
    ):
        raise ValueError("start outside open physical intervals")
    psf = np.ascontiguousarray(psf, dtype=float)
    if psf.shape != (5, 5):
        raise ValueError("expected 5x5 PSF")
    keep = slice(None) if mask is None else ~np.asarray(mask, bool).reshape(625)

    @lru_cache(1)
    def fun(key):
        p, d = decode(np.array(key))
        a = planes(p, mode, psf)
        return (a[:, 0] - data.reshape(625))[keep], (a[:, 1:] * d)[keep]

    r = least_squares(
        lambda z: fun(tuple(z))[0].copy(),
        encode(np.asarray(start, float)),
        jac=lambda z: fun(tuple(z))[1].copy(),
        method="lm",
        max_nfev=max_nfev,
        x_scale="jac",
        ftol=1e-13,
        gtol=1e-13,
        xtol=1e-13,
    )
    return decode(r.x)[0], r.status, r.nfev, r.cost
