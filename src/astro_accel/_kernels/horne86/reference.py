"""Ordered NumPy/SciPy specification. Arrays are (slit, spatial, dispersion)."""

import numpy as np
from scipy.linalg import cholesky
from scipy.special import eval_legendre


def gram_sum(x):
    v = x.reshape(*x.shape[:-1], -1, 32).cumsum(-2)[..., -1, :]
    for n in (16, 8, 4, 2, 1):
        v = v[..., :n] + v[..., n:]
    return v[..., 0]


def fit(d, v, m, f, t, check):
    w = m * f / v
    a, b, c, u, h = map(gram_sum, (w * f, w * f * t, w * f * t * t, w * d, w * d * t))
    l = np.sqrt(a)
    r = b / np.where(l > 0, l, 1)
    z = c - r * r
    ok = (z > 0) & (a > 0)
    s = np.sqrt(np.where(ok, z, 1))
    if check:
        for i, j in zip(*np.where(ok)):
            L = cholesky([[a[i, j], b[i, j]], [b[i, j], c[i, j]]], lower=True)
            assert np.allclose(
                L, [[l[i, j], 0], [r[i, j], s[i, j]]], rtol=1e-10, atol=1e-12
            )
    l = np.where(ok, l, 1)
    y = u / l
    slope = np.where(ok, ((h - r * y) / s) / s, 0)
    intercept = np.where(ok, (y - r * slope) / l, 0)
    p = np.maximum(0, intercept[..., None] + slope[..., None] * t)
    norm = p.cumsum(1)[:, -1:, :]
    return np.where(norm > 0, p / np.where(norm > 0, norm, 1), 1 / d.shape[1])


def columns(d, b, m, f, p, q):
    active = np.ones_like(f, dtype=bool)
    var = np.full_like(f, np.inf)
    for _ in range(d.shape[1] + 1):
        v = b + abs(f * p) / q
        w = m * p / v
        den = (w * p).cumsum(1)[:, -1:, :]
        safe = np.where(den > 0, den, 1)
        f = np.where(active, (w * d).cumsum(1)[:, -1:, :] / safe, f)
        var = np.where(active, np.where(den > 0, 1 / safe, np.inf), var)
        score = np.where(m, (d - f * p) ** 2 / (b + abs(f * p) / q), 0)
        active = active & (score.max(1, keepdims=True) > 25) & (den > 0)
        if not active.any():
            return f, var
        np.put_along_axis(
            m,
            score.argmax(1, keepdims=True),
            np.take_along_axis(m, score.argmax(1, keepdims=True), 1) & ~active,
            1,
        )
    raise RuntimeError


def extract(d, b, mask, q=100.0, loop=False):
    m = mask.copy()
    t = eval_legendre(1, np.linspace(-1, 1, d.shape[-1])).astype(d.dtype)
    f = (m * d).cumsum(1)[:, -1:, :]
    var = np.empty_like(f)
    v = b
    for _ in range(3):
        p = fit(d, v, m, f, t, loop)
        if loop:
            for i in range(len(d)):
                for j in range(d.shape[-1]):
                    k = np.s_[i : i + 1, :, j : j + 1]
                    f[k], var[k] = columns(d[k], b[k], m[k], f[k], p[k], q)
        else:
            f, var = columns(d, b, m, f, p, q)
        v = b + abs(f * p) / q
    return f[:, 0], var[:, 0], m, p
