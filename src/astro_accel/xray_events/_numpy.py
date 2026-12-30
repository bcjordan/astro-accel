"""FP64 implementations for machines without CUDA or a native compiler."""

import math

import numpy as np


def blocks(count, width, prior, size, dp, prev):
    for i, m in enumerate(size):
        for k in range(1, m + 1):
            n = count[i, k] - count[i, :k]
            w = np.maximum(1e-6, width[i, k] - width[i, :k])
            scores = dp[i, :k] + n * (np.log(np.maximum(n, 1) / w) - 1) - prior[i]
            j = np.argmax(scores)
            prev[i, k] = j
            dp[i, k] = scores[j]


def logtail(k, mu, lf):
    if not mu:
        return -np.inf
    upper = mu <= k
    n = k if upper else k - 1
    lp = n * math.log(mu) - mu - lf[n]
    term = total = 1.0
    while term > total * 1e-16 and (upper or n):
        if upper:
            n += 1
            term *= mu / n
        else:
            term *= n / mu
            n -= 1
        total += term
    z = lp + math.log(total)
    return (z if upper else math.log1p(-math.exp(z))) / math.log(10)


def scan(t, a, b, prefix, dt, rates, lf, out):
    def live(x):
        j = np.searchsorted(a, x, side="right") - 1
        return prefix[j] + (np.minimum(b[j], x) - a[j])

    for i, row in enumerate(t):
        end = row + dt[:, None]
        k = np.searchsorted(row, end, side="right") - np.searchsorted(row, row)
        mu = rates[i] * (live(end) - live(row))
        out[i].flat = [logtail(n, m, lf) for n, m in zip(k.flat, mu.flat)]


def fold(a, b, g, f, h):
    c = np.empty((2, len(f), h), complex)
    for i, freq in enumerate(f):
        for j, x in enumerate((a, b)):
            # Compensated product before taking the fractional turn.
            xh = 134217729 * x - (134217729 * x - x)
            fh = 134217729 * freq - (134217729 * freq - freq)
            p = x * freq
            low = ((xh * fh - p) + xh * (freq - fh) + (x - xh) * fh) + (x - xh) * (
                freq - fh
            )
            phase = (p - np.rint(p) + low) * (2 * np.pi)
            for k in range(1, h + 1):
                omega = 2 * np.pi * freq * k
                window = np.diff(np.exp(1j * omega * g), axis=1).sum() / (
                    1j * omega * np.diff(g, axis=1).sum()
                )
                c[j, i, k - 1] = (
                    np.exp(1j * k * phase).sum() - len(x) * window
                ) / np.sqrt(len(x))
    power = 2 * np.cumsum(abs(c) ** 2, axis=-1)
    return (c[0] * c[1].conj()).real, power, (power - 4 * np.arange(h)).max(-1), c


def response(m, t, out):
    out[:] = t @ m.T


def _objective(a, b, p, q, alpha, x, y):
    m = x * p + y * q
    bg = b.copy()
    if alpha:
        u = alpha * (a + b) - (1 + alpha) * m
        z = np.sqrt(u * u + 4 * alpha * (1 + alpha) * b * m)
        bg = (u + z) / (2 * alpha * (1 + alpha))
        neg = u < 0
        bg[neg] = 2 * b[neg] * m[neg] / (z - u)[neg]
    mu = m + alpha * bg

    def dev(n, v):
        return v - n + n * np.log(np.where(n > 0, n, 1) / np.maximum(v, 1e-90))

    score = 1 - a / np.maximum(mu, 1e-90)
    k = a / np.maximum(mu * mu, 1e-90)
    if alpha:
        k *= np.where(bg > 0, b / np.maximum(b + alpha**2 * k * bg**2, 1e-90), 1)
    return (
        (dev(a, mu) + dev(b, bg)).sum(),
        p @ score,
        q @ score,
        (p * p) @ k,
        (p * q) @ k,
        (q * q) @ k,
    )


def fit(on, off, t, init, ratio, out):
    for i, (a, b, alpha) in enumerate(zip(on, off, ratio)):
        for j, line in enumerate(t):
            args = (a, b, t[0], line if j else np.zeros_like(line), alpha)
            x, y, damp = init[i], 0.0, 1e-6
            obj = _objective(*args, x, y)
            for it in range(80):
                w, g, h, r, s, u = obj
                if max(abs(g if x else min(0, g)), abs(h if y else min(0, h))) < 1e-9:
                    break
                xx = r + damp * max(r, 1e-6)
                yy = u + damp * max(u, 1e-6)
                dy = max(-y, (s * g - xx * h) / (xx * yy - s * s))
                dx = -(g + s * dy) / xx
                if dx < -x:
                    dx = -x
                    dy = max(-y, -(h + s * dx) / yy)
                updated = _objective(*args, x + dx, y + dy)
                if updated[0] <= w + 1e-13 * max(1, w):
                    x += dx
                    y += dy
                    obj = updated
                    damp = max(1e-12, damp * 0.25)
                else:
                    damp *= 10
            else:
                it = 80
            out[i, j] = 2 * obj[0], x, y, it
