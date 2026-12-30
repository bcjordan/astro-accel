"""Jacobi states [batch, planet, xyz-vxyz], solar masses incl. primary."""

import numpy as np

G = 0.01720209895**2


def dot(a, b):
    return (a[:, :, 0] * b[:, :, 0] + a[:, :, 1] * b[:, :, 1]) + a[:, :, 2] * b[:, :, 2]


def heliocentric(x, m):
    w = m[:, 1:] / m.cumsum(1)[:, 1:]
    return np.concatenate(
        [
            np.zeros_like(x[:, :1]),
            x
            + np.concatenate(
                [np.zeros_like(x[:, :1]), (x * w[..., None]).cumsum(1)[:, :-1]], 1
            ),
        ],
        1,
    )


def invariants(x, m):
    y = heliocentric(x.astype(float), m)
    y -= ((m[..., None] * y).sum(1) / m.sum(1)[:, None])[:, None, :]
    r, v = y[:, :, :3], y[:, :, 3:]
    i, j = np.triu_indices(m.shape[1], 1)
    d = r[:, i] - r[:, j]
    return (
        0.5 * (m * dot(v, v)).sum(1)
        - (G * m[:, i] * m[:, j] / np.sqrt(dot(d, d))).sum(1),
        (m[..., None] * np.cross(r, v)).sum(1),
    )


def hill2(m, a):
    p = m[:, 1:]
    return (
        (a[:, :, None] + a[:, None, :])
        * 0.5
        * np.cbrt((p[:, :, None] + p[:, None, :]) / (3 * m[:, 0, None, None]))
    ) ** 2


def drift(r, v, mu, h):
    R = np.sqrt(dot(r, r))
    u = np.sqrt(mu)
    alpha = 2 / R - dot(v, v) / mu
    b = dot(r, v) / u
    c = 1 - alpha * R
    X = u * h / R
    for k in range(4):
        z = alpha * X * X
        C = 0.5 - z * (
            1 / 24
            - z
            * (
                1 / 720
                - z
                * (
                    1 / 40320
                    - z
                    * (
                        1 / 3628800
                        - z
                        * (1 / 479001600 - z * (1 / 87178291200 - z / 20922789888000))
                    )
                )
            )
        )
        S = 1 / 6 - z * (
            1 / 120
            - z
            * (
                1 / 5040
                - z
                * (
                    1 / 362880
                    - z
                    * (
                        1 / 39916800
                        - z
                        * (
                            1 / 6227020800
                            - z * (1 / 1307674368000 - z / 355687428096000)
                        )
                    )
                )
            )
        )
        U = X * X * C
        W = X * X * X * S
        T = X * (1 - z * S)
        F = (R * X + b * U + c * W) - u * h
        D = R + b * T + c * U
        if k < 3:
            X = X - F / (D - 0.5 * F * (b * (1 - z * C) + c * T) / D)
    new = r + (h - W / u)[..., None] * v - (U / R)[..., None] * r
    v += (u * (alpha * W - X) / (R * D))[..., None] * r - (U / D)[..., None] * v
    r[:] = new
    return (~((abs(F / D) < 1e-14) & (abs(z) <= 0.25) & (D > 0))).any(1)


def reference(x, m, H, h, n):
    x = x.copy()
    r, v = x[:, :, :3], x[:, :, 3:]
    M = m.cumsum(1)
    mu = G * M[:, 1:]
    flags = np.zeros(len(x), np.int32)
    i, j = np.triu_indices(m.shape[1], 1)
    for step in range(n + 1):
        y = heliocentric(r, m)
        d = y[:, j] - y[:, i]
        s = dot(d, d)
        flags |= (s[:, : m.shape[1] - 1] > 1e4).any(1).astype("i") * 2
        sel = i > 0
        flags |= (s[:, sel] < H[:, i[sel] - 1, j[sel] - 1]).any(1)
        f = d * (G / (s * np.sqrt(s)))[..., None]
        a = np.zeros_like(y)
        for l, (p, q) in enumerate(zip(i, j)):
            a[:, p] += m[:, q, None] * f[:, l]
            a[:, q] -= m[:, p, None] * f[:, l]
        acc = a[:, 1:] - (a * m[..., None]).cumsum(1)[:, :-1] / M[:, :-1, None]
        rr = dot(r, r)
        v += (h * 0.5 if step in (0, n) else h) * (
            acc + r * (mu / (rr * np.sqrt(rr)))[..., None]
        )
        if step < n:
            flags |= drift(r, v, mu, h).astype("i") * 4
    return x, flags
