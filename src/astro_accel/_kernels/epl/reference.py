"""All angles in arcsec. Reduced deflections, beta12=1/2."""

import numpy as np
from scipy.ndimage import convolve
from scipy.special import hyp2f1


def rays(p, x, y, method="scipy", source=None):
    b, g, q, a, h, k, m = p.T[:, :, None]
    t = g - 1
    c, s = np.cos(a), np.sin(a)
    z = q * (x * c + y * s) + 1j * (y * c - x * s)
    r = np.abs(z)
    u = z / r
    w = -(1 - q) / (1 + q) * u**2
    B = b * np.sqrt(q)
    if method == "numpy":
        term = np.ones_like(w)
        f = term.copy()
        for n in range(1, 81):
            term *= w * ((n - 1 + t / 2) / (n + 1 - t / 2))
            f += term
            if np.max(np.abs(term)) < 1e-18:
                break
    elif method == "lenstronomy":
        from lenstronomy.LensModel.Profiles.epl import EPL

        model = EPL()
        alpha = []
        for bi, gi, qi, ai, *_ in p:
            e = (1 - qi) / (1 + qi) * np.exp(2j * ai)
            ax, ay = model.derivatives(x, y, bi, gi, e.real, e.imag)
            alpha.append(ax + 1j * ay)
        alpha = np.array(alpha)
    else:
        f = hyp2f1(1, t / 2, 2 - t / 2, w)
    if method != "lenstronomy":
        alpha = (c + 1j * s) * 2 * B / (1 + q) * (B / r) ** (t - 1) * u * f
    ax, ay = alpha.real + h * x + k * y, alpha.imag + k * x - h * y
    X, Y = x - 0.5 * ax, y - 0.5 * ay
    dx, dy = X - 0.51, Y - 0.28
    Q = 0.87
    radius_squared = Q * dx**2 + dy**2 / Q
    R = np.sqrt(radius_squared) / 0.12
    low = R < 1
    L = np.log(R / 2)
    angle = np.where(
        low, np.arccosh(np.maximum(1 / R, 1)), np.arccos(np.minimum(1 / R, 1))
    )
    F = np.divide(angle, np.sqrt(abs(1 - R**2)), out=np.ones_like(R), where=R != 1)
    H = L + F
    small = R < 0.01
    v = R[small] ** 2
    l = -L[small]
    H[small] = v * (
        l / 2 - 0.25 + v * (3 * l / 8 - 7 / 32 + v * (5 * l / 16 - 37 / 192))
    )
    j = m * H / radius_squared
    bx, by = x - ax - j * Q * dx, y - ay - j * dy / Q
    if source is None:
        source = (bx, by)
    psi = (
        (x * alpha.real + y * alpha.imag) / (2 - t)
        + 0.5 * h * (x * x - y * y)
        + k * x * y
    )
    tau = 0.5 * (
        (x - X) ** 2
        + (y - Y) ** 2
        - psi
        + (X - source[0]) ** 2
        + (Y - source[1]) ** 2
        - m * (L**2 + np.where(low, -(angle**2), angle**2))
    )
    # symmetric EPL Hessian from homogeneity and its trace
    K = (2 - t) * (B / r) ** t / 2
    D = ((1 - t) * alpha - K * (x + 1j * y)) / (x - 1j * y) + h + 1j * k
    a11, a12, a22 = K + D.real, D.imag, K - D.real
    d = R**2 - 1
    W = np.divide(1 - F, d, out=np.full_like(R, 1 / 3), where=d != 0)
    near = abs(d) < 1e-4
    W[near] = 1 / 3 - d[near] / 5 + d[near] ** 2 / 7 - d[near] ** 3 / 9
    J = (m * W / 0.12**2 - 2 * j) / radius_squared
    U, V, T = j * Q + J * (dx * Q) ** 2, J * dx * dy, j / Q + J * (dy / Q) ** 2
    A = 1 - a11 - U + 0.5 * (U * a11 + V * a12)
    C = -a12 - V + 0.5 * (U * a12 + V * a22)
    E = -a12 - V + 0.5 * (V * a11 + T * a12)
    G = 1 - a22 - T + 0.5 * (V * a12 + T * a22)
    return np.stack([bx, by, A * G - C * E, tau], axis=-1)


def grid():
    y, x = np.mgrid[:24, :24].reshape(2, -1)
    return (x - 11.5) * 0.22, (y - 11.5) * 0.22


def image(r):
    z = np.exp(-((r[..., 0] - 0.09) ** 2 + (r[..., 1] + 0.04) ** 2) / 0.08)
    psf = np.outer([1, 2, 1], [1, 2, 1]) / 16
    return convolve(z.reshape(-1, 24, 24), psf[None], mode="constant").reshape(-1, 576)
