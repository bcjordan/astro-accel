"""FP64 weighted along-scan fits. Days relative to a common origin."""

import numpy as np
from scipy.linalg import lstsq


def geometry(t, s, c, pf, y, sigma):
    t, s, c, pf, y, sigma = np.broadcast_arrays(
        *[np.asarray(v, float) for v in (t, s, c, pf, y, sigma)]
    )
    if (
        t.ndim != 1
        or len(t) < 10
        or np.any(sigma <= 0)
        or not np.isfinite([t, s, c, pf, y, sigma]).all()
    ):
        raise ValueError("invalid scans")
    D = np.column_stack([s, c, s * t / 365.25, c * t / 365.25, pf]) / sigma[:, None]
    if np.linalg.matrix_rank(D) != 5:
        raise ValueError("singular baseline")
    b = y / sigma
    r = b - D @ lstsq(D, b, lapack_driver="gelsy")[0]
    return t, D, b, r


def design(star, g):
    t, D, _, _ = star
    P, e, tp = np.asarray(g, float).T[..., None]
    M = (2 * np.pi * ((t - tp) / P) + np.pi) % (2 * np.pi) - np.pi
    E = M + np.sign(M) * 0.85 * e
    for _ in range(20):
        step = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E -= step
        if np.max(abs(step)) < 2e-15:
            break
    if np.max(abs(E - e * np.sin(E) - M)) > 5e-15:
        raise ArithmeticError
    X = np.cos(E) - e
    Y = np.sqrt(1 - e * e) * np.sin(E)
    s, c = D[:, :2].T
    return np.concatenate(
        [
            np.broadcast_to(D, X.shape + (5,)),
            np.stack([c * X, s * X, c * Y, s * Y], -1),
        ],
        -1,
    )


def single(star, g):
    A = design(star, g)
    r = star[3]
    z = lstsq(A, r, lapack_driver="gelsy")[0]
    u = r - A @ z
    return r @ r - u @ u


def vector(star, grid):
    out = []
    for i in range(0, len(grid), 512):
        A = design(star, grid[i : i + 512])
        Q, R = np.linalg.qr(A)
        out.append(np.sum((Q.transpose(0, 2, 1) @ star[3])[:, 5:] ** 2, 1))
    return np.concatenate(out)
