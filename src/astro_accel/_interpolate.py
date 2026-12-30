"""NumPy substitutes for the limited interpolation operations used by IFU nods."""

import numpy as np


def gaussian_filter(a, sigma):
    r = int(4 * sigma + 0.5)
    kernel = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    for axis in (0, 1):
        a = np.apply_along_axis(
            lambda x: np.convolve(
                np.pad(x, r, mode="symmetric"), kernel / kernel.sum(), "valid"
            ),
            axis,
            a,
        )
    return a


def gaussian_fit(resid, p0, bounds):
    x = np.array(p0)
    damp = 1e-4
    for _ in range(80):
        r = resid(x)
        step = 1e-6 * np.maximum(1, abs(x))
        jac = np.stack(
            [(resid(x + d) - r) / h for d, h in zip(np.diag(step), step)], axis=1
        )
        delta = np.linalg.solve(jac.T @ jac + damp * np.eye(len(x)), jac.T @ r)
        new = np.clip(x - delta, *bounds)
        if np.linalg.norm(resid(new)) < np.linalg.norm(r):
            x = new
            damp *= 0.5
            if np.linalg.norm(delta) < 1e-8:
                break
        else:
            damp *= 10
    return x[1], x[2], x[0]


def map_coordinates(a, coords, order, mode="constant", cval=0.0):
    if a.ndim == 2 and order == 1:
        y, x = coords
        i, j = np.floor(y).astype(int), np.floor(x).astype(int)
        h, w = a.shape
        z = sum(
            a[(i + dy).clip(0, h - 1), (j + dx).clip(0, w - 1)]
            * (1 - abs(y - i - dy))
            * (1 - abs(x - j - dx))
            for dy in (0, 1)
            for dx in (0, 1)
        )
        return np.where((y >= 0) & (y <= h - 1) & (x >= 0) & (x <= w - 1), z, cval)
    (x,) = coords
    if order == 1:
        return np.interp(x, np.arange(len(a)), a, left=cval, right=cval)
    # Clamped cubic interpolant with zero endpoint slopes (mirror extension).
    n = len(a)
    mat = 4 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    mat[0, 1] = mat[-1, -2] = 2
    second = np.linalg.solve(mat, 6 * np.diff(np.pad(a, 1, mode="reflect"), n=2))
    i = np.floor(x).astype(int).clip(0, n - 2)
    t = x - i
    z = (
        (1 - t) * a[i]
        + t * a[i + 1]
        + (((1 - t) ** 3 - (1 - t)) * second[i] + (t**3 - t) * second[i + 1]) / 6
    )
    return np.where((x >= 0) & (x <= n - 1), z, cval)
