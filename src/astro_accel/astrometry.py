"""FP64 batch astrometry. Angles rad, PM east/north mas/yr, parallax mas, RV km/s."""

import numpy as np

try:
    from numba import njit, prange
except ImportError:
    prange = range

    def njit(fn=None, **kwargs):
        return fn if fn is not None else lambda f: f


MAS = np.deg2rad(1 / 3600000)


def propagate(state, years):
    """ERFA rectilinear barycentric propagation including light time and perspective."""
    import erfa

    a, d, x, y, p, v = np.asarray(state, float).T
    if np.any(p <= 0) or np.any(abs(d) >= np.pi / 2):
        raise ValueError("positive parallax and nonpolar coordinates required")
    b, e, u, w, q, r = erfa.starpm(
        a,
        d,
        x * MAS / np.cos(d),
        y * MAS,
        p / 1000,
        v,
        2451545.0,
        0.0,
        2451545.0,
        365.25 * np.asarray(years, float),
    )
    return np.column_stack((b, e, u * np.cos(e) / MAS, w / MAS, q * 1000, r))


def propagate_cov(state, cov, years, steps=(0.25, 0.25, 0.025, 0.025, 0.01, 0.05)):
    """Push 3x3 (east,north,plx) or 6x6 (east,north,mue,mun,plx,rv)
    through starpm to 3x3 (east,north,plx), positional units mas.
    Central-difference Jacobian, first order, other parameters fixed.
    """
    s = np.asarray(state, float)
    out = propagate(s, years)
    cols = {3: [0, 1, 4], 6: range(6)}[cov.shape[-1]]
    jac = []
    for j in cols:
        h = steps[j]
        delta = np.zeros_like(s)
        delta[:, j] = h * (MAS / np.cos(s[:, 1]) if j == 0 else MAS if j == 1 else 1.0)
        diff = propagate(s + delta, years) - propagate(s - delta, years)
        diff[:, 0] = (
            np.arctan2(np.sin(diff[:, 0]), np.cos(diff[:, 0])) * np.cos(out[:, 1]) / MAS
        )
        diff[:, 1] /= MAS
        jac.append(diff[:, [0, 1, 4]] / (2 * h))
    J = np.stack(jac, axis=-1)
    return out, J @ cov @ J.transpose(0, 2, 1)


def match(state, target, years, radius_arcsec, return_state=False):
    """All pairs using the packaged C++ spatial hash. Target Nx2 radians, output arcsec."""
    from . import spatial

    p = propagate(state, years)
    a, b = np.rad2deg(p[:, :2]).T
    c, d = np.rad2deg(target).T
    pairs = spatial.cone_join(a, b, c, d, radius_arcsec, backend="auto")
    return (p, pairs) if return_state else pairs


def pma(short, long, cov, correction=0.0):
    """Contrasts in common tangent basis. Supply complete contrast covariance."""
    delta = np.subtract(short, long, dtype=float) - correction
    x, y = np.moveaxis(delta, -1, 0)
    a, b, c = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
    det = a * c - b * b
    if np.any(~((a > 0) & (det > 0) & (b == cov[..., 1, 0]))):
        raise ValueError("invalid covariance")
    chi = (c * x * x - 2 * b * x * y + a * y * y) / det
    return delta, chi, np.sqrt(chi)


def epochs(state, years, positions, short, cov):
    """Positions NxEx2 in TAN mas relative to reference state at t=0.
    short = observed instantaneous PM at t=0. Independent contrasts only
    for scoring, supply NxEx2x2 marginal PM contrast covariances.
    """
    t = np.broadcast_to(years, positions.shape[:2])
    if np.any(t == 0):
        raise ValueError("zero baseline")
    pred = propagate(np.repeat(state, t.shape[1], axis=0), t.ravel())
    sky = pred[:, :2].reshape(positions.shape)
    residual = positions - tan(sky, state[:, :2]) / MAS
    return pma(short[:, None, :] - state[:, None, 2:4], residual / t[..., None], cov)


def acceleration(delta, baseline, parallax, radii):
    """Constant acceleration estimator AU/yr² and sky-plane mass curve Msun.
    Requires endpoint PM minus chord, true separation in AU, zero LOS offset.
    """
    a = 2 * np.linalg.norm(delta, axis=-1) / np.asarray(baseline) / parallax
    return a, a[..., None] * np.square(radii) / 39.47692641425194


def tan(sky, centers):
    sky, centers = np.asarray(sky, float), np.asarray(centers, float)
    a, d = np.moveaxis(sky, -1, 0)
    b, e = centers.T[:, :, None]
    w = np.sin(d) * np.sin(e) + np.cos(d) * np.cos(e) * np.cos(a - b)
    if np.any(w <= 0):
        raise ValueError("outside TAN hemisphere")
    return np.stack(
        (
            np.cos(d) * np.sin(a - b) / w,
            (np.sin(d) * np.cos(e) - np.cos(d) * np.sin(e) * np.cos(a - b)) / w,
        ),
        axis=-1,
    )


@njit
def _fit(X, Y, w):
    n, p = X.shape
    A = np.zeros((p, p + 2))
    for i in range(n):
        if w[i] == 0:
            continue
        for j in range(p):
            u = w[i] * X[i, j]
            for k in range(p):
                A[j, k] += u * X[i, k]
            A[j, p] += u * Y[i, 0]
            A[j, p + 1] += u * Y[i, 1]
    for j in range(p):
        if A[j, j] <= 1e-12 * A[0, 0]:
            return False, A
        pivot = A[j, j]
        for k in range(j, p + 2):
            A[j, k] /= pivot
        for i in range(p):
            if i == j:
                continue
            v = A[i, j]
            for k in range(j, p + 2):
                A[i, k] -= v * A[j, k]
    return True, A


@njit
def _res(X, Y, A, i):
    p = X.shape[1]
    x, y = Y[i, 0], Y[i, 1]
    for j in range(p):
        x -= X[i, j] * A[j, p]
        y -= X[i, j] * A[j, p + 1]
    return x, y


@njit(parallel=True)
def _losao(X, Y, sig, draws, iters):
    m, n, p = X.shape
    out = np.full((m, n, 2), np.nan)
    for f in prange(m):
        w = np.empty(n)
        for h in range(n):
            best = p
            for draw in draws:
                if h in draw:
                    continue
                w[:] = 0.0
                for i in draw:
                    w[i] = 1.0
                ok, A = _fit(X[f], Y[f], w)
                if not ok:
                    continue
                count = 0
                for i in range(n):
                    if i == h:
                        continue
                    x, y = _res(X[f], Y[f], A, i)
                    if x * x + y * y < 9 * sig[f, i] ** 2:
                        count += 1
                if count > best:
                    best = count
                    B = A
            if best == p:
                continue
            for step in range(iters):
                for i in range(n):
                    if i == h:
                        w[i] = 0.0
                        continue
                    x, y = _res(X[f], Y[f], B, i)
                    s = sig[f, i]
                    w[i] = (
                        (1.0 if np.hypot(x, y) < 3 * s else 0.0)
                        if step == 0
                        else 1 / max(1.0, np.hypot(x, y) / (1.345 * s))
                    ) / s**2
                ok, B = _fit(X[f], Y[f], w)
                if not ok:
                    break
            if ok:
                out[f, h, 0], out[f, h, 1] = _res(X[f], Y[f], B, h)
    return out


def plates(xy, sky, centers, sigma, degree=1, trials=24, iters=6, seed=7097):
    """Normalized detector xy [-1,1], reference sky & isotropic sigma radians.
    True leave-one-out RANSAC + fixed IRLS refits. NaN for insufficient consensus.
    Returns reference minus fit TAN radians, robust per-axis scatter radians.
    """
    x, y = np.asarray(xy, float).transpose(2, 0, 1)
    if degree not in (1, 2) or iters < 1 or trials < 1:
        raise ValueError("degree or iterations")
    X = np.stack(
        [np.ones_like(x), x, y] + ([x * x, x * y, y * y] if degree == 2 else []), -1
    )
    sig = np.broadcast_to(np.asarray(sigma, float), x.shape)
    if sky.shape != xy.shape or centers.shape != (len(x), 2) or not np.all(sig > 0):
        raise ValueError("shape or errors")
    rng = np.random.default_rng(seed)
    draws = np.array(
        [rng.choice(x.shape[1], X.shape[2], replace=False) for _ in range(trials)]
    )
    res = _losao(X, tan(sky, centers), sig, draws, iters)
    return res, 1.4826 * np.median(
        abs(res - np.median(res, axis=1, keepdims=True)), axis=1
    )


from ._dispatch import use_gpu
from ._kernels.gaia.reference import geometry as gaia_geometry
from ._kernels.gaia.solver import Scanner
from ._kernels.wcs.wcs_solve import Index as WCSIndex
from ._kernels.wcs.wcs_solve import wcs_solve as _solve


def gaia_orbit(star, grid, *, backend="cpu"):
    """Scan (period, eccentricity, epoch) trials on gaia_geometry output. Return Δχ² and replay count."""
    use_gpu(backend)
    t, D, b, r = (np.asarray(a, dtype=float) for a in star)
    if (
        t.ndim != 1
        or len(t) < 10
        or D.shape != (len(t), 5)
        or b.shape != t.shape
        or r.shape != t.shape
        or not all(np.isfinite(a).all() for a in (t, D, b, r))
    ):
        raise ValueError("invalid along-scan geometry")
    return Scanner(backend)((t, D, b, r), grid)


def wcs_solve(index, frames, *, backend="cpu", **kwargs):
    """Solve flux-ranked FITS-pixel frames against a WCSIndex of tangent-plane tiles."""
    use_gpu(backend)
    return _solve(index, frames, mode=backend, **kwargs)


__all__ = [
    "WCSIndex",
    "acceleration",
    "epochs",
    "gaia_geometry",
    "gaia_orbit",
    "match",
    "plates",
    "pma",
    "propagate",
    "propagate_cov",
    "tan",
    "wcs_solve",
]
