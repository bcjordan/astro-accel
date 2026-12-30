"""Small deterministic reference problems for the FP64 likelihood and fitting engines."""

import numpy as np
from scipy.special import gammaincinv

from . import gw, imaging, neutrino, pulsar, spectral


def _sersic():
    # Independent subpixel integral of an exponential profile. No PSF blur.
    y, x = np.indices((16, 16))
    p = np.array([7.2, 8.1, 3.0, 2.0, 1.0, 0.75, 0.3])
    c, s = np.cos(p[6]), np.sin(p[6])
    image = np.empty_like(x, dtype=float)
    dist = np.maximum(abs(x - 7), abs(y - 8))
    for pixels, n in [
        (dist <= 1, 16),
        (dist == 2, 8),
        ((dist >= 3) & (dist <= 4), 4),
        (dist > 4, 1),
    ]:
        u = (np.arange(n) + 0.5) / n - 0.5
        dx = x[pixels, None, None] + u - p[0]
        dy = y[pixels, None, None] + u[:, None] - p[1]
        r = np.hypot(c * dx + s * dy, (c * dy - s * dx) / p[5])
        image[pixels] = (p[2] * np.exp(gammaincinv(2.0, 0.5) * (1 - r / p[3]))).mean(
            (1, 2)
        )
    return image, p


def _catalog():
    ra = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    return dict(
        ra_rad=ra,
        dec_rad=np.zeros(100),
        sigma_rad=np.full(100, 0.04),
        period=np.arange(100) % 5,
        b_spat=np.full(100, 1 / (4 * np.pi)),
        gamma_grid=np.array([2.0, 3.0]),
        e_ratio=np.tile([1.0, 0.7], (100, 1)),
    )


def check_engines(backends):
    """Measure relative opacity error and absolute errors for the other engines."""
    nu = np.linspace(1000, 1024, 1539)
    lines = (
        nu,
        np.linspace(999, 1025, 63),
        np.linspace(1, 2, 63),
        np.full(63, 0.01),
        np.full(63, 0.002),
    )
    opacity = spectral.opacity_xsec(*lines, backend="scipy")
    image, p = _sersic()
    catalog = _catalog()
    ns = np.array([0.0, 1.0, 3.0])
    kappa = 1 / 0.04**2
    ratio = (
        2
        * kappa
        * np.exp(-kappa * (1 - np.cos(catalog["ra_rad"])))[:, None]
        * catalog["e_ratio"]
    )
    profile = 2 * np.log1p((ratio[:, :, None] - 1) * ns / 100).sum(0)
    plan = pulsar.pta_like(
        np.tile(np.eye(4) * 1e9, (2, 1, 1)), np.ones((2, 4)), np.eye(3)[:2]
    )
    theta = np.array([[[-14.0, 4.0], [-15.0, 3.0], [-15.0, 3.0]]])
    power = (
        plan.norm
        * np.exp(-plan.logf * theta[0, :, 1, None])
        * 10 ** (2 * theta[0, :, 0, None])
    )
    cov = np.eye(8) + 1e18 * (
        np.kron(plan.hd, np.diag(power[0])) + np.diag(power[1:].ravel())
    )
    score = -0.5 * (np.linalg.solve(cov, np.ones(8)).sum() + np.linalg.slogdet(cov)[1])
    f = np.arange(25.0, 120.25, 0.25)
    ref = gw.TaylorF2Source(1.2, 0.247, 40.0)
    h = ref.strain(f, 0.0, [0.6 + 0.4j], [0.0])
    summary = gw.relative_summary(
        f, h, h, np.full_like(h.real, 1e44), np.arange(0, len(f), 5)
    )
    draws = [[1.20001, 0.247, 40.0, 0.0, 0.0, 0.0001, 0.3]]
    exact = gw.relative_binning(summary, ref, draws, backend="numpy")
    result = {}
    errors = []
    for b in backends:
        actual = spectral.opacity_xsec(*lines, backend=b)
        fit, _, status, _ = imaging.sersic_fit(
            image[None], (p * [1, 1, 1.01, 1, 1, 1, 1])[None], psf=[[1.0]], backend=b
        )
        with neutrino.icecube_stack(catalog, backend=b) as engine:
            ts = engine.eval_stack_profile(
                [0.0], [0.0], np.full((5, 2), 0.2), np.ones((5, 1, 2)), ns
            )["ts_grid"]
        if not isinstance(actual, np.ndarray) or not isinstance(opacity, np.ndarray):
            raise TypeError("Expected opacity arrays without timing metadata")
        measurements = {
            "opacity_xsec": float(np.max(abs(actual / opacity - 1))),
            "sersic_fit": float(np.max(abs(fit - p))),
            "icecube_stack": float(np.max(abs(ts - profile))),
            "pta_like": float(abs(plan(theta, backend=b)[0] - score)),
            "relative_binning": float(
                np.max(abs(gw.relative_binning(summary, ref, draws, backend=b) - exact))
            ),
        }
        if status[0] <= 0:
            errors.append([b, "sersic_status", int(status[0])])
        for name, value in measurements.items():
            limit = 1e-11 if name == "opacity_xsec" else 1e-10
            if not np.isfinite(value) or value > limit:
                errors.append([b, name, value])
        result[b] = measurements
    return result, errors
