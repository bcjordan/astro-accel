"""ICRS-facing adapter to the frozen local tangent-frame fitter."""

import numpy as np

from .orbit_iod import ellipse, fit, vet

__all__ = ["fit", "vet", "ellipse", "pack", "to_icrs", "solve"]


def basis(a, d):
    sa, ca = np.sin(a), np.cos(a)
    sd, cd = np.sin(d), np.cos(d)
    return np.stack(
        (
            np.stack((-sa, ca, np.zeros_like(a)), -1),
            np.stack((-ca * sd, -sa * sd, cd), -1),
            np.stack((ca * cd, sa * cd, sd), -1),
        ),
        -2,
    )


def pack(tdb, sky, obs, sun, velocity, forecast, observer, sigma_arcsec):
    """Pack barycentric ICRS data for fit. All times in the same TDB day system.
    Inputs (n,8) epochs, (n,8,2) RA/Dec in radians, (n,8,3) observer in AU,
    (n,3) Sun position and velocity in AU and AU/day at epoch 4,
    (n,) absolute forecast epoch, (n,3) future observer, scalar or (n,) error.
    """
    t, sky, obs, sun, velocity, observer = map(
        lambda v: np.asarray(v, dtype=float), (tdb, sky, obs, sun, velocity, observer)
    )
    n = len(t)
    if (
        t.shape != (n, 8)
        or sky.shape != (n, 8, 2)
        or obs.shape != (n, 8, 3)
        or any(v.shape != (n, 3) for v in (sun, velocity, observer))
    ):
        raise ValueError("invalid input dimensions")
    a, d = sky.transpose(2, 0, 1)
    R = basis(a[:, 3], d[:, 3])
    # Same angle-difference TAN evaluation as astro_accel.astrometry.tan at collection.
    b, e = a[:, 3, None], d[:, 3, None]
    w = np.sin(d) * np.sin(e) + np.cos(d) * np.cos(e) * np.cos(a - b)
    if np.any(w <= 0):
        raise ValueError("outside TAN hemisphere")
    q = np.concatenate(
        [
            (t - t[:, 3, None])[..., None],
            obs @ R.transpose(0, 2, 1),
            np.stack(
                (
                    np.cos(d) * np.sin(a - b) / w,
                    (np.sin(d) * np.cos(e) - np.cos(d) * np.sin(e) * np.cos(a - b)) / w,
                ),
                axis=-1,
            ),
        ],
        axis=2,
    )

    def rotate(v):
        return (R @ v[..., None])[..., 0]

    return np.column_stack(
        [
            q.reshape(n, 48),
            rotate(sun),
            rotate(velocity),
            np.broadcast_to(forecast, (n,)) - t[:, 3],
            rotate(observer),
            np.broadcast_to(sigma_arcsec, (n,)) / 206264.80624709636,
        ]
    ), R


def to_icrs(y, R):
    """Transform states, fixed-time STM, and east/north covariance into ICRS axes.
    BK parameters remain in the original chart. Report negative-energy fits separately.
    """
    I = R.transpose(0, 2, 1)
    Q = np.zeros_like(y["cov"])
    Q[:, :3, :3] = Q[:, 3:, 3:] = I
    u = (I @ y["u"][..., None])[..., 0]

    def coords(v):
        return np.stack(
            [
                np.arctan2(v[:, 1], v[:, 0]) % (2 * np.pi),
                np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])),
            ],
            -1,
        )

    sky = coords(u)
    T = basis(*sky.T)[:, :2] @ I @ basis(*coords(y["u"]).T)[:, :2].transpose(0, 2, 1)
    out = dict(y)
    out.update(
        state=(Q @ y["state"][..., None])[..., 0],
        u=u,
        radec=sky,
        sky=T @ y["sky"] @ T.transpose(0, 2, 1),
    )
    for k in ["cov", "stm"]:
        out[k] = Q @ y[k] @ Q.transpose(0, 2, 1)
    return out


def solve(*args, backend="cpu", **kwargs):
    """Pack observed ICRS angles, run the frozen fitter, and return ICRS results."""
    x, R = pack(*args, **kwargs)
    y = fit(x, backend)
    h = y["state"] - x[:, 48:54]
    bound = (
        np.sum(h[:, 3:] ** 2, 1) * np.linalg.norm(h[:, :3], axis=1)
        < 2 * 0.01720209895**2
    )
    out = to_icrs(y, R)
    out.update(bound=y["valid"] & bound, accepted=vet(y), rotation=R)
    return out
