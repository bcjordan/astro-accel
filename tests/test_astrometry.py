import numpy as np
import pytest

from astro_accel import astrometry as ast


def test_propagation():
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.time import Time

    s = np.array(
        [
            [2 * np.pi - 1e-6, 0.3, 120.0, -35.0, 20.0, 10.0],
            [1.0, -0.2, -90.0, 75.0, 33.0, -6.0],
        ]
    )
    c = SkyCoord(
        ra=s[:, 0] * u.rad,
        dec=s[:, 1] * u.rad,
        pm_ra_cosdec=s[:, 2] * u.mas / u.yr,
        pm_dec=s[:, 3] * u.mas / u.yr,
        distance=(1000 / s[:, 4]) * u.pc,
        radial_velocity=s[:, 5] * u.km / u.s,
        obstime=Time("J2000", scale="tdb"),
    )
    target = c.apply_space_motion(dt=12 * u.yr)
    sky = np.stack([target.ra.rad, target.dec.rad], axis=1)
    out, (i, j, d) = ast.match(s, sky, 12, 0.01, True)
    np.testing.assert_allclose(out[:, :2], sky, atol=2e-13, rtol=0)
    np.testing.assert_allclose(out[:, 2], target.pm_ra_cosdec.value, atol=1e-9, rtol=0)
    assert sorted(zip(i, j)) == [(0, 0), (1, 1)] and d.max() < 1e-6
    for n in (3, 6):
        _, cov = ast.propagate_cov(s, np.eye(n), 12)
        assert (np.linalg.eigvalsh(cov) > 0).all()
    pos = ast.tan(sky[:, None], s[:, :2]) / ast.MAS
    delta, chi, _ = ast.epochs(s, [12], pos, s[:, 2:4], np.eye(2))
    np.testing.assert_allclose(delta, 0, atol=1e-6)
    with pytest.raises(ValueError):
        ast.propagate(s * [1, 1, 1, 1, -1, 1], 12)


def test_pma():
    v = np.array([[3, 4], [0, 0]], dtype=np.float32)
    cov = np.array([[3.0, 0.5], [0.5, 2.0]])
    delta, chi, sig = ast.pma(v, 0, cov)
    assert delta.dtype == np.float64
    np.testing.assert_allclose(
        chi, (v * np.linalg.solve(cov, v.T).T).sum(1), rtol=1e-14
    )
    np.testing.assert_allclose(sig**2, chi, rtol=1e-14)
    acc, mass = ast.acceleration(delta, 10, 2, np.array([1.0, 2.0]))
    np.testing.assert_allclose(acc, [0.5, 0])
    np.testing.assert_allclose(
        mass[0], [0.5 / 39.47692641425194, 2 / 39.47692641425194]
    )
    with pytest.raises(ValueError):
        ast.pma(v, 0, np.ones((2, 2)))


@pytest.mark.parametrize("degree", [1, 2])
def test_plates(degree):
    xy = np.random.default_rng(76).uniform(-1, 1, (2, 18, 2))
    x, y = xy.transpose(2, 0, 1)
    u = 0.001 * x + (0.0002 * y * y if degree == 2 else 0)
    v = 0.002 * y
    u[:, 0] += 1e-5
    sky = np.stack((np.arctan(u), np.arctan(v / np.hypot(1, u))), axis=-1)
    centers = np.zeros((2, 2))
    np.testing.assert_allclose(
        ast.tan(sky, centers), np.stack((u, v), axis=-1), rtol=0, atol=2e-18
    )
    res, mad = ast.plates(xy, sky, centers, 1e-8, degree=degree, trials=64)
    np.testing.assert_allclose(res[:, 0, 0], 1e-5, rtol=0, atol=1e-15)
    assert np.isfinite(mad).all()
    bad, _ = ast.plates(xy * 0, sky, centers, 1e-8)
    assert np.isnan(bad).all()
