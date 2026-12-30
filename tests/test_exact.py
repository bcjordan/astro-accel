import numpy as np
import pytest
from astropy.timeseries import LombScargle

from astro_accel import _backend
from astro_accel.imaging import rolling_sky_threshold as sky
from astro_accel.inference import drw_loglike_exact as drw
from astro_accel.inference import rv_delta_chi2 as rv
from astro_accel.timeseries import lomb_scargle_exact as gls

rng = np.random.default_rng(128)
t = np.sort(rng.uniform(0, 30, 64))
y = np.sin(2 * np.pi * 0.75 * t) + 0.02 * rng.normal(size=t.size)
dy = rng.uniform(0.05, 0.3, t.size)
im = rng.integers(-32768, 32768, (46, 53), dtype=np.int16)
orbits = [[3, 0, 0], [7, 0.85, 0.3]]
coeff = ([0, 1, -1], [0, 2, 0.3])


@pytest.mark.parametrize("backend", ["cpu", "numpy"])
def test_gls(backend):
    f = 0.125 + np.arange(513) / 256
    got = gls(t + 2450000, y, dy, 0.125, 1 / 256, len(f), threads=2, backend=backend)
    ref = LombScargle((t + 2450000) - 2450000, y, dy).power(f, method="cython")
    assert got.dtype == np.float64 and f[got.argmax()] == 0.75
    np.testing.assert_allclose(got, ref, atol=1e-11, rtol=0)


@pytest.mark.parametrize(
    "image",
    [im[:, ::-1], im[:41, :41].astype(">i2"), np.full((43, 41), -32768, np.int16)],
)
def test_sky(image):
    image = image.copy()
    image[20, 20] = 32767
    q, z, flags = sky(image, backend="cpu")
    assert (q.dtype, z.dtype, flags.dtype) == (np.int16, np.float64, bool)
    for a, b in zip((q, z, flags), sky(image, backend="numpy")):
        np.testing.assert_array_equal(a, b)
    if image.shape == (43, 41):
        assert flags[0, 0] and flags.sum() == 1


@pytest.mark.parametrize("m", [1, 32, 35])
def test_drw(m):
    epochs = t.copy()
    epochs[2] = epochs[1]
    args = (epochs, y, dy, [0.01, 3, 500], np.linspace(0, 1, m))
    got = drw(*args, backend="cpu")
    assert got.dtype == np.float64 and got.shape == (3, m)
    np.testing.assert_allclose(got, drw(*args, backend="numpy"), atol=1e-8, rtol=0)


def test_rv():
    args = (t, y, dy, orbits, *coeff)
    got = rv(*args, backend="cpu")
    assert got.dtype == np.float64 and (got[:, 0] == 0).all()
    np.testing.assert_allclose(got, rv(*args, backend="numpy"), atol=1e-8, rtol=0)


@pytest.mark.parametrize(
    "fn,args",
    [
        (gls, (t, dy * 0, dy, 1, 1, 4)),
        (gls, (t, y, dy, 0, 1, 2)),
        (gls, (t * 0, y, dy, 1, 1, 2)),
        (sky, (im[:40],)),
        (sky, (im.astype(float),)),
        (drw, (t[::-1], y, dy, [1], [1])),
        (drw, (t, y, dy, [0], [1])),
        (drw, (t, y, dy * 0, [1], [1])),
        (rv, (t, y, dy, [[1, 0.99, 0]], *coeff)),
    ],
)
def test_invalid(fn, args):
    for backend in ("cpu", "numpy"):
        with pytest.raises(ValueError):
            fn(*args, backend=backend)


def test_no_compiler(monkeypatch):
    _backend.resolve.cache_clear()
    _backend.library.cache_clear()
    monkeypatch.setenv("PATH", "")
    try:
        for fn, args in [
            (sky, (im,)),
            (gls, (t, y, dy, 0.5, 0.01, 8)),
            (drw, (t, y, dy, [1], [1])),
            (rv, (t, y, dy, orbits, *coeff)),
        ]:
            expected = fn(*args, backend="numpy")
            actual = fn(*args)
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b)
            with pytest.raises(FileNotFoundError):
                fn(*args, backend="cpu")
    finally:
        _backend.resolve.cache_clear()
