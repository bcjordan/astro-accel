"""Small deterministic parity cases. A pinned accelerator must actually run."""

import os

import numpy as np
import pytest

from astro_accel import (
    cosmology,
    gw,
    inference,
    lensing,
    nbody,
    radio,
)
from astro_accel import imaging as im
from astro_accel import spatial as sp
from astro_accel import spectral as spec
from astro_accel import timeseries as ts
from astro_accel._kernels import sersic


def compare(a, b, exact=False):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key], exact)
    elif isinstance(a, tuple):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y, exact)
    elif exact or np.asarray(a).dtype.kind in "biu":
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)


def check(fn, *args, cpu=False, exact=False, **kw):
    backend = "cpu" if cpu else os.environ.get("EXPECTED_BACKEND", "cpu")
    ref = fn(*args, backend="numpy", **kw)
    actual = fn(*args, backend=backend, **kw)
    compare(actual, ref, exact)
    return actual


@pytest.fixture
def rng():
    return np.random.default_rng(130)


def test_psf(rng):
    x = rng.normal(size=(26, 32))
    check(im.gaussian_psf, x, cpu=True)
    y, x = np.indices((27, 27))
    assert np.max(abs(im.gaussian_psf(4 * x - 2 * y + 5))) < 1e-11


def test_lanczos(rng):
    check(
        im.lanczos3_stack,
        rng.normal(size=(3, 19, 19)),
        [[0.2, 0.5], [0.0, 0.0], [0.5, 0.75]],
        cpu=True,
        exact=True,
    )


def test_zogy(rng):
    p = np.zeros((2, 16, 16))
    p[:, 0, 0] = 1
    a = rng.normal(size=(2, 4, 16, 16))
    a[:, 2:] = 1
    check(im.zogy_subtract, a, p, [1, 1.3])


def test_shift(rng):
    p = rng.normal(size=(6, 2, 17, 19))
    p[:, 1] = 1
    check(im.shift_stack, p, rng.uniform(-1, 1, (3, 6, 2)))


def test_sersic():
    p = np.array([10.0, 2.0, 1.5, 12.2, 12.3, 0.7, 0.2])
    image = sersic.planes(p, "reference")[:, 0].reshape(25, 25)
    fit = check(im.sersic_fit, image, p * 1.001, cpu=True)
    np.testing.assert_allclose(fit[0], p, rtol=1e-9)
    with pytest.raises(ValueError):
        im.sersic_fit(image, p, backend="cuda")


def test_lacosmic(rng):
    x = rng.normal(100, 1, (32, 39))
    x[13, 15] = 4000
    mask, _ = check(im.lacosmic_reject, x, exact=True)
    assert mask[13, 15]


def test_transit():
    t = np.linspace(-1, 1, 11)
    check(
        ts.mandel_agol,
        t,
        np.ones_like(t),
        np.full_like(t, 0.1),
        [[0.12, 0.3, 0.0, 1.2]],
        [[0.3, 0.1], [0.0, 0.0]],
        0.01,
        cpu=True,
    )


def test_pdm(rng):
    t = np.arange(256.0) / 32
    check(ts.pdm_aov, t, np.sin(t) + rng.normal(size=t.size), [0.33, 0.51, 1.0, 1.0])
    check(ts.pdm_aov, t, np.tile(np.arange(32.0), 8), [1.0, 1.0, 0.75])


def test_tls(rng):
    check(
        ts.tls_search,
        np.arange(128) / 16,
        rng.normal(1, 0.01, 128),
        np.ones(128),
        [1.0, 1.2],
        [[0.2, 1, 0.2], [0.5, 1, 0.5]],
    )


def test_voigt(rng):
    check(
        spec.voigt_doublet,
        rng.normal(size=(7, 32)),
        rng.uniform(0.1, 2, (7, 32)),
        np.arange(-16, 16)[None, :],
        np.zeros(7, int),
        cpu=True,
        exact=True,
    )


def test_photoz(rng):
    check(
        spec.photoz_nnls,
        rng.random((6, 7, 2)),
        rng.random((4, 7)),
        np.ones((4, 7)),
        np.zeros((4, 7), bool),
        3,
    )


def test_losvd(rng):
    check(
        spec.ppxf_losvd,
        rng.normal(size=(2, 128)),
        rng.normal(size=(3, 128)),
        np.ones((3, 128)),
        np.array([[0.0, 60.0], [12.0, 80.0]]),
    )


def test_todcor(rng):
    a, b = rng.normal(size=(2, 4, 64))
    result = check(spec.todcor, np.array([[a[1] + 0.5 * b[2], np.ones(64)]]), a, b, 3)
    assert result["i"][0] == 3 and result["j"][0] == 6


def test_horne(rng):
    x = rng.uniform(8, 10, (2, 7, 64))
    x[0, 2, 8] = 100
    check(spec.horne_extract, x, np.ones_like(x), np.ones_like(x, bool))


def test_pairs(rng):
    def sky(n):
        a = rng.uniform(0, 0.01, n)
        return np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1)

    check(sp.angular_pairs, sky(71), sky(65), exact=True)


def test_sht(rng):
    check(cosmology.map2alm, rng.normal(size=768), 8, 12)


def test_fof(rng):
    check(sp.fof_knn, rng.normal(size=(65, 3)), 0.65, 1.0)


@pytest.mark.parametrize("p", [2, 3])
def test_power(rng, p):
    x = rng.random((128, 4))
    x[:, :3] *= 32
    check(cosmology.interlaced_power, x, p, 32, 1.0)
    check(cosmology.interlaced_power, x, p, 32, 1.0, ordered=True, cpu=True, exact=True)


def test_whfast():
    x = np.array([[[1.0, 0, 0, 0, 0.017, 0], [0, 2.0, 0, -0.012, 0, 0]]])
    check(
        nbody.whfast, x, np.array([[1.0, 1.0e-6, 2.0e-6]]), np.zeros((1, 2, 2)), 0.2, 2
    )


def test_gravity(rng):
    check(nbody.gravity, rng.normal(size=(3, 39)), rng.random(39), 0.1)


def test_lens(rng):
    check(
        lensing.sie_shear,
        [[3.0, 0.7, 0.2, 0.01, 0.03, 0.2, 0.7]],
        rng.normal(size=(48, 48)),
        np.ones((48, 48)),
    )


def test_dedisp(rng):
    check(
        radio.dedisperse,
        rng.normal(size=(8, 256)),
        np.array([np.arange(8), np.zeros(8)]),
        [1, 4, 8],
    )


def test_grid(rng):
    x, y = rng.uniform(5, 250, (2, 65))
    a = check(radio.uv_grid, x, y, rng.normal(size=65) + 1j * rng.normal(size=65))
    check(radio.uv_grid, x, y, a, True)


def test_clean(rng):
    p = np.zeros((256, 256))
    p[128, 128] = 1
    check(radio.clean, rng.normal(size=(128, 128)), p, limit=5)


def test_gw(rng):
    check(
        gw.matched_filter,
        rng.normal(size=64) + 1j * rng.normal(size=64),
        rng.normal(size=(3, 64)),
        np.repeat(np.eye(16), 4, axis=1),
        1,
        256,
    )


def test_mcmc():
    rows = [
        (0.1 + i * 0.2, 10 + i, "DV_over_rs" if i in (0, 5) else tag)
        for i in range(7)
        for tag in (["DM_over_rs"] if i in (0, 5) else ["DM_over_rs", "DH_over_rs"])
    ]
    check(inference.cosmo_mcmc, rows, np.eye(12), steps=2)


def test_auto_fallback(monkeypatch, rng):
    from astro_accel import _dispatch

    monkeypatch.setattr(_dispatch, "cuda_available", lambda: False)
    monkeypatch.setattr(_dispatch, "avx2", lambda: False)
    a = rng.normal(size=(32, 32))
    compare(im.gaussian_psf(a), im.gaussian_psf(a, backend="numpy"), True)
    with pytest.raises(RuntimeError):
        im.gaussian_psf(a, backend="cpu")
    with pytest.raises(ValueError):
        im.gaussian_psf(a, backend="unknown")


def test_cpu_without_fftw(monkeypatch, rng):
    monkeypatch.setattr(cosmology, "has_fftw", lambda: False)
    check(cosmology.map2alm, rng.normal(size=192), 4, 6, cpu=True)
    x = rng.uniform(size=(48, 4))
    check(cosmology.interlaced_power, x, 2, 32, 1.0, cpu=True, exact=True)


def test_auto_ordered(rng):
    x = rng.random((100, 4))
    x[:, 3] = np.geomspace(1e-6, 1e6, len(x))
    compare(
        cosmology.interlaced_power(x, 3, 32, 1.0, ordered=True),
        cosmology.interlaced_power(x, 3, 32, 1.0, backend="numpy"),
        True,
    )


@pytest.mark.parametrize("backend", ["numpy", "cpu"])
def test_invalid_inputs(backend):
    with pytest.raises(ValueError):
        ts.mandel_agol(
            [1.0], [1.0], [0.0], [[0.1, 0.2, 0.0, 1.0]], [[0.3, 0.1]], backend=backend
        )
    with pytest.raises(ValueError):
        spec.horne_extract(
            np.ones((1, 4, 13)),
            np.ones((1, 4, 13)),
            np.ones((1, 4, 13)),
            backend=backend,
        )
    with pytest.raises(ValueError):
        radio.uv_grid([1.0], [2.0], [1.0, 2.0], backend=backend)
    with pytest.raises(ValueError):
        sp.fof_knn(np.zeros((10, 3)), 1.0, backend=backend)


def test_ordered_tsc_cell_center(rng):
    from astro_accel._kernels.lss_pk import OrderedSpectrum, Spectrum

    x = rng.random((100, 4))
    x[:, 3] = np.geomspace(1e-6, 1e6, len(x))
    ordered = OrderedSpectrum(3, 32, 1.0)
    ordered.nt = 4
    ref = Spectrum(3, 32, 1.0)
    for shift in (0.0, 0.5):
        np.testing.assert_array_equal(
            ordered.mesh(x, shift, "add"), ref.mesh(x, shift, "add")
        )
