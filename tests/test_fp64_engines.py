"""Numerical contracts on both installed backends, without archive access."""

import os

import mpmath as mp
import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.signal import convolve2d
from scipy.special import voigt_profile

import astro_accel as aa
from astro_accel._fp64_checks import _catalog, _sersic

BACKENDS = ["cpu", "cuda"] if os.getenv("EXPECTED_BACKEND") == "cuda" else ["cpu"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_untruncated_lines(backend):
    x = np.geomspace(1000, 1030, 2049)
    centers = np.array([998.0, 1003.41, 1012.0, 1022.32, 1031.3])
    widths = np.array([0.1, 0.002, 0.009, 0.01, 0.22])
    gamma = np.array([0.5, 0.003, 2e-5, 0.002, 0.4])
    strength = np.arange(1.0, 6.0) * 1e-21
    expected = (
        voigt_profile(x[:, None] - centers, widths / np.sqrt(2), gamma) @ strength
    )
    result = aa.spectral.opacity_xsec(
        x, centers, strength, widths, gamma, backend=backend
    )
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, expected, rtol=1e-11, atol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_exomol_grid(backend):
    x = np.linspace(999.0, 1010.0, 251)
    cols = (
        [1000.0, 1005.0],
        [120.0, 900.0],
        [1e6, 2e7],
        [0.07, 0.1],
        [0.5, 0.6],
        [0.01, -0.002],
        [1e-7, 1e-7],
        28.0,
    )
    states = ([0.02, 0.05], [350.0, 900.0], [100.0, 202.0])
    table = aa.spectral.opacity_xsec_pt_grid(x, *cols, *states, backend=backend)
    for row, (p, t, q) in zip(table, zip(*states)):
        lines = aa.spectral.compute_line_params_exomol(*cols, q, t, p, backend="numpy")
        for native, ref in zip(
            aa.spectral.compute_line_params_exomol(*cols, q, t, p), lines
        ):
            np.testing.assert_allclose(native, ref, rtol=1e-13, atol=0)
        np.testing.assert_allclose(
            row,
            aa.spectral.opacity_xsec(x, *lines, backend="scipy"),
            rtol=1e-11,
            atol=0,
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_psf_jacobian_and_masked_recovery(backend):
    image, p = _sersic()
    psf = np.array([[0, 1, 0], [1, 5, 2], [0, 1, 0]]) / 10.0
    expected = convolve2d(image, psf, mode="same")
    planes = aa.imaging.sersic_planes(p, image.shape, psf, backend=backend)
    np.testing.assert_allclose(planes[0], expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        planes, aa.imaging.sersic_planes(p, image.shape, psf), rtol=1e-11, atol=1e-12
    )
    for i in range(7):
        step = np.eye(7)[i] * 1e-5
        plus, minus = (
            aa.imaging.sersic_planes(p + d, image.shape, psf)[0] for d in [step, -step]
        )
        np.testing.assert_allclose(
            planes[i + 1], (plus - minus) / 2e-5, rtol=2e-6, atol=2e-8
        )
    images = np.stack([expected, expected])
    images[1, 0, 0] = 1e4
    mask = images > 1e3
    starts = np.tile(p, (2, 1))
    starts[:, 2] *= 1.05
    fitted, chi, status, iterations = aa.imaging.sersic_fit(
        images, starts, mask, psf, inv_vars=np.ones_like(images), backend=backend
    )
    assert np.all(status > 0) and np.all(iterations > 0) and np.all(chi < 1e-18)
    np.testing.assert_allclose(fitted, np.tile(p, (2, 1)), rtol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_profile_scrambles(backend):
    data = _catalog()
    f = np.full((5, 2), 0.2)
    weights = np.tile(np.array([0.3, 0.7])[None, :, None], (5, 1, 2))
    src = ([0.1, 0.8], [0.015, -0.04], f, weights)

    def run(b):
        with aa.neutrino.icecube_stack(data, backend=b) as eng:
            result = eng.eval_stack_profile(*src, [0.0, 0.2, 1.0, 5.0])
            assert result["ts_best"] > 0 and result["n_matched"] > 0
            first = eng.scramble_trials_single(0.1, 0.015, f, 12, seed=32)
            stack = eng.scramble_trials_stack(*src, 12, seed=32)
        with pytest.raises(RuntimeError, match="closed"):
            eng.eval_stack_profile(*src)
        return result["ts_grid"], result["opt_ts_per_g"], first["ts"], stack["ts"]

    actual = run(backend)
    for candidate, reference in zip(actual, run("cpu")):
        np.testing.assert_allclose(candidate, reference, rtol=0, atol=1e-10)
    assert np.ptp(actual[2]) > 0 and np.ptp(actual[3]) > 0
    with aa.neutrino.icecube_stack(data, backend=backend) as eng:
        null = eng.scramble_trials_single(0.0, 1.0, f, 3)
        assert np.all(null["ts"] == 0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("model", ["CURN", "HD"])
def test_projected_likelihood(backend, model):
    rng = np.random.default_rng(61)
    r = rng.normal(size=(3, 6, 6)) * 1e8
    y = rng.normal(size=(3, 6))
    plan = aa.pulsar.pta_like(r, y, np.eye(3))
    z = rng.uniform([-15.0, 2.0], [-13.0, 5.0], size=(4, 4, 2))
    z[0, 0, 0] = -200.0
    expected = []
    for row in z:
        power = (
            plan.norm
            * 10 ** (2 * row[:, 0, None])
            * np.exp(-row[:, 1, None] * plan.logf)
        )
        overlap = plan.hd if model == "HD" else np.eye(3)
        if not power[0].any():
            # The zero-common control has an ill-conditioned intrinsic block.
            # Form and factor the independent covariances in extended precision.
            with mp.workdps(55):
                score = mp.mpf(0)
                for design_block, variance, residual in zip(r, power[1:], y):
                    a = mp.matrix(design_block)
                    v = mp.matrix(residual)
                    c = mp.eye(6) + a * mp.diag(variance.tolist()) * a.T
                    score -= (mp.log(mp.det(c)) + (v.T * mp.lu_solve(c, v))[0, 0]) / 2
                expected.append(float(score))
            continue
        design = block_diag(*r)
        prior = np.kron(overlap, np.diag(power[0])) + np.diag(power[1:].ravel())
        cov = np.eye(18) + design @ prior @ design.T
        expected.append(
            -0.5
            * (np.linalg.slogdet(cov)[1] + y.ravel() @ np.linalg.solve(cov, y.ravel()))
        )
    values = plan(z, model=model, backend=backend)
    if model == "HD":
        # Both the mixed batch and the all-zero batch must reduce to CURN.
        independent = plan(z[:1], model="CURN", backend=backend)
        np.testing.assert_array_equal(values[:1], independent)
        np.testing.assert_array_equal(
            plan(z[:1], model="HD", backend=backend), independent
        )
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(values, plan(z, model=model), rtol=0, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cubic_and_full_grid(backend):
    f = np.arange(20.0, 600.25, 0.25)
    ref = aa.gw.TaylorF2Source(1.1975, 0.247, 42.0, 400.0, 12.0)
    resp = [0.3 + 0.4j, 0.6 - 0.2j]
    delays = [0.007, -0.004]
    h = ref.strain(f, 1.0, resp, delays)
    inv = np.full(h.shape, 1e45)
    data = 0.7j * h
    draws = np.array(
        [
            [1.19753, 0.246, 40.0, 380.0, 15.0, 0.00004, 0.61],
            [1.1975, 0.247, 42.0, 400.0, 12.0, 0.0, 0.0],
        ]
    )
    for chi in (0.0, 0.03):
        edges = aa.gw.relative_edges(f, ref, 0.0001, 0.0005, chi)
        summary = aa.gw.relative_summary(f, data, h, inv, edges)
        values = aa.gw.relative_binning(summary, ref, draws, backend)
        np.testing.assert_allclose(
            values,
            aa.gw.relative_binning(summary, ref, draws, "numpy"),
            rtol=0,
            atol=1e-10,
        )
        if chi == 0:
            trial = aa.gw.TaylorF2Source(*draws[0, :5]).strain(
                f, 1.0 + draws[0, 5], resp, delays
            ) * np.exp(1j * draws[0, 6])
            direct = (((data - 0.5 * trial).conj() * trial).real * inv).sum()
            np.testing.assert_allclose(values[0], direct, rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize(
    "key,value",
    [
        ("period", np.full(100, 5)),
        ("gamma_grid", np.ones(33)),
        ("sigma_rad", np.zeros(100)),
        ("e_ratio", np.ones((100, 1))),
    ],
)
def test_invalid_catalog(key, value):
    with pytest.raises(ValueError):
        aa.neutrino.icecube_stack({**_catalog(), key: value})


def test_input_contracts():
    with pytest.raises(ValueError):
        aa.spectral.opacity_xsec([3, 2], [1], [1], [1], [1])
    with pytest.raises(ValueError):
        aa.spectral.opacity_xsec([2, 3], [1], [1], [0], [1])
    with pytest.raises(ValueError):
        aa.imaging.sersic_fit_batch(
            np.ones((1, 16, 16)),
            np.ones((1, 16, 16)),
            np.ones((1, 7)),
            np.ones((23, 23)),
        )
    with pytest.raises(ValueError):
        aa.pulsar.pta_like(np.ones((1, 2, 2)), np.ones((1, 2)), [[1, 1, 1]])
    with pytest.raises(ValueError):
        aa.gw.TaylorF2Source(1.2, 0.251, 40.0)
    with aa.neutrino.icecube_stack(_catalog()) as engine:
        with pytest.raises(ValueError):
            engine.eval_stack_profile(
                [0.0], [0.0], np.ones((5, 2)) * 0.2, np.ones((5, 1, 2)), [100.0]
            )


def test_relative_grid_and_input_validation():
    f = np.linspace(20, 120, 221)
    ref = aa.gw.TaylorF2Source(1.2, 0.247, 42.0)
    np.testing.assert_array_equal(
        aa.gw.relative_edges(f, ref, 0.01, 0.001, 1e-12), np.arange(len(f))
    )
    with pytest.raises(ValueError):
        aa.gw.relative_edges(f[::-1], ref, 0.01, 0.001, 0.03)
    with pytest.raises(ValueError):
        aa.gw.relative_edges(f, ref, 0.01, 0.001, -0.1)
    with pytest.raises(ValueError):
        ref.strain(f, 0, [1, 1], [0])
    h = ref.strain(f, 0, [1], [0])
    with pytest.raises(ValueError):
        aa.gw.relative_summary(
            f,
            h,
            h,
            np.ones_like(h.real),
            np.array([0, 5, 4, len(f) - 1], dtype=np.uint32),
        )
    with pytest.raises(ValueError):
        aa.gw.relative_summary(f, h, h, np.ones_like(h), np.arange(len(f)))
