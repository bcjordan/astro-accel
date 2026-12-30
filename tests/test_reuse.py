"""Regression tests for repeated calls, dispatch and independent convergence."""

import os

import numpy as np
import pytest

import astro_accel as aa

B = os.environ.get("EXPECTED_BACKEND", "cpu")


def test_gather_plan_interleaved():
    from astro_accel import _spatial

    q = np.array([[0.0, 0.0, 0.0]])
    h = np.array([0.125])
    first = aa.spatial.OptixGatherPlan(q, h)
    q[0, 0] = 0.5
    h[0] = 0.0
    second = aa.spatial.OptixGatherPlan(q, h)
    with pytest.raises(ValueError):
        first([[np.nan, 0.0, 0.0]])
    if B == "cuda":
        points = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        np.testing.assert_array_equal(first(points)[1], [0])
        pipeline = tuple(_spatial._pipelines.values())
        np.testing.assert_array_equal(first(points[::-1])[1], [1])
        np.testing.assert_array_equal(second(points)[1], [1])
        np.testing.assert_array_equal(first(points)[1], [0])
        assert tuple(_spatial._pipelines.values()) == pipeline
        aa.spatial.clear_optix_cache()
        assert not _spatial._pipelines


def test_batched_transitions():
    rng = np.random.default_rng(308)
    x = rng.normal(size=(3, 3, 51))
    x[:, 0] = np.cumsum(abs(x[:, 0]), axis=1)
    x[1, 0] = x[0, 0]
    x[2, 0, 1] = x[2, 0, 0]
    x[:, 2] = 0.3
    p = np.tile([[0.3, 0.5, 0.0, 0.7], [0.2, 0.1, 0.0, 0.0]], (37, 1, 1))
    p[:, 0, 3] = np.arange(37) % 5
    fn = aa.inference.celerite_semi_separable
    for data in (x, x[:, :, :1]):
        expected = np.vstack([fn(star[None], p) for star in data])
        np.testing.assert_allclose(fn(data, p, backend=B), expected, rtol=0, atol=1e-11)
    p[0, 0, 1] += 1
    p[:, 1, 1] *= 2
    np.testing.assert_allclose(fn(x, p, backend=B), fn(x, p), rtol=0, atol=1e-11)


def test_carma_snapshot_and_invalidation():
    roots = np.array([[-0.2 + 1j, -0.2 - 1j], [-0.1, -0.6], [-0.4, -0.4]])
    ma = np.array([[1.0, 0.25], [0.9, 0.5], [0.8, 0.3]])
    bank = aa.timeseries.CarmaBank(roots, ma)
    fn = aa.timeseries.carma_kalman
    t = np.arange(8.0)
    args = t, np.cos(t), 0.2
    result = fn(*args, roots, ma, backend=B, predict=True)
    for a, b in zip(result, bank.evaluate(*args, backend=B, predict=True)):
        np.testing.assert_array_equal(a, b)
    ma[0, 0] = 0.4
    roots[1, 0] = -0.2
    updated = fn(*args, roots, ma, backend=B)
    np.testing.assert_array_equal(bank.evaluate(*args, backend=B), result[0])
    assert np.all(updated[0, :2] != result[0][0, :2])
    with pytest.raises(ValueError, match="conjugate"):
        aa.inference.CarmaBank(roots + 1j, ma)


def test_dense_neighbor_tiles():
    rng = np.random.default_rng(31)
    p = np.column_stack((rng.uniform(0, 55, (535, 3)), rng.uniform(0.4, 1, 535)))
    fn = aa.cosmology.threepcf_slepian
    np.testing.assert_allclose(fn(p, backend=B), fn(p), rtol=1e-11, atol=1e-9)


def test_alard_qr():
    rng = np.random.default_rng(27)
    r = 1e4 + rng.normal(size=(96, 96))
    s = 1.01 * r + rng.normal(0, 0.1, r.shape)
    s[8, 8] += 30
    args = r, s, np.ones_like(r), np.ones_like(s), np.zeros_like(s, bool)
    ref = aa.imaging.alard_lupton(*args)
    z = aa.lensing.alard_lupton(*args, backend=B)
    assert all(row["solver"] == "QR" for row in z[4])
    for i in (2, 3, 5):
        np.testing.assert_array_equal(z[i], ref[i])
    np.testing.assert_allclose(z[0], ref[0], rtol=0, atol=1e-8)


def test_kelson_staggered_convergence():
    from astro_accel.spectral import kelson_sky_packed as fit_packed

    rng = np.random.default_rng(605)
    x = np.ones((3, 5, 2048))
    x[:, 0] = rng.uniform(0.0, 30.0, (3, 2048))
    x[:, 1] = rng.uniform(-1.0, 1.0, (3, 2048))
    x[1, 2, 88] += 30
    x[2, 2, :30] += 100
    early = fit_packed(x, 30, backend=B)
    full = fit_packed(x, 30, backend=B, fixed=True)
    assert not early[1][0].any() and early[1][1, 88] == 1
    for a, b in zip(early, full):
        assert a.tobytes() == b.tobytes()


def test_auto_host_batches(monkeypatch):
    from astro_accel import _dispatch

    monkeypatch.setattr(_dispatch, "cuda_available", lambda: True)
    monkeypatch.setattr(_dispatch, "avx2", lambda: True)
    monkeypatch.setattr(_dispatch.shutil, "which", lambda name: name)
    assert _dispatch.auto_backend("auto", small=True) == "cpu"
    assert _dispatch.auto_backend("auto", small=False) == "cuda"
    assert _dispatch.auto_backend("cuda", small=True) == "cuda"
    from astro_accel._kernels import horne86

    monkeypatch.setattr(horne86, "extract", lambda *a, **kw: kw["gpu"])
    assert not aa.spectral.horne_extract(np.ones((2, 7, 64)), None, None)
    assert aa.spectral.horne_extract(np.ones((2, 7, 64)), None, None, backend="cuda")
