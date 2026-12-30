import os
import sys

import numpy as np
import pytest
from scipy.optimize import lsq_linear
from scipy.stats import poisson

import astro_accel as aa
from astro_accel import _backend as be
from astro_accel import blendsolve as bs
from astro_accel import pulsar_timing as pt
from astro_accel import spectral_cube as sc
from astro_accel import xray_events as xr
from tests.fixture_cube import nod


def test_existing_spatial():
    from tests.spatial_parity import run_all_tests
    run_all_tests()


@pytest.mark.parametrize("name", aa.MODULES)
def test_facade(name):
    assert aa.load(name) is getattr(aa, name)


def test_dispatch():
    for src in ("blend.cpp", "cube.cpp", "harmonic.cpp", xr._SRC):
        expected = os.environ.get("EXPECTED_BACKEND", "cpu")
        assert be.resolve(src, expected) == expected, src
        # A host testing explicit CPU calls may also have a working GPU.
        assert be.resolve(src) == os.getenv("EXPECTED_AUTO_BACKEND", expected), src


def test_missing_toolchain(monkeypatch):
    def missing(*args):
        raise FileNotFoundError

    be.resolve.cache_clear()
    monkeypatch.setattr(be, "gpu", missing)
    monkeypatch.setattr(be, "library", missing)
    try:
        assert pt.Scorer().backend == "numpy"
        assert xr.blocks([[1, 2]], 10)[0][0].tolist() == [0, 10]
        assert bs.Plan(bs.design(np.eye(4)[None]), 1).backend == "numpy"
        assert sc.run_batch(
            [(np.zeros((2, 8, 8)), None, np.array([1.0, 2.0]), 1.0, 0.1)]
        ) == ([], None, [])
        with pytest.raises(FileNotFoundError):
            pt.Scorer(backend="cuda")
    finally:
        be.resolve.cache_clear()


@pytest.fixture(params=["numpy", "auto"])
def backend(request):
    return request.param


def check(a, b, tol=2e-11):
    assert a.dtype in (np.float64, np.complex128)
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def test_pulsar(backend):
    rng = np.random.default_rng(9)
    p, w = rng.random((2, 4, 137), dtype=np.float32)
    t = np.stack([pt.train(x, y) for x, y in zip(p, w)])
    score = pt.Scorer(backend=backend)
    m = (
        np.exp(2j * np.pi * np.arange(1, 21)[:, None] * p[:, None, :]) * w[:, None, :]
    ).sum(-1)
    scale = 2 / (w.astype(float) ** 2).sum(1)
    h = (np.cumsum(abs(m) ** 2, 1) * scale[:, None] - 4 * np.arange(20)).max(1)
    expected = np.column_stack((h, (m.view(float) * t).sum(1) * np.sqrt(scale)))
    check(score(p, w, t), expected)
    check(
        score.resamples(np.stack([p, p], axis=1), w, t),
        np.repeat(expected[:, None], 2, 1),
    )
    with pytest.raises(ValueError):
        score(p, w * 0, t)
    assert not pt.decisions(np.ones((1, 999, 2)), np.ones((1, 1, 2))).any()


def test_events(backend):
    t = np.array([[0.0, 0.0, 1, 6, 7, 8], [1, 2, 3, 6, 6, 9]])
    g = [[0, 4], [6, 10]]
    edges, stat = xr.blocks(t, 10, backend=backend)
    ref, s = xr.blocks(t, 10, backend="numpy")
    for a, b in zip(edges, ref):
        np.testing.assert_array_equal(a, b)
    check(stat, s)
    check(
        xr.scan(t, g, 0.2, [3], backend=backend)[0, 0],
        poisson.logsf([2, 2, 0, 2, 1, 0], [0.6, 0.6, 0.6, 0.6, 0.6, 0.4]) / np.log(10),
    )
    with pytest.raises(ValueError):
        xr.scan([[4]], g, 1, backend=backend)
    for a, b in zip(
        xr.fold(*t, g, [0.1, 3.25], backend=backend),
        xr.fold(*t, g, [0.1, 3.25], backend="numpy"),
    ):
        check(a, b)


def test_fit(backend):
    rng = np.random.default_rng(145)
    args = (np.linspace(6, 7, 20), np.ones(20), np.ones(20), np.eye(20), np.zeros(20))
    t = xr.response(*args, backend=backend)
    check(t, xr.response(*args, backend="numpy"))
    inputs = (rng.poisson(6, (3, 20)), rng.poisson(4, (3, 20)), [0.2, 0, 0.8], t)
    result = xr.fit(*inputs, backend=backend)
    assert (result[:, :, 3] < 80).all()
    check(result[:, :, :3], xr.fit(*inputs, backend="numpy")[:, :, :3], 1e-9)


def test_blend(backend):
    rng = np.random.default_rng(123)
    a = bs.design(rng.normal(size=(2, 4, 9, 9)))
    w = rng.random((2, 9, 9))
    w[:, 0] = 0
    y = rng.normal(size=w.shape)
    y[:, 0] = np.nan
    plan = bs.Plan(a, w, backend)
    ref = [
        lsq_linear(
            u.reshape(7, -1).T * v.ravel()[:, None] ** 0.5,
            np.nan_to_num(d * v**0.5).ravel(),
            bounds=([0] * 4 + [-np.inf] * 3, np.inf),
            method="bvls",
        ).x
        for u, v, d in zip(a, w, y)
    ]
    check(sc.host(plan.solve(y)), ref)
    y[:, 1] = np.nan
    with pytest.raises(ValueError):
        plan.solve(y)
    with pytest.raises(np.linalg.LinAlgError):
        bs.Plan(a, 0, backend)


def test_cube(backend):
    batch = [nod()]
    nods, snr, ids = sc.run_batch(batch, backend)
    assert ids == [0] and np.isfinite(snr).any()
    check(snr, sc.reference_radial(nods))
    check(snr, sc.run_batch(batch, "numpy")[1], 2e-9)
    with pytest.raises(ValueError):
        sc.run_batch([], backend)


def test_numpy_only(monkeypatch):
    import subprocess

    monkeypatch.setenv("PATH", "")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys, numpy as np
sys.modules.update(dict(scipy=None,cupy=None))
from astro_accel import spectral_cube as sc, blendsolve as bs, xray_events as xr, pulsar_timing as pt
from tests.fixture_cube import nod
assert pt.Scorer().backend=='numpy'
assert xr.scan([[0,1]],[[0,2]],.2,[1]).dtype==np.float64
assert bs.Plan(bs.design(np.eye(4)[None]),1).backend=='numpy'
assert np.isfinite(sc.run_batch([nod()])[1]).any()
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("n", [1, 2, 7, 32, 129])
def test_gaussian_blocks(n):
    from astropy.stats import bayesian_blocks

    rng = np.random.default_rng(11)
    t = np.arange(n, dtype=float)
    x = rng.normal(size=n) + 6 * (t > n // 2)
    s = rng.uniform(0.7, 1.3, n)
    inputs = (t, x, s)
    got = xr.gaussian_blocks(*inputs, backend="cpu", trace=True)
    ref = xr.gaussian_blocks(*inputs, backend="numpy", trace=True)
    for a, b in zip(got, ref):
        assert a.tobytes() == b.tobytes()
    if n >= 7:
        np.testing.assert_array_equal(
            got[0], bayesian_blocks(*inputs, fitness="measures", ncp_prior=8.0)
        )
    with pytest.raises(ValueError):
        xr.gaussian_blocks(t, x, s * 0)
