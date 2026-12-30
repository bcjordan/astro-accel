"""Small deterministic science checks. GPU jobs explicitly request the accelerated backend."""

import os

import numpy as np
import pytest
from numpy.testing import assert_allclose as close
from numpy.testing import assert_array_equal as equal
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

import astro_accel as aa

B = os.environ.get("EXPECTED_BACKEND", "cpu")


@pytest.fixture
def rng():
    return np.random.default_rng(407)


def test_actions():
    x = np.array(
        [[1.0, 0.05, 1.1, 0.1, 0.04, 0.2], [0.9, -0.03, -0.95, 0.03, 0.01, 0.18]]
    )
    y = aa.galactic_dynamics.actions_staeckel(x, backend=B)
    close(y[:, 1], 1760 * x[:, 0] * x[:, 2], rtol=1e-15)
    assert (y[:, [0, 2]] > 0).all()
    close(y, aa.galactic_dynamics.actions_staeckel(x, order=128), rtol=1e-9, atol=1e-10)


def test_gaia(rng):
    from astro_accel._kernels.gaia.reference import single

    t = np.sort(rng.uniform(0, 500, 42))
    a = rng.normal(size=len(t))
    star = aa.astrometry.gaia_geometry(
        t, np.sin(a), np.cos(a), rng.normal(size=len(t)), np.sin(t), 1
    )
    g = np.array([[35, 0.12, 2], [600, 0.2, 4], [45, 0.95, 1]])
    y, replays = aa.astrometry.gaia_orbit(star, g, backend=B)
    assert replays == 2
    close(y, [single(star, p) for p in g], atol=1e-12)


def test_wcs(rng):
    tile = rng.uniform(-1200, 1200, (160, 2))
    index = aa.astrometry.WCSIndex([tile], rank=12)
    out = aa.astrometry.wcs_solve(index, [tile + [1536.5, 1540.5]], rank=10, backend=B)
    assert out["ids"] == [0] and out["seeds"][0][0] == 0
    assert out["hold"].any()
    close(out["residual"][out["hold"]], 0, atol=1e-8)


def test_heliolinc():
    x = np.zeros((4, 4))
    x[:, 0] = [0, 0.5, 1, 0]
    states, pairs = aa.solarsys.heliolinc(x, None, [0, 0, 0, 1], 0.5, backend=B)
    equal(states, x)
    equal(pairs, [1, 6])
    with pytest.raises(OverflowError):
        aa.solarsys.heliolinc(x, None, [0] * 4, 1, capacity=1, backend=B)


def test_iod():
    from tests import iod_fixture as f

    y = aa.solarsys.orbit_iod(f.x, backend=B)
    equal(y["valid"], f.valid)
    close(y["state"], f.state, atol=1e-11, rtol=0)
    equal(
        aa.solarsys.vet_orbit(y),
        np.asarray(f.valid) & (np.asarray(f.chi) <= 23.209251158954356),
    )


def test_3pcf():
    p = np.array([[0, 0, 0, 1], [1, 0, 0, 2], [0, 1, 0, 3]], float)
    y = aa.cosmology.threepcf_slepian(p, backend=B)
    assert y.shape == (45, 10, 10)
    close(y[0, 0, 0], 36 / (4 * np.pi), rtol=1e-14)
    equal(y[:, :, 1:], 0)
    equal(y, y.transpose(0, 2, 1))


def test_master():
    close(
        aa.cosmology.master_coupling(np.r_[4 * np.pi, np.zeros(16)], 8, backend=B),
        np.eye(9),
        atol=1e-14,
    )


def test_wigner():
    close(aa.primitives.wigner3j_sg(2, 2, 0, 1, -1, 0), -1 / np.sqrt(5), rtol=1e-14)
    assert aa.primitives.wigner3j_sg(2, 2, 5) == 0


def test_halo():
    from astro_accel._kernels.halomf.halomf import RHO

    mass = np.geomspace(1e10, 1e14, 16)
    q = np.geomspace(0.001, 3, 64)
    result = aa.cosmology.halomf_sigma(
        mass, [0.0, 1.0], q, np.ones_like(q), q[None], [0.3], [[1.0, 0.7]], backend=B
    )
    from scipy.special import spherical_jn

    x = q[:, None] * np.cbrt(3 * mass / (4 * np.pi * 0.3 * RHO))
    close(
        result[0, :, 0],
        np.array([[1.0], [0.49]]) * (q @ (3 * spherical_jn(1, x) / x) ** 2),
        rtol=1e-12,
    )


def test_alard(rng):
    from astro_accel._kernels.alard.reference import subtract

    r = rng.normal(size=(96, 96))
    s = 1.1 * r + rng.normal(0, 0.1, r.shape)
    s[40, 40] += 30
    args = r, s, np.ones_like(s), np.ones_like(s), np.zeros_like(s, bool)
    y = aa.imaging.alard_lupton(*args, backend=B)
    ref = subtract(args)
    for i in (0, 1):
        close(y[i], ref[i], atol=1e-11)
    for i in (2, 3, 5):
        equal(y[i], ref[i])
    assert y[3][40, 40]


def test_epsf(rng):
    y, x = np.mgrid[-4:5, -4:5]
    dx, dy = rng.uniform(-0.45, 0.45, (2, 64, 1, 1))
    data = np.exp(-((x - dx) ** 2 + (y - dy) ** 2) / 2)
    pos = rng.uniform(-1, 1, (64, 2))
    ref = aa.imaging.epsf_build(data, pos, backend="numpy")
    a = aa.imaging.epsf_build(data, pos, backend=B)
    for k in ("grid", "state", "residual"):
        close(a[k], ref[k], atol=1e-11, rtol=1e-11)


def test_kron():
    y, x = np.mgrid[:64, :64]
    data = 50 * np.exp(-((x - 30) ** 2 + (y - 25) ** 2) / 20)
    p, s, c, ap, z, _ = aa.imaging.kron_deblend(
        data, data, np.ones_like(data), backend=B
    )
    assert len(c) == 1 and p[25, 30] and s[25, 30]
    assert len(ap) == len(z) == 2 and np.isfinite(z).all()
    assert 0 < z[0, 0] <= data.sum() * (1 + 1e-12)
    close(z, aa.imaging.kron_deblend(data, data, np.ones_like(data))[4], rtol=1e-12)


def test_radon(rng):
    x = rng.normal(size=(32, 32)) + np.eye(32) * 3
    a = aa.imaging.radon_streak(x, backend=B, min_length=8)
    ref = aa.imaging.radon_streak(x, backend="numpy", min_length=8)
    assert a.keys() == ref.keys() and len(a) == 12
    for k in ref:
        equal(a[k], ref[k])


def dense(K, y):
    return -0.5 * (
        np.linalg.slogdet(K)[1] + y @ np.linalg.solve(K, y) + len(y) * np.log(2 * np.pi)
    )


def test_celerite():
    t = np.linspace(0, 4, 21)
    y = np.sin(t)
    p = np.array([[[1, 0.4, 0, 0.25], [0.2, 0.1, 0, 0]]])
    ll = aa.inference.celerite_semi_separable(
        np.array([[t, y, t * 0 + 0.01]]), p, backend=B
    )
    h = abs(t[:, None] - t)
    K = (
        np.exp(-0.4 * h) * np.cos(0.25 * h)
        + 0.2 * np.exp(-0.1 * h)
        + 0.01 * np.eye(len(y))
    )
    close(ll, dense(K, y), atol=1e-11, rtol=0)


def test_carma():
    t = np.linspace(0, 10, 23)
    y = np.sin(t)
    ll = aa.inference.carma_kalman(t, y, 0.1, [-0.5], [1.0], backend=B)
    K = np.exp(-0.5 * abs(t[:, None] - t)) + 0.01 * np.eye(len(y))
    close(ll, dense(K, y), atol=1e-11, rtol=0)


@pytest.mark.parametrize("replay", [False, True])
def test_nystrom(replay):
    K = np.diag(np.linspace(0.2, 1, 16))
    b = np.arange(1.0, 17)
    x, d = aa.inference.nystrom_pcg(
        K, 1.0, b, rank=2 if replay else 16, backend=B, maxiter=1 if replay else 256
    )
    assert d["fallback"] is replay
    close(x, b / (np.diag(K) + 1), rtol=1e-11)
    ld = np.log1p(np.diag(K)).sum()
    if replay:
        close(d["logdet"], ld)
    else:
        assert d["bounds"][0] <= ld <= d["bounds"][1]


def test_empca(rng):
    x = rng.normal(size=(32, 20))
    w = rng.uniform(0.5, 1, x.shape)
    q, c = aa.statistics.empca_weighted(x, w, iterations=2, backend=B)
    close(q.T @ q, np.eye(10), atol=1e-12)
    close(((x - c @ q.T) * w) @ q, 0, atol=1e-11)


@pytest.mark.parametrize("external", [True, False])
def test_kde(rng, external):
    x = rng.normal(size=(128, 5))
    q = rng.normal(size=(13, 5)) if external else x
    f = aa.primitives.dualtree_p3 if external else aa.statistics.kde_dualtree
    a = f(x, q if external else None, bandwidth=0.8, backend=B)
    ref = (
        logsumexp(-(cdist(q, x) ** 2) / (2 * 0.8**2), axis=1)
        - np.log(len(x))
        - 5 * np.log(0.8 * np.sqrt(2 * np.pi))
    )
    close(a, ref, atol=1e-12, rtol=0)


def test_hdbscan(rng):
    x = rng.normal(0, 0.01, (100, 5))
    x[:50] += 1
    y = aa.clustering.hdbscan_boruvka(x, 5, 12, backend=B)
    close(y.core, np.sort(cdist(x, x))[:, 4], rtol=1e-13)
    assert len(y.mst) == 99
    assert (
        len(set(y.labels[:50])) == len(set(y.labels[50:])) == 1
        and y.labels[0] != y.labels[-1]
    )


def test_hsm():
    y, x = np.mgrid[-15.5:16, -15.5:16]
    psf = np.exp(-(x * x + y * y) / 2)
    data = np.exp(-x * x / 10 - y * y / 7)[None]
    a = aa.lensing.hsm_shear(data, psf, backend=B)
    assert np.isfinite(a).any()
    close(a, aa.lensing.hsm_shear(data, psf, backend="numpy"), atol=1e-11, rtol=1e-11)


def test_epl():
    from astro_accel._kernels.epl.reference import rays

    p = np.array([[1.0, 2.0, 0.8, 0.2, 0.03, 0.01, 0.04]])
    x = np.linspace(0.2, 1.7, 30)
    y = 1 - x
    close(
        aa.lensing.epl_multiplane(p, xy=(x, y), backend=B),
        rays(p, x, y),
        atol=1e-12,
        rtol=1e-12,
    )


def test_shear():
    ra = np.arange(12) * 0.001
    v = aa.lensing.shear_catalog(
        ra, ra * 0, np.full(len(ra), 0.1 + 0j), np.arange(12) % 3
    )
    count, means, _, _ = aa.lensing.shear_2pt(v, [0.0001, 0.02], backend=B)
    equal(count, [66])
    close(means[0, :2], [0.01, 0.01], atol=1e-13)


def test_ias():
    x = np.array(
        [
            [
                1.0,
                1e-5,
                2e-5,
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
                2,
                0,
                0,
                0,
                0,
                np.sqrt(0.5),
            ]
        ]
    )
    y = aa.nbody.ias15_ttv(x, 0.1, 0.01, 0.04, backend=B)
    assert y.shape == (1, 56) and y[0, 4] > 0 and y[0, 5] >= 0
    state = y[0, 38:].reshape(3, 6)
    close(x[0, :3] @ state[:, 3:], x[0, :3] @ x[0, 3:].reshape(3, 6)[:, 3:], atol=1e-14)


def test_fmm(rng):
    x = rng.normal(size=(3, 40))
    m = rng.random(40)
    a = aa.nbody.fmm_gravity(x, m, 0.1, 1.0, backend=B)
    d = x[:, None, :] - x[:, :, None]
    u = 1 / np.sqrt((d * d).sum(0) + 0.01)
    np.fill_diagonal(u, 0)
    close(a, np.vstack([(d * u**3) @ m, -u @ m]), atol=1e-12, rtol=1e-12)


def test_rm():
    q = np.linspace(0.01, 0.5, 20)
    f = np.arange(-10.0, 11)
    p = np.exp(2j * (q - q.mean()) * 3)[None]
    a, y, c = aa.radio.rm_synthesis(p, aa.radio.rm_plan(q, f), 2.0, backend=B)
    close(a, p @ np.exp(-2j * np.outer(q - q.mean(), f)) / len(q), atol=1e-13)
    equal(c, 0)
    close(y, a, atol=1e-14)


def test_xspec():
    from scipy.sparse import eye

    e = np.arange(1.0, 6)
    n = np.array([3, 2, 1, 5, 9.0])
    r = aa.spectral.Response(
        eye(5, format="csr"), e, np.ones(5), e * 0.03, n, np.ones(5), np.ones(5) * 0.1
    )
    c, w, a = aa.spectral.xspec_rmf_cash(r, [1.0], [2.0], "pl", backend=B)
    model = np.exp(-0.03 * e) / e**2
    close(a[0], n.sum() / model.sum(), rtol=1e-13)
    m = model * a[0]
    close(c[0], 2 * np.sum(m - n + n * np.log(n / m)), rtol=1e-13)
    assert np.isfinite(w).all()


def test_kelson(rng):
    wave = rng.uniform(0, 10, 1000)
    y = rng.uniform(-1, 1, len(wave))
    flux = 20 + np.sin(wave) + y
    flux[35] += 25
    args = wave, y, flux, np.ones_like(y) * 0.2
    a, b = aa.spectral.kelson_sky_bspline(*args, backend=B)
    ref, mask = aa.spectral.kelson_sky_bspline(*args, backend="scipy")
    close(a, ref, rtol=1e-11)
    equal(b, mask)
    assert b[35]


def test_iccf(rng):
    t = np.arange(100.0)
    s = np.column_stack((t, rng.normal(size=100), t * 0 + 0.01))
    r, d = aa.timeseries.iccf_reverberation(
        s, s + [3, 0, 0], n_mc=5, lags=np.arange(-10.0, 11.0), backend=B
    )
    assert r.shape == (6, 21) and d[0, 0] == 3 and d[0, 3] == 1
    close(r[0, 13], 1.0, atol=1e-14)


def test_multiband(rng):
    from astropy.timeseries import LombScargleMultiband

    t = np.sort(rng.uniform(0, 100, 128))
    bands = np.arange(len(t)) % 3
    x = np.sin(2 * np.pi * 0.25 * t) + bands
    f = np.linspace(0.1, 0.4, 31)
    got = aa.timeseries.multiband_ls(t, x, bands, f, backend=B)
    close(
        got,
        LombScargleMultiband(t, x, bands).power(f, method="flexible"),
        atol=1e-12,
        rtol=0,
    )
    assert got.argmax() == 15


def test_occult():
    a = aa.timeseries.starry_occult(
        [2.0, 0.0, 0.0], 0.0, [0.5, 0.5, 2.0], [[1.0]], backend=B
    )
    close(a, [[1.0, 0.75, 0.0]], atol=1e-13)


def test_bayestar(rng):
    y = rng.normal(size=(2, 6))
    t = rng.normal(size=(16, 6))
    pi = -rng.random((2, 31))
    mu = np.linspace(-1, 1, 31)
    e = np.arange(91) * 0.05
    r = np.arange(6) * 0.12
    g, p = aa.galactic_dust.bayestar_los(
        y, pi, -1.8, t, mu, e, r, rng.random((1, 3, 33)), -2, -1, backend=B
    )
    for i, m, k in [(0, 0, 0), (1, 15, 55), (1, 30, 90)]:
        close(
            g[i, m, k],
            logsumexp(-1.8 * np.sum((y[i] - t - mu[m] - e[k] * r) ** 2, axis=1))
            + pi[i, m],
            atol=1e-12,
            rtol=0,
        )
    assert (np.diff(p, axis=2) >= 0).all() and p.min() >= 0 and p.max() < 91


@pytest.mark.parametrize("dim", [2, 3])
def test_cubic(dim):
    f = np.prod(1 + np.indices((7,) * dim), axis=0)
    c = aa.primitives.coefficients(f)
    q = np.array([[0.0] * dim, [6.0] * dim, [1.375, 2.0, 0.5][:dim]])
    y = np.prod(1 + q, axis=1)
    close(
        aa.primitives.cubic_interp_p5(c, q, backend=B),
        np.column_stack([y, y[:, None] / (1 + q)]),
        rtol=1e-14,
    )
    with pytest.raises(ValueError):
        aa.primitives.cubic_interp_p5(c, q - 1, backend=B)


@pytest.mark.parametrize("eps", [None, 1e-9])
def test_zfp(rng, eps):
    x = rng.normal(size=(20, 41)).astype("f4")
    x[3, :3] = np.nan, np.inf, -np.inf
    block, audit = aa.io.encode(x, eps)
    y = aa.io.decode(block)
    assert audit["special"] == 3
    close(x, y, rtol=0, atol=eps or 0)
    if eps is None:
        equal(x.view("u4"), y.view("u4"))


def test_ring():
    meta = dict(shape=[8, 8], size=256, offset=0, bitpix=32)
    assert aa.io.make_plan(meta, capacity=128) == [(0, 128, []), (128, 256, [])]
    with pytest.raises(ValueError):
        aa.io.make_plan(meta, [(0, 0)], radius=1)
    if B == "cuda":
        import cupy as cp

        with aa.io.fits_ring_zfp(1, 256) as ring:
            s = ring.slots[0]
            s.dev.set(np.arange(64, dtype=">i4").view("u1"))
            cp.cuda.runtime.deviceSynchronize()
            out = cp.empty(64, dtype="d")
            ring.convert(s, s.dev.data.ptr, out, meta, 0, 64, 8, 8)
            s.stream.synchronize()
            equal(out.get(), np.arange(64))


def test_gather(rng):
    p = rng.uniform(-0.5, 0.5, (400, 3))
    p[:3] = [[0, 0, 0], [0.25, 0, 0], [np.nextafter(0.25, 1), 0, 0]]
    q = p[:24]
    r = np.linspace(0.0, 0.3, len(q))
    r[0] = 0.25
    auto = "optix" if os.getenv("EXPECTED_AUTO_BACKEND", B) == "cuda" else "cpu"
    for backend in ["optix", "cuda", "auto"] if B == "cuda" else ["cpu", "auto"]:
        ptr, ids, actual = aa.spatial.optix_neighbors(
            p, q, r, backend=backend, return_backend=True
        )
        print("CSR", backend, actual, len(ids))
        assert actual == (backend if backend != "auto" else auto)
        for i, x in enumerate(q):
            equal(
                np.sort(ids[ptr[i] : ptr[i + 1]]),
                np.flatnonzero(((p - x) ** 2).sum(1) <= r[i] ** 2),
            )


def test_gather_fallback(monkeypatch):
    import astro_accel._dispatch as dispatch
    import astro_accel._spatial as spatial

    monkeypatch.setattr(dispatch, "cuda_available", lambda: True)

    def missing(*args):
        raise OSError("missing SDK")

    monkeypatch.setattr(spatial, "_gather_gpu", missing)
    args = np.zeros((2, 3)), np.zeros((1, 3)), [0.0]
    with pytest.warns(RuntimeWarning):
        ptr, ids, b = aa.spatial.optix_neighbors(*args, return_backend=True)
    assert b == "cpu"
    equal(ptr, [0, 2])
    equal(ids, [0, 1])
    with pytest.raises(OSError):
        aa.spatial.optix_neighbors(*args, backend="optix")


def test_dda():
    s, image = aa.radiative_transfer.mcrt_dda(10.0, 1024, backend=B)
    assert s["invalid"] == 0 and s["closure"] < 1e-12 and s["steps"] > 0
    assert image.shape == (4, 128, 128) and image.sum() > 0
    # Camera totals include every scatter. The finite map crops projected corners.
    assert np.all(image.sum((1, 2)) <= np.array(s["camera"]) + 1e-14)
    ref, expected = aa.radiative_transfer.mcrt_dda(10.0, 1024, backend="cpu")
    close(image, expected, atol=1e-12, rtol=0)
    close(s["camera"], ref["camera"], atol=1e-12, rtol=0)
    close(np.array(s["escape"]) + s["absorb"], 1, atol=1e-12, rtol=0)


def test_ozaki(rng):
    f = aa.primitives.ozaki_dgemm
    with pytest.raises(ValueError):
        f(np.eye(4), np.eye(4))
    x = np.broadcast_to(1.0, (2048, 2048))
    with pytest.raises(ValueError):
        f(x, x, mode="oz4")
    if B == "cuda":
        import cupy as cp

        a = cp.asarray(rng.uniform(0.5, 1.0, size=x.shape))
        b = cp.asarray(rng.uniform(0.5, 1.0, size=x.shape))
        c, info = f(a, b, return_stats=True)
        print("GEMM", info)
        assert info["slices"] == 9 and info["output"] == "oz9" and not info["fallback"]
        close(c.get(), (a @ b).get(), atol=2e-12, rtol=1e-12)
        a[0, 0] = 1.0e-150
        c, d = f(a, b, return_stats=True)
        print("GEMM replay", d)
        assert d["fallback"] and d["output"] == "fp64"
        close(c.get(), (a @ b).get(), atol=2e-12, rtol=1e-12)


def test_checkasm():
    sim = aa.simd
    full = os.environ.get("FULL_CHECKASM") == "1"
    data = sim.checkasm(full=full)
    assert not data["errors"]
    for name, rows in data["records"].items():
        assert set(rows) == set(sim.available()) and "scalar" in rows
        for isa, row in rows.items():
            print(name, isa, row)
            assert row["cases"] and row["values"] and row["rejections"]
            if full:
                assert row["random_inputs"] >= 10_000_000
            assert row["decision_mismatches"] == row["fp_mismatches"] == 0
    with pytest.raises(RuntimeError):
        sim.select("xray_blocks", 1, "unknown")


def test_simd_routes(rng):
    sim = aa.simd
    t = np.arange(39.0) / 8
    for fn, args in [
        (
            aa.imaging.rolling_sky_threshold,
            (rng.integers(-200, 200, (43, 73), dtype="i2"),),
        ),
        (aa.imaging.lacosmic_reject, (rng.normal(53.0, 8.0, (25, 33)),)),
        (
            aa.radio.dedisperse,
            (
                rng.integers(256, size=(10, 79), dtype="u1"),
                np.arange(10)[None] % 3,
                [1, 4],
            ),
        ),
        (aa.timeseries.lomb_scargle_exact, (t, np.sin(t), t * 0 + 1, 0.1, 0.01, 129)),
    ]:
        got = fn(*args, backend="cpu")
        ref = fn(*args, backend="numpy")
        for x, y in zip(got, ref, strict=True):
            close(x, y, rtol=0, atol=1e-12)
    args = rng.uniform(0, 100, (3, 47)), 100.0
    edges, score = aa.xray_events.xray_blocks(*args)
    ref, expected = sim.xray_blocks(*args, isa="scalar")
    for x, y in zip(edges, ref, strict=True):
        equal(x, y)
    close(score, expected, rtol=0, atol=1e-13)


def test_kde_adaptive(rng):
    x = rng.normal(size=(60, 3))
    q = rng.normal(size=(9, 3))
    h = 0.7

    def direct(points, width):
        return logsumexp(
            -0.5 * (cdist(points, x) / width) ** 2
            - 3 * np.log(width * np.sqrt(2 * np.pi)),
            axis=1,
        ) - np.log(len(x))

    pilot = direct(x, h)
    widths = h * np.exp(0.5 * (pilot.mean() - pilot))
    close(
        aa.statistics.kde_dualtree(x, q, adaptive=True, bandwidth=h, backend=B),
        direct(q, widths),
        atol=2e-12,
        rtol=0,
    )


def test_dispatch_rejects_unapproved_modes():
    assert aa.__version__ == "4.2.0"
    assert not hasattr(aa.inference, "rsvd")
    for fn, args in [
        (aa.imaging.radon_streak, (np.zeros((8, 8)),)),
        (aa.galactic_dynamics.actions_staeckel, (np.ones((1, 6)),)),
        (aa.statistics.empca_weighted, (np.ones((12, 12)), np.ones((12, 12)))),
        (aa.lensing.epl_multiplane, (np.ones((1, 7)),)),
        (aa.spatial.optix_neighbors, (np.zeros((2, 3)), np.zeros((1, 3)), [0.1])),
        (aa.inference.nystrom_pcg, (np.eye(8), 0.2, np.ones(8))),
    ]:
        with pytest.raises(ValueError):
            fn(*args, backend="float")
    with pytest.raises(TypeError):
        aa.nbody.fmm_gravity(np.ones((3, 4)), np.ones(4), 1.0, mixed=True)
    with pytest.raises(TypeError):
        aa.statistics.kde_dualtree(np.zeros((12, 3)), eps=1e-4)


def test_small_disconnected_gather():
    ptr, ids = aa.spatial.optix_neighbors(
        np.zeros((4, 3)), np.ones((3, 3)) * 0.5, np.zeros(3), backend=B
    )
    equal(ptr, [0] * 4)
    assert ids.size == 0


def test_fallback_to_lbvh(monkeypatch):
    import astro_accel._dispatch as dispatch
    import astro_accel._spatial as spatial

    calls = []

    def missing_optix(p, q, h, backend):
        calls.append(backend)
        if backend == "optix":
            raise OSError("driver unavailable")
        return np.array([0, 1]), np.array([0])

    monkeypatch.setattr(dispatch, "cuda_available", lambda: True)
    monkeypatch.setattr(spatial, "_gather_gpu", missing_optix)
    with pytest.warns(RuntimeWarning, match="optix"):
        ptr, ids, used = aa.spatial.optix_neighbors(
            [[0, 0, 0]], [[0, 0, 0]], [0], return_backend=True
        )
    assert used == "cuda" and calls == ["optix", "cuda"]
    equal(ptr, [0, 1])
    equal(ids, [0])


def test_nystrom_sign_guard():
    b = np.array([1.0, 0.0, 1.0, 1.0])
    x, d = aa.inference.nystrom_pcg(np.zeros((len(b), len(b))), 1.0, b, backend=B)
    assert d["fallback"] and not d["pcg"]["signs_safe"]
    close(x, b, atol=1e-14)


def test_simd_scalar_reference():
    # Exercise the histogram compatibility mode separately from the exact-event DP.
    t = np.arange(300.0, dtype=float)[None]
    for path in aa.simd.available():
        got, score = aa.simd.xray_blocks(t, 300.0, compat=True, isa=path)
        ref, scalar = aa.simd.xray_blocks(t, 300.0, compat=True, isa="scalar")
        equal(got, ref)
        close(score, scalar, atol=1e-13, rtol=0)


def test_ias_circular_transits():
    # In the negligible-planet-mass limit, inferior conjunctions are analytic.
    row = [
        1.0,
        1e-18,
        1e-18,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        1,
        2,
        0,
        0,
        0,
        0,
        np.sqrt(0.5),
    ]
    out = aa.nbody.ias15_ttv([row], 9.0, 0.01, 0.04, backend=B)[0]
    equal(out[:2], [2, 1])
    close(out[6:8], [np.pi / 2, 5 * np.pi / 2], rtol=0, atol=1e-13)
    close(out[22], np.pi * np.sqrt(2), rtol=0, atol=1e-13)
