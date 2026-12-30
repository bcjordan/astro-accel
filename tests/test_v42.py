"""Installed CPU and CUDA parity tests for the 4.2 public functions."""

import numpy as np
import pytest
from scipy import interpolate, ndimage

import astro_accel as aa
from astro_accel import imaging as im
from astro_accel import spectral as sp
from astro_accel import timeseries as ts
from astro_accel._dispatch import cuda_available

from . import v42_reference as ref


@pytest.fixture(params=["cpu", "cuda"])
def backend(request):
    if request.param == "cuda" and not cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


def bitwise(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype
    assert x.tobytes() == y.tobytes()


@pytest.mark.parametrize("shared,n", [(True, 256), (False, 257), (False, 2000)])
def test_ragged(backend, shared, n):
    rng = np.random.default_rng(114)
    o = np.array([0, 31, 62] if shared else [0, 3, 67, 412])
    x = rng.uniform(-np.pi, np.pi, 31 if shared else o[-1])
    x[:3] = [-np.pi, 0, np.pi]
    c = rng.normal(size=(o[-1], 2)).view(complex).ravel()
    modes = rng.normal(size=(len(o) - 1, n, 2)).view(complex).reshape(-1, n)
    t1 = ts.nufft1d1_ragged_csr(x, c, o, n, shared=shared, backend=backend)
    t2 = ts.nufft1d2_ragged_csr(x, modes, o, shared=shared, backend=backend)
    for i, (a, b) in enumerate(zip(o[:-1], o[1:], strict=True)):
        mat = np.exp(1j * np.outer(x if shared else x[a:b], np.arange(n) - n // 2))
        for z, target in [(t1[i], c[a:b] @ mat), (t2[a:b], mat.conj() @ modes[i])]:
            assert np.linalg.norm(z - target) <= 2e-12 * np.linalg.norm(target)
    np.testing.assert_allclose(np.vdot(t1, modes), np.vdot(c, t2), rtol=2e-12)


@pytest.mark.parametrize("length,n", [(256, 2000), (257, 2000), (321, 513)])
def test_uniform_ls(backend, length, n):
    rng = np.random.default_rng(923)
    t = rng.uniform(0, 100, length) + 2450000.0
    o = np.arange(4) * length
    y = rng.normal(size=o[-1])
    y[:length] += 5 * np.sin(2 * np.pi * 0.3 * (t - t[0]))
    y[-length:] = 1
    e = rng.uniform(0.1, 0.3, len(y))
    f = np.linspace(0.01, 10.0, n)
    args = (np.tile(t, 3), y, o, f, e)
    direct = aa.batched_lomb_scargle(*args, mode="native").values["power_1f"]
    auto = aa.batched_lomb_scargle(*args, backend=backend)
    shared = ts.lomb_scargle_ragged_nufft(
        t, y, o, f, e, backend=backend, shared=True, return_device=backend == "cuda"
    )
    for z in [auto, shared]:
        got = z.values["power_1f"]
        if hasattr(got, "get"):
            got = got.get()
        assert z.values["valid"].tolist() == [True, True, False]
        assert not got[-1].any()
        err = np.linalg.norm((got - direct)[:2], axis=1) / np.linalg.norm(
            direct[:2], axis=1
        )
        assert err.max() < 2e-12
        np.testing.assert_array_equal(got.argmax(1), direct.argmax(1))


def test_dispatch_and_contracts(backend):
    f = np.linspace(0.1, 5, 256)
    f[10] += 0.001
    args = (np.linspace(0, 2, 25), np.arange(25.0), [0, 25], f)
    z = aa.batched_lomb_scargle(*args, backend=backend)
    exact = aa.batched_lomb_scargle(*args, backend=backend, mode="native")
    bitwise(z.values["power_1f"], exact.values["power_1f"])
    with pytest.raises(ValueError):
        ts.lomb_scargle_ragged_nufft(*args, backend=backend)
    with pytest.raises(ValueError):
        ts.nufft1d1_ragged_csr([0, 1], [1, 1], [0, 3], 128, backend=backend)
    with pytest.raises(ValueError):
        ts.nufft1d2_ragged_csr([4], np.ones((1, 16)), [0, 1], backend=backend)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_background(backend, dtype):
    rb = pytest.importorskip("skimage.restoration").rolling_ball
    a = np.random.default_rng(99).uniform(size=(25, 36)).astype(dtype)[:, ::-1]
    for safe in (False, True):
        if safe:
            a[4, 3] = np.nan
        bitwise(
            im.rolling_ball_background(a, 7, nansafe=safe, backend=backend),
            rb(a, radius=7, nansafe=safe),
        )


def gdal_mode(a, shape, nd):
    import rasterio as rio
    from rasterio.warp import reproject

    dst = np.empty(shape, a.dtype)

    def transform(h, w):
        return rio.Affine(a.shape[1] / w, 0, 100, 0, -a.shape[0] / h, 1000)

    reproject(
        a,
        dst,
        src_transform=transform(*a.shape),
        dst_transform=transform(*shape),
        src_crs="EPSG:3857",
        dst_crs="EPSG:3857",
        src_nodata=nd,
        dst_nodata=nd,
        resampling=rio.enums.Resampling.mode,
        num_threads=16,
        MODE_TIES="FIRST",
    )
    return dst


@pytest.mark.parametrize("dtype", [np.uint16, np.int16])
def test_mode(backend, dtype):
    pytest.importorskip("rasterio")
    a = np.random.default_rng(101).integers(0, 20, (72, 96), dtype=dtype)
    if dtype == np.int16:
        a -= 10
    nd = np.iinfo(dtype).max
    a[:15, :20] = nd
    for shape in [(24, 32), (6, 8)]:
        out, mask = im.mode_resample_16bit(
            a, shape, backend=backend, nodata=nd, return_mask=True
        )
        expected = gdal_mode(a, shape, nd)
        bitwise(out, expected)
        bitwise(mask, expected != nd)
    for policy, value in [("FIRST", 8), ("MIN", 2), ("MAX", 8)]:
        tile = np.array([[8, 2], [8, 2]], dtype)
        assert (
            im.mode_resample_16bit(tile, (1, 1), tie=policy, backend=backend).item()
            == value
        )


@pytest.mark.parametrize("mode", ["reflect", "nearest", "wrap", "mirror", "constant"])
def test_median(backend, mode):
    a = np.random.default_rng(305).integers(256, size=(22, 73), dtype=np.uint8)
    bitwise(
        im.median_filter_uint8(a, 17, mode, 41, backend=backend),
        ndimage.median_filter(a, 17, mode=mode, cval=41),
    )


def arc_inputs(count=6):
    rng = np.random.default_rng(231)
    dt = np.linspace(-2.0, 0, 12)
    phi = rng.uniform(0.7, 1.3, (12, 90, 128))
    psi = rng.normal(0, 0.2, phi.shape)
    r = np.linspace(4.0, 17.6, 128)
    psi[:, :72] += 4 * np.exp(
        -(((r[None, None, :] - (10 + 2 * dt[:, None, None])) / 0.26) ** 2)
    )
    hyp = rng.uniform([6, 0.5, -0.4, -0.3, -0.4], [16, 3, 0.4, 0.3, 0.4], (count, 5))
    hyp[:2] = [[10.0, 2.0, 0.0, 0.0, 0.0], [10.0, -2.0, 0.0, 0.0, 0.0]]
    return psi, phi, dt, hyp


def test_arc(backend):
    psi, phi, dt, hyp = arc_inputs()
    z = im.ccor1_expanding_arc(psi, phi, dt, hyp, backend=backend)
    expected = ref.reference_expanding_arc_full_fp64(
        psi, phi, dt, *ref.get_sector_trig(), hyp
    )
    for a, b in zip(z.values(), expected, strict=True):
        bitwise(a, b)
    assert z["snr"][0] > 0 and z["snr"][1] == 0
    with pytest.raises(ValueError):
        im.ccor1_expanding_arc(psi, phi, dt + 0.1, hyp, backend=backend)


def track_inputs(k=3, h=14, w=19):
    rng = np.random.default_rng(22)
    t = np.linspace(-1.0, 1.0, 12)
    off = t[None, :, None] * rng.normal(size=(k, 1, 2)) + t[
        None, :, None
    ] ** 2 * rng.normal(size=(k, 1, 2))
    phi = rng.uniform(0.25, 1.5, (12, h, w))
    phi[1] = 0
    psi = rng.normal(size=phi.shape)
    psi[3, 5, 5] = 100
    return psi, phi, off


def test_curved_stack(backend):
    args = track_inputs()
    z = im.coronagraph_kepler_stack(*args, backend=backend)
    for a, b in zip(
        z.values(), ref.reference_kepler_stack_full_fp64(*args), strict=True
    ):
        bitwise(a, b)
    assert z["raw"].max() > z["trim2"].max()
    with pytest.raises(ValueError):
        im.coronagraph_kepler_stack(*args[:2], args[2][:, :5], backend=backend)


@pytest.mark.parametrize("n", [20, 65, 928])
def test_scintillation(backend, n):
    rng = np.random.default_rng(n)
    f = np.linspace(850.0, 1650.0, n)
    data = rng.normal(size=(n, 23))
    wave = 299792458.0 / (f * 1e6)
    target = np.arange(wave.min() + 1.0e-10, wave.max() - 1.0e-10, np.ptp(wave) / n)[
        ::-1
    ]
    q = np.clip(np.round(299792458.0 / target / 1e6, 6), f.min(), f.max())
    image = interpolate.make_interp_spline(f, data, axis=0)(q)
    lam, z = sp.pulsar_scintillation_resample(f[::-1], data[::-1], backend=backend)
    bitwise(lam, target)
    np.testing.assert_allclose(z, image, rtol=0, atol=5e-15)
    expected = np.fft.fftshift(
        np.abs(np.fft.fft2(image - image.mean()) / image.size) ** 2
    )
    plan = sp.ScintillationPlan(f, backend=backend)
    np.testing.assert_allclose(plan(data, secondary=True), expected, rtol=0, atol=1e-15)


def terrain_input(n=43):
    y, x = np.mgrid[:n, : n + 4]
    z = np.random.default_rng(390).normal(0, 0.06, x.shape)
    z[(y - n // 2) ** 2 + (x - n // 2) ** 2 <= 25] -= 12
    z[3, 2] = np.nan
    return z


def test_pit(backend):
    z = terrain_input()
    maps = im.terrain_pit_svf_lrm(z, lrm_sigma=3, backend=backend)
    expected = ref.run_lunar_pit_python_reference(z, lrm_sigma=3)
    assert maps.keys() == expected.keys()
    for name, image in maps.items():
        np.testing.assert_allclose(
            image, expected[name], atol=2.05e-12, rtol=0, err_msg=name
        )
    assert maps["pit_score"][21, 21] > 0 and maps["svf"][3, 2] == 0


def test_cuda_pipeline_and_csr_guard(monkeypatch):
    if not cuda_available():
        pytest.skip("CUDA unavailable")
    import cupy as cp

    from astro_accel._kernels import nufft

    rng = np.random.default_rng(884)
    o = np.r_[0, rng.integers(20, 48, 1003).cumsum()]
    t = rng.uniform(0, 97, o[-1])
    y = rng.normal(size=len(t))
    f = np.linspace(0.01, 10, 2000)
    use_fused = nufft._can_fuse(cp, o, len(f))
    assert not nufft._can_fuse(cp, np.array([0, 257]), len(f))
    launched = []
    fused = nufft._fused

    def observe(*args):
        launched.append(True)
        return fused(*args)

    monkeypatch.setattr(nufft, "_fused", observe)
    with cp.cuda.Stream(non_blocking=True):
        got = aa.batched_lomb_scargle(t, y, o, f, backend="cuda").values["power_1f"]
        csr = aa.batched_lomb_scargle(t, y, o, f, backend="cuda", mode="csr").values[
            "power_1f"
        ]
    assert len(launched) == int(use_fused)
    assert (
        np.max(np.linalg.norm(got - csr, axis=1) / np.linalg.norm(csr, axis=1)) < 2e-12
    )
    np.testing.assert_array_equal(got.argmax(1), csr.argmax(1))


def test_rank_deficient_and_bad_inputs(backend):
    t = np.arange(20.0)
    f = np.linspace(0.5, 1.0, 256)
    y = (-1.0) ** t
    z = ts.lomb_scargle_ragged_nufft(t, y, [0, len(t)], f, backend=backend)
    assert np.isfinite(z.values["power_1f"]).all()
    np.testing.assert_allclose(z.values["power_1f"][0, 0], 1.0, rtol=2e-12)
    with pytest.raises(ValueError):
        im.median_filter_uint8(np.zeros((2, 3), np.uint8), 4, backend=backend)
    with pytest.raises(ValueError):
        im.mode_resample_16bit(
            np.zeros((2, 3), np.uint16), (1, 2), valid=np.ones((2, 1)), backend=backend
        )
    with pytest.raises(ValueError):
        im.terrain_pit_svf_lrm(np.ones((2, 2)), lrm_sigma=-1, backend=backend)
    with pytest.raises(ValueError):
        sp.ScintillationPlan([400, 401, 401, 402], backend=backend)
