import importlib.util

import numpy as np
import pytest

import astro_accel as aa

gpu = pytest.mark.skipif(
    importlib.util.find_spec("cupy") is None, reason="install cuda extra"
)
rng = np.random.default_rng


def pair(fn, *args, **kwargs):
    a = fn(*args, compute_hash=True, **kwargs)
    b = fn(*args, compute_hash=True, **kwargs, backend="cuda")
    assert b.run_info.backend_used == "cuda" and b.run_info.peak_vram_mb > 0
    for key, x in a.values.items():
        y = b.values[key]
        print(
            fn.__name__,
            key,
            "max_abs",
            np.max(np.abs(x.astype(float) - y)),
            "mismatch",
            np.count_nonzero(x != y),
        )
        np.testing.assert_array_equal(x, y)
    assert a.run_info.output_sha256 == b.run_info.output_sha256
    return b.values


@gpu
def test_lomb():
    t = np.sort(rng(2).uniform(0, 30, 421))
    y = np.cos(2 * np.pi * t * 0.4)
    f = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    z = pair(
        aa.batched_lomb_scargle,
        t,
        y,
        [0, 130, len(t)],
        f,
        1 + t * 0.01,
        mode="exact",
        harmonics=True,
    )
    assert (z["power_1f"].argmax(axis=1) == 3).all()
    assert (z["power_2f"].argmax(axis=1) == 1).all()


@gpu
def test_ragged_bls():
    t = np.r_[np.arange(93), np.arange(8203)].astype(float)
    y = np.where(t % 16 < 2, 0.7, 1.0)
    z = pair(
        aa.batched_bls,
        t,
        y,
        [0, 93, len(t)],
        [15.0, 16.0, 17.0],
        bins=16,
        widths=[1, 2, 4],
    )
    assert (z["snr"].argmax(axis=1) == 1).all()
    np.testing.assert_allclose(z["depth"][:, 1], 0.3)
    assert (z["width_bin"][:, 1] == 2).all()


@gpu
def test_bls_wrap():
    t = np.arange(203.0)
    z = pair(
        aa.batched_bls,
        t,
        (t % 8 != 7) * (t % 8 != 0) * 1.0,
        [0, 203],
        [8.0],
        bins=8,
        widths=[2],
    )
    assert z["start_bin"][0, 0] == 7


@gpu
def test_occultations():
    t = np.tile(np.arange(100), 6)
    r = rng(7).normal(0, 0.001, 600).reshape(6, -1)
    r[:2, 10:21] += 0.6
    r[2:4, 70:81] -= 0.6
    z = pair(
        aa.batched_occultation_filter,
        t,
        r.ravel(),
        np.full(600, 0.03),
        np.arange(7) * 100,
        days=100,
        widths=[5, 10, 20],
    )
    assert z["start"][0, 1, 0] == 10 and z["start"][1, 1, 1] == 70
    assert z["snr"][2].max() < 1


@gpu
@pytest.mark.parametrize("n", range(4, 12))
def test_stack(n):
    r = rng(n)
    f = r.normal(size=(n, 49, 54)).astype("f4")
    v = r.uniform(-0.9, 0.9, (11, 2)).astype("f4")
    pair(aa.shift_and_stack_fp32, f, np.linspace(-1, 2, n, dtype="f4"), v)


@gpu
def test_ties_and_impulse():
    f = np.zeros((5, 16, 16), "f4")
    f[2, 4, 4] = 1e4
    f[:, 8, 8] = 3
    z = pair(aa.shift_and_stack_fp32, f, np.arange(5), np.zeros((16, 2), "f4"))
    assert z["best_snr"][4, 4] == 0 and z["best_snr"].argmax() == 8 * 16 + 8
    assert not z["best_vid"].any()


@gpu
def test_photometry():
    x = np.arange(-8.0, 9)
    p = np.exp(-x * x / 4)
    p /= p.sum()
    s = 1 + x * x * 0.1
    d = 12 + 2 * x + np.array([0.0, 100.0, -30.0])[:, None] * p
    bg = np.column_stack([np.ones(len(x)), x])
    z = pair(aa.forced_psf_photometry, d, p, s, bg)
    np.testing.assert_allclose(z["flux"], [0, 100, -30], atol=1e-12)
    mat = np.column_stack([bg, p]) / s[:, None]
    np.testing.assert_allclose(z["sigma"], np.sqrt(np.linalg.inv(mat.T @ mat)[-1, -1]))
    assert z["chi2_red"].max() < 1e-25
    np.testing.assert_array_equal(z["depth_5sigma"], 5 * z["sigma"])


@pytest.mark.parametrize("o", [[1, 4], [0, 3], [0, 1, 4], [0, 4, 4], [0, 4.0]])
def test_bad_csr(o):
    with pytest.raises(ValueError):
        aa.batched_bls(np.arange(4), np.arange(4), o, [1])


def test_bad_precision():
    with pytest.raises(TypeError):
        aa.shift_and_stack_fp32(np.ones((4, 2, 2)), np.arange(4), [[0, 0]])


def test_rank_failure():
    with pytest.raises(FloatingPointError):
        aa.forced_psf_photometry([[1, 2, 3]], [1, 1, 1], np.ones(3))


def test_bad_backend():
    with pytest.raises(ValueError):
        aa.forced_psf_photometry([[1, 2, 3]], [1, 2, 1], np.ones(3), backend="auto")


def test_duplicate_night():
    with pytest.raises(ValueError):
        aa.batched_occultation_filter([1, 1, 2, 3], np.ones(4), np.ones(4), [0, 2, 4])


def test_cpu():
    z = aa.batched_lomb_scargle(np.arange(5), [1, 2, 3, 4, 5], [0, 5], [0.1])
    assert z.run_info.backend_used == "cpu" and z.run_info.peak_vram_mb == 0


@gpu
def test_bls_weighted():
    r = rng(722)
    t = np.sort(r.uniform(-5, 50, 517))
    pair(
        aa.batched_bls,
        t,
        r.normal(size=len(t)),
        [0, 103, 517],
        [2.5, 3.234],
        r.uniform(0.05, 0.1, len(t)),
        bins=93,
        widths=(7, 3),
    )


@gpu
def test_ragged_tail():
    t = np.arange(9000.0)
    y = np.ones(len(t))
    y[8300:8400] = 0.2
    z = pair(aa.batched_bls, t, y, [0, len(t)], [10000.0], bins=100, widths=[1])
    assert z["start_bin"][0, 0] == 83 and z["depth"][0, 0] > 0.79


@gpu
def test_psf_noisy():
    r = rng(4)
    p = r.random((17, 81))
    s = r.random((17, 81)) + 0.01
    d = r.normal(size=(17, 81))
    z = pair(aa.forced_psf_photometry, d, p, s)
    for i in range(len(p)):
        A = np.column_stack([np.ones(81), p[i] / p[i].sum()]) / s[i, :, None]
        beta, res, *_ = np.linalg.lstsq(A, d[i] / s[i], rcond=None)
        np.testing.assert_allclose(
            [z["flux"][i], z["chi2_red"][i]], [beta[-1], res[0] / 79], rtol=1e-11
        )


@gpu
def test_native():
    r = rng(17)
    t = r.uniform(0, 22, 141)
    args = (t, r.normal(size=len(t)), [0, 74, 141], np.linspace(0.1, 2, 41))
    ref = aa.batched_lomb_scargle(*args)
    got = aa.batched_lomb_scargle(*args, backend="cuda", mode="native")
    for k, v in ref.values.items():
        np.testing.assert_allclose(got.values[k], v, atol=1e-12, rtol=0)


@gpu
def test_sparse_events():
    t = np.tile(np.arange(0, 100, 7), 4)
    r = rng(72).normal(size=len(t))
    pair(
        aa.batched_occultation_filter,
        t,
        r,
        np.ones_like(r),
        np.arange(5) * 15,
        days=100,
        widths=[3, 6, 90],
    )


@gpu
def test_rank_scale():
    for unit in [1e-14, 1e14]:
        with pytest.raises(FloatingPointError):
            aa.forced_psf_photometry([[1, 2, 3]], [1.0, 1.0, 1.0], unit, backend="cuda")
        pair(aa.forced_psf_photometry, [[1, 2, 3]], [1.0, 2.0, 1.0], unit)


@gpu
def test_explicit_stack_scale():
    r = rng(14)
    pair(
        aa.shift_and_stack_fp32,
        r.normal(size=(14, 22, 23)).astype("f4"),
        np.arange(14),
        np.array([[1.0, -1.0], [0.25, 0]], "f4"),
        scale=3.5,
    )


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "case",
    [
        lambda x: aa.batched_lomb_scargle([0, 1, 2], [1, 2, x], [0, 3], [0.2]),
        lambda x: aa.batched_bls([0, 1, 2], [1, 2, 3], [0, 3], [x]),
        lambda x: aa.batched_occultation_filter([0, 0], [0, 0], [1, x], [0, 1, 2]),
        lambda x: aa.shift_and_stack_fp32(
            np.full((4, 2, 2), x, "f4"), np.arange(4), [[0, 0]]
        ),
        lambda x: aa.forced_psf_photometry([[1, 2, 3]], [1, 2, 1], x),
        lambda x: aa.batched_template_chi2([[0, 1]], [[1, 1]], [[x, 1]]),
    ],
)
def test_reject_nonfinite(case, invalid):
    with pytest.raises(ValueError):
        case(invalid)


def test_templates():
    args = (
        [[6.0, 3.0, 8.0], [-2.0, -1.0, 1.0]],
        [[1, 1, 0], [1, 1, 0]],
        [[1, 2, 1], [2, 1, 1], [2, 1, 1]],
    )
    z = aa.batched_template_chi2(*args)
    assert (
        z.run_info.output_sha256
        == aa.batched_template_chi2(*args).run_info.output_sha256
    )
    np.testing.assert_array_equal(z.values["template"], [1, 0])
    np.testing.assert_array_equal(z.values["scale"], [3, 0])
    np.testing.assert_array_equal(z.values["chi2"], [0, 5])
    for w in ([[0, 0]], [[0, -1]], [[1]]):
        with pytest.raises(ValueError):
            aa.batched_template_chi2([[1, 2]], w, [[1, 2]])


@gpu
def test_spectral_parity():
    r = rng(11)
    f = r.normal(size=(513, 13))
    w = r.uniform(size=f.shape)
    w[:, 3] = 0
    t = r.normal(size=(17, 13))
    t[0] = 0
    z = pair(aa.batched_template_chi2, f, w, t)
    for i in range(8):
        aw = np.sqrt(w[i])
        amp = np.array(
            [
                max(
                    0, np.linalg.lstsq((aw * row)[:, None], aw * f[i], rcond=None)[0][0]
                )
                for row in t
            ]
        )
        chi2 = ((f[i] - amp[:, None] * t) ** 2 * w[i]).sum(axis=1)
        assert z["template"][i] == chi2.argmin()
        np.testing.assert_allclose(z["chi2"][i], chi2.min(), atol=1e-13)


def test_cpu_recoveries():
    t = np.arange(240)
    box = aa.batched_bls(
        t, (t % 16 >= 2).astype(float), [0, 240], [15, 16, 17], bins=16, widths=[2]
    ).values
    assert box["snr"].argmax() == 1
    np.testing.assert_allclose(box["depth"][0, 1], 1)
    f = np.full((4, 3, 3), -1e10, dtype="f4")
    assert (
        aa.shift_and_stack_fp32(f, np.arange(4), [[0, 0]]).values["best_snr"].max()
        < -1e9
    )
    fit = aa.forced_psf_photometry([[2, 5, 2]], [0, 1, 0], 1)
    np.testing.assert_allclose(fit.values["flux"], 3)
    with pytest.raises(TypeError):
        aa.batched_bls([0, 1, 2**54], [0, 1, 2], [0, 3], [2])
    assert (
        not aa.batched_lomb_scargle(t, np.ones_like(t), [0, len(t)], [0.1])
        .values["valid"]
        .any()
    )


def test_installed_wheel():
    from importlib.metadata import distribution
    from importlib.resources import files

    dist = distribution("astro-accel")
    assert dist.version == "4.0.0"
    assert (
        dist.locate_file("astro_accel/__init__.py").resolve()
        == files(aa).joinpath("__init__.py").resolve()
    )
    for name in ("kernels.cu", "stack.cu", "py.typed"):
        assert files(aa).joinpath(name).is_file()


def test_ragged_mask_large_epoch_and_hash():
    t = np.arange(20) / 8 + 2450000
    y = np.ma.array(np.r_[np.ones(10), np.arange(10.0)], mask=np.arange(20) == 12)
    args = (t, y, [0, 10, 20], [0.2, 0.51])
    z = aa.batched_lomb_scargle(*args)
    assert isinstance(z.run_info, aa.RunInfo) and z.run_info.output_sha256 is None
    assert set(z.values) == {"power_1f", "valid"}
    assert z.values["valid"].tolist() == [False, True]
    assert not z.values["power_1f"][0].any()
    q = aa.batched_lomb_scargle(t - 2450000, *args[1:], compute_hash=True)
    assert len(q.run_info.output_sha256) == 64
    np.testing.assert_array_equal(q.values["power_1f"], z.values["power_1f"])
    with pytest.raises(ValueError):
        aa.batched_lomb_scargle(*args, return_device=True)


def test_astropy_inputs():
    u = pytest.importorskip("astropy.units")
    Time = pytest.importorskip("astropy.time").Time
    t = Time(60000 + np.arange(8) / 8, format="mjd")
    args = (t, np.arange(8) * u.Jy, [0, 8], [0.2, 0.5] / u.day)
    z = aa.batched_lomb_scargle(*args)
    ref = aa.batched_lomb_scargle(t.mjd, args[1].value, args[2], args[3].value)
    np.testing.assert_array_equal(z.values["power_1f"], ref.values["power_1f"])


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=gpu)])
def test_bad_pixels(backend):
    p = np.arange(1.0, 8)
    d = np.array([[1.0, 3.0, np.nan, 6.0, 2.0, 4.0, np.nan]])
    mask = np.isnan(d[0])
    valid = ~mask
    a = np.column_stack((np.ones(7), p / p.sum()))[valid]
    beta, res, *_ = np.linalg.lstsq(a, d[0, valid], rcond=None)
    for kw in [
        {"noise": 1, "mask": mask},
        {"noise": np.where(mask, np.inf, 1)},
        {"ivar": valid.astype(float)},
        {"noise": np.ma.array(np.ones(7), mask=mask)},
    ]:
        z = aa.forced_psf_photometry(d, p, backend=backend, **kw).values
        np.testing.assert_allclose(z["flux"], beta[-1])
        np.testing.assert_allclose(z["chi2_red"], res / 3)


@gpu
def test_device_chain():
    import cupy as cp

    args = (np.arange(16), np.r_[np.ones(8), np.arange(8.0)], [0, 8, 16], [0.15, 0.3])
    kw = {"backend": "cuda", "return_device": True}
    z = aa.batched_lomb_scargle(*args, **kw)
    assert all(isinstance(x, cp.ndarray) for x in z.values.values())
    assert z.values["valid"].tolist() == [False, True]
    assert z.run_info.output_sha256 is None
    out = aa.batched_template_chi2(
        z.values["power_1f"], cp.ones((2, 2)), [[1, 2]], compute_hash=True, **kw
    )
    assert isinstance(out.values["scale"], cp.ndarray)
    assert len(out.run_info.output_sha256) == 64


def test_scale_table():
    import math

    from astro_accel.imaging import _SCALES

    x, w = np.polynomial.legendre.leggauss(128)
    a = 10 * x[:, None]
    b = a + (10 - a) * (x + 1) / 2
    cdf = np.vectorize(lambda x: math.erfc(-x / math.sqrt(2)) / 2)
    density = np.exp(-(a * a + b * b) / 2) / (2 * np.pi)
    integrand = (a + b) ** 2 * density * 10 * w[:, None] * w * (10 - a) / 2
    mass = cdf(b) - cdf(a)
    for n, scale in _SCALES.items():
        var = n - 4 + n * (n - 1) * np.sum(integrand * mass ** (n - 2))
        assert abs(scale - (n - 2) / np.sqrt(var)) < 1e-10
    with pytest.raises(ValueError, match="scale"):
        aa.shift_and_stack_fp32(np.zeros((12, 2, 2), "f4"), np.arange(12), [[0, 0]])


def test_numpy_only_power(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "astropy.timeseries", None)
    t = rng(125).uniform(0, 20, 33)
    y = np.sin(t)
    e = np.linspace(1, 2, len(t))
    f = [0.16, 0.39]
    got = aa.batched_lomb_scargle(t, y, [0, len(t)], f, e)
    null = np.sum(((y - np.average(y, weights=e**-2)) / e) ** 2)
    for j, freq in enumerate(f):
        a = 2 * np.pi * freq * t
        design = np.column_stack([np.ones_like(t), np.sin(a), np.cos(a)])
        _, rss, *_ = np.linalg.lstsq(design / e[:, None], y / e, rcond=None)
        np.testing.assert_allclose(got.values["power_1f"][0, j], 1 - rss[0] / null)


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=gpu)])
def test_default_mode_and_weighted_epoch(backend):
    t = np.r_[np.arange(12) / 8 + 60000, np.arange(12) / 4 + 2450000]
    y = rng(425).normal(size=24)
    args = (y, [0, 12, 24], [0.14, 0.27, 0.6], np.arange(24) + 1)
    z = aa.batched_lomb_scargle(t, *args, backend=backend)
    ref = aa.batched_lomb_scargle(
        t - np.repeat(t[::12], 12), *args, mode="native", backend=backend
    )
    np.testing.assert_array_equal(ref.values["power_1f"], z.values["power_1f"])
    assert "power_2f" not in z.values


def test_masked_degrees_and_conflicts():
    args = ([[0, 1, 2, 3]], [1, 2, 4, 1])
    with pytest.raises(ValueError):
        aa.forced_psf_photometry(*args, noise=1, ivar=1)
    with pytest.raises(ValueError):
        aa.forced_psf_photometry(*args, noise=1, mask=[False, True, False, True])
    with pytest.raises(ValueError):
        aa.forced_psf_photometry(*args, noise=1, mask=[0, 1, 0, 0])
    with pytest.raises(ValueError):
        aa.forced_psf_photometry(*args, ivar=[1, -1, 0, 1])
    with pytest.raises(ValueError):
        aa.batched_bls([0, 1, 2], np.ma.array([0, 1, 2], mask=[0, 0, 1]), [0, 3], [2])


@gpu
def test_all_device_outputs(monkeypatch):
    import cupy as cp

    def fail(*args, **kwargs):
        pytest.fail("unexpected host output conversion")

    monkeypatch.setattr(cp, "asnumpy", fail)
    for fn, args, extras in [
        (aa.batched_bls, (np.arange(8), np.arange(8), [0, 8], [5.0]), {}),
        (aa.batched_occultation_filter, ([0, 0], [1, 2], [1, 1], [0, 1, 2]), {}),
        (
            aa.shift_and_stack_fp32,
            (np.ones((5, 4, 4), "f4"), np.arange(5), [[0, 0]]),
            {},
        ),
        (aa.forced_psf_photometry, ([[1, 3, 2]], [0, 1, 0], 1), {}),
        (
            aa.batched_lomb_scargle,
            (np.arange(8), np.arange(8), [0, 8], [0.14]),
            {"mode": "exact"},
        ),
    ]:
        result = fn(*args, backend="cuda", return_device=True, **extras)
        assert all(isinstance(v, cp.ndarray) for v in result.values.values())
