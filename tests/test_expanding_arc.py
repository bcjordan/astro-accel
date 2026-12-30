"""Constructed angular ties, causal endpoints and cross-backend score decisions."""

import numpy as np
import pytest

import astro_accel as aa
from astro_accel._dispatch import cuda_available
from astro_accel.coronagraph import ccor1_expanding_arc as score

from .test_v42 import arc_inputs, bitwise


@pytest.fixture(params=["float32", "float64"])
def precision(request):
    return request.param


@pytest.fixture(params=["cpu", "cuda"])
def backend(request):
    if request.param == "cuda" and not cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param


def compare(args, backend, precision, **kw):
    args = tuple(np.asarray(x, dtype=precision) for x in args)
    expected = score(*args, backend="numpy", precision=precision, **kw)
    native = score(*args, backend="cpu", precision=precision, **kw)
    actual = (
        aa.imaging.ccor1_expanding_arc_cuda(*args, precision=precision, **kw)
        if backend == "cuda"
        else native
    )
    assert actual.keys() == expected.keys() == native.keys()
    for name in ("snr", "fpos", "width", "start"):
        bitwise(actual[name], expected[name])
        bitwise(native[name], expected[name])
    target = expected["snr"]
    np.testing.assert_array_equal(actual["snr"].argmax(-1), target.argmax(-1))
    peak = target.max(axis=-1, keepdims=True)
    for cut in (np.nextafter(peak, -np.inf), peak, np.nextafter(peak, np.inf)):
        np.testing.assert_array_equal(actual["snr"] >= cut, target >= cut)
    return actual


@pytest.mark.parametrize("start,length", [(1, 31), (79, 30), (0, 90), (0, 0)])
def test_angular_ties_wrap_and_empty(backend, precision, start, length):
    # Sectors 1..31 leave exactly two tied 30-sector windows, at 1 and 2.
    a = np.zeros((3, 90, 128))
    a[:, (np.arange(length) + start) % 90, 0] = 2
    h = [[6, 0, 0, 0, 0], [4, 0, 0, 0, 0], [4, 0, 0, 0, 0]]
    z = compare((a, np.ones_like(a), [-0.5, -0.25, 0], h), backend, precision)
    if length:
        assert z["snr"].argmax() == 1 and z["snr"][1] > 0
        assert z["start"][1] == start and z["fpos"][1] == 1
        assert z["width"][1] == (90 if length == 90 else 30)
    else:
        assert all((z[name] == 0).all() for name in ("snr", "width", "fpos"))
        assert (z["start"] == -1).all()


@pytest.mark.parametrize("speed,radius", [(2, 4.75), (-2, 17)])
def test_two_visible_samples(backend, precision, speed, radius):
    t = np.array([-1.25, -0.5, -0.25, 0])
    r = np.linspace(4, 17.6, 128)
    ridge = np.abs(r - (radius + speed * t[:, None, None])) < 0.2
    a = np.broadcast_to(3.0 * ridge, (4, 90, 128))
    w = np.ones_like(a)
    w[:, ::7, :] = 0
    h = [[radius, -speed, 0, 0, 0], [radius, speed, 0, 0, 0]]
    z = compare((a, w, t, h), backend, precision)
    assert z["snr"][0] == 0 and z["snr"][1] > 0
    assert z["width"][1] == 90


def test_prefix_gap_and_future_outliers(backend, precision):
    rng = np.random.default_rng(707)
    a, w, _, bank = arc_inputs(257)
    bank[2::2, 1] *= -1
    bank[-1] = bank[0]
    bank[0] = [16, -3, 0, 0, 0]
    a = np.concatenate((rng.normal(size=(8, 90, 128)), a))
    w = np.concatenate((np.ones((8, 90, 128)), w))
    w[:, 8:13] = 0
    # Absolute times are exactly representable in both precisions.
    t = np.r_[np.arange(8) * 0.25, 6 + np.arange(12) * 0.1875]
    indices = [19, 15, 18, 19]
    prefix = compare((a, w, t, bank), backend, precision, score_indices=indices)
    extended = compare(
        (
            np.r_[a, 1e9 * rng.normal(size=(6, 90, 128))],
            np.r_[w, 1e7 * w[:6]],
            np.r_[t, 10 + np.arange(6)],
            bank,
        ),
        backend,
        precision,
        score_indices=indices,
    )
    assert (prefix["snr"].max(1) > 0).all()
    assert prefix["snr"][0].argmax() == len(bank) - 1
    for key, values in prefix.items():
        bitwise(values, extended[key])
        bitwise(values[0], values[-1])
    # The gap excludes all eight early frames, even at the earlier endpoint.
    single = compare((a[8:16], w[8:16], t[8:16] - t[15], bank), backend, precision)
    for key in prefix:
        bitwise(prefix[key][1], single[key])


def test_lookback_edges(backend, precision):
    a = np.zeros((15, 90, 128))
    a[:, :, 0] = 2
    h = [[4, 0, 0, 0, 0]]
    w = np.ones_like(a)
    t = np.arange(-14, 1) * 0.125
    full = compare((a, w, t, h), backend, precision)
    last = compare((a[1:], w[1:], t[1:], h), backend, precision)
    for key in full:
        bitwise(full[key], last[key])
    for age, hit in [(3.75, True), (3.751, False)]:
        z = compare((a[:3], w[:3], [-age, -0.25, 0], h), backend, precision)
        assert bool(z["snr"][0]) == hit


@pytest.mark.parametrize("indices", [[], [False], [1.0], [-1], [12], [[1]], 1])
def test_bad_indices(indices):
    with pytest.raises(ValueError):
        score(*arc_inputs(), score_indices=indices, backend="numpy")


def test_validation_and_layout():
    a, w, t, h = arc_inputs()
    for invalid in (
        (a[:0], w[:0], t[:0], h),
        (a, w, t, h[:0]),
        (a[:, :-1], w[:, :-1], t, h),
        (a[:, :, :-1], w[:, :, :-1], t, h),
        (a, w[1:], t, h),
        (a, w, t[:-1], h),
        (a, -w, t, h),
        (a, w, t, h[:, :-1]),
        (a, w, t[::-1], h),
        (a, w, t * 0, h),
        (a, w, t + 1, h),
        (a, w, t, np.full_like(h, np.inf)),
        (a * np.nan, w, t, h),
        (a, w * np.nan, t, h),
        (a, w, t * np.nan, h),
        (a, w, t, np.full_like(h, np.finfo(float).max)),
    ):
        with pytest.raises(ValueError):
            score(*invalid, backend="numpy")
    with pytest.raises(ValueError):
        score(a, w, t, h, precision="float16", backend="numpy")
    with pytest.raises(TypeError):
        score(a, w, t, h, precision="float32", backend="numpy")
    with pytest.raises(ValueError):
        score(a, w, t, h, backend="invalid")
    with pytest.raises(ValueError, match="subtraction"):
        score(a[:3], w[:3], [0, 1e-25, 1], h, score_indices=[2], backend="numpy")
    with pytest.raises(ValueError, match="split"):
        score(a, w, t, np.tile(h, (1000, 1)), score_indices=[0] * 3000, backend="numpy")
    got = score(np.asfortranarray(a), np.asfortranarray(w), t, h, backend="cpu")
    ref = score(a, w, t, h, backend="numpy")
    for key in ref:
        bitwise(got[key], ref[key])


def test_explicit_backends_cannot_fall_back(monkeypatch):
    from astro_accel import _dispatch
    from astro_accel._kernels.coronagraph import arc

    args = arc_inputs()
    monkeypatch.setattr(_dispatch, "avx2", lambda: False)
    monkeypatch.setattr(_dispatch, "cuda_available", lambda: False)
    monkeypatch.setattr(arc, "cuda_available", lambda: False)
    with pytest.raises(RuntimeError, match="AVX2"):
        score(*args, backend="cpu")
    with pytest.raises(RuntimeError, match="CUDA"):
        aa.coronagraph.ccor1_expanding_arc_cuda(*args)
    assert score(*args)["snr"][0] > 0
