"""Small independent checks of the released comparison protocol."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def bench():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "run_benchmarks.py"
    spec = importlib.util.spec_from_file_location("bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_psf_reference_against_lstsq(bench):
    d, p, s = bench.inputs("psf", 7)[0]
    z = bench.reference("psf", (d, p, s))
    model = np.column_stack([np.ones(len(p)), p / p.sum()])
    for i, (y, noise) in enumerate(zip(d, s)):
        a = model / noise[:, None]
        beta, rss, *_ = np.linalg.lstsq(a, y / noise, rcond=None)
        sigma = np.sqrt(np.linalg.inv(a.T @ a)[1, 1])
        np.testing.assert_allclose(
            [z[k][i] for k in ("flux", "sigma", "chi2_red", "depth_5sigma")],
            [beta[1], sigma, rss[0] / (len(p) - 2), 5 * sigma],
            rtol=1e-12,
        )


@pytest.mark.parametrize("method", ["finufft", "cufinufft"])
def test_single_grid_batch(monkeypatch, bench, method):
    calls = []
    n = 100
    bench.CASE = "grid"
    bench.ARGS, bench.KW = bench.inputs(bench.CASE, n)
    t, y, o, f = bench.ARGS
    assert len(f) == 4096
    assert np.all(np.diff(o) == 256)
    assert np.all(t.reshape(n, -1) == t[:256])
    assert np.all(np.diff(f) == f[1] - f[0])

    def transform(times, flux, **kw):
        calls.append(kw)
        np.testing.assert_array_equal(times, t[:256])
        np.testing.assert_array_equal(flux, y.reshape(n, -1))
        return SimpleNamespace(power=np.zeros((n, len(f))))

    monkeypatch.setitem(sys.modules, "nifty_ls", SimpleNamespace(lombscargle=transform))
    z, _ = bench.execute(method, n, None)
    assert len(calls) == 1
    assert calls[0]["backend"] == method
    assert (calls[0]["fmin"], calls[0]["fmax"], calls[0]["Nf"]) == (f[0], f[-1], len(f))
    assert z["power_1f"].shape == (n, len(f))
