"""Installed API, backend and compilation contracts."""

import importlib
import platform
import sys
from pathlib import Path

import numpy as np
import pytest

import astro_accel as aa


def test_public_exports():
    assert aa.__version__ == "4.1.0"
    assert aa.imaging.shift_and_stack_fp32 is aa.shift_and_stack_fp32
    assert aa.spectral.batched_template_chi2 is aa.batched_template_chi2
    assert aa.imaging.forced_psf_photometry is aa.forced_psf_photometry
    original = list(sys.path)
    for name in aa.MODULES:
        assert aa.load(name) is importlib.import_module(f"astro_accel.{name}")
    assert sys.path == original
    with pytest.raises(KeyError):
        aa.load("unknown")


def test_identical_timestamps():
    with np.errstate(all="raise"), pytest.raises(ValueError, match="timestamps"):
        aa.batched_lomb_scargle(
            [0, 1, 2, 4, 4, 4], [0, 1, 2, 0, 2, 1], [0, 3, 6], [0.1]
        )


def test_arm_guard(monkeypatch):
    from astro_accel import _backend, _dispatch
    from astro_accel._kernels.build import build, native_library

    _backend.resolve.cache_clear()
    _backend.library.cache_clear()
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    _dispatch.avx2.cache_clear()
    try:
        assert _backend.resolve("ou.cpp", "auto") == "numpy"
        for fun, args in [
            (build, (__file__,)),
            (native_library, (__file__, "stub.cpp")),
            (_backend.library, ("stub.cpp",)),
        ]:
            with pytest.raises(RuntimeError, match="x86-64"):
                fun(*args)
    finally:
        _dispatch.avx2.cache_clear()
        _backend.resolve.cache_clear()


def test_legacy_jit():
    from astro_accel._cache import workspace
    from astro_accel._legacy import imaging, inference, spatial, spectral, timeseries

    assert imaging._load_or_build_cpp_lib()
    assert inference._load_cpp_lib()
    assert spatial._load_cpp_lib()
    assert spectral._load_cpu_lib()
    assert timeseries.compile_or_load_cpp_lib()
    assert aa.firewall.ensure_compiled().parent == workspace()
    assert len(list(workspace().glob("*.so"))) >= 6
    assert not list(Path(aa.__file__).parent.rglob("*.so"))


def test_reexported_kernels():
    assert all(
        callable(getattr(aa.io, key))
        for key in ["fits_ring_zfp", "encode", "decode", "make_plan"]
    )
    assert all(
        callable(getattr(aa.primitives, key))
        for key in ["dualtree_p3", "cubic_interp_p5", "coefficients", "wigner3j_sg"]
    )
    assert all(
        callable(getattr(aa.astrometry, key)) for key in ["gaia_geometry", "WCSIndex"]
    )
    assert all(callable(getattr(aa.radio, key)) for key in ["rm_plan", "rm_synthesis"])
    assert all(
        callable(getattr(aa.cosmology, key))
        for key in ["isotropic_3pcf", "halomf_sigma", "HaloPlan"]
    )
    assert all(callable(getattr(aa.lensing, key)) for key in ["shear_catalog"])
    assert all(
        callable(getattr(aa.galactic_dynamics, key)) for key in ["prepare_staeckel"]
    )
    assert all(
        callable(getattr(aa.solarsys, key))
        for key in ["heliolinc", "orbit_iod", "vet_orbit", "orbit_icrs", "pack_orbit"]
    )


def test_cli_quick_bench():
    from astro_accel.cli import _format_bench_table, run_quick_bench

    report = run_quick_bench()
    assert report["version"] == "4.1.0"
    assert report["mode"] == "quick"
    assert len(report["benchmarks"]) == 3
    for row in report["benchmarks"]:
        assert row["warm_median_ms"] > 0.0
    table = _format_bench_table(report)
    assert "HDBSCAN" in table and "CARMA" in table and "Kerr" in table
