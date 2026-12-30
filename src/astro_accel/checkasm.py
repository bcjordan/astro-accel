"""Guarded differential tests, including tails and invalid inputs."""

import ctypes as ct

import numpy as np

from ._kernels.simd import ffmpeg_simd_kernels as sim

cfg = {
    "seed": 4301729,
    "lengths": [1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025],
    "absolute_fp64": 1e-13,
    "minimum_random_inputs_per_kernel": 10000000,
}
names = sim.NAMES
funcs = [getattr(sim, k) for k in names]


def arrays(a):
    if isinstance(a, (list, tuple)):
        for v in a:
            yield from arrays(v)
    else:
        yield np.ascontiguousarray(a)


def difference(a, b):
    worst = 0.0
    byte_differences = 0
    misses = decisions = total = 0
    for x, y in zip(arrays(a), arrays(b), strict=True):
        assert x.shape == y.shape, (x.shape, y.shape)
        total += x.size
        assert x.dtype == y.dtype
        byte_differences += int(np.count_nonzero(x.view("u1") != y.view("u1")))
        if x.dtype.kind == "f":
            assert x.dtype == y.dtype == np.float64
            delta = ct.c_double()
            misses += sim.library().compare64(
                x.ctypes.data,
                y.ctypes.data,
                x.size,
                cfg["absolute_fp64"],
                ct.byref(delta),
            )
            worst = max(worst, delta.value)
        else:
            decisions += int(np.count_nonzero(x != y))
    return dict(
        different_bytes=byte_differences,
        values=total,
        fp_mismatches=misses,
        decision_mismatches=decisions,
        max_abs=worst,
    )


def _fuzz(cert):
    paths = sim.available()
    rng = np.random.default_rng(cfg["seed"])
    records = {
        k: {
            name: dict(
                cases=0,
                different_bytes=0,
                random_inputs=0,
                values=0,
                fp_mismatches=0,
                decision_mismatches=0,
                max_abs=0.0,
                rejections=0,
            )
            for name in paths
        }
        for k in names
    }
    errors = []

    def test(i, args, n=0, threads=1, reject=False, **kw):
        ref = None
        for name in paths:
            a = records[names[i]][name]
            a["cases"] += 1
            a["random_inputs"] += n
            try:
                y = funcs[i](*args, isa=name, threads=threads, **kw)
            except ValueError:
                if not reject:
                    raise
                a["rejections"] += 1
                continue
            if reject:
                raise AssertionError((names[i], name, "invalid input accepted"))
            if ref is None:
                ref = y
            d = difference(ref, y)
            for k, v in d.items():
                a[k] = max(a[k], v) if k == "max_abs" else a[k] + v
            if d["decision_mismatches"] + d["fp_mismatches"] and len(errors) < 10:
                errors.append([names[i], name, a["cases"], d])

    for n in cfg["lengths"]:
        for threads in (1, 4):
            test(0, (rng.normal(50, 7, (5, n)),), 5 * n, threads)
            test(
                1,
                (rng.integers(-32768, 32768, (43, n + 40), dtype="i2"),),
                43 * (n + 40),
                threads,
            )
            test(2, (rng.normal(size=(n + 10, 3)), 0.6, 8.0), (n + 10) * 3, threads)
            test(
                3,
                (
                    rng.integers(256, size=(257, n + 3), dtype="u1"),
                    np.tile(np.arange(257) % 4, (4, 1)),
                    [1, n],
                ),
                257 * (n + 3),
                threads,
            )
            test(
                4,
                (rng.uniform(0, 100, (2, n + 1)), 100.0),
                2 * (n + 1),
                threads,
                debug=True,
            )
            test(
                5,
                (
                    rng.uniform(0, 100, 73),
                    rng.normal(size=73),
                    rng.uniform(0.5, 2, 73),
                    0.2,
                    0.003,
                    n,
                ),
                219,
                threads,
            )
    bulk = [
        lambda: (rng.normal(100, 20, (256, 513)),),
        lambda: (rng.integers(-32768, 32768, (128, 513), dtype="i2"),),
        lambda: (rng.uniform(-50, 50, (16384, 3)), 2.5, 8.0),
        lambda: (
            rng.integers(256, size=(513, 1029), dtype="u1"),
            np.tile(np.arange(513) % 5, (3, 1)),
            [1, 7, 32],
        ),
        lambda: (rng.uniform(0, 100, (1024, 96)), 100.0),
        lambda: (
            rng.uniform(0, 100, 32768),
            rng.normal(size=32768),
            rng.uniform(0.5, 2, 32768),
            0.2,
            0.003,
            256,
        ),
    ]
    for i, make in enumerate(bulk):
        target = cfg["minimum_random_inputs_per_kernel"] if cert else 1
        while records[names[i]]["scalar"]["random_inputs"] < target:
            args = make()
            n = sum(a.size for a in args[:3]) if i == 5 else args[0].size
            test(i, args, n, 4, **({"debug": True} if i == 4 else {}))

    random_end = {k: v["scalar"]["cases"] for k, v in records.items()}
    for v in (0.0, np.nextafter(0.0, 1.0), 64999.0, 65000.0, 65535.0):
        a = np.full((19, 33), v)
        a[8, 16] = 64999
        test(0, (a,))
    for v in (-32768, 0, 32767):
        x = np.full((49, 105), v, dtype="i2")
        x[20, 20:25] = [-32768, 3, 4, 5, 32767]
        test(1, (x,))
    for v in (0, 255):
        test(
            3,
            (
                np.full((1025, 135), v, "u1"),
                np.zeros((3, 1025), "i4"),
                [1, 7, 128, 135],
            ),
        )
    for b in (np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, 2.0)):
        test(
            2,
            (
                np.repeat(
                    np.column_stack((np.arange(32), np.zeros((32, 2)))), 2, axis=0
                ),
                b,
                16,
            ),
        )
    test(2, (np.zeros((65, 3)), 1, 1))
    for t in (
        np.ones((3, 65)),
        np.arange(65.0)[None, :],
        np.repeat(np.arange(33.0), 2)[None, :],
    ):
        test(4, (t, 100.0), debug=True)
    t = np.arange(32.0) / 10
    test(5, (t, np.ones(32), np.ones(32), 0.1, 0.05, 17), reject=True)
    test(5, (t, np.sin(t), np.ones(32), 0.5, 0.001, 17))
    for v in (np.nan, np.inf, -np.inf):
        test(0, (np.full((3, 17), v),), reject=True)
        test(2, (np.full((12, 3), v), 1.0), reject=True)
        test(4, (np.full((2, 32), v), 100.0), reject=True)
        test(5, (t, np.full(32, v), np.ones(32), 0.1, 0.05, 17), reject=True)
    # Additional invalid dtype checks for the integer-only kernels.
    for v in (np.nan, np.inf, -np.inf):
        test(1, (np.full((41, 41), v),), reject=True)
        test(3, (np.full((3, 64), v), np.zeros((1, 3), "i4"), [1]), reject=True)
    test(
        3,
        (
            rng.integers(256, size=(259, 77), dtype="u1"),
            np.arange(259)[None, :] % 6 - 3,
            [1, 72],
        ),
    )
    test(
        5,
        (t, np.full(32, np.nextafter(0.0, 1.0)), np.ones(32), 0.1, 0.05, 17),
        reject=True,
    )

    return dict(records=records, random_cases=random_end, errors=errors)


def _check_kerr_bhpt():
    """Fast differential sanity check for Kerr BHPT and modular series kernels."""
    import shutil

    from ._dispatch import cuda_available
    from ._kernels import kerr_bhpt, modular_series

    backends = ["cpu"]
    if cuda_available() and shutil.which("nvcc"):
        backends.append("cuda")

    rng = np.random.default_rng(cfg["seed"])
    a = np.array([0.0, 0.9, -0.9, 0.99], dtype=np.float64)
    p = np.array([10.0, 8.0, 12.0, 6.0], dtype=np.float64)
    e = np.array([0.0, 0.25, 0.2, 0.1], dtype=np.float64)

    geo_ref = kerr_bhpt.kerr_geodesics(a, p, e, backend="cpu")
    # Schwarzschild circular analytic check: Omega_phi = p^(-3/2)
    geo_err = abs(float(geo_ref.Omega_phi[0]) - 10.0 ** (-1.5))

    l_arr = np.array([2, 2, 3, 4], dtype=np.int32)
    m_arr = np.array([2, -2, 2, 3], dtype=np.int32)
    c_arr = np.array([0.0, 0.75, -1.2, 1.5], dtype=np.float64)
    swsh_ref = kerr_bhpt.spheroidal_harmonics(l_arr, m_arr, c_arr, backend="cpu")
    # Spherical limit c=0: lambda = l(l+1) - 2
    swsh_err = abs(float(swsh_ref.lam[0]) - 4.0)

    flux_ref = kerr_bhpt.sasaki_nakamura_flux(
        a[:2], p[:2], e[:2], l_max=2, n_max_ecc=2, backend="cpu", return_diagnostics=True
    )
    max_werr = float(np.max(flux_ref.diagnostics["max_wronskian_err"]))

    p0 = modular_series.MODULAR_PRIMES[0]
    A = rng.integers(0, p0, size=(4, 16, 16), dtype=np.uint32)
    B = rng.integers(0, p0, size=(4, 16, 16), dtype=np.uint32)
    mul_dir = modular_series.modular_bivariate_mul(A, B, p0, method="direct", backend="cpu")
    mul_ntt = modular_series.modular_bivariate_mul(A, B, p0, method="ntt", backend="cpu")
    mod_mismatches = int(np.count_nonzero(mul_dir != mul_ntt))

    gpu_max_diff = 0.0
    if "cuda" in backends:
        geo_gpu = kerr_bhpt.kerr_geodesics(a, p, e, backend="cuda")
        swsh_gpu = kerr_bhpt.spheroidal_harmonics(l_arr, m_arr, c_arr, backend="cuda")
        flux_gpu = kerr_bhpt.sasaki_nakamura_flux(
            a[:2], p[:2], e[:2], l_max=2, n_max_ecc=2, backend="cuda", return_diagnostics=True
        )
        mul_gpu = modular_series.modular_bivariate_mul(A, B, p0, method="ntt", backend="cuda")
        mod_mismatches += int(np.count_nonzero(mul_dir != mul_gpu))
        gpu_max_diff = float(
            max(
                np.max(np.abs(geo_ref.Omega_phi - geo_gpu.Omega_phi)),
                np.max(np.abs(swsh_ref.lam - swsh_gpu.lam)),
                np.max(np.abs(flux_ref.F_inf - flux_gpu.F_inf)),
            )
        )
        max_werr = max(max_werr, float(np.max(flux_gpu.diagnostics["max_wronskian_err"])))

    errors = []
    if geo_err > 1e-13:
        errors.append(["kerr_geodesics", geo_err])
    if swsh_err > 1e-13:
        errors.append(["spheroidal_harmonics", swsh_err])
    if max_werr > 1e-11:
        errors.append(["sasaki_nakamura_wronskian", max_werr])
    if mod_mismatches != 0:
        errors.append(["modular_bivariate_mul", mod_mismatches])
    if gpu_max_diff > 1e-12:
        errors.append(["kerr_bhpt_gpu_parity", gpu_max_diff])

    return (
        dict(
            backends=backends,
            geodesic_analytic_err=geo_err,
            swsh_analytic_err=swsh_err,
            max_wronskian_err=max_werr,
            modular_mismatches=mod_mismatches,
            gpu_max_diff=gpu_max_diff,
        ),
        errors,
    )


def checkasm(*, full=False):
    """Compare every available ISA against scalar. Full mode uses 10M random inputs per kernel."""
    token = sim.guarded.set(True)
    try:
        result = _fuzz(full)
        kerr_summary, kerr_errors = _check_kerr_bhpt()
        result["kerr_bhpt"] = kerr_summary
        result["errors"].extend(kerr_errors)
        from ._fp64_checks import check_engines
        engines, errors = check_engines(kerr_summary["backends"])
        result["fp64_engines"] = engines
        result["errors"].extend(errors)
        if result["errors"]:
            raise AssertionError(result["errors"])
        return result
    finally:
        sim.guarded.reset(token)
