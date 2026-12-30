"""Command-line environment report, SIMD differential checks, and quick benchmarks."""

import argparse
import json
import platform
import shutil
import time

import numpy as np

from . import __version__, _dispatch


def _time_warm(fn, repeats: int = 5) -> tuple[float, object]:
    """Run one warmup call followed by `repeats` timed calls; return median ms and last output."""
    out = fn()
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms)), out


def run_quick_bench() -> dict:
    """Run 3 fast local CPU FP64 spot-benchmarks and return timing + verification metrics."""
    from . import clustering, gw, inference

    rng = np.random.default_rng(42)
    rows = []

    # 1. Exact 6D HDBSCAN Boruvka (10,000 x 6D clustered points)
    centers = rng.uniform(-6.0, 6.0, size=(10, 6))
    pts = np.vstack([c + rng.normal(0.0, 0.35, size=(1000, 6)) for c in centers])
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    hdb_ms, hdb_out = _time_warm(
        lambda: clustering.hdbscan_boruvka(
            pts, min_samples=5, min_cluster_size=50, backend="cpu"
        ),
        repeats=5,
    )
    labels = np.asarray(hdb_out.labels)
    n_clusters = int(len(set(labels.tolist()) - {-1}))
    rows.append(
        {
            "workload": "Exact 6D HDBSCAN Boruvka",
            "shape": "10,000 x 6D",
            "backend": "cpu",
            "warm_median_ms": round(hdb_ms, 2),
            "throughput": f"{len(pts) / (hdb_ms / 1000.0):,.0f} pts/s",
            "check": f"{n_clusters} clusters (exact FP64)",
        }
    )

    # 2. CARMA(2,1) Kalman Likelihood (32 curves x 512 models x 128 epochs)
    n_curves, n_models, n_epochs = 32, 512, 128
    t_arr = np.cumsum(rng.uniform(0.5, 2.5, size=(n_curves, n_epochs)), axis=1)
    y_arr = rng.normal(0.0, 1.0, size=(n_curves, n_epochs))
    dy_arr = np.full((n_curves, n_epochs), 0.15, dtype=np.float64)
    re_part = -rng.uniform(0.05, 0.6, size=n_models)
    im_part = rng.uniform(0.05, 0.8, size=n_models)
    roots = np.column_stack([re_part + 1j * im_part, re_part - 1j * im_part])
    ma = np.column_stack([np.ones(n_models), rng.uniform(0.05, 0.5, size=n_models)])
    bank = inference.CarmaBank(roots, ma)
    carma_ms, ll = _time_warm(
        lambda: bank.evaluate(t_arr, y_arr, dy_arr, backend="cpu"),
        repeats=5,
    )
    finite_ok = bool(np.all(np.isfinite(ll)))
    rows.append(
        {
            "workload": "CARMA(2,1) Kalman",
            "shape": "32 x 512 x 128",
            "backend": "cpu",
            "warm_median_ms": round(carma_ms, 2),
            "throughput": f"{(n_curves * n_models) / (carma_ms / 1000.0):,.0f} evals/s",
            "check": "all finite FP64" if finite_ok else "NON-FINITE",
        }
    )

    # 3. Kerr Equatorial Geodesics (10,000 orbits + Schwarzschild analytic parity check)
    n_orbits = 10000
    a_arr = rng.uniform(-0.98, 0.98, size=n_orbits)
    e_arr = rng.uniform(0.0, 0.7, size=n_orbits)
    p_arr = 10.0 + rng.uniform(0.5, 20.0, size=n_orbits)
    a_arr[0], p_arr[0], e_arr[0] = 0.0, 10.0, 0.0
    geo_ms, geo = _time_warm(
        lambda: gw.kerr_geodesics(a_arr, p_arr, e_arr, backend="cpu"),
        repeats=5,
    )
    exact_omega_phi = 10.0 ** (-1.5)
    rel_err = abs(float(geo.Omega_phi[0]) - exact_omega_phi) / exact_omega_phi
    rows.append(
        {
            "workload": "Kerr Equatorial Geodesics",
            "shape": "10,000 orbits",
            "backend": "cpu",
            "warm_median_ms": round(geo_ms, 2),
            "throughput": f"{n_orbits / (geo_ms / 1000.0):,.0f} orbits/s",
            "check": f"analytic err {rel_err:.1e}",
        }
    )

    return {
        "version": __version__,
        "system": platform.system(),
        "machine": platform.machine(),
        "avx2_fma": _dispatch.avx2(),
        "mode": "quick",
        "benchmarks": rows,
    }


def _format_bench_table(report: dict) -> str:
    header = (
        f"astro-accel {report['version']} quick CPU FP64 benchmark "
        f"({report['system']} {report['machine']}, AVX2/FMA={report['avx2_fma']})"
    )
    cols = [
        ("Workload", 28),
        ("Shape", 16),
        ("Warm Median", 12),
        ("Throughput", 18),
        ("Verification", 26),
    ]
    sep = "-" * (sum(w for _, w in cols) + 3 * (len(cols) - 1))
    lines = [
        header,
        sep,
        " | ".join(f"{name:<{w}}" for name, w in cols),
        sep,
    ]
    for r in report["benchmarks"]:
        lines.append(
            " | ".join(
                [
                    f"{r['workload']:<28}",
                    f"{r['shape']:<16}",
                    f"{r['warm_median_ms']:>9.2f} ms",
                    f"{r['throughput']:>18}",
                    f"{r['check']:<26}",
                ]
            )
        )
    lines.append(sep)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(prog="astro-accel")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="show runtime capabilities")
    test = commands.add_parser(
        "checkasm", help="compare SIMD kernels with scalar results"
    )
    test.add_argument(
        "--full",
        action="store_true",
        help="exercise ten million random inputs per kernel",
    )
    bench = commands.add_parser(
        "bench", help="run fast local CPU FP64 spot-benchmarks"
    )
    bench.add_argument(
        "--quick",
        action="store_true",
        default=True,
        help="run three quick CPU FP64 spot-benchmarks (default)",
    )
    bench.add_argument(
        "--json",
        action="store_true",
        help="output benchmark results as JSON",
    )
    args = parser.parse_args()
    if args.command == "doctor":
        result = dict(
            version=__version__,
            system=platform.system(),
            machine=platform.machine(),
            avx2_fma=_dispatch.avx2(),
            cuda=_dispatch.cuda_available(),
            compilers={name: shutil.which(name) for name in ("g++", "nvcc")},
        )
        print(json.dumps(result, indent=2))
    elif args.command == "checkasm":
        from subprocess import SubprocessError

        from .checkasm import checkasm

        try:
            result = checkasm(full=args.full)
        except (OSError, RuntimeError, SubprocessError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
    else:
        report = run_quick_bench()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(_format_bench_table(report))
