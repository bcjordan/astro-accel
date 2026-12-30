"""Write the benchmark report from the released JSON measurements."""

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAMES = {
    "ls": "Lomb–Scargle · native",
    "exact": "Lomb–Scargle · exact",
    "long": "Lomb–Scargle · long",
    "circular": "Circular BLS",
    "bls": "BLS vs Astropy fast",
    "events": "Two-band dip filter",
    "stack": "Trimmed stack",
    "psf": "Forced PSF",
    "sed": "Template fit",
    "grid": "Shared grid",
    "short": "Short ragged grid",
}
MAIN = ["ls", "exact", "circular", "events", "stack", "psf", "sed"]
GPUS = ["L4", "L40S"]
METHODS = ["ref1", "ref4", "cpu", *GPUS]


def read(name):
    return json.loads((HERE / f"{name}.json").read_text())


def index():
    matrix = read("matrix")
    data = {}
    for r in matrix["rows"]:
        host = matrix["hosts"][r["host"]]
        assert host["astro-accel"] == "1.2.0"
        m = r["method"]
        if m in ("cuda", "cufinufft"):
            gpu = host["gpu"].removeprefix("NVIDIA ")
            m = gpu if m == "cuda" else "cuFINUFFT " + gpu
        batch = data.setdefault(r["case"], {}).setdefault(r["n"], {})
        assert m not in batch, (r["case"], r["n"], m)
        batch[m] = r
    for case in NAMES:
        for batch in data[case].values():
            assert set(METHODS) <= batch.keys()
    return data


def fmt(x):
    if x == 0:
        return "0"
    if x >= 100:
        return f"{x:,.0f}"
    return f"{x:.3g}"


def survey_times(r):
    return [
        r["read_ms"],
        r["pack_ms"],
        *[statistics.median(r[b + "_ms"][1:]) for b in ("cpu", "cuda")],
    ]


def summary(data):
    lines = [
        "| Workload | Units | Ref 1 | Ref 4 | CPU | L4 | L40S |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for k in MAIN:
        n = max(data[k])
        lines.append(
            f"| {NAMES[k]} | {n:,} | "
            + " | ".join(fmt(data[k][n][m]["warm_ms"]) for m in METHODS)
            + " |"
        )
    return "\n".join(lines)


def surveys():
    lines = [
        "| Slice | Units | Read | Prepare | CPU (IQR) | L4 (IQR) | Estimated totals CPU / L4 (ms) | Max abs. error |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for name, r in read("survey").items():
        a, b, c, d = survey_times(r)
        lines.append(
            f"| {name} | {r['units']:,} | {fmt(a)} | {fmt(b)} | {fmt(c)} ({fmt(r['cpu_iqr_ms'])}) | {fmt(d)} ({fmt(r['cuda_iqr_ms'])}) | {fmt(a + b + c)} / {fmt(a + b + d)} | {max(r['max_abs'].values()):.2g} |"
        )
    return "\n".join(lines)


def grids(data):
    lines = [
        "| Times and frequencies | Curves | CPU | FINUFFT | L4 | cuFINUFFT L4 | L40S | cuFINUFFT L40S |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for case, name in [("grid", "Shared, 4,096"), ("short", "Ragged, 16")]:
        for n, batch in sorted(data[case].items()):
            lines.append(
                f"| {name} | {n:,} | "
                + " | ".join(
                    fmt(batch[m]["warm_ms"])
                    for m in [
                        "cpu",
                        "finufft",
                        "L4",
                        "cuFINUFFT L4",
                        "L40S",
                        "cuFINUFFT L40S",
                    ]
                )
                + " |"
            )
    return "\n".join(lines)


def comparison_notes():
    readme = (ROOT / "README.md").read_text()
    start = readme.index("## What the comparisons establish")
    return readme[start:readme.index("## Core API")].strip()


def main():
    data = index()
    sections = [
        f"""# Benchmarks for astro-accel 4.0.0

{comparison_notes()}

## Warm host-to-host time

All times are milliseconds. Each cell in this summary is the median of three warm calls. See the [complete measurements](#complete-measurements) for the interquartile range (IQR), cold latency and differences. The [matrix](benchmarks/matrix.json) retains individual observations, package versions, device details, output archive SHA-256 values and field-level errors.

{summary(data)}

Ref 1 and Ref 4 use one and four CPU processes. CPU is the package backend with Astropy installed. Native and exact differ on CUDA only. Bold type in the [performance figure](paper/figures/fig1_throughput_and_speedup.png) indicates a GPU time below both references.

## Regular grid comparison

{grids(data)}

For shared times the generator draws one irregular sequence of 256 samples and independent Gaussian flux rows. Every method returns one power per frequency from 1/512 to 8 in steps of 1/512. Each nifty-ls measurement calls the selected backend once with a two-dimensional batch. FINUFFT uses one thread. cuFINUFFT uses the same host inputs and returns host powers. Both use library defaults for accuracy.

For the separate short ragged experiment each curve has 200–400 distinct observation times. The frequency grid is uniform from 1/16 through 1. The nifty-ls wrapper must call the transform for each distinct time vector, so those times include Python dispatch. The main native and exact runs use 16 geometrically spaced frequencies over the same interval. No NUFFT measurements were taken on that nonuniform grid.

## Reference workloads

- Lomb–Scargle uses Astropy Cython, unit errors and a floating mean. Long curves have 800–1,000 observations. All other ragged scans use 200–400. The routine returns one power grid without doubling frequencies.
- Circular BLS uses periodic SciPy correlations over 32 bins at periods 1, 2, 4 and 8 with widths 2 and 4. The separate Astropy fast comparison uses corresponding durations and oversampling two. Its boundary behavior changes the answer. The records retain both tests.
- Two-band dip filter uses independent SciPy correlations of five explicit profiles, 256 nights, widths 6 and 12, unit errors and zero floor. One unit comprises two bands.
- Trimmed stack uses SciPy linear coordinate interpolation, five 32 × 32 frames and 512 velocities per cube. Both versions remove the extrema before scaling. Throughput counts cubes.
- Forced PSF uses a vectorized NumPy weighted regression with an intercept, centered unit-sum PSF, analytic uncertainty and direct residuals. Each stamp has 49 pixels. All stamps in each block are fitted together.
- Template fit uses SciPy BLAS matrix products for amplitudes and vectorized residuals for 64 templates and 12 bands.

## Timing and interpretation

Each repeat runs in a fresh process and uses a fresh device compilation cache. The first and immediately repeated calls give cold and warm latency after setup imports. Lazy imports inside calls count. Ref 4 includes pool startup in its cold measurement and joins four results each call. Reference blocks contain up to 512 units except the stack. BLAS and OpenMP use one thread. CPU model names were unavailable. Host differences can affect device results.

The external clock includes input validation, preparation inside the call, synchronization, transfers and finite checks. Optional hashing is off. Input generation, output archive writing and comparison are outside the timer. Peak MB counts maximum live CuPy pool bytes requested inside one package call divided by one million. It excludes the driver, compiler and external library allocations. A dash means unmeasured. Each trial compares cold and warm outputs and the runner checks archive identity across processes except cuFINUFFT, whose reduction order may vary. Reported errors compare the last retained arrays. With three samples the IQR is half the range under linear quantile interpolation. These are descriptive spreads.

## Survey replay

{surveys()}

One archive read and preparation pass are shared across backends. The table uses the median and IQR of the last three of four calls. End-to-end (read + prepare + compute) is an estimate that excludes scheduling, temporary files and inter-host exchange. ZTF and TESS use 4,096 frequencies from 1/512 to 8 cycles per day. Euclid uses a fixed Gaussian PSF and unit error on finite, nonconstant 7 × 7 tiles. These are timing exercises without scientific selection. [Survey measurements](benchmarks/survey.json)

## Controls and injections

The [fixed controls](benchmarks/controls.py) use 64 injected and 64 null examples per test. Correct recovery requires the injected grid location and a score above 0.1 for Lomb–Scargle or 6 for the other two tests. The null column counts any exceedance. [Validation records](benchmarks/checks.json) also contain same-host exact checks and separate memory probes for the 100-curve shared grid.

| Host | Backend | Test | Recovered / 64 | Null / 64 |
|:--|:--|:--|--:|--:|"""
    ]
    for gpu, result in read("checks").items():
        for backend, tests in result["controls"].items():
            for k, row in tests.items():
                name = NAMES.get(k, k)
                sections.append(
                    f"| {gpu} | {backend} | {name} | {row['injected_correct_above_cut']} | {row['null_any_above_cut']} |"
                )
    sections.append("""
## Complete measurements

Warm and cold columns show median (IQR) in milliseconds. Rate is units per second. Maximum absolute error excludes discrete indices. Differing index entries sum mismatched output fields against Ref 1. The matrix also records differences against the package CPU backend.
""")
    for case, name in NAMES.items():
        sections.extend(
            [
                f"### {name}\n",
                "| Units | Method | Warm (IQR) | Cold (IQR) | Rate | Peak MB | Max abs. error | Differing index entries |",
                "|--:|:--|--:|--:|--:|--:|--:|--:|",
            ]
        )
        for n, batch in sorted(data[case].items()):
            for m, r in batch.items():
                diff = r["index_mismatches"]
                err = max(v for k, v in r["max_abs"].items() if k not in diff)
                peak = fmt(r["pool_mb"]) if r["pool_mb"] else "—"
                sections.append(
                    f"| {n:,} | {m} | {fmt(r['warm_ms'])} ({fmt(r['warm_iqr_ms'])}) | {fmt(r['cold_ms'])} ({fmt(r['cold_iqr_ms'])}) | {fmt(r['per_s'])} | {peak} | {err:.2g} | {sum(diff.values()):,} |"
                )
        sections.append("")
    sections.append("""## Reproduction

Install the wheel with the bench and survey dependencies, plus the matching CUDA extra and cuFINUFFT on each GPU host. The reference environment used Python 3.12, NumPy 2.3.5, SciPy 1.16.3, Astropy 7.2.0, nifty-ls 1.1.0, FINUFFT and cuFINUFFT 2.5.0, and CuPy 14.3.0. Run from the checkout. Use distinct output folders for each host. Ref 4 uses Linux fork.

```sh
python benchmarks/run_benchmarks.py --device cpu --output cpu/result.json --arrays cpu
python benchmarks/run_benchmarks.py --device cuda --output l4/result.json --arrays l4
python benchmarks/run_benchmarks.py --device cuda --output l40s/result.json --arrays l40s
python benchmarks/compare.py cpu/result.json l4/result.json l40s/result.json --output benchmarks/matrix.json
```

For a quick check use `--small` on each host. Full plots require every batch. For the survey replay run `python benchmarks/surveys.py prepare` and then the same script with `cpu` and `cuda` in order, sharing the generated files. Copy survey.json into benchmarks. Run `benchmarks/controls.py` and `benchmarks/validation.py` on each GPU host. Store the two JSON objects as controls and validation under each device name in benchmarks/checks.json. Regenerate this document and all charts with `python benchmarks/report.py` and `python benchmarks/figures.py`.""")
    (ROOT / "BENCHMARKS.md").write_text("\n".join(sections) + "\n")


if __name__ == "__main__":
    main()
