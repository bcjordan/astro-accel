"""Reproducible host-to-host benchmark. Run with --help for options."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import itertools

import numpy as np

if "--trial" in sys.argv and sys.argv[-2] in ("ref1", "ref4", "cpu"):
    from astropy.timeseries import BoxLeastSquares, LombScargle
    from scipy import linalg, ndimage

import astro_accel as aa

SIZES = {
    "ls": [1000, 10000, 50000],
    "long": [1000],
    "exact": [1000],
    "circular": [1000, 10000, 50000],
    "bls": [1000, 10000, 50000],
    "events": [1000, 10000, 50000],
    "stack": [10, 20, 40],
    "psf": [1000, 10000, 100000],
    "sed": [1000, 10000, 50000],
    "grid": [100, 1000],
    "short": [100, 1000],
}
FUNCS = {
    "circular": aa.batched_bls,
    "bls": aa.batched_bls,
    "events": aa.batched_occultation_filter,
    "psf": aa.forced_psf_photometry,
    "sed": aa.batched_template_chi2,
}
LS = {"ls", "long", "exact", "grid", "short"}


def inputs(case, n):
    r = np.random.default_rng(307)
    if case in LS or case in ("bls", "circular"):
        lengths = (
            r.integers(800, 1001, n) if case == "long" else r.integers(200, 401, n)
        )
        if case == "grid":
            lengths[:] = 256
        off = np.r_[0, lengths.cumsum()]
        t = np.cumsum(r.uniform(0.01, 0.3, off[-1]))
        t -= np.repeat(t[off[:-1]], lengths)
        if case == "grid":
            t = np.tile(t[: lengths[0]], n)
        flux = r.standard_normal(len(t))
        if case in ("bls", "circular"):
            return (t, flux, off, np.array([1.0, 2.0, 4.0, 8.0])), {
                "bins": 32,
                "widths": [2, 4],
            }
        freq = (
            np.arange(1, 4097) / 512 if case == "grid" else np.geomspace(1 / 16, 1, 16)
        )
        if case == "short":
            freq = np.arange(1, 17) / 16
        return (t, flux, off, freq), {"mode": "exact" if case == "exact" else "native"}
    if case == "events":
        keep = r.random((2 * n, 256)) < 0.875
        t = np.nonzero(keep)[1]
        off = np.r_[0, keep.sum(axis=1).cumsum()]
        return (t, r.standard_normal(len(t)), np.ones(len(t)), off), {
            "days": 256,
            "widths": [6, 12],
            "floor": 0.0,
        }
    if case == "stack":
        # Sort by the same two keys used to pack the velocity bank.
        v = r.uniform(-1, 1, (512, 2)).astype("f4")
        v = v[v[:, 0].argsort()]
        return (
            r.standard_normal((n, 5, 32, 32)).astype("f4"),
            np.arange(5, dtype="f4"),
            v,
        ), {}
    if case == "psf":
        x, y = np.indices((7, 7)) - 3
        p = np.exp(-(x * x + y * y) / 3).ravel()
        return (r.standard_normal((n, 49)), p, r.uniform(0.5, 1.5, (n, 49))), {}
    return (
        r.uniform(size=(n, 12)),
        r.uniform(size=(n, 12)),
        r.uniform(size=(64, 12)),
    ), {}


def correlate(t, r, e, o):
    # Build the five physical profiles independently of the prefix-sum implementation.
    rows = np.repeat(np.arange(len(o) - 1), np.diff(o))
    data = np.zeros((len(o) - 1, 256))
    weight = np.zeros_like(data)
    data[rows, t] = r / e**2
    weight[rows, t] = 1 / e**2
    out = []
    for width in (6, 12):
        peaks = []
        for left, right, d, heights in (
            (1, 1, 6, [1]),
            (1, 1, 6, [0.2, 0.45, 0.35]),
            (0, 2, 6, [1 / 3] * 3),
            (2, 0, 6, [1 / 3] * 3),
            (1, 1, 12, [1 / 3] * 3),
        ):
            profile = np.zeros(width + 1)
            for j, h in enumerate(heights):
                profile[left * width * j // d : width + 1 - right * width * j // d] += h

            def corr(x, h, width=width):
                return ndimage.correlate1d(x, h)[:, width // 2 : 256 - width // 2]

            q = corr(data, profile) / np.sqrt(np.maximum(1, corr(weight, profile**2)))
            peaks.append(
                np.stack(
                    [np.minimum(q[::2], q[1::2]), -np.maximum(q[::2], q[1::2])], axis=1
                )
            )
        a = np.concatenate(peaks, axis=-1)
        idx = a.argmax(axis=-1)
        out.append([a.max(axis=-1), idx % (256 - width), idx // (256 - width)])
    return dict(zip(("snr", "start", "template"), np.array(out).transpose(1, 2, 0, 3)))


def stack_ref(cube, t, v):
    coords = np.indices(cube.shape[1:], dtype="f4")
    # One call per frame, evaluating every velocity and every pixel together.
    samples = np.stack(
        [
            ndimage.map_coordinates(
                im, coords[:, None] + v[:, ::-1].T[:, :, None, None] * dt, order=1
            )
            for im, dt in zip(cube, t)
        ]
    )
    a = (samples.sum(0) - samples.max(0) - samples.min(0)) * np.float32(
        2.098621290568 / 3
    )
    return {"best_snr": a.max(0), "best_vid": a.argmax(0)}


def reference(case, args):
    if case in LS:
        t, y, o, f = args
        freq = f
        z = np.array(
            [
                LombScargle(t[a:b], y[a:b], np.ones(b - a)).power(freq, method="cython")
                for a, b in itertools.pairwise(o)
            ]
        )
        return {"power_1f": z, "valid": np.ones(len(z), dtype=bool)}
    if case == "circular":
        t, y, o, p = args
        n = len(o) - 1
        rows = np.repeat(np.arange(n), np.diff(o))
        total = np.diff(o)[:, None]
        sums = np.add.reduceat(y, o[:-1])[:, None]

        def bins(x):
            return (
                np.bincount(index, weights=x, minlength=n * 32)
                .reshape(n, 32)
                .astype(float)
            )

        results = []
        for period in p:
            index = 32 * rows + np.floor((t % period) * 32 / period).astype(int)
            counts, values = bins(None), bins(y)
            scores = []
            depths = []
            for width in (2, 4):

                def window(a, width=width):
                    return ndimage.correlate1d(
                        a, np.ones(width), mode="wrap", origin=-width // 2
                    )

                inside = window(counts)
                outside = total - inside
                v = window(values)
                a, b = np.maximum(1, inside), np.maximum(1, outside)
                depth = (sums - v) / b - v / a
                score = np.where(
                    (inside > 0) & (outside > 0),
                    np.maximum(0, depth) / np.sqrt(1 / a + 1 / b),
                    0.0,
                )
                scores.append(score)
                depths.append(depth)
            z = np.hstack(scores)
            idx = z.argmax(1)
            best = z.max(1)
            d = np.hstack(depths)[np.arange(n), idx]
            results.append(
                np.array(
                    [
                        best,
                        np.where(best > 0, d, 0.0),
                        idx % 32,
                        np.where(best > 0, 2 + 2 * (idx // 32), 0),
                    ]
                )
            )
        return dict(
            zip(("snr", "depth", "start_bin", "width_bin"), np.stack(results, axis=2))
        )
    if case == "bls":
        t, y, o, p = args
        fits = []
        for a, b in itertools.pairwise(o):
            model = BoxLeastSquares(t[a:b], y[a:b])
            row = []
            for period in p:
                z = model.power(
                    [period],
                    period * np.array([2, 4]) / 32,
                    objective="snr",
                    method="fast",
                    oversample=2,
                )
                start = (
                    round((z.transit_time[0] - 0.5 * z.duration[0]) * 32 / period) % 32
                )
                row.append(
                    (
                        z.depth_snr[0],
                        z.depth[0],
                        start,
                        round(z.duration[0] * 32 / period),
                    )
                )
            fits.append(row)
        return dict(
            zip(
                ("snr", "depth", "start_bin", "width_bin"),
                np.array(fits).transpose(2, 0, 1),
            )
        )
    if case == "events":
        return correlate(*args)
    if case == "psf":
        d, p, s = args
        # Closed-form weighted regression with intercept, vectorized over stamps.
        w = 1 / s**2
        p = p / p.sum()
        total = w.sum(axis=1)
        center = (w @ p) / total
        x = p - center[:, None]
        mean = np.sum(w * d, axis=1) / total
        norm = np.sum(w * x * x, axis=1)
        flux = np.sum(w * x * (d - mean[:, None]), axis=1) / norm
        sigma = 1 / np.sqrt(norm)
        residual = d - mean[:, None] - flux[:, None] * x
        chi = np.sum(w * residual**2, axis=1) / (len(p) - 2)
        return {
            "flux": flux,
            "sigma": sigma,
            "chi2_red": chi,
            "depth_5sigma": 5 * sigma,
        }
    f, w, t = args
    gemm = linalg.blas.dgemm
    amp = np.maximum(gemm(1, f * w, t.T) / gemm(1, w, (t * t).T), 0)
    cost = np.sum(w[:, None, :] * (f[:, None, :] - amp[:, :, None] * t) ** 2, axis=2)
    idx = cost.argmin(1)
    sel = np.arange(len(f)), idx
    return {"template": idx, "scale": amp[sel], "chi2": cost[sel]}


def chunk(case, args, lo, hi):
    if case in LS or case in {"bls", "circular", "events"}:
        j = 3 if case == "events" else 2
        if j == 3:
            lo, hi = 2 * lo, 2 * hi
        o = args[j]
        return (
            *[x[o[lo] : o[hi]] for x in args[:j]],
            o[lo : hi + 1] - o[lo],
            *args[j + 1 :],
        )
    if case == "psf":
        return (args[0][lo:hi], args[1], args[2][lo:hi])
    return (args[0][lo:hi], args[1][lo:hi], args[2])


def combine(results, axis=0):
    return {k: np.concatenate([r[k] for r in results], axis=axis) for k in results[0]}


def part(bounds):
    lo, hi = bounds
    if CASE == "stack":
        return combine(
            [
                {k: x[None] for k, x in stack_ref(im, *ARGS[1:]).items()}
                for im in ARGS[0][lo:hi]
            ]
        )
    return combine(
        [
            reference(CASE, chunk(CASE, ARGS, i, min(i + 512, hi)))
            for i in range(lo, hi, 512)
        ]
    )


def execute(method, n, pool):
    if method.startswith("ref"):
        if pool is None:
            return part((0, n)), 0
        edges = np.linspace(0, n, 5, dtype=int)
        return combine(pool.map(part, list(itertools.pairwise(edges))), axis=0), 0
    if method in ("finufft", "cufinufft"):
        import nifty_ls

        t, y, offsets, f = ARGS
        kw = {"nthreads": 1} if method == "finufft" else {}
        if CASE == "short":
            # Distinct times preclude sharing a transform batch across curves.
            power = np.stack(
                [
                    nifty_ls.lombscargle(
                        t[a:b],
                        y[a:b],
                        fmin=f[0],
                        fmax=f[-1],
                        Nf=len(f),
                        backend=method,
                        **kw,
                    ).power.reshape(-1)
                    for a, b in itertools.pairwise(offsets)
                ]
            )
            return {"power_1f": power, "valid": np.ones(n, dtype=bool)}, None
        # A single transform batch. All curves share the same sampling times.
        power = nifty_ls.lombscargle(
            t[: len(t) // n],
            y.reshape(n, -1),
            fmin=f[0],
            fmax=f[-1],
            Nf=len(f),
            backend=method,
            **kw,
        ).power
        if hasattr(power, "get"):
            power = power.get()
        return {"power_1f": power, "valid": np.ones(n, dtype=bool)}, None
    if CASE == "stack":
        runs = [
            aa.shift_and_stack_fp32(im, *ARGS[1:], backend=method) for im in ARGS[0]
        ]
        return {k: np.stack([r.values[k] for r in runs]) for k in runs[0].values}, max(
            r.run_info.peak_vram_mb for r in runs
        )
    fn = aa.batched_lomb_scargle if CASE in LS else FUNCS[CASE]
    z = fn(*ARGS, backend=method, **KW)
    return z.values, z.run_info.peak_vram_mb


def trial(case, n, method, path):
    global CASE, ARGS, KW
    CASE = case
    ARGS, KW = inputs(case, n)
    size = n
    pool = None
    timings = []
    peaks = []
    for i in range(2):
        start = time.perf_counter_ns()
        if method == "ref4" and i == 0:
            pool = mp.get_context("fork").Pool(4)
        values, peak = execute(method, size, pool)
        timings.append((time.perf_counter_ns() - start) / 1e6)
        peaks.append(peak)
        if i == 0:
            first = values
    if pool is not None:
        pool.close()
        pool.join()
    for k, x in values.items():
        if not np.isfinite(x).all():
            raise ValueError("nonfinite " + k)
        if method != "cufinufft":
            np.testing.assert_array_equal(x, first[k])
    np.savez(path, **values)
    return [*timings, max(peaks) if peak is not None else None]


def differences(a, b):
    errors = {}
    counts = {}
    hist = np.zeros(19, dtype=int)
    assert set(a) == set(b)
    for k, x in a.items():
        assert x.shape == b[k].shape
        d = np.abs(x.astype(float) - b[k])
        errors[k] = float(d.max())
        if k in {"template", "start", "start_bin", "width_bin", "best_vid"}:
            counts[k] = int(np.count_nonzero(d))
        else:
            hist += np.histogram(
                d,
                bins=np.r_[
                    0, np.nextafter(0.0, 1.0), 10.0 ** np.arange(-16, 1), np.inf
                ],
            )[0]
    return {"max_abs": errors, "index_mismatches": counts, "hist": hist.tolist()}


def bench(args, case, n, method):
    samples = []
    hashes = []
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "values.npz"
        for i in range(args.repeats):
            env = dict(
                os.environ,
                CUPY_CACHE_DIR=f"{d}/cupy{i}",
                CUDA_CACHE_PATH=f"{d}/driver{i}",
            )
            cmd = [sys.executable, __file__, "--trial", case, str(n), method, str(path)]
            line = subprocess.check_output(cmd, env=env, text=True).splitlines()[-1]
            samples.append(json.loads(line))
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        if len(set(hashes)) > 1 and method != "cufinufft":
            raise ValueError("nonrepeatable output")
        cold, warm, peak = zip(*samples)
        row = {
            "case": case,
            "n": n,
            "method": method,
            "cold_ms": float(np.median(cold)),
            "warm_iqr_ms": float(np.subtract(*np.percentile(warm, [75, 25]))),
            "cold_iqr_ms": float(np.subtract(*np.percentile(cold, [75, 25]))),
            "warm_ms": float(np.median(warm)),
            "per_s": 1000 * n / float(np.median(warm)),
            "pool_mb": max(peak) if peak[0] is not None else None,
            "samples": samples,
            "sha256": hashes,
        }
        with np.load(path) as z:
            values = dict(z)
        if args.arrays:
            np.savez(args.arrays / f"{case}-{n}-{method}.npz", **values)
        return row, values


def metadata(device):
    info = {"python": platform.python_version(), "cpu": platform.machine()}
    if Path("/proc/cpuinfo").exists():
        info["cpu"] = next(
            x.split(":", 1)[1].strip()
            for x in Path("/proc/cpuinfo").read_text().splitlines()
            if x.startswith("model name")
        )
    packages = ["numpy", "astropy", "scipy", "astro-accel", "nifty-ls", "finufft"]
    if device == "cuda":
        import cupy as cp

        props = cp.cuda.runtime.getDeviceProperties(0)
        info.update(
            gpu=props["name"].decode(),
            memory=props["totalGlobalMem"],
            driver=cp.cuda.runtime.driverGetVersion(),
            runtime=cp.cuda.runtime.runtimeGetVersion(),
        )
        packages += ["cupy-cuda12x", "cupy-cuda13x", "cufinufft"]
    for pkg in packages:
        try:
            info[pkg] = version(pkg)
        except ModuleNotFoundError:
            pass
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["all", *SIZES], default="all")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", type=Path, default=Path("result.json"))
    p.add_argument("--arrays", type=Path, help="retain per-method output arrays")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--trial", nargs=4, help=argparse.SUPPRESS)
    p.add_argument(
        "--small", action="store_true", help="only the smallest batch per case"
    )
    args = p.parse_args()
    if args.trial:
        case, n, method, path = args.trial
        print(json.dumps(trial(case, int(n), method, path)))
        return
    if args.repeats < 1:
        p.error("--repeats must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.arrays:
        args.arrays.mkdir(parents=True, exist_ok=True)
    rows = []
    meta = metadata(args.device)
    for case, sizes in SIZES.items():
        if args.case not in ("all", case):
            continue
        for n in sizes[:1] if args.small else sizes:
            methods = ["ref1", "ref4", "cpu"] if args.device == "cpu" else ["cuda"]
            if (
                case in {"short", "grid"}
                and "nifty-ls" in meta
                and (args.device == "cpu" or "cufinufft" in meta)
            ):
                methods += ["finufft" if args.device == "cpu" else "cufinufft"]
            for method in methods:
                print(case, n, method, flush=True)
                row, values = bench(args, case, n, method)
                if method == "ref1":
                    ref, base = values, row["warm_ms"]
                if args.device == "cpu":
                    row.update(differences(values, ref), speedup=base / row["warm_ms"])
                rows.append(row)
                args.output.write_text(
                    json.dumps({"host": meta, "rows": rows}, indent=2) + "\n"
                )


if __name__ == "__main__":
    main()
