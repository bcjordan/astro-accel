# Benchmarks for astro-accel 4.0.0

![astro-accel 4.0.0 matched CPU and GPU benchmarks](docs/astro_accel_v4_benchmarks.png)

All benchmarks below measure the installed `astro-accel 4.0.0` release head-to-head against production astronomy and scientific computing libraries on identical deterministic FP64 host inputs and identical FP64 host outputs.

## Methodology and Hardware

- **Timing statistic:** Warm median of 7 runs after JIT warmup (3 runs for baselines exceeding 15 s per call).
- **Matched CPU fairness:** Parallel CPU competitors (`Astropy`, `PyCCF`, `celerite2`, `lenstronomy`, `SciPy`, `NumPy`, `scikit-learn`, `hdbscan`, `Numba`) are timed as **actual elapsed wall clock** across 16 workers (`OMP_NUM_THREADS=1` inside forked processes) or 16 native threads on the same **16-vCPU Linux x86-64 (AVX2 + FMA, GCC 11.4, OpenMP)** host.
- **End-to-end GPU fairness:** All GPU timings include **H2D transfer, kernel execution, device synchronization, and D2H transfer** (plus host 4-prime Chinese Remainder Theorem reconstruction for modular series).
- **GPU hosts:** **NVIDIA L4 (24 GB, CUDA 12.6)** for matched GPU-to-GPU comparisons and modular series; **NVIDIA A100-SXM4 (40 GB, CUDA 12.6)** and **NVIDIA L4** for high-throughput FP64 Kerr BHPT grids.
- **Software stack:** `astro_accel==4.0.0`, `numpy==2.1.3`, `scipy==1.15.3`, `astropy==8.0.3`, `numba==0.68.1`, `scikit-learn==1.9.1`, `celerite2==0.3.3`, `lenstronomy==1.14.3`, `nifty-ls==1.1.0`, `cufinufft==2.6.0`, `cupy==13.6.0`, `torch==2.6.0+cu124`, `jax==0.5.3`, `pybhpt==1.1.1`.
- **Machine-readable records:** [benchmarks/v4_benchmarks.json](benchmarks/v4_benchmarks.json) and [benchmarks/survey.json](benchmarks/survey.json).

---

## Matched CPU-to-CPU (16-vCPU vs 16-vCPU, FP64)

| Workload | Problem Size | `astro-accel` CPU (16T) | Domain Library (16-worker) | Compiled Reference (16T) | Speedup vs Domain | Speedup vs Compiled | FP64 Parity |
|---|---|---:|---:|---:|---:|---:|---|
| Multiband Lomb–Scargle | 64 × 5-band × 50k freqs | **163.3 ms** | 36.45 s (`Astropy` Pool16) | 1.63 s (`Numba` 16T) | **223×** | **9.95×** | `1.3e-15` |
| Exact 6D HDBSCAN Borůvka | 100k × 6D stars | **279.1 ms** | 60.78 s (`scikit-learn` 16T) | 7.77 s (`hdbscan` Cython 16T) | **218×** | **27.9×** | `ARI=0.9998`, core `0.0` |
| Exact ICCF Reverberation | 16 × 10k draws × 401 lags | **4.66 s** | 186.52 s (`PyCCF` Pool16) | 10.36 s (`Numba` 16T) | **40.0×** | **2.22×** | `1.3e-15` |
| CARMA(2,1) Kalman | 64 × 4,096 × 256 epochs | **72.4 ms** | 1.59 s (`celerite2` Pool16) | 190.2 ms (`Numba` 16T) | **22.0×** | **2.63×** | `3.8e-09` |
| Strong Lensing EPL+NFW | 10k × 64×64 grid | **807.0 ms** | 13.23 s (`lenstronomy` Pool16) | 12.10 s (`SciPy` Pool16) | **16.4×** | **15.0×** | `5.1e-08` |
| Exact Dual-Tree 6D KDE | 100k × 6D stars | **2.43 s** | 30.17 s (`scikit-learn` Pool16) | 18.20 s (`SciPy`) / 5.84 s (`Numba`) | **12.4×** | **7.5×** / **2.40×** | `2.4e-10` |
| Fast Radon Streak | 2048², 4 quadrants | **809.8 ms** | 4.02 s (`NumPy` Pool4) | 1.86 s (`Numba` 16T) | **4.96×** | **2.30×** | `0.0` (exact) |

---

## Matched GPU-to-GPU (NVIDIA L4 vs NVIDIA L4, FP64, incl. H2D + D2H)

Every GPU measurement below runs on the same **NVIDIA L4** with identical host NumPy inputs and host NumPy outputs.

| Workload | Problem Size | `astro-accel` L4 | Matched L4 Competitor | Matched L4 Speedup | H2D + D2H Share | FP64 Parity | Cross-Device vs 16-Worker CPU |
|---|---|---:|---:|---:|---:|---|---|
| Ragged Batched Lomb–Scargle | 10k × 200 pts × 2k freqs | **2.13 s** | 48.57 s (`nifty-ls cuFINUFFT`) / 3.24 s (`PyTorch` FP64) | **22.8×** / **1.52×** | 4.6% | `6.9e-14` | **9.46×** vs `Astropy` Cython Pool16 |
| Exact ICCF Reverberation | 16 × 10k draws × 401 lags | **2.02 s** | 27.33 s (`PyTorch` FP64) | **13.6×** | 14.8% | `1.1e-15` | **92.5×** vs `PyCCF` Pool16 |
| Celerite Semi-Separable GP | 3 × 1,024 × 20k cadences | **97.8 ms** | 668.2 ms (`JAX` x64 jit+vmap) | **6.83×** | 0.5% | `1.6e-08` | **4.65×** vs `celerite2` Pool16 (**190×** vs 1T) |
| Multiband Lomb–Scargle | 64 × 5-band × 50k freqs | **188.6 ms** | 1.14 s (`JAX` x64 jit) | **6.03×** | 3.2% | `7.8e-16` | **193×** vs `Astropy` Pool16 |
| Exact Dual-Tree 6D KDE | 100k × 6D stars | **1.57 s** | 4.56 s (`PyTorch` FP64) | **2.91×** | 0.1% | `8.2e-14` | **19.3×** vs `scikit-learn` Pool16 |
| Strong Lensing EPL+NFW | 10k × 64×64 grid | **907.4 ms** | 2.35 s (`JAX` x64 jit+vmap) | **2.59×** (~**4.9×** compute) | 59.1% (`1.31 GB` D2H) | `1.6e-08` | **14.6×** vs `lenstronomy` Pool16 |
| Fast Radon Streak | 2048², 4 quadrants | **318.0 ms** | 524.2 ms (`PyTorch` FP64) | **1.65×** | 45.0% (`268 MB` D2H) | `0.0` (exact) | **12.6×** vs `NumPy` Pool4 |

---

## Kerr BHPT & Modular Perturbation Series (`astro_accel.gw`, Cross-Device)

These gravitational-wave perturbation theory routines target domain packages (`pybhpt 1.1.1`, `python-flint`) and compiled C++17 baselines that are CPU-only, so GPU-to-CPU ratios are explicitly labeled as cross-device.

| Routine | Workload | GPU End-to-End (incl. H2D + D2H) | CPU-Only Baselines | Cross-Device Speedup | Accuracy & Physics Verification |
|---|---|---:|---:|---|---|
| `gw.modular_mst_batch` | `MST_v40_e40` (32 phys × 4 primes + host CRT) | **416.3 ms** (L4: 324 ms kernel + 91 ms CRT) | 249.0 s (`python-flint` exact Q) · 8.52 s (8c C++17) | **598×** vs FLINT · **20.5×** vs 8c C++17 | `0` rational CRT mismatches vs exact `fractions.Fraction` |
| `gw.modular_mst_batch` | `MST_v19_e40` (64 phys × 4 primes + host CRT) | **167.6 ms** (L4: 93 ms kernel + 73 ms CRT) | 9.83 s (`python-flint` exact Q) · 2.69 s (8c C++17) | **58.7×** vs FLINT · **16.1×** vs 8c C++17 | Exact Sasaki–Tagoshi rational coefficients |
| `gw.spheroidal_harmonics` | 10,000 modes (`s = -2`, `l in [2, 9]`) | **44.8 ms** (A100) · **45.1 ms** (L4) | 20.89 s (1c `pybhpt 1.1.1`) · 73.2 ms (8c C++17) | **466×** vs 1c `pybhpt` | `8.08e-14` vs 50-digit reference; `1.37e-14` on `S(pi/2)` |
| `gw.kerr_geodesics` | 10,000 orbits (`|a| <= 0.998`, `p - p_sep >= 1e-3`) | **2.10 ms** (A100) · **18.0 ms** (L4) | 400.4 ms (1c `pybhpt`) · 84.8 ms (8c C++17) | **191×** vs 1c `pybhpt` · **40.4×** vs 8c C++17 | `9.998e-14` max rel err vs 50-digit reference |
| `gw.sasaki_nakamura_flux` | 1,000 eccentric Kerr orbits (`84,600` modes, `l_max=4`, `|n|<=4`) | **455.4 ms** (A100, `185.8k modes/s`) · **6.34 s** (L4) | 17.35 s (8c `pybhpt`) · 65.70 s (1c `pybhpt`) · 32.93 s (8c C++17) | **38.1×** vs 8c `pybhpt` · **144×** vs 1c `pybhpt` · **72.3×** vs 8c C++17 | Max Wronskian `8.73e-12`; `< 2e-10` vs `pybhpt`; `0` Hawking area-law violations across 100 superradiant orbits; `1.34e-15` L4/A100 parity |

---

## Real Survey Replay & Synthetic Injection Controls

### Survey Replay (4,096 frequencies for ZTF & TESS; 7×7 tiles for Euclid)

| Survey Slice | Units | Read + Prepare | CPU Warm Median | L4 Warm Median | Estimated End-to-End (CPU / L4) | Max Abs. Diff |
|---|---:|---:|---:|---:|---:|---:|
| ZTF | 4,096 light curves (292,115 samples) | 1,433 ms | 76,669 ms | **672 ms** | 78.1 s / **2.1 s** (**37×**) | `8.0e-13` |
| TESS | 8 light curves (145,577 samples) | 867 ms | 25,163 ms | **332 ms** | 26.0 s / **1.2 s** (**22×**) | `1.2e-14` |
| Euclid | 52,485 tiles | 447 ms | 260 ms | **130 ms** | 707 ms / **576 ms** | `0.0` |

### Injection & Null Controls

Across 64 injected signals and 64 pure-noise null trials per routine on both CPU and CUDA (L4 and L40S), Lomb–Scargle, Circular BLS, and the two-band occultation filter each achieved **64 / 64** injection recoveries and **0 / 64** null exceedances ([benchmarks/checks.json](benchmarks/checks.json)).

---

## Quick Local Spot-Benchmark

Verify local CPU throughput and FP64 accuracy in ~2–3 seconds from any installed environment:

```sh
astro-accel bench --quick
```

Pass `--json` for machine-readable output. To verify SIMD differential accuracy across instruction sets, run `astro-accel checkasm`.
