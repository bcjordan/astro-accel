# Benchmarks for astro-accel 4.2.0

## Lomb–Scargle in 4.2.0

The same NVIDIA L4 processed 10,000 synthetic curves with distinct times, 180–220 samples each and 2,000 frequencies. The search used FP64 weights and a floating mean. Times are warm medians from host input to synchronized host output. The direct runs used three calls each and the accelerated runs used nine. All four 4.2 paths returned the same 10,000 peak bins as 4.1.0.

| Path | Time | Speedup vs 4.1.0 | Worst per-curve relative L2 error |
|---|---:|---:|---:|
| 4.1.0 direct | 2,135.7 ms | 1.0× | Reference |
| 4.2.0 direct | 2,131.1 ms | 1.0× | 0 |
| General CSR | 174.2 ms | 12.3× | 1.89e−13 |
| **Public API, automatic mode** | **99.2 ms** | **21.5×** | 1.93e−13 |
| Fused pipeline, prevalidated arrays | 58.4 ms | 36.6× | 1.93e−13 |

The fused timing includes both transfers and the three-stream computation. It starts with validated arrays and 32-bit offsets. The public API also checks inputs, builds validity masks and result metadata, and checks the output for nonfinite values. The fused path requires 2,000 frequencies, at most 256 samples per curve and sufficient shared memory. See the [kernel guide](docs/KERNELS.md) for dispatch rules.

### Shared and independent timestamps

A second L4 comparison used seven warm public calls and three calls to `nifty-ls` 1.1.0 with cuFINUFFT 2.6.0 at its default tolerance. Times include input and output transfers. Both workflows agreed with direct evaluation on every peak bin.

| Input | Public automatic | nifty-ls | Worst relative L2, public / nifty-ls |
|---|---:|---:|---:|
| Shared, 1,000 curves × 1,000 observations × 10,000 bins | **86.9 ms** | 149.4 ms | 2.77e−13 / 5.06e−9 |
| Independent, same shape as the replay | 101.6 ms | 50,717.7 ms | 1.93e−13 / 2.83e−9 |

The shared comparison used prepacked CSR timestamps for astro-accel and a single batched call for nifty-ls. On independent timestamps the nifty-ls workflow called the library once per curve, including repeated planning and transfers. That timing depends heavily on plan reuse. The shared batch had a full warm-up and the independent nifty-ls loop warmed up on 64 curves. At its default tolerance, nifty-ls exceeded the 2e−12 relative error target in both comparisons.

In a separate synthetic check, direct, CPU, CUDA CSR and fused searches each recovered **512/512** injected sinusoids within one frequency bin. All four also crossed threshold on **12/512** held-out noise curves (2.34%). The threshold came from the 99th percentile of a separate 512-curve noise sample. These counts describe the synthetic inputs only.

### Imaging and spectral results

Warm medians for the 4.2 development build used 16 CPU threads and an L4, with complete host outputs and five calls per backend. The reference column identifies the numerical check. The CPU was faster on the rolling ball, categorical mode and reused spline at these sizes.

| Workload | CPU | L4 | Reference and worst error across devices |
|---|---:|---:|---|
| Rolling ball, 512², radius 35 | 0.981 ms | 2.133 ms | scikit-image, byte identical |
| 16-bit mode, 1,024² to 256² | 0.946 ms | 1.326 ms | GDAL 3.12.2 via Rasterio, byte identical |
| Byte median, 512², 31² window | 3.151 ms | 0.745 ms | SciPy, byte identical |
| FP64 polar arcs, 4,096 templates × 12 frames | 23.570 ms | 4.222 ms | CPU and CUDA byte identical on four outputs |
| FP64 orbit stacks, 24 tracks × 12 frames of 96 × 128 | 5.348 ms | 4.185 ms | NumPy, byte identical on four maps |
| Terrain, 128 × 132, eleven maps | 13.501 ms | 6.214 ms | NumPy and SciPy, 1.78e−15 absolute |
| Wavelength resampling, 928 × 154, reused plan | 0.314 ms | 0.995 ms | SciPy spline, 2.22e−15 absolute |
| Secondary spectrum, same shape, including setup | 6.436 ms | 4.923 ms | SciPy and NumPy, 7.45e−20 absolute |

The arc timing predates the shared CPU and CUDA implementation. The packaged scorer has separate tests for FP32 and FP64, including missing sectors, inward motion, ties and appended future frames. Agreement applies to the tested arrays at each precision. The timings exclude preparation of the polar planes and orbital projections. Earlier results below refer to their stated versions.

## FP64 engines in 4.1

These warm medians come from the pre-integration engine benchmarks. They measure the numerical workloads below, excluding compilation, archive preparation and one-time setup. The installed wheel has separate correctness tests. CPU rows compare 16 threads with 16 workers on the same host. GPU rows compare L4 runs including per-call transfers and synchronized readback. Fixed catalogs, PTA designs and GW summaries can stay resident. Each row uses the same input problem for both timings.

| Workload | Device | Engine | Comparator | Ratio |
|---|---|---:|---:|---:|
| ExoMol HCN, 100k lines × 50k points | CPU | 12.67 ms | SciPy wofz, 47.09 s | 3,716× |
| Same HCN grid | L4 | 14.85 ms | JAX x64, 9.04 s / PyTorch FP64, 16.39 s | 609× / 1,104× |
| ExoMol HCN, 500k × 100k | L4 | 75.30 ms | JAX x64, 85.01 s / PyTorch FP64, 163.84 s | 1,129× / 2,176× |
| Sérsic, 512 Euclid VIS + 500 synthetic 64×64 stamps | CPU | 3.0740 s | Numba, 16.9434 s | 5.51× |
| Same 64×64 stamps | L4 | 1.8527 s | JAX x64, 7.4259 s / PyTorch FP64, 2.9703 s | 4.01× / 1.60× |
| Sérsic, 500 synthetic 128×128 stamps | CPU | 3.5916 s | Numba, 32.8897 s | 9.16× |
| Same 128×128 stamps | L4 | 3.3884 s | JAX x64, 18.4887 s / PyTorch FP64, 6.1985 s | 5.46× / 1.83× |
| IceCube, 100 sources, 26 × 64 profile and optimization | L4 | 28.7 ms | JAX x64, 486.6 ms / PyTorch FP64, 359.8 ms | 17.0× / 12.6× |
| 67 pulsars, 4,096 CURN draws | CPU | 52.78 ms | SciPy, 266.62 ms | 5.05× |
| Same CURN batch | L4 | 41.09 ms | JAX x64, 141.16 ms / PyTorch FP64, 164.57 ms | 3.44× / 4.00× |
| 67 pulsars, 128 Hellings–Downs draws | CPU | 476.61 ms | SciPy, 899.36 ms | 1.89× |
| GW170817 BNS, 10k cubic likelihoods | CPU | 2.799 ms | Numba, 6.898 ms | 2.46× |
| GW150914 BBH, 10k cubic likelihoods | CPU | 2.039 ms | Numba, 2.719 ms | 1.33× |

### Accuracy and scope

* **Opacity.** All line wings contribute. Finite-order multipoles and Chebyshev interpolation accelerate well-separated tiles. On the smaller HCN grid the maximum relative difference was 1.82e-14 against direct SciPy and 4.77e-15 between backends on identical input arrays. The CPU also ran the larger grid in 65.22 ms. The larger L4 reference timings came from a separate run on the same workload and device class.
* **Sérsic.** Both batches used 80 iterations at most, a double-Gaussian PSF and disabled CUDA multiply-add contraction. The 64×64 comparison had 573 jointly converged fits out of 1,012. Their maximum relative parameter difference was 1.17e-6. For 128×128, 367 of 500 jointly converged with maximum difference 1.05e-5. Check fit status. Astropy with SciPy TRF used stratified 64- and 16-object subsets on 16 processes. Linear projections of 34.55 and 613.70 s imply 11.2× and 170.9×, respectively. These estimates use a different optimizer.
* **IceCube.** The unpruned reference and both backends agreed within 3.41e-13 in profile TS for two controls and a 100-blazar stack. For NGC 1068, 10,000 right-ascension scrambles took 1.3818 s on L4. A 200-trial JAX x64 measurement of 1.884 s projects to 94.19 s at 10,000 trials (68.2× estimated). The 100-blazar stack was consistent with background (empirical p = 0.321).
* **PTA.** Fixed timing and white noise, 14 Fourier pairs, single-threaded BLAS. The maximum pairwise FP64 log likelihood difference was 8.572e-11 on 256 validation draws per model. Single-process Enterprise measured 9.86570 s for CURN and 11.93314 s for HD. The 16-thread CPU times correspond to 186.9× and 25.0× against that single process. These ratios compare different worker counts. The fastest measured CURN path was CUDA and the fastest HD path was CPU (CUDA HD took 835.22 ms).
* **Relative binning.** Exact FP64 evaluation of the cubic relative-binning expression uses a fixed-sky, restricted TaylorF2 model. At phase spacing χ = 0.03, BNS used 271 bins across 259,585 grid points and BBH used 86 across 177. Full-grid AVX2 took 1,624.282 and 2.127 ms (580.39× and 1.04× method speedups). Bilby linear binning with 16 processes took 73.801 and 33.361 ms (26.37× and 16.36×). Its linear expansion differed from cubic by up to 0.198 and 0.829 in log likelihood. CUDA took 3.130 and 2.797 ms, slower than native CPU for both. Against the same cubic model, FP64 backend differences stayed within 9.09e-13. Against direct strain the maximum errors on 1,000 draws were 7.608e-4 and 5.387e-3. The BNS refinement sequence missed strict monotonicity at the rounding floor. The primary BBH mass interval missed the reference with the narrow time prior. These timings cover likelihood batches only.

## Version 4.0 measurements

![astro-accel 4.0.0 matched CPU and GPU benchmarks](docs/astro_accel_v4_benchmarks.png)

All benchmarks below measure the installed `astro-accel 4.0.0` release head-to-head against production astronomy and scientific computing libraries on identical deterministic FP64 host inputs and identical FP64 host outputs.

## Methodology and Hardware

- **Timing statistic:** Warm median of 7 runs after JIT warmup (3 runs for baselines exceeding 15 s per call).
- **Matched CPU fairness:** Parallel CPU competitors (`Astropy`, `PyCCF`, `celerite2`, `lenstronomy`, `SciPy`, `NumPy`, `scikit-learn`, `hdbscan`, `Numba`) are timed as **actual elapsed wall clock** across 16 workers (`OMP_NUM_THREADS=1` inside forked processes) or 16 native threads on the same **16-vCPU Linux x86-64 (AVX2 + FMA, GCC 11.4, OpenMP)** host.
- **End-to-end GPU fairness:** All GPU timings include **H2D transfer, kernel execution, device synchronization, and D2H transfer** (plus host 4-prime Chinese Remainder Theorem reconstruction for modular series).
- **GPU hosts:** **L4 (24 GB, CUDA 12.6)** for matched GPU-to-GPU comparisons and modular series; **A100-SXM4 (40 GB, CUDA 12.6)** and **L4** for high-throughput FP64 Kerr BHPT grids.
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

## Matched GPU-to-GPU (L4 vs L4, FP64, incl. H2D + D2H)

Every GPU measurement below runs on the same **L4** with identical host NumPy inputs and host NumPy outputs.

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
