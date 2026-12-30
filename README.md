# astro-accel 4.2.0

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25775352.svg)](https://doi.org/10.5281/zenodo.25775352)

High-precision CPU (AVX2/OpenMP) and CUDA astronomy kernels for Python. `astro-accel` ships six batched core routines alongside specialist kernels covering time series, imaging, strong lensing, clustering, density estimation, dynamics, spectroscopy, cosmology, gravitational-wave Kerr black-hole perturbation theory (BHPT), and exact modular perturbation series.

[Benchmarks](BENCHMARKS.md) · [Kernel guide](docs/KERNELS.md) · [Prior art](docs/PRIOR_ART.md) · [Core methods](paper/paper.md) · [Changes](CHANGELOG.md) · [MIT license](LICENSE)

## New in 4.2.0

On an NVIDIA L4, a search of 10,000 light curves with distinct timestamps and 2,000 frequencies took **99.2 ms through the public API** (21.5× faster than 4.1.0). The fused pipeline took **58.4 ms with prevalidated inputs** (36.6× faster). Both timings include transfers. All 10,000 peak bins agreed with direct FP64 evaluation.

On a separate batch of 1,000 curves with shared timestamps and 10,000 frequencies, the public search took **86.9 ms**, compared with **149.4 ms** for batched `nifty-ls` with cuFINUFFT. See the [benchmark results](BENCHMARKS.md) for timing boundaries, accuracy and controls.

| Family | What changed |
|---|---|
| Period search | `batched_lomb_scargle` selects a batched FP64 NUFFT on eligible uniform grids. Use `mode="native"` for direct sums. Type 1 and 2 transforms support ragged rows. |
| Raster filters | Rolling-ball background, 16-bit mode resampling and byte median filters matched the reference bytes on tested images. |
| Polar arcs | A trailing-window scorer compares expanding and inward templates with deterministic sector ties in FP64 or explicit FP32. |
| Orbit stacks | Projected tracks return three FP64 score maps and an integer valid count. |
| Terrain | Eleven maps describe sky visibility, relief and pit morphology. |
| Pulsar scintillation | Reusable cubic splines resample dynamic spectra for a normalized secondary spectrum. |

The [kernel guide](docs/KERNELS.md) gives array layouts, backend requirements and numerical limits.

## Five FP64 engines in 4.1

| Python entry point | Example workload | Matched warm speedup |
|---|---|---|
| `spectral.opacity_xsec` | 100,000 HCN lines, 50,000 wavenumbers | 3,716× vs 16-process SciPy on CPU, 609× vs JAX x64 on L4 |
| `imaging.sersic_fit` | 1,012 PSF-convolved 64×64 stamps | 5.51× vs 16-thread Numba on CPU, 4.01× vs JAX x64 on L4 |
| `neutrino.icecube_stack` | Profile of 100 sources over 1,134,450 events | 17.0× vs JAX x64 on L4 |
| `pulsar.pta_like` | 4,096 uncorrelated common red-noise draws | 5.05× vs 16-process SciPy on CPU, 3.44× vs JAX x64 on L4 |
| `gw.relative_binning` | 10,000 binary neutron star draws | 2.46× vs 16-thread Numba for the same cubic approximation |

These are measurements of the underlying engines before packaging. The [benchmark notes](BENCHMARKS.md) separate measured batches from projections and explain numerical limits. For GW170817, cubic binning accelerated the full-grid CPU calculation by 580×. The shorter GW150914 binary black hole grid yielded only 1.04×. FP64 evaluation preserves the chosen binned model, which approximates the full waveform likelihood.

## Earlier performance measurements

![astro-accel 4.0.0 matched CPU and GPU benchmarks](docs/astro_accel_v4_benchmarks.png)

### Version 4.0 highlights

All timings below are warm medians of 7 runs with verified **exact FP64 parity** on identical host inputs and outputs. Parallel CPU baselines execute real wall-clock 16-worker pools or 16 native threads on the same 16-vCPU host. All GPU timings are **end-to-end host-to-host**, including H2D and D2H transfers.

### Matched CPU-to-CPU (16-vCPU vs 16-vCPU, FP64)

| Workload | Problem Size | `astro-accel` CPU | Matched 16-Worker Baseline | Speedup | vs 16T Compiled |
|---|---|---:|---:|---:|---:|
| Multiband Lomb–Scargle | 64 × 5-band × 50k freqs | **163 ms** | 36.45 s (`Astropy` 16-proc) | **223×** | **9.95×** vs `Numba` 16T |
| Exact 6D HDBSCAN Borůvka | 100k × 6D stars | **279 ms** | 60.78 s (`scikit-learn` 16T) | **218×** | **27.9×** vs `hdbscan` 16T |
| Exact ICCF Reverberation Lag | 16 × 10k draws × 401 lags | **4.66 s** | 186.52 s (`PyCCF` 16-proc) | **40.0×** | **2.22×** vs `Numba` 16T |
| CARMA(2,1) Kalman Likelihood | 64 × 4,096 × 256 epochs | **72.4 ms** | 1.59 s (`celerite2` 16-proc) | **22.0×** | **2.63×** vs `Numba` 16T |
| Strong Lensing EPL+NFW | 10k × 64×64 grid | **807 ms** | 13.23 s (`lenstronomy` 16-proc) | **16.4×** | **15.0×** vs `SciPy` 16-proc |
| Exact Dual-Tree 6D KDE | 100k × 6D stars | **2.43 s** | 30.17 s (`scikit-learn` 16-proc) | **12.4×** | **7.5×** `SciPy` · **2.40×** `Numba` |
| Fast Radon Streak Transform | 2048², 4 quadrants | **810 ms** | 4.02 s (`NumPy` Pool4) | **4.96×** | **2.30×** vs `Numba` 16T |

### Matched GPU-to-GPU (L4 vs L4, FP64, incl. H2D + D2H)

| Workload | Problem Size | `astro-accel` L4 | Matched L4 Competitor | Speedup | Cross-Device Note |
|---|---|---:|---:|---:|---|
| Ragged Batched Lomb–Scargle | 10k × 200 pts × 2k freqs | **2.13 s** | 48.57 s (`nifty-ls cuFINUFFT`) | **22.8×** | **1.52×** vs `PyTorch` FP64 L4 |
| Exact ICCF Reverberation Lag | 16 × 10k draws × 401 lags | **2.02 s** | 27.33 s (`PyTorch` FP64) | **13.6×** | **92.5×** vs 16-proc `PyCCF` |
| Celerite Semi-Separable GP | 3 × 1,024 × 20k cadences | **97.8 ms** | 668.2 ms (`JAX` x64 jit+vmap) | **6.83×** | **4.65×** vs 16-proc / **190×** vs 1T `celerite2` |
| Multiband Lomb–Scargle | 64 × 5-band × 50k freqs | **189 ms** | 1.14 s (`JAX` x64 jit) | **6.03×** | **193×** vs 16-proc `Astropy` |
| Exact Dual-Tree 6D KDE | 100k × 6D stars | **1.57 s** | 4.56 s (`PyTorch` FP64) | **2.91×** | **19.3×** vs 16-proc `scikit-learn` |
| Strong Lensing EPL+NFW | 10k × 64×64 grid | **907 ms** | 2.35 s (`JAX` x64 jit+vmap) | **2.59×** | ~**4.9×** compute-only |
| Fast Radon Streak Transform | 2048², 4 quadrants | **318 ms** | 524 ms (`PyTorch` FP64) | **1.65×** | Exact dyadic parity |

### Kerr BHPT & Modular Series (`astro_accel.gw` — Cross-Device GPU vs CPU-Only Libraries)

| Routine | Workload | `astro-accel` GPU (incl. H2D + D2H) | CPU-Only Domain Baseline | Speedup | Exactness |
|---|---|---:|---:|---:|---|
| `gw.modular_mst_batch` | MST series (`v^40, e^40`) + 4-prime CRT | **416 ms** (L4, incl. host CRT) | 249.0 s (`python-flint`) / 8.52 s (8c C++17) | **598×** / **20.5×** | 0 rational mismatches |
| `gw.spheroidal_harmonics` | 10,000 modes (`s = -2`) | **44.8 ms** (A100; 45.1 ms L4) | 20.89 s (1c `pybhpt 1.1.1`) | **466×** | `8.1e-14` vs 50-digit truth |
| `gw.kerr_geodesics` | 10,000 eccentric orbits | **2.10 ms** (A100; 18.0 ms L4) | 400 ms (1c `pybhpt`) / 84.8 ms (8c C++17) | **191×** / **40.4×** | `1.0e-13` vs 50-digit truth |
| `gw.sasaki_nakamura_flux` | 1,000 orbits (84,600 modes) | **455 ms** (A100; 6.34 s L4) | 17.35 s (8c `pybhpt`) / 65.70 s (1c `pybhpt`) | **38.1×** / **144×** | `< 2e-10` vs `pybhpt`; Wronskian `8.7e-12` |

See [BENCHMARKS.md](BENCHMARKS.md) and [benchmarks/v4_benchmarks.json](benchmarks/v4_benchmarks.json) for full hardware provenance, transfer breakdowns, and survey replay measurements.

## Install and Verify

Install the release with Python 3.11 or newer.

```sh
python -m pip install astro-accel
astro-accel doctor
astro-accel checkasm
astro-accel bench --quick
```

For CUDA 12 GPU acceleration (CuPy 13 or 14):

```sh
python -m pip install 'astro-accel[cuda]'
```

NumPy, SciPy, and mpmath are required. Compiled native CPU kernels use Linux x86-64 with AVX2, FMA, GCC, OpenMP, and `libmvec`, and compile lazily into a user cache directory (`ASTRO_ACCEL_CACHE_DIR`, `XDG_CACHE_HOME/astro_accel`, or the system temporary directory) without writing into `site-packages`. Optional extras include `astropy`, `astrometry`, `cache`, `dynamics`, `lensing`, `pulsar`, `survey`, `dev`, and `bench`.

## Quick Start

### Ragged Batched Period Search

```python
import numpy as np
from astro_accel import batched_lomb_scargle

t = np.r_[np.arange(120) / 20, np.arange(83) / 16]
flux = np.cos(2 * np.pi * t * np.repeat([0.7, 1.1], [120, 83]))
freq = np.linspace(0.01, 2, 2000)
scan = batched_lomb_scargle(t, flux, [0, 120, 203], freq)
print(freq[scan.values["power_1f"].argmax(axis=1)])
```

Pass `backend="cuda"` to execute on GPU and `return_device=True` to keep results in CuPy device memory:

```python
scan = batched_lomb_scargle(
    t, flux, [0, 120, 203], freq, backend="cuda", return_device=True
)
peak_indices = scan.values["power_1f"].argmax(axis=1)
```

### Kerr Black-Hole Gravitational-Wave Fluxes

```python
import numpy as np
from astro_accel import gw

a = np.array([0.0, 0.9, 0.99])
p = np.array([10.0, 6.0, 4.0])
e = np.array([0.0, 0.35, 0.60])

geo = gw.kerr_geodesics(a, p, e)
F_inf, J_inf, F_H, J_H, diag = gw.sasaki_nakamura_flux(
    a, p, e, l_max=4, n_max_ecc=4, return_diagnostics=True
)
print("Orbital frequencies:", geo.Omega_r, geo.Omega_phi)
print("Energy fluxes (inf, horizon):", F_inf, F_H)
print("Max Wronskian error:", diag["max_wronskian_err"])
```

## Core & Kernel API Overview

All batched core routines return `Result(values, run_info)` with `backend_used`, output `shape`, `timing_ms`, `peak_vram_mb`, and optional `output_sha256` (`compute_hash=True`). Time series use flat observations and integer CSR offsets.

- **Time series (`astro_accel`, `astro_accel.timeseries`)**: `batched_lomb_scargle`, `multiband_ls`, `iccf_reverberation`, `batched_bls`, `batched_occultation_filter`, `mandel_agol`, `starry_occult`, `tls_search`, `pdm_aov`.
- **Gravitational waves & perturbation theory (`astro_accel.gw`)**: `relative_binning`, `sasaki_nakamura_flux`, `kerr_geodesics`, `spheroidal_harmonics`, `modular_bivariate_mul`, `modular_bivariate_inv`, `modular_mst_batch`, `crt_rational_reconstruct`, `matched_filter`.
- **Neutrinos and pulsar timing** use `neutrino.icecube_stack` and `pulsar.pta_like`.
- **Inference, statistics & clustering (`inference`, `statistics`, `clustering`)**: `carma_kalman` / `CarmaBank`, `celerite_semi_separable`, `nystrom_pcg`, `kde_dualtree`, `hdbscan_boruvka`, `empca_weighted`.
- **Imaging, lensing & spectroscopy (`imaging`, `lensing`, `spectral`)**: `opacity_xsec`, `sersic_fit`, `shift_and_stack_fp32`, `forced_psf_photometry`, `radon_streak`, `alard_lupton`, `epsf_build`, `kron_deblend`, `epl_multiplane`, `hsm_shear`, `shear_2pt`, `batched_template_chi2`, `xspec_rmf_cash`, `kelson_sky_bspline`.
- **Dynamics, astrometry, cosmology, radio & I/O**: `actions_staeckel`, `gaia_orbit`, `wcs_solve`, `heliolinc`, `orbit_iod`, `ias15_ttv`, `fmm_gravity`, `threepcf_slepian`, `master_coupling`, `halomf_sigma`, `rm_synthesis`, `optix_neighbors`, `mcrt_dda`, `bayestar_los`, `fits_ring_zfp`, `simd`.

See [docs/KERNELS.md](docs/KERNELS.md) for complete signatures, backend dispatch rules, and domain bounds.

## Verification and Citation

Run `python -m build` and `python verify_dist.py` to compare every runtime file byte for byte across the source tree, wheel and source archive. See [CONTRIBUTING.md](CONTRIBUTING.md) for test instructions, [BENCHMARKS.md](BENCHMARKS.md) for benchmark methodology, and [CITATION.cff](CITATION.cff) for citation metadata.
