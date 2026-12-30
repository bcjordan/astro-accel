# Changes

## 4.2.0

- Accelerated weighted Lomb–Scargle searches with complex128 ragged NUFFTs. On an L4, the 10,000-curve replay took 99.2 ms in automatic mode (21.5× faster than 4.1.0) and 58.4 ms with prevalidated inputs (36.6×). On shared timestamps the public search took 86.9 ms versus 149.4 ms for batched `nifty-ls`. [Benchmark details](BENCHMARKS.md)
- Added rolling-ball backgrounds, 16-bit mode resampling and uint8 medians with byte-for-byte reference tests.
- Added polar arc scoring with a 14-frame, 3.75-hour lookback, deterministic ties and NumPy, CPU and CUDA implementations in FP64 and FP32. Added FP64 projected orbit stacks.
- Added eleven terrain maps and pulsar scintillation resampling with reusable spline plans and centered secondary spectra.
- Extended package verification and installed tests to cover the new native sources, causal prefixes and backend agreement.

## 4.1.0

- Added AVX2/OpenMP and CUDA FP64 engines for untruncated Voigt opacity, PSF-convolved Sérsic batches, IceCube stacking and sky scrambles, pulsar timing likelihoods and fixed-sky TaylorF2 relative binning.
- Added the `neutrino` and `pulsar` modules. Preserved the single-stamp `imaging.sersic_fit` contract. See the [kernel guide](docs/KERNELS.md) for batch parameter order and status codes.
- Extended `astro-accel checkasm` with five differential checks and distribution verification with all new native sources. [Benchmark notes](BENCHMARKS.md) distinguish full-grid and binned likelihood errors, conditional fit accuracy and projected timings.

## 4.0.0

- Added 36 verified kernel families across time series, imaging, strong lensing, clustering, statistics, dynamics, spectroscopy, cosmology, radio, radiative transfer, gravitational-wave Kerr BHPT (`gw.kerr_geodesics`, `gw.spheroidal_harmonics`, `gw.sasaki_nakamura_flux`), and 30-bit multi-prime modular perturbation series (`gw.modular_bivariate_mul`, `gw.modular_bivariate_inv`, `gw.modular_mst_batch`, `gw.crt_rational_reconstruct`).
- Added package-relative compatibility modules, recursive source packaging, and the `astro-accel doctor`, `astro-accel checkasm`, and `astro-accel bench --quick` CLI commands. All top-level symbols from 1.2.0 remain available.
- Added SciPy and mpmath to the runtime dependencies. Native libraries compile lazily into a user cache outside `site-packages`. Lomb–Scargle rejects curves with identical timestamps.
- Published full matched CPU-to-CPU, GPU-to-GPU, and Kerr BHPT benchmark tables and machine-readable records in [BENCHMARKS.md](BENCHMARKS.md) and [benchmarks/v4_benchmarks.json](benchmarks/v4_benchmarks.json).

## 1.2.0

- **Migration.** Calls return `Result(values, run_info)`. Read timing and memory from `RunInfo`. Set `compute_hash=True` for `output_sha256`. CUDA callers may request CuPy arrays with `return_device=True`.
- Lomb–Scargle now defaults to `mode="native"` and a single frequency grid. For the previous two-grid verification workflow, pass `mode="exact", harmonics=True`. Each curve starts at its first retained time. Constant curves have zero power and a false `valid` flag.
- NumPy is the sole required dependency. Added optional Astropy integration and separate CUDA 12 and 13 extras.
- Forced PSF photometry accepts bad-pixel masks, infinite noise and zero inverse variance. Only retained pixels count toward residual degrees of freedom.
- Recomputed the trimmed stack scale for 4–11 independent normal exposures. Scores can change slightly. Revalidate any fixed threshold.
- Added batched regular-grid and short ragged comparisons, vectorized reference photometry, survey replay at 4,096 frequencies, timing spreads and a reproducible figure set.
