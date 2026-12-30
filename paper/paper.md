---
title: "astro-accel: Batched astronomical searches and measurements on CPU and CUDA"
tags:
  - Python
  - astronomy
  - periodograms
  - photometry
authors:
  - name: Brian Jordan
    affiliation: 1
affiliations:
  - name: Independent
    index: 1
date: 28 December 2026
bibliography: paper.bib
---

# Summary

astro-accel 4.0.0 retains six search and measurement routines with a common interface for CPU and CUDA. The measurements below use the archived 1.2.0 implementation of these six routines. The 34 additional families have separate validation domains and timings. We evaluate host-to-host latency, numeric deviations and changes in winning hypotheses on synthetic batches. We also replay public ZTF, TESS and Euclid slices to measure how much time remains in reading and preparing data.

# Statement of need

Survey researchers often need to screen unequal-length time series at a small set of trial frequencies and then measure fixed-position fluxes on prepared images. Existing period-search and image-analysis tools have different input layouts and reporting conventions. A practical comparison requires consistent handling of missing samples, transfers, synchronization and ties. This package lets a pipeline keep flat observation arrays, select a backend explicitly, inspect all trial scores and verify outputs before applying a cut.

A catalog search can begin with a periodogram, identify isolated dips, and return to pixels for a flux measurement. Each step has a different natural unit of work. Padding every time series to the longest cadence sequence wastes space, while moving a device array between unrelated libraries can obscure the cost of data preparation. We ask two operational questions. How long does it take to obtain all requested outputs from host arrays? When do two implementations select different hypotheses despite nearly identical scores?

The software accepts a deliberately limited set of numerical inputs. The caller retains responsibility for quality masks, units, coordinates, systematic corrections and statistical calibration. Returning the complete trial grid allows investigators to inspect competing peaks. That choice also limits the largest feasible batch.

# Prior art and ecosystem comparison

The sinusoidal least-squares periodogram [@lomb1976] [@scargle1982] extends to a weighted floating mean [@zechmeister2009]. Aliasing and grid selection remain important [@vanderplas2018]. Box least squares uses a periodic two-level model [@kovacs2002]. Astropy provides both direct and accelerated implementations [@astropy2022]. The contribution here is the shared execution contract across search and measurement routines. Existing packages already implement individual methods, GPU batching and multi-backend execution.

| Software | Existing capability | Boundary of this comparison |
|:--|:--|:--|
| Astropy timeseries | Units, normalization choices, BLS diagnostics and false-alarm tools | Direct LS and fast BLS timed. CPU LS delegates to Astropy when installed. |
| nifty-ls [@garrison2024] | NUFFTs on regular frequency grids, shared-time batches and multiple terms | A single shared grid is timed in each batch. Independent trial frequencies remain useful for sparse or irregular grids. |
| cuvarbase, gpu_lomb_scargle, periodfind [@cuvarbase] [@gpuls] [@periodfind] | Accelerated period statistics and multi-object searches | Direct precedents for batching. No relative speed claim. |
| Transit Least Squares, batman, jaxoplanet [@hippke2019] [@kreidberg2015] [@jaxoplanet] | Physical transit searches, synthesis and differentiable models | Rectangular screening cannot estimate physical transit parameters. |
| KBMOD [@whidden2019] [@smotherman2021] | Image preparation, trajectory searches and candidate filtering | Only registered image arrays and supplied velocities enter our stack. |
| Lightkurve, LSDB, SciPy cKDTree [@lightkurve] [@lsdb] [@virtanen2020] | Detrending, catalog queries and neighbor search | Upstream preparation and association remain external. |
| Photutils [@photutils] | Detection, grouping, PSF construction and nonlinear fitting | Fixed-position linear flux estimation only. |

The Tractor [@lang2016], scarlet [@melchior2018] and SourceXtractor++ [@bertin2020] address image modeling, deblending and joint source extraction. Our fixed-design fit assumes someone has already selected positions and PSFs. DESI Redrock [@redrock], EAZY [@brammer2008] and LePhare [@ilbert2006] address redshift inference. Our spectral fit ranks supplied templates without a redshift prior or a model for the instrument.

The [extended review](../docs/PRIOR_ART.md) gives project links and selection guidance. This survey of interfaces cannot establish exclusivity or general performance leadership.

# Architecture and mathematical specification

Each call returns a dictionary of arrays and a RunInfo record. A compressed sparse row (CSR) representation stores samples of object i in the half-open interval [oᵢ, oᵢ₊₁). Offsets begin at zero, increase strictly and terminate at the observation count. The Two-band dip filter consumes consecutive pairs of segments. Host arrays are the default. CUDA callers may retain CuPy outputs for subsequent device operations. Explicit CUDA requests fail if the device path cannot run. CUDA kernels use CuPy runtime compilation. Host code handles input validation and some preprocessing, including the construction of event prefix sums and whitened PSF designs.

When callers enable `compute_hash`, the SHA-256 stream receives each field’s name, shape and dtype followed by the C-order bytes. The `output_sha256` field records the result. The digest excludes the clock, memory consumption and backend. It tests identity of these outputs under a specified environment. It cannot detect a mistake shared by two implementations.

## Periodic signals

With independent standard deviations σᵢ, set wᵢ = σᵢ⁻². At each frequency f we fit a constant and sine and cosine terms at angular frequency 2πf. Standard power is 1 − χ²(f)/χ²(constant). Subtracting each curve’s first retained time rotates its sine and cosine basis by a constant angle at each frequency. The fitted subspace and hence power are invariant in exact arithmetic. Constant curves receive zero power and a false validity flag. The optional second array fits 2f independently. The CPU uses Astropy Cython when installed and a weighted NumPy projection otherwise. CUDA mode `exact` evaluates both phase rotations with host scalar trigonometry, then accumulates ordered weighted sums on the device. The default `native` mode assigns a curve-frequency pair to a thread and evaluates both passes on the device. Direct work grows in proportion to the total sample count times the number of trials.

For BLS we fold time relative to the first sample and assign phase to half-open bins. Let W be total weight, u the in-box weight and v the in-box sum of weighted, globally centered flux. For a negative excursion with positive support inside and outside the box, define I = u(W − u)/W. Depth is −v/I and the ranking statistic is −v/√I. We retain the largest positive score over all circular starts, breaking ties by width order and then start. A fit with no positive score returns zeros. The CPU uses block histograms and circular sums. The device loops over samples and starts in a fixed order.

## Two-band dip filter

For each tested width, start and profile h, a band receives score Σ hᵢwᵢrᵢ / √max(1, Σ hᵢ²wᵢ), where residual magnitude r is positive for dimming and variance includes the squared floor. Five profiles combine nested boxes. A newly added box with height increment a inside accumulated height b changes the variance coefficient by a(a + 2b). Prefix sums evaluate the resulting weighted windows. For each polarity we maximize the smaller signed score across the two bands. The minimum across bands, multiple testing and gaps in support preclude interpreting this score as a Gaussian detection significance.

## Imaging and spectral fits

For velocity v, each exposure is sampled bilinearly at x + v(t − tₘᵢₙ), with zero outside the image. The stack removes one maximum and one minimum, divides by the remaining count and multiplies by the supplied or tabulated scale. We retain the score and velocity ID at each pixel. Groups of eight velocities share device tiles. FP32 contraction, summation order and edge coordinates can change the winner in a close comparison.

### Normalization of the trimmed stack

Let S be the sum of n independent standard normal variates, with minimum A and maximum B. The trimmed mean M = (S − A − B)/(n − 2) has expectation zero by symmetry. Gaussian integration by parts gives Cov(S,A+B) = E[Σᵢ ∂(A+B)/∂xᵢ] = 2, since the unique minimum and maximum each have derivative one almost surely. Thus Var(M) = (n − 4 + E[(A+B)²])/(n − 2)². Choose the two extrema in n(n − 1) ordered ways and require every other draw to lie between them. The expectation is the integral over a < b of

    (a+b)² n(n−1) φ(a) φ(b) [Φ(b) − Φ(a)]ⁿ⁻² da db

where φ and Φ denote the standard normal density and CDF. The table in `imaging.py` stores 1/√Var(M) for n = 4 through 11. The regression test integrates over −10 ≤ a < b ≤ 10 by Gauss–Legendre quadrature. For n = 3 and 12 through 64 the caller must supply a positive scale. Interpolation, correlations, missing support and maximization over velocities affect the observed noise distribution.

### Flux and templates

For forced photometry, divide the linear nuisance columns, unit-sum PSF and data by their per-pixel standard deviations. Modified Gram–Schmidt projects out nuisance columns before normalizing the remaining PSF. If its remaining norm is L, flux is the projected data coefficient divided by L and formal uncertainty is 1/L. The residual sum of squares divided by remaining degrees of freedom estimates reduced χ². Masked pixels, infinite noise and zero inverse variance receive zero weight and are excluded from the residual degrees of freedom. PSF normalization includes the full stamp. Rank failure raises an error.

For flux vector F and template T the nonnegative amplitude is max(0, Σ wFT / Σ wT²), defined as zero at zero weighted norm. The first template minimizing Σ w(F − aT)² wins. The CPU streams templates. CUDA assigns one spectrum per thread. Both evaluate residuals directly in binary64 and visit bands in the same order.

# Benchmark design

We timed three fresh processes per configuration, each with one cold call and one warm call. Each timer includes validation, data preparation inside the routine, synchronization, host transfers and finite checks. Optional output hashing was disabled. Synthetic input generation and archive serialization occurred outside the timer. The [complete measurements](../BENCHMARKS.md) include the interquartile range, cold latency, device memory and all raw timing samples. With only three observations, the interquartile range describes variability in these runs and cannot establish a stable population ranking.

Table 1 reports warm medians in milliseconds. Ref 1 and Ref 4 use one and four CPU processes. The references use Astropy Cython for Lomb–Scargle, vectorized NumPy weighted regression for Forced PSF and SciPy for the remaining workloads. CPU is the package backend with Astropy installed. All scans here fit one grid. The native and exact rows use different numbers of curves, so comparisons between modes require matching the 1,000-curve rows in the [matrix](../benchmarks/matrix.json).

| Workload | Units | Ref 1 | Ref 4 | CPU | L4 | L40S |
|:--|--:|--:|--:|--:|--:|--:|
| Lomb–Scargle · native | 50,000 | 14,547 | 3,673 | 14,828 | 651 | 389 |
| Lomb–Scargle · exact | 1,000 | 283 | 75.1 | 288 | 3,626 | 1,922 |
| Circular BLS | 50,000 | 1,783 | 754 | 1,734 | 1,305 | 700 |
| Two-band dip filter | 50,000 | 4,248 | 1,147 | 4,171 | 1,058 | 628 |
| Trimmed stack | 40 | 5,252 | 1,463 | 18,894 | 48.2 | 26.5 |
| Forced PSF | 100,000 | 81.7 | 32.8 | 478 | 253 | 164 |
| Template fit | 50,000 | 812 | 284 | 1,053 | 8.14 | 3.32 |

![Warm throughput and speedup relative to one reference process. Bold ratios beat both references.](figures/fig1_throughput_and_speedup.png)

For 50,000 ragged light curves of 200–400 samples and 16 geometrically spaced trial frequencies, `native` reduced the four-process time by a factor of 9.43 on L40S. At 1,000 curves on that device `native` required 7.29 ms and `exact` required 1,922 ms. The latter performs two host phase rotations per curve. The largest Trimmed stack batch contains 40 cubes of five 32 × 32 exposures at 512 velocities. The CPU implementation emulates the device interpolation order, while the reference uses SciPy coordinate interpolation. Larger tiles and other velocity grids may behave differently.

For 100,000 Forced PSF stamps the vectorized reference beat both GPUs. It took 81.7 ms with one process and 32.8 ms with four. The L4 and L40S times were 253 and 164 ms. The reference solves a two-column model with a weighted intercept and slope over blocks of 512 stamps. The package also accepts a multi-column nuisance design. The benchmark exercises only a constant sky.

![Warm latency by batch size and peak memory requested from the CuPy pool.](figures/fig2_batch_scaling_and_vram.png)

# Frequency grids and shared timestamps

Table 2 reports warm medians in milliseconds. On the dense grid we evaluate 4,096 equally spaced frequencies for 100 or 1,000 independent flux vectors at the same 256 irregular timestamps. Each nifty-ls call receives the entire two-dimensional batch. FINUFFT runs with one thread. In the short-grid comparison each curve has its own 200–400 timestamps and 16 evenly spaced trial frequencies. Each distinct time vector requires a separate nifty-ls call, including Python dispatch. We use library accuracy defaults.

| Times and frequencies | Curves | CPU | FINUFFT | L4 | cuFINUFFT L4 | L40S | cuFINUFFT L40S |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Shared, 4,096 | 100 | 6,105 | 50.2 | 56.3 | 19.2 | 19.7 | 12.2 |
| Shared, 4,096 | 1,000 | 60,307 | 413 | 543 | 114 | 188 | 77.2 |
| Ragged, 16 | 100 | 32.1 | 116 | 2.86 | 704 | 1.96 | 386 |
| Ragged, 16 | 1,000 | 340 | 1,224 | 14.3 | 7,238 | 6.82 | 3,840 |

At 1,000 curves on L40S, cuFINUFFT was 2.43 times faster on the dense grid. The direct native scan took 6.82 ms on the short ragged grid, where repeated cuFINUFFT calls took 3,840 ms. Both cadence and frequency count change between experiments. The comparison cannot isolate either factor. On the shared grid the largest absolute power differences from Astropy Cython were 1.03e-06 for FINUFFT, 1.83e-07 for cuFINUFFT and 1.11e-14 for native CUDA. The direct method also supports nonuniform frequency grids. We did not time a transform approximation to those grids.

# Agreement and controls

CUDA `exact` and same-host CPU output hashes agreed for 16,000 powers and 1,000 validity flags on each device. The independent reference differed by at most 5.55e-17 in power. Across the main ragged native runs the corresponding maximum was 9.23e-16. Hash agreement tests only the measured inputs and environment.

![Maximum absolute differences and differing index entries at the largest batch size for each workload.](figures/fig3_numerical_parity_envelope.png)

The Astropy fast BLS comparison failed to reproduce the same winning start in 21,585 of 200,000 trials per GPU at 50,000 curves. The largest score discrepancy was 2.59. We retain that comparison because [wrap padding and endpoints](https://github.com/astropy/astropy/blob/v7.2.0/astropy/timeseries/periodograms/bls/bls.c) matter in scientific use. An independent periodic SciPy correlation with matching bins agreed on all starts and widths. The largest score discrepancy there was 2.66e-15. Against the independent references the Two-band dip filter changed 47 starts and 51 profile indices, and the Trimmed stack preserved all 40,960 velocity indices at the largest size. Retain diagnostics for near ties.

In the [fixed simulations](../benchmarks/controls.py) each backend recovered all 64 injected signals at the correct grid point in each of three tests. For each test zero of 64 Gaussian controls exceeded the cut. We required power above 0.1 for the sinusoid and scores above 6 for Circular BLS and the Two-band dip filter. These small, high-signal controls establish limited software checks. Survey completeness and rare false alarms require separate calibration.

# Survey replay

The [replay script](../benchmarks/surveys.py) uses one measured read and preparation pass per survey. We time four complete calls per backend and report the median and interquartile range of the last three in milliseconds. The end-to-end ratio divides estimated sequential CPU time by L4 time, adding the same read and preparation times to each. It excludes scheduling, intermediate file exchange and inter-host transport.

| Slice | Units | Read | Prepare | CPU (IQR) | L4 (IQR) | End-to-end CPU / L4 | Max abs. error |
|:--|--:|--:|--:|--:|--:|--:|--:|
| ZTF | 4,096 | 963 | 470 | 76,669 (663) | 672 (8.72) | 37.1× | 8e-13 |
| TESS | 8 | 760 | 107 | 25,163 (337) | 332 (0.0815) | 21.7× | 1.2e-14 |
| Euclid | 52,485 | 420 | 27 | 260 (48.4) | 130 (9.13) | 1.23× | 0 |

![Read, preparation, computation and estimated total times in milliseconds.](figures/fig4_real_survey_workload_and_architecture.png)

The first 4,096 qualifying [ZTF data release 24](https://caltech-ipac.github.io/irsa-tutorials/irsa-hats-with-lsdb/) curves in one row group each have at least 50 valid observations and nonconstant magnitudes. Quality flags, finite-value and positive-error cuts left 292,115 samples. The first eight listed [TESS sector 1](https://archive.stsci.edu/missions-and-data/tess) files supplied 145,577 valid quality-zero corrected flux samples. Each scan uses 4,096 frequencies from 1/512 to 8 cycles per day. On ZTF the compute-only ratio of 114× falls to 37.1× when read and preparation time enter the estimate.

We extracted a 98-row strip from an [Euclid VIS](https://irsa.ipac.caltech.edu/onlinehelp/euclid/euclid/overview.html) stack and tiled it into finite, nonconstant 7 × 7 stamps. A fixed Gaussian and unit noise give a repeatable workload without calibrated source photometry. The outputs agreed exactly. Reading the strip took longer than either fit.

# Availability and limitations

The [software](../README.md) is distributed under the MIT license. The [benchmark protocol](../BENCHMARKS.md#reproduction) accompanies the raw timing records and figure generator. CPU model identifiers were unavailable. Device comparisons mix differences in host, compiler and runtime. Memory measurements exclude driver context, compiler and external allocations. The survey slices omit detrending, registration, association and candidate selection. No throughput extrapolation or discovery claim follows from these measurements.

# References
