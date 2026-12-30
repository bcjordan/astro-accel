# Where this package fits

The contribution is a small common execution and validation interface. The underlying searches have a long history. Multiple projects already batch light curves on GPUs, several support heterogeneous backends, and existing analysis packages handle much more of the scientific workflow. This review covers the interfaces and publications linked below. It cannot establish that any combination of features is unique.

## Period searches

[Lomb (1976)](https://doi.org/10.1007/BF00648343) and [Scargle (1982)](https://doi.org/10.1086/160554) connect uneven sampling with sinusoidal least squares. The weighted, floating-mean model follows [Zechmeister & Kürster (2009)](https://doi.org/10.1051/0004-6361:200811296). The periodic two-level model builds on [Kovács, Zucker & Mazeh (2002)](https://doi.org/10.1051/0004-6361:20020802). Our circular binned search fixes the start grid and widths explicitly.

| Project | What it already does | Decision for a new analysis |
|---|---|---|
| [Astropy LombScargle](https://docs.astropy.org/en/stable/timeseries/lombscargle.html) | Units, weighting, mean fitting, multiple normalizations and methods, automatic sampling and false-alarm tools. The direct Cython method accepts irregular trial frequencies. | Start here for statistical interpretation or one-off fits. With Astropy installed, our CPU scan delegates to its Cython implementation. A direct NumPy projection is also available. Speedups against it concern repeated direct scans, not its fast algorithms. |
| [Astropy BoxLeastSquares](https://docs.astropy.org/en/stable/timeseries/bls.html) | Physical durations, fast binned and slow searches, parameter estimates and diagnostics. | Use it when duration is specified in days or a model and diagnostic statistics are needed. Our box widths are integer fractions of each period. The benchmark explicitly converts these for every trial. |
| [nifty-ls](https://github.com/flatironinstitute/nifty-ls) | FINUFFT and cuFINUFFT on regular frequency grids, Astropy integration, shared-time batches and multi-term options. | Prefer it for dense regular grids. Our separate single-harmonic fits at f and 2f do not fit a two-harmonic model. See the [controlled comparison](../BENCHMARKS.md#regular-grid-comparison). |
| [cuvarbase](https://github.com/johnh2o2/cuvarbase) | Hoffman’s PyCUDA implementations include Lomb–Scargle and box searches. Existing code can schedule work over asynchronous GPU streams. | Relevant prior art for both speed and batching. Check compatibility with the target toolchain. There is no head-to-head timing here. |
| [gpu_lomb_scargle](https://github.com/mgowanlock/gpu_lomb_scargle) | Single and multiple object CPU/GPU LS, including error-aware variants and a Python interface. | A particularly close alternative for large catalogs. Claims of first GPU batching or first heteroscedastic GPU LS would be untenable. |
| [periodfind](https://github.com/scope-ml/periodfind) | A common interface across several periodicity statistics and accelerated implementations. | Consider it for comparing statistics or ranking periods. We prioritize returning full grids, validation and paired imaging measurements. |

[VanderPlas (2018)](https://doi.org/10.3847/1538-4365/aab766) explains why frequency selection, the sampling window and aliases matter even when two numerical implementations agree. [Astropy Collaboration (2022)](https://doi.org/10.3847/1538-4357/ac7c74) describes the larger framework. [Garrison et al. (2024)](https://doi.org/10.3847/2515-5172/ad82cd) give the NUFFT construction. Comparing a direct, irregular-grid method to a regular-grid transform without matching frequency coverage would confound algorithm and workload.

## Transit analysis and survey preparation

- [Transit Least Squares](https://doi.org/10.1051/0004-6361/201834672) searches with transit-shaped templates including ingress, egress and limb darkening. A rectangular dip can lose sensitivity to shallow structured signals. BLS throughput alone says nothing about completeness.
- [batman](https://doi.org/10.1086/683602) computes physical transit light curves. [jaxoplanet](https://jax.exoplanet.codes/en/stable/) provides JAX-based orbits and light curves for differentiable modeling. Both are appropriate after screening. Neither is a speed baseline for a circular box scan.
- [Lightkurve](https://lightkurve.github.io/lightkurve/reference/lightcurve.html) represents time, quality and flux together and supplies [systematics correction](https://lightkurve.github.io/lightkurve/reference/correctors.html). A flat numeric array has discarded that context. Select and detrend upstream. Our Two-band dip filter assumes baseline-subtracted magnitudes and one sample per night per band.
- [LSDB](https://docs.lsdb.io/en/latest/data-access/hats.html) handles partitioned sky data, including the indexing and margins needed for distributed crossmatches. [SciPy cKDTree](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query.html) provides parallel nearest-neighbor queries. Unit vectors and chord distance avoid a longitude seam. The spatial module provides spherical joins and sky deduplication. The six-routine benchmark does not time catalog association.

## Image and spectral processing

[Whidden et al. (2019)](https://doi.org/10.3847/1538-3881/aafd2d) and [Smotherman et al. (2021)](https://doi.org/10.3847/1538-3881/ac22ff) describe GPU moving-object searches and false-positive control. [KBMOD](https://github.com/dirac-institute/kbmod) is the stronger starting point for an observatory pipeline with image metadata, reprojection, trajectory search and filtering. Our routine starts with registered, equally weighted images and a caller-supplied velocity bank. Bilinear sampling and two-sided trimming give a score map. It has neither a per-pixel variance model nor orbit fitting. Its runtime cannot be compared to a complete KBMOD analysis.

[Photutils](https://docs.astropy.org/projects/photutils/en/stable/user_guide/psf.html) supports source detection, grouping and PSF model fitting. Use it for blended sources, position fitting or empirical PSFs. Our narrower fit takes prepared stamps at fixed positions with a fixed profile and a linear sky model. The timed reference solves weighted regression with a constant sky in vectorized NumPy. Tests also use independent least squares. The spectral routine is a one-parameter nonnegative weighted template fit. Optimized matrix products are a strong baseline for short spectra. There is no continuum model, line inference, redshift marginalization or uncertainty propagation between templates.

[The Tractor (Lang et al. 2016)](https://doi.org/10.3847/0004-6256/151/2/36) fits image models using prior source information. [scarlet (Melchior et al. 2018)](https://doi.org/10.1016/j.ascom.2018.07.001) separates blended components across bands. [SourceXtractor++ (Bertin et al. 2020)](https://www.aspbooks.org/publications/527/461.pdf) supports simultaneous model fitting across frames. Use those tools when neighboring objects, morphology or joint image models matter. The fixed PSF routine estimates one amplitude per prepared stamp.

[DESI Redrock](https://github.com/desihub/redrock) fits spectroscopic redshifts. [EAZY (Brammer et al. 2008)](https://doi.org/10.1086/591786) and [LePhare](https://lephare.readthedocs.io/en/stable/) ([Ilbert et al. 2006](https://doi.org/10.1051/0004-6361:20065138)) support photometric redshift inference. The template kernel compares supplied vectors with one nonnegative coefficient. It leaves redshift grids, filters, priors and calibration to the caller.

## Evidence boundary

The measured comparison covers Astropy, specific SciPy routines, and nifty-ls on a common regular grid. Every other comparison above is functional. The largest ragged run has 50,000 objects. A million-object survey would require chunking and evaluating I/O, scheduling and memory separately. We make no throughput extrapolation. Output hashes make equality checkable within a stated environment. They convey neither scientific validity nor cross-platform bitwise guarantees.

## Algorithm references for version 4.0.0

These references describe the methods and software that informed the implementations. A shared algorithm does not imply identical conditioning, stopping rules, boundary conventions or selection decisions.

| Method | Reference and scope |
|---|---|
| Ozaki splitting and ozIMMU | [Ozaki et al. (2012)](https://doi.org/10.1007/s11075-011-9478-1) describe error-free transformations for matrix products. [ozIMMU](https://github.com/enp1s0/ozIMMU) applies splitting to integer tensor cores. The guarded product here is opt-in. |
| SIMD dispatch and checkasm | The [dav1d checkasm harness](https://code.videolan.org/videolan/dav1d/-/tree/master/tests/checkasm) and [FFmpeg checkasm](https://github.com/FFmpeg/FFmpeg/tree/master/tests/checkasm) are software precedents for comparisons with scalar kernels. |
| IAS15 | [Rein and Spiegel (2015)](https://doi.org/10.1093/mnras/stu2164) developed adaptive high-order Gauss–Radau integration. |
| WHFast | [Rein and Tamayo (2015)](https://doi.org/10.1093/mnras/stv1257) describe a symplectic Wisdom–Holman integrator. |
| pPXF | [Cappellari and Emsellem (2004)](https://doi.org/10.1086/381875) recover line-of-sight velocity distributions by penalized likelihood. The spectral kernel covers a subset of that workflow. |
| HSM | [Hirata and Seljak (2003)](https://doi.org/10.1046/j.1365-8711.2003.06683.x) analyze PSF corrections and shear calibration. Compare fit statuses before using GalSim thresholds. |
| ZOGY | [Zackay, Ofek and Gal-Yam (2016)](https://doi.org/10.3847/0004-637X/830/1/27) derive optimal image subtraction. |
| Alard–Lupton | [Alard and Lupton (1998)](https://doi.org/10.1086/305984) fit a convolution kernel from the images. |
| L.A.Cosmic | [van Dokkum (2001)](https://doi.org/10.1086/323894) uses Laplacian edge detection for cosmic-ray rejection. |
| TLS | [Hippke and Heller (2019)](https://doi.org/10.1051/0004-6361/201834672) search with transit-shaped templates. |
| Mandel–Agol | [Mandel and Agol (2002)](https://doi.org/10.1086/345520) give analytic limb-darkened transit models. Transit and occultation headers retain their upstream MIT notices. |
| TODCOR | [Zucker and Mazeh (1994)](https://doi.org/10.1086/173605) introduce two-dimensional cross-correlation for double-lined spectra. |
| Stäckel Fudge | [Binney (2012)](https://doi.org/10.1111/j.1365-2966.2012.21757.x) estimates actions in axisymmetric potentials. |
| Celerite | [Foreman-Mackey et al. (2017)](https://doi.org/10.3847/1538-3881/aa9332) use semiseparable structure for Gaussian process inference. |
| Kelson sky fitting | [Kelson (2003)](https://doi.org/10.1086/375502) models the spectroscopic sky before rectification. |
| Multiband periodograms | [VanderPlas and Ivezić (2015)](https://doi.org/10.1088/0004-637X/812/1/18) fit shared and band-dependent terms. |
| Three-point correlation | [Slepian and Eisenstein (2015)](https://doi.org/10.1093/mnras/stv2119) separate the angular dependence with spherical harmonics. |
| Effective PSF | [Anderson and King (2000)](https://doi.org/10.1086/316632) derive an effective PSF for undersampled images. |
| Optimal extraction | [Horne (1986)](https://doi.org/10.1086/131801) describes variance-weighted CCD spectral extraction. |
| FMM | [Greengard and Rokhlin (1987)](https://doi.org/10.1016/0021-9991%2887%2990140-9) introduce the fast multipole method. The softened gravity implementation has a finite expansion order. |
| Bayestar | [Green et al. (2019)](https://doi.org/10.3847/1538-4357/ab5362) infer a three-dimensional dust map. The line-of-sight routine uses a fixed discretization. |
| CARMA | [Kelly et al. (2014)](https://doi.org/10.1088/0004-637X/788/1/33) model variability with continuous-time autoregressive moving-average processes. |
