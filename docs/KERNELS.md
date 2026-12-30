# Kernel guide for astro-accel 4.2.0

## New routines in 4.2

All new functions take host arrays. Choose `backend="cpu"` for C++17, AVX2 and OpenMP or `backend="cuda"` for CuPy. The terrain GPU routine additionally needs nvcc and targets compute capability 8.9. The separate time-series, coronagraph, terrain and spectral functions default to automatic backend selection. Raster functions default to one CPU thread and accept `num_threads`. Set `OMP_NUM_THREADS` before starting Python to bound other CPU calls.

### Nonuniform Fourier transforms and period search

`timeseries.nufft1d1_ragged_csr(x, c, offsets, n_modes)` returns a complex128 matrix, one row per curve, with modes `k = arange(n_modes) - n_modes // 2`. It sums `c[j] * exp(1j * k * x[j])`. The unnormalized adjoint `timeseries.nufft1d2_ragged_csr(x, modes, offsets)` uses negative phase and returns a flat array. Use radians in [−π, π], 16 through 8,388,608 modes and strictly increasing integer offsets beginning at zero. Point indices must fit signed 32-bit indexing. Set `shared=True` to pass a single x vector for equal-length rows. Coefficients remain packed.

`timeseries.lomb_scargle_ragged_nufft(t, y, offsets, frequencies, errors=None)` returns a core `Result` with `power_1f` and `valid`. For `shared=True`, supply one time vector and packed observations and errors. Each row needs at least three observations with distinct times, positive uncertainties and a positive increasing uniform grid of at least 16 frequencies. Constant data give zero power and a false validity flag.

```python
import numpy as np
from astro_accel import timeseries

t = np.linspace(0, 20, 101)
y = np.concatenate([np.sin(2*np.pi*f*t) for f in (0.35, 0.62)])
grid = np.linspace(0.1, 1.1, 1001)
scan = timeseries.lomb_scargle_ragged_nufft(t, y, [0, 101, 202], grid, shared=True)
print(grid[scan.values["power_1f"].argmax(axis=1)])
```

`batched_lomb_scargle` retains its CPU default. Its new default `mode="auto"` uses the NUFFT for a single uniform grid of at least 256 bins on a supported backend. Irregular grids, short grids and independent harmonics use direct evaluation. Choose `mode="native"` for direct evaluation, `"exact"` for host trigonometry, `"nufft"` for automatic NUFFT selection or `"csr"` for the general FFT path. Both fast modes use a relative time origin per row, inverse-variance weights and a floating mean.

The general path uses a 16-point prolate spheroidal window on a twice-oversampled grid and three transforms per row. Work per well-conditioned row scales as O(samples + bins log bins). For 2,000 bins, at most 256 observations per row and at least 94,208 bytes of opt-in shared memory per block, CUDA uses a 14-point stencil and a 4,096-cell radix-eight FFT. Three streams overlap transfers of up to 500 curves per tile. The returned host array owns its pooled pinned buffer. Set `return_device=True` to retain CUDA results on the device.

NUFFT power is an approximation in double precision. Atomic accumulation can change low bits. Near-singular covariance fits use a direct weighted least-squares refit. For difficult phase ranges or exceptionally small frequency spacings compare with direct evaluation. The numerical tests check worst-row relative L2 error against direct sums and peak agreement on seeded curves.

### Raster kernels

- `imaging.rolling_ball_background(image, radius=100, nansafe=False)` returns the background for a float32 or float64 plane. The centered circular kernel has a nonnegative integer radius. Subtract the result for the residual. The NaN-safe scan follows scikit-image row order.
- `imaging.mode_resample_16bit(image, out_shape, extent=None, nodata=None, valid=None, tie="FIRST", return_mask=False)` computes GDAL-style running weighted mode on a single axis-aligned int16 or uint16 band. Extent is (left, top, right, bottom) in source pixel-edge coordinates increasing down and right. Supply an in-bounds extent and an optional Boolean validity plane. Ties support FIRST, MIN and MAX. Empty footprints use nodata or zero. Request the mask to distinguish valid zeros. No CRS transform is applied.
- `imaging.median_filter_uint8(image, size, mode="reflect", cval=0)` uses an odd centered square of width 1 through 255. Boundary options are reflect, mirror, nearest, wrap and constant. Padded image sizes must fit signed 32-bit indexing.

### Coronagraph stacks and terrain

Both stackers take finite numerator and nonnegative weight planes over time. Zero weight omits a sample. Prepare the frames, orbital projections and masks before calling these functions.

- `coronagraph.ccor1_expanding_arc(psi, phi, dt_hr, hypotheses)` also appears in `imaging`. Supply two nonempty (T, 90, 128) arrays, with sectors centered at 2°, 6°, …, 358° and radii from 4 to 17.6 solar radii. Each of K template rows gives radius, radial velocity, acceleration, x offset and y offset in solar radii and hours. Input arrays are checked and packed in the selected precision. Use `precision="float32"` with explicitly converted arrays for single precision. The default is `"float64"`. Both support `backend="numpy"`, `"cpu"`, `"cuda"` and `"auto"`. The `ccor1_expanding_arc_cuda` entry point requires CUDA.
- For a single endpoint, supply strictly increasing relative hours ending at zero. For multiple endpoints, pass a nonempty integer vector as `score_indices` and strictly increasing hours from a common origin. Each score uses at most the latest 14 frames within 3.75 hours through that index. Templates refer to the position at each endpoint. Results have shape (K,) or (number of indices, K) in request order. Split requests larger than 16,777,216 scores.
- Arc outputs are `snr`, positive fraction `fpos`, `width` and zero-based `start`. Ties favor the lowest start, then the first width in (30, 45, 60, 90) sectors. A missing arc returns (0, 0, 0, −1). This is a score on supplied planes. Any upstream background and mask estimates must themselves respect the time order for a causal analysis.
- `imaging.coronagraph_kepler_stack(psi, phi, offsets, min_valid=8)` takes (time, height, width) arrays and (tracks, time, 2) pixel displacements (dx, dy). Each track returns raw SNR, SNR after removing the two largest numerators, valid count and minimum half-stack SNR under raw, trim2, nvalid and halfmin. Trimmed scores require two additional valid frames. Split large banks to bound the four output cubes.
- `imaging.terrain_pit_svf_lrm(dem, pixel_size=2., lrm_sigma=25.)` uses meters and a Gaussian sigma in pixels. Nonfinite values and elevations outside (−50000, 50000) are missing. A four-level pyramid supplies 32 horizon directions and eight ring radii. The result contains svf, pos_open, neg_open, lrm, slope, pit_score, pit_depth, pit_radius_m, pit_dd_ratio, pit_wall_frac and pit_rim_lip. Angles use radians and invalid centers return zeros.

### Pulsar dynamic spectra

`spectral.pulsar_scintillation_resample(frequency_mhz, data, secondary=False, window=None)` takes four or more strictly ordered positive channels and a (frequency, time) image. It returns descending wavelengths in meters and cubic not-a-knot interpolation at the corresponding MHz coordinates rounded to six decimals. With `secondary=True`, the function centers the image, optionally applies a same-shape taper and recenters, then returns shifted 2D Fourier power normalized by the square of the number of resampled pixels. For repeated images, construct `plan = spectral.ScintillationPlan(frequency_mhz, backend="cuda")` once on the selected device. Use `plan.lam` and `plan(data, secondary=True)`.

## FP64 engines added in 4.1

Choose `backend="cpu"` for AVX2/OpenMP or `backend="cuda"` for L4. Native builds use a temporary directory outside the installation. Use the CUDA extra with nvcc for opacity, imaging and neutrinos. The PTA and GW paths compile through CuPy. Set BLAS threads to one when using OpenMP for PTA batches.

### Molecular cross-sections

`spectral.opacity_xsec(nu, nu_s, S_T, dnu_D, gamma_L)` evaluates all Voigt wings on an increasing wavenumber vector in inverse centimeters. Supply equal-length line vectors of shifted centers, integrated strengths, Doppler widths (√2 times Gaussian sigma) and Lorentz half-widths. The result is in square centimeters per molecule for compatible line strengths. Use `backend="scipy"` for a direct reference. `compute_line_params_exomol` prepares a state and `opacity_xsec_pt_grid` batches paired pressures (bar), temperatures (K) and partition functions.

```python
import numpy as np
from astro_accel import spectral

grid = np.linspace(999., 1001., 1024)
cross_section = spectral.opacity_xsec(grid, [1000.], [1e-20], [.01], [.002])
```

### PSF-convolved morphology

`imaging.sersic_fit(data, start, psf=psf, inv_vars=weights, backend="cpu")` takes [N,H,W] images, [N,7] starts and an odd normalized PSF up to 21×21. Batch columns are x, y, intensity at the half-light radius, half-light radius in pixels, index, axis ratio and angle in radians. True mask values or zero weights exclude pixels. The batch returns parameters, χ², status and iterations. Positive status means convergence, zero means the iteration limit and negative means a stall. `sersic_fit_batch(images, inv_vars, p_inits, psf)` exposes solver tolerances. `sersic_planes(p, shape, psf)` returns intensity followed by seven derivative planes. The original 2D 25×25 CPU interface retains its order (intensity, radius, index, x, y, ratio, angle) and SciPy return tuple.

### Neutrino profiles

Use `with neutrino.icecube_stack(data, backend="cpu") as engine:` to reuse a catalog. Provide event vectors `ra_rad`, `dec_rad`, `sigma_rad`, `period` (five populated periods numbered 0–4) and `b_spat`, plus `gamma_grid` of length G ≤ 32 and `e_ratio` shaped [events,G]. Pass source angles in radians to `engine.eval_stack_profile(ra, dec, f_k, w_tilde, ns_grid)`. For M ≤ 128 sources, normalize period fractions [5,G] over periods and source weights [5,M,G] over sources. The optional signal-count grid spans zero to the smaller of 500 and half the minimum period count divided by its fraction. The result includes the TS grid and profiled maxima. Use `scramble_trials_single(ra, dec, f_k, n_trials, seed)` for scalar angles or `scramble_trials_stack(ra, dec, f_k, w_tilde, n_trials, seed)` for a stack. The angular prefilter uses ten event errors and the CUDA profile uses a five-term expansion for small contributions.

### Pulsar timing arrays

`plan = pulsar.pta_like(R, y, positions, span=seconds)` takes whitened timing-projected square design blocks [P,M,M], residuals [P,M] and unit sky vectors [P,3]. Supply the observation span in seconds (default 5854.878 days). M is twice the number of Fourier frequencies, up to 60 columns on CUDA. Call `plan(draws, model="HD", backend="cpu")` or select `"CURN"`. Each [batch,P+1,2] draw gives log10 amplitude and spectral slope for the common process followed by each pulsar. Scores omit parameter-independent constants.

### Gravitational-wave relative binning

`gw.TaylorF2Source(mass, eta, distance, tidal, delta_tidal)` takes detector-frame chirp mass in solar masses, symmetric mass ratio, distance in Mpc and optional tidal terms. Use `idx = gw.relative_edges(f, ref, dm, dt, chi)` for a mass and time offset envelope, then `summary = gw.relative_summary(f, data, fiducial, inv_psd, idx)` on a uniform positive frequency grid with [detector,frequency] arrays. `gw.relative_binning(summary, ref, draws)` returns log likelihood ratios for seven-column draws containing the five source fields, relative time in seconds and GW phase in radians. For repeated CUDA batches cache `evaluate = summary.cuda()` and call `evaluate(ref.prepare(draws))`. Geometry and frequency support must remain fixed. Cubic interpolation approximates the full grid. Validate the bin spacing over your prior against `chi=0`, which retains all points.

## Earlier kernels

The new numerical routines default to `backend="cpu"` and also accept `"cuda"` unless noted below. The neighbor search and disk transport default to `"auto"`. Use Linux x86-64, GCC with OpenMP, AVX2, FMA and glibc libmvec for compiled CPU paths. The GPU implementations target CUDA 12 and SM 8.9 with CuPy, NVRTC, nvcc and cuBLAS. The optical traversal path also needs a ray tracing driver and OptiX headers. Set `OPTIX_INCLUDE_DIR` to the header directory if needed. For transit timing install mpmath, for cache records install zfpy, and for focal distance preparation install galpy. The [occultation header license](../src/astro_accel/_kernels/occult/upstream/LICENSE) accompanies the code.

```python
import numpy as np
from astro_accel import spatial, inference

p = np.array([[0., 0., 0.], [.25, 0., 0.], [.4, .2, 0.]])
offsets, ids, device = spatial.optix_neighbors(p, p[:1], [.25], return_backend=True)
assert set(ids[offsets[0]:offsets[1]]) == {0, 1}

K = np.exp(-np.sum((p[:, None] - p[None, :])**2, axis=-1))
x, info = inference.nystrom_pcg(K, .01, np.array([1., 2., 3.]))
assert info["res"] <= 1e-12
```

### Repeated calls and backend selection

For a fixed set of query spheres, construct `plan = spatial.OptixGatherPlan(q, h)` and call `offsets, ids = plan(points)` with each new point set. The plan snapshots the centers and radii. The first call builds the query boxes. The pipeline and scratch buffers are shared per CUDA context. Switching plans rebuilds the boxes, as does an ordinary `optix_neighbors` call. Call `spatial.clear_optix_cache()` before destroying the current context to release its resources.

For repeated likelihoods, construct `bank = inference.CarmaBank(roots, ma)` and call `bank.evaluate(t, y, dy, backend="cuda")`. The same bank can evaluate different observations on CPU and GPU. The convenience function caches up to eight small banks by parameter content, so in-place edits are detected. Both the bank and `carma_kalman` are also available in `timeseries`. The strict GP batches stars and trials and reuses the last exact transition table when its inputs and table fit within 160 MiB.

With `backend="auto"`, host arrays use compiled CPU kernels for Horne extraction up to 2,097,152 samples, HDBSCAN up to 25,000 rows, occultation up to 1,000,000 output values and Kron deblending up to 1,048,576 pixels on supported CPUs. Larger batches prefer CUDA when available. These thresholds are heuristics. Explicit CPU and CUDA choices override them.

The single-slit function `spectral.kelson_sky` is an alias for `kelson_sky_bspline`. For batches, `spectral.kelson_sky_packed(data, spans)` accepts a (slit, 5, pixel) array with span coordinate, normalized row, flux, weight and error. Kelson fitting stops each slit when a clipping pass rejects no new pixels. Set `fixed=True` to run every pass for comparison. The Alard–Lupton fit is available through both `imaging` and `lensing`. The CUDA path retains stamp rows, weighted design matrices and clipping masks on the device, and returns the final planes, detection masks, fit history and retained indices to the host.

### Dynamics, astrometry and small bodies

| Call | Inputs, outputs and limits |
|---|---|
| `galactic_dynamics.actions_staeckel(prepared)` | Rows of R, vR, vT, z, vz, Δ² in units of 8 kpc and 220 km/s. Use `prepare_staeckel` on the first five columns to compute the focus. Bound orbits with nonzero angular momentum only. Check returned Jr, Lz, Jz for finiteness. Logarithmic radial quadrature is the default after 57 original convergence misses. |
| `astrometry.gaia_orbit(star, grid)` | Construct the star with `gaia_geometry(t, sin_angle, cos_angle, parallax_factor, y, sigma)`. Grid columns are period in days, eccentricity and periastron epoch. Returns Δχ² and QR replay count. Long periods, high eccentricities and series longer than 96 scans use QR. None of six original stars crossed the detection threshold. |
| `astrometry.wcs_solve(index, frames)` | Build `WCSIndex(tiles)` on ranked tangent-plane arcseconds. Supply at least 64 ranked FITS pixel pairs per frame. Returns successful indices, seeds, SIP fits and residuals. The original selection was infeasible. Its amendment recovered 64/64 tile identities. Only 63/64 met both sky cuts. Field 26 had 61.395 mas RMS on 42 holdouts. |
| `solarsys.heliolinc(x, h, groups, radius)` | Corrected short-arc linkage. Pass projected N×4 states and h=None or N×2×7 observations with a three-parameter hypothesis. Returns states and sorted i·N+j pairs. Use within the external-sphere, small-z domain. |
| `solarsys.orbit_iod(x)` | Eight observations per N×59 tangent-frame row in AU, TDB days and radians. `orbit_icrs` also accepts sky coordinates. Reject invalid fits. Both native paths reproduced the ordered NumPy decisions on 1,552 rows. The scalar SciPy unconstrained solver changed 57 decisions. Of 240 injections, 237 passed the cut and 214 also covered the truth in the formal 95% region. |
| `nbody.ias15_ttv(x, t, r, h)` | Rows contain three masses then xyz and velocity per body, G=1. Supply integration duration, transit radius and Hill scale. Returns 56 columns with counts, encounter and step diagnostics, two 16-event banks and final states. Timing agreed within 10 ns on the benchmark. Four injected anomalies were recovered, three were in the target amplitude band. |
| `nbody.fmm_gravity(x, mass, eps)` | Cartesian 3×N positions, positive Plummer softening. Returns three accelerations and potential. Default expansion order 10 gave 4.32e−14 RMS relative force error on the test field. One adversarial star missed a tighter individual threshold. |

### Statistics, cosmology and inference

| Call | Inputs, outputs and limits |
|---|---|
| `cosmology.threepcf_slepian(data)` | x, y, z in Mpc/h and weight. Returns 45×10×10 resolved coefficients. Use `isotropic_3pcf` to sum over order. Blocked CPU and GPU results passed per-degree checks. Some small resolved entries missed a stricter relative tolerance. |
| `cosmology.master_coupling(w, L)` | Scalar mask powers through 2L give an (L+1)² coupling matrix. `primitives.wigner3j_sg(a,b,j,x,y,z)` evaluates an integer symbol on CPU. |
| `cosmology.halomf_sigma(mass,z,q,dlnq,delta2,omega_m,growth)` | Returns variance, slope, abundances, biases and integrated counts by cosmology, redshift, field and mass. Use `HaloPlan` for repeated quadrature and pinned transfers. |
| `statistics.empca_weighted(x,w)` | Row spectra with matching nonnegative weights. Zero masks missing flux. Returns rank-ten basis and coefficients. |
| `statistics.kde_dualtree(x,query=None)` | Gaussian log densities in one to eight dimensions. `adaptive=True` uses an exact pilot. `primitives.dualtree_p3` exposes the same exact traversal, including warp box bounds for general GPU queries. |
| `clustering.hdbscan_boruvka(x)` | Euclidean five- or six-dimensional data. Pass stable unique IDs for order invariance. Returns labels, core distances and trees. The canonical tree passed the exhaustive pair audit. Two injected groups merged, giving 75% one-to-one recovery. The reduced-precision topology prediction failed. |
| `inference.celerite_semi_separable(x,p)` | Strict SHO plus shared-rate OU. Supply time, residual and noise variance by star and two (a,c,b,ω) terms per trial. Validate positive semidefiniteness and check for invalid pivots. |
| `inference.carma_kalman(t,y,dy,roots,ma)` | Stable poles through order four, real moving-average coefficients and positive standard errors. Returns log likelihoods by curve and model. `predict=True` adds innovations and variances. |
| `inference.nystrom_pcg(K,mu,b)` | Symmetric positive semidefinite K, positive variance shift and nonzero RHS. Returns solution and diagnostics. Six frozen solves passed. The default rank-128 refined guard checks residual, forward bound, signs and log determinant interval. A rejection triggers dense Cholesky and a fresh residual check. The rank-32 randomized spectral approximation failed and is excluded. |

### Imaging, spectra and light curves

| Call | Inputs, outputs and limits |
|---|---|
| `imaging.alard_lupton(ref,science,var_ref,var_science,mask)` | Aligned planes and a bad-pixel mask. Fits on stamps and returns difference, noise, flags, peaks, clipping trace and retained rows. |
| `imaging.epsf_build(stamps,xy)` | N×9×9 stamps and normalized field coordinates. Returns a spatial grid, stellar states, residuals and fit trace. Use `epsf_fit` with a fixed grid. Photutils provides a timing baseline with a different estimator. A 0.495 millipixel phase bias remained. |
| `imaging.kron_deblend(data,filtered,variance)` | Returns detection and segmentation planes, catalog, apertures, photometry and diagnostics. The GPU path is hybrid. |
| `imaging.radon_streak(image,variance,mask)` | Power-of-two square images. Returns scores keyed by quadrant and segment length. Bitwise parity applies to the dyadic reference. Low-SNR completeness and midpoint recovery fell below 95%. |
| `lensing.hsm_shear(data,psf)` | Batch of square stamps with one shared PSF. CPU width must be divisible by four. Inspect fit status before interpreting corrected moments. |
| `lensing.epl_multiplane(p,xy=(x,y))` | Seven-parameter lens rows and rays in arcseconds. Returns source coordinates, signed Jacobian determinant and delay. Pass 24² data instead of xy for residual sums. |
| `lensing.shear_2pt(v,edges)` | Use `shear_catalog` with contiguous patch IDs. Returns counts, means, errors and jackknife covariance for GG, NG or ΔΣ. |
| `radio.rm_synthesis(p,prepared,cut)` | Complex channel rows. Prepare with `rm_plan(lambda_squared,phi,weights)`. Returns dirty and restored spectra and iteration counts. Check the cap before claiming convergence. |
| `spectral.xspec_rmf_cash(response,columns,shapes,kind)` | Sparse `Response`, absorbing columns and power-law or blackbody grid. Returns C, W and amplitude. All 256 simulated decisions matched the reference. Only 239 selected the generating family. |
| `spectral.kelson_sky_bspline(wavelength,y,flux,error)` | Sky estimate and clipping mask in detector coordinates. Rejection decisions matched. The real-data variance test failed and extreme synthetic lines showed modeling errors. |
| `timeseries.iccf_reverberation(first,second)` | Each series contains increasing times, fluxes and errors. Returns centered correlations and FR/RSS statistics. Use joint successes. The original raw-moment implementation can give different values. |
| `timeseries.multiband_ls(t,y,bands,frequency,dy)` | Flexible model with one to three shared harmonics and one band harmonic. Weak higher-order pivots trigger ordered dense replay. |
| `timeseries.starry_occult(x,y,r,maps)` | Analytic occultation of real spherical-harmonic maps. Returns flux by map and cadence. Independent quadrature agreed. The original least-squares map missed the 2° recovery target. |
| `galactic_dust.bayestar_los(phot,log_pi,scale,templates,mu,E,R,uniforms,jump,slope)` | Six bands, 16 templates, 31 distance bins and 91 extinction bins. Use `distance_kpc()` for the shared knots. Returns likelihood grids and cumulative chain indices. `primitives.cubic_interp_p5(coefficients,points)` returns values and gradients in two or three dimensions. Build coefficients with `primitives.coefficients`. |

### Gravitational waves, Kerr BHPT and modular series

| Call | Inputs, outputs and limits |
|---|---|
| `gw.kerr_geodesics(a,p,e)` | Equatorial Kerr spin `|a| < 1`, semi-latus rectum `p > 0` and eccentricity `0 <= e < 1` (scalar or broadcast arrays). Returns `KerrGeodesicsResult(Omega_r, Omega_phi, E, Lz, Upsilon_r, Upsilon_phi, Gamma, p_sep)` in FP64 with automatic double-double Carlson elliptic guards near the separatrix. Defaults to `backend="auto"` (CUDA for `N >= 1024` when available, AVX2/OpenMP CPU otherwise). |
| `gw.spheroidal_harmonics(l,m,c,s=-2)` | Harmonic indices `l >= 2`, `|m| <= l` and real spheroidicity `c` for spin weight `s = -2`. Returns `(lam, S_eq, dS_eq)` or `(lam, S_eq, dS_eq, d2S_eq)` with `return_d2=True` via Householder tridiagonalization, implicit QL and pentadiagonal Rayleigh polish. Defaults to `backend="auto"` (CUDA for `N >= 512`). |
| `gw.sasaki_nakamura_flux(a,p,e,l_max=4,n_max_ecc=4)` | Batched eccentric equatorial Kerr gravitational-wave fluxes `(F_inf, J_inf, F_H, J_H)` summed through `l_max` and radial harmonics `|n| <= n_max_ecc`. Automatically replays any mode whose Wronskian conservation error exceeds `wronskian_thresh` (default `1e-11`) in double-double precision. Set `return_diagnostics=True` to include `max_wronskian_err`, `total_modes`, `dd_replays`, `backend` and `elapsed_ms`. |
| `gw.modular_bivariate_mul(A,B,prime,method="auto")` | Exact truncated bivariate power-series multiplication over `F_p[[v, e]] / (v^Nv, e^Ne)` (`1 <= Nv, Ne <= 64`) for the four 30-bit NTT-friendly primes in `gw.MODULAR_PRIMES`. Switches automatically between 4-corner-balanced direct convolution and radix-4/2 2D NTT (`method="direct"` or `"ntt"` overrides). Companion `gw.modular_bivariate_inv(A, prime)` computes exact Newton–Raphson series inverses. |
| `gw.modular_mst_batch(eps,lam,q,l,m,prime,cf_depth=4,n_iters=4)` | Batched Mano–Suzuki–Takasugi three-term continued-fraction solver over `F_p[[v, e]]`, returning `(dnu, r1)`. Combine four prime evaluations with `gw.crt_rational_reconstruct(residues)` to recover exact rational post-Newtonian coefficients. |

### Data movement, ray tracing and SIMD

* Use `with io.fits_ring_zfp(slots=4) as ring` for bounded uncompressed FITS transfers to CUDA. Use validated HDU metadata with `ring.read`. `io.make_plan`, `io.encode` and `io.decode` run on CPU. Use trusted cache records only. Reversible encoding is the default. A positive epsilon stores corrections for outliers and special pixels. Bare single-precision ZFP failed all three tested tolerances.
* `spatial.optix_neighbors(points,q,h)` searches the nonperiodic unit cube centered on zero. Returns CSR offsets and unordered neighbor IDs. Auto tries OptiX, then a CUDA linear bounding volume hierarchy, then a CPU tree. Pass `backend="optix"` to require hardware traversal. Inflated single-precision boxes bound the search. The inclusive distance test uses doubles.
* `radiative_transfer.mcrt_dda(depth,n)` traces a multiple of four packets on the nonuniform reference disk. It returns diagnostics and four 128² images. CUDA and CPU use a direct grid walk. Camera totals can exceed the finite field of view. Check energy closure and invalid counts.
* `simd` exposes `rolling_sky_threshold`, `dedisperse`, `lacosmic_reject`, `xray_blocks` and `lomb_scargle_exact`. Query `simd.available()` or request `isa="scalar"`, `"avx2"` or `"avx512"`. A baseline dispatcher checks processor and operating system support. The existing CPU routes use the new kernels for supported layouts, including packed unsigned bytes for dedispersion. The older `xray_events.blocks` remains available separately. Three archived X-ray scores exceeded the 1e−13 comparison tolerance against that version, with unchanged segmentations. The new `xray_events.xray_blocks` checks close scores using scalar logarithms.
* Run `simd.checkasm()` for guarded unaligned buffers, tail lengths, adversarial inputs, invalid-input rejection and scalar comparisons across supported instruction sets. Use `full=True` to extend random coverage to at least ten million inputs per kernel. This also tests the internal friends-of-friends comparison kernel.
* `primitives.ozaki_dgemm(A,B,return_stats=True)` is an opt-in SM 8.9 utility. All three dimensions must be at least 2,048. Only guarded auto mode is available. Nine slices use integer products and FP64 reconstruction, with native FP64 replay on range, spread, truncation or cancellation flags. Synthetic near-tie rankings failed. Recompute close decisions with the intended reference. No science API substitutes this utility automatically.

