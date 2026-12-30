"""Batched spectral differential imaging with clipped, zonal noise estimation."""

import ctypes as ct
import math

import numpy as np

from ._backend import library, resolve
from .blendsolve import array_module

try:
    from scipy import ndimage, optimize
except ImportError:
    from . import _interpolate as ndimage

    optimize = None

C_KMS = 299792.458

# Primary hydrogen recombination accretion lines (vacuum wavelengths in microns)
TARGET_LINES = {
    "PaA": 1.87561,  # H I 4->3 (G140H nrs2 / G235H nrs1)
    "BrG": 2.16612,  # H I 7->4 (G235H nrs1)
    "BrA": 4.05226,  # H I 5->4 (G395H nrs1)
    "PfB": 4.65378,  # H I 7->5 (G395H nrs2)
    "PfA": 7.45985,  # H I 6->5 (MIRI Ch1-long)
}


def psf_fwhm_arcsec(lam_um: float) -> float:
    """Empirical JWST IFU _s3d.fits PSF FWHM (arcsec): diffraction + spaxel/EMSM quadrature."""
    diff = 1.028 * (lam_um * 1e-6) / 6.5 * 206264.806
    return math.hypot(diff, 0.135 if lam_um < 5.3 else 0.22)


def fit_star_centroid(
    med_img: np.ndarray, valid_mask: np.ndarray
) -> tuple[float, float, float]:
    """Robust sub-pixel star centroid that tolerates saturated central 1-2 pixels."""
    ny, nx = med_img.shape
    work = np.where(valid_mask & np.isfinite(med_img), med_img, np.nan)
    filled = np.where(np.isfinite(work), work, 0.0)
    sm = ndimage.gaussian_filter(filled, sigma=1.5)
    sm[:2, :] = -np.inf
    sm[-2:, :] = -np.inf
    sm[:, :2] = -np.inf
    sm[:, -2:] = -np.inf
    py, px = np.unravel_index(int(np.argmax(sm)), sm.shape)

    rbox = 4
    y0, y1 = max(0, py - rbox), min(ny, py + rbox + 1)
    x0, x1 = max(0, px - rbox), min(nx, px + rbox + 1)
    sub = work[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    good = np.isfinite(sub) & (sub > 0)
    if good.sum() < 9:
        return float(px), float(py), float(np.nanmax(filled))

    vals = sub[good]
    vmax = float(np.nanmax(vals))
    w = np.where(good, np.clip(sub, 0, None), 0.0)
    wsum = float(w.sum())
    cx0 = float((w * xx).sum() / wsum) if wsum > 0 else float(px)
    cy0 = float((w * yy).sum() / wsum) if wsum > 0 else float(py)

    xv = xx[good].ravel()
    yv = yy[good].ravel()
    zv = vals.ravel()
    wts = np.sqrt(np.clip(zv, 1e-6, None))

    def resid(p):
        amp, x0p, y0p, sig, bg = p
        mod = amp * np.exp(-0.5 * ((xv - x0p) ** 2 + (yv - y0p) ** 2) / (sig**2)) + bg
        return (mod - zv) * wts

    try:
        p0 = [vmax, cx0, cy0, 1.0, float(np.nanpercentile(zv, 10))]
        bounds = (
            [0.0, cx0 - 2.5, cy0 - 2.5, 0.35, -abs(vmax)],
            [vmax * 10.0 + 1.0, cx0 + 2.5, cy0 + 2.5, 4.0, vmax],
        )
        if optimize is None:
            cx, cy, amp = ndimage.gaussian_fit(resid, p0, bounds)
        else:
            res = optimize.least_squares(resid, p0, bounds=bounds, max_nfev=80)
            cx, cy = float(res.x[1]), float(res.x[2])
            amp = float(res.x[0])
    except Exception:
        cx, cy, amp = cx0, cy0, vmax

    yy_all, xx_all = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(xx_all - cx, yy_all - cy)
    ap = (rr <= 3.5) & valid_mask & np.isfinite(med_img)
    ap_flux = float(np.nansum(np.clip(med_img[ap], 0.0, None)))
    return cx, cy, max(ap_flux, amp, 1e-6)


def select_asymmetric_window(
    lam: np.ndarray, lam0: float, lam_lo: float, lam_hi: float
) -> np.ndarray | None:
    """Return boolean mask of wavelength channels around lam0, supporting asymmetric windows near detector edges.

    Requires at least +/- 500 km/s coverage around lam0 (for full line core + guard band)
    and at least 3500 km/s total continuum span on one or both sides!
    """
    v_kms = C_KMS * (lam - lam0) / lam0
    v_avail_lo = C_KMS * (lam_lo - lam0) / lam0
    v_avail_hi = C_KMS * (lam_hi - lam0) / lam0
    # Must cover at least [-450, +450] km/s cleanly inside detector
    if v_avail_lo > -450.0 or v_avail_hi < 450.0:
        return None
    # Adapt window asymmetrically up to [-5200, +5200] km/s so we always have ~100 continuum channels!
    v_left = max(v_avail_lo + 100.0, -3600.0)
    v_right = min(v_avail_hi - 100.0, 3600.0)
    if v_right < 2200.0:
        v_left = max(v_avail_lo + 100.0, -5600.0)
    if v_left > -2200.0:
        v_right = min(v_avail_hi - 100.0, 5600.0)
    m = (v_kms >= v_left) & (v_kms <= v_right)
    if m.sum() < 40:
        return None
    return m


def _median(a, axis, keepdims=False, *, native=True):
    if not native:
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "All-NaN slice encountered", RuntimeWarning
            )
            return np.nanmedian(a, axis=axis, keepdims=keepdims)
    x = np.array(np.moveaxis(a, axis, -1), order="C", copy=True, dtype=np.float64)
    out = np.empty(x.shape[:-1], dtype=np.float64)
    if x.size >= 2**31:
        raise ValueError("split the cube")
    fn = library("cube.cpp").medians
    fn.restype = None
    fn(out.size, x.shape[-1], ct.c_void_p(x.ctypes.data), ct.c_void_p(out.ctypes.data))

    return np.expand_dims(out, axis) if keepdims else out


def _nod(
    sub_cube: np.ndarray,
    sub_dq: np.ndarray | None,
    lam_um: np.ndarray,
    lam0: float,
    pix_scale: float,
    n_klip: int = 8,
    grid_half_pix: int = 14,
    v_line_half: float = 180.0,
    v_guard_half: float = 420.0,
    v_scan_grid: np.ndarray | None = None,
    native=True,
):
    """Run independent 3D SDI-KLIP on a SINGLE individual nod cube around wavelength lam0."""
    from functools import partial

    median = partial(_median, native=native)
    sub_cube = np.asarray(sub_cube, float)
    lam_um = np.asarray(lam_um, float)
    nz, ny, nx = sub_cube.shape
    v_kms = C_KMS * (lam_um - lam0) / lam0

    valid = np.isfinite(sub_cube) & (sub_cube != 0.0)
    if sub_dq is not None:
        # Mask DO_NOT_USE (bit 0 = 1) and SATURATED (bit 1 = 2) so saturated stellar cores never bias KLIP!
        valid &= (sub_dq & 3) == 0

    core_ch = np.abs(v_kms) <= v_line_half
    cont_ch = (np.abs(v_kms) > v_guard_half) & (np.abs(v_kms) <= 5600.0)
    if core_ch.sum() < 3 or cont_ch.sum() < 25:
        return None

    core_frac = float(valid[core_ch].mean())
    cont_frac = float(valid[cont_ch].mean())
    if core_frac < 0.15 or cont_frac < 0.15:
        return None

    cont_cube = np.where(valid[cont_ch], sub_cube[cont_ch], np.nan)
    with np.errstate(all="ignore"):
        med_cont = median(cont_cube, axis=0)
    valid_spatial = np.isfinite(med_cont) & (
        np.sum(valid[cont_ch], axis=0) >= max(10, int(0.4 * cont_ch.sum()))
    )
    if valid_spatial.sum() < 64:
        return None

    cx, cy, star_ap_flux = fit_star_centroid(med_cont, valid_spatial)
    if not (3.0 <= cx <= nx - 4.0 and 3.0 <= cy <= ny - 4.0):
        return None
    if star_ap_flux <= 1.0:
        return None

    # Step 1: Isolated 1-channel CR/spike suppression along wavelength axis
    clean_cube = np.where(valid, sub_cube, np.nan).astype(np.float64)
    if nz >= 5:
        raw = np.where(np.isfinite(clean_cube), clean_cube, 0.0)
        med3 = raw.copy()
        med3[1:-1] = np.maximum(
            np.minimum(raw[:-2], raw[1:-1]),
            np.minimum(np.maximum(raw[:-2], raw[1:-1]), raw[2:]),
        )
        diff3 = clean_cube - med3
        with np.errstate(all="ignore"):
            mad3 = 1.4826 * median(np.abs(diff3[cont_ch]), axis=0)
        fin_m = np.isfinite(mad3) & (mad3 > 0)
        fallback = float(np.nanmedian(mad3[fin_m])) if fin_m.any() else 1.0
        mad3 = np.where(fin_m, mad3, fallback)
        cr_mask = np.isfinite(diff3) & (np.abs(diff3) > 7.0 * mad3[None, :, :])
        nb_ok = np.zeros_like(cr_mask)
        nb_ok[1:-1] = (np.abs(diff3[:-2]) < 3.5 * mad3[None, :, :]) & (
            np.abs(diff3[2:]) < 3.5 * mad3[None, :, :]
        )
        iso_cr = cr_mask & nb_ok
        clean_cube[iso_cr] = med3[iso_cr]

    yy, xx = np.mgrid[0:ny, 0:nx]
    rr_arcsec = np.hypot(xx - cx, yy - cy) * pix_scale

    zones = [
        ("inner", 0.00, 0.55, 0.12, 0.45),
        ("mid", 0.25, 0.95, 0.45, 0.85),
        ("outer", 0.65, 1.55, 0.85, 1.45),
    ]

    resid_cube = np.full((nz, ny, nx), np.nan, dtype=np.float64)
    star_core_mask = (rr_arcsec <= 0.25) & valid_spatial
    with np.errstate(all="ignore"):
        star_spec = np.nansum(
            np.where(star_core_mask[None, :, :], clean_cube, 0.0), axis=(1, 2)
        )
    star_cont_med = float(np.nanmedian(star_spec[cont_ch]))
    star_line_ew = float(np.nanmax(star_spec[core_ch]) / max(star_cont_med, 1e-6) - 1.0)

    cont_idx = np.where(cont_ch)[0]
    # Check whether continuum exists on BOTH sides of lam0 (for polynomial degree choice!)
    has_both_sides = bool(
        (v_kms[cont_idx] < -v_guard_half).sum() >= 8
        and (v_kms[cont_idx] > v_guard_half).sum() >= 8
    )

    for zname, r_fmin, r_fmax, r_umin, r_umax in zones:
        fit_mask = (rr_arcsec >= r_fmin) & (rr_arcsec <= r_fmax) & valid_spatial
        use_mask = (rr_arcsec >= r_umin) & (rr_arcsec <= r_umax) & valid_spatial
        if fit_mask.sum() < 20 or use_mask.sum() < 5:
            continue

        X_all = clean_cube[:, fit_mask]
        m_vec = med_cont[fit_mask]
        col_valid = np.isfinite(X_all)
        X_cont = X_all[cont_idx].copy()
        col_med = median(X_cont, axis=0)
        nan_c = ~np.isfinite(X_cont)
        if nan_c.any():
            X_cont[nan_c] = np.take(col_med, np.where(nan_c)[1])

        # Filter out continuum channels containing unrelated strong emission lines (H2, CO, FeII)
        ch_rms = median(np.abs(X_cont - col_med[None, :]), axis=1)
        ch_med_rms = float(np.nanmedian(ch_rms))
        ch_mad_rms = float(1.4826 * np.nanmedian(np.abs(ch_rms - ch_med_rms))) + 1e-12
        good_cont_local = ch_rms <= (ch_med_rms + 4.5 * ch_mad_rms)
        if good_cont_local.sum() < 18:
            good_cont_local = np.ones(len(cont_idx), dtype=bool)
        Xc = X_cont[good_cont_local]
        good_cont_idx = cont_idx[good_cont_local]

        pix_mad = 1.4826 * np.median(
            np.abs(Xc - np.median(Xc, axis=0, keepdims=True)), axis=0
        )
        floor = max(
            float(np.percentile(pix_mad[pix_mad > 0], 10))
            if (pix_mad > 0).any()
            else 1e-6,
            1e-6,
        )
        inv_sig = 1.0 / np.maximum(pix_mad, floor)

        b0 = m_vec * inv_sig
        b0_norm = float(np.linalg.norm(b0))
        if b0_norm <= 0:
            continue
        u0 = b0 / b0_norm

        Xw = Xc * inv_sig[None, :]
        c0 = Xw @ u0
        Xw_res = Xw - np.outer(c0, u0)

        k_eff = min(n_klip, Xw_res.shape[0] - 2, Xw_res.shape[1] - 2)
        if k_eff >= 1:
            Vt = yield ("kl", Xw_res, k_eff)
            U = np.vstack([u0[None, :], Vt]).T
        else:
            U = u0[:, None]
        X_fill = np.where(col_valid, X_all, col_med[None, :])
        Xw_all = X_fill * inv_sig[None, :]
        coeffs = Xw_all @ U
        Rw_all = Xw_all - coeffs @ U.T
        R_all = Rw_all / inv_sig[None, :]
        R_all[~col_valid] = np.nan

        # Per-spaxel low-order continuum polish (degree 2 if both sides present, degree 1 if one-sided edge)
        v_norm = v_kms / 3000.0
        vc = v_norm[good_cont_idx]
        if has_both_sides:
            A_poly = np.vstack([np.ones_like(vc), vc, vc**2]).T
            A_all = np.vstack([np.ones_like(v_norm), v_norm, v_norm**2]).T
        else:
            A_poly = np.vstack([np.ones_like(vc), vc]).T
            A_all = np.vstack([np.ones_like(v_norm), v_norm]).T
        R_cont = np.where(np.isfinite(R_all[good_cont_idx]), R_all[good_cont_idx], 0.0)
        poly_coef = np.linalg.lstsq(A_poly, R_cont, rcond=None)[0]
        R_all = R_all - A_all @ poly_coef

        full_tmp = np.full((nz, ny, nx), np.nan, dtype=np.float64)
        full_tmp[:, fit_mask] = R_all
        resid_cube[:, use_mask] = full_tmp[:, use_mask]

    # Step 3b: Azimuthal radial-median ring subtraction per wavelength channel for r >= 0.25"
    # Removes any radially symmetric stellar BrA/PaA PSF halo or diffraction ring (e.g., strong T Tauri accretors like GQ Lup A!)
    # while preserving compact off-axis point sources (>90% throughput since a point source covers <15% of ring!).
    ring_edges = np.arange(0.25, 1.50, 0.12)
    for r0, r1 in zip(ring_edges[:-1], ring_edges[1:]):
        rmask = (rr_arcsec >= r0) & (rr_arcsec < r1) & valid_spatial
        if rmask.sum() < 12:
            continue
        vals_r = resid_cube[:, rmask]
        with np.errstate(all="ignore"):
            med_r = median(vals_r, axis=1)
        med_r = np.where(np.isfinite(med_r), med_r, 0.0)
        resid_cube[:, rmask] = vals_r - med_r[:, None]

    # Step 4: Shift residual cube to common star-centered grid (North up, East left)
    gsize = 2 * grid_half_pix + 1
    out_cube = np.full((nz, gsize, gsize), np.nan, dtype=np.float64)
    gy, gx = np.mgrid[0:gsize, 0:gsize]
    src_y = (gy - grid_half_pix) + cy
    src_x = (gx - grid_half_pix) + cx
    coords = np.array([src_y, src_x])

    valid_shift = (
        ndimage.map_coordinates(
            valid_spatial.astype(float), coords, order=1, mode="constant", cval=0.0
        )
        > 0.85
    )

    # Apply SciPy's exact finite-grid cubic spline as separable linear maps.
    def shift(n, loc, order):
        return np.stack(
            [
                ndimage.map_coordinates(v, [loc], order=order, mode="constant")
                for v in np.eye(n)
            ],
            axis=1,
        )

    fin = np.isfinite(resid_cube)
    weight = shift(ny, src_y[:, 0], 1) @ fin.astype(float) @ shift(nx, src_x[0], 1).T
    vals = (
        shift(ny, src_y[:, 0], 3)
        @ np.where(fin, resid_cube, 0.0)
        @ shift(nx, src_x[0], 3).T
    )
    mask = (weight > 0.85) & valid_shift
    out_cube[mask] = vals[mask] / weight[mask]
    # Step 5: Fine 10 km/s velocity scan across [-250, +250] km/s
    if v_scan_grid is None:
        v_scan_grid = np.arange(-250.0, 251.0, 10.0)

    dlam_med = float(np.median(np.abs(np.diff(lam_um))))
    dv_pix = C_KMS * dlam_med / lam0
    sig_v = max(52.0, 1.15 * dv_pix)

    fwhm_arc = psf_fwhm_arcsec(lam0)
    sig_pix = (fwhm_arc / 2.3548) / pix_scale
    kr = max(2, int(math.ceil(3.0 * sig_pix)))
    ky, kx = np.mgrid[-kr : kr + 1, -kr : kr + 1]
    kern = np.exp(-0.5 * (kx**2 + ky**2) / (sig_pix**2))

    # Sample independent non-overlapping continuum velocities from whichever continuum sides are populated!
    v_min_c, v_max_c = float(v_kms[cont_idx].min()), float(v_kms[cont_idx].max())
    c_left = (
        np.arange(max(v_min_c + 250.0, -5000.0), -600.0, 260.0)
        if v_min_c < -900.0
        else np.array([])
    )
    c_right = (
        np.arange(650.0, min(v_max_c - 250.0, 5000.0), 260.0)
        if v_max_c > 900.0
        else np.array([])
    )
    v_cont_samples = np.concatenate([c_left, c_right])

    def spectral(v):
        w = np.exp(-0.5 * ((v_kms[None, :] - v[:, None]) / sig_v) ** 2)
        w[w <= 0.05] = 0
        return w

    wc = spectral(v_cont_samples)
    wc = wc[(wc > 0).sum(1) >= 2]
    wv = spectral(v_scan_grid)
    wv[(wv > 0).sum(1) < 2] = 0
    S_cube, V_maps, C_stack = yield ("mf", out_cube, kern, np.vstack([wv, wc]), len(wv))
    with np.errstate(all="ignore"):
        spec_mad_map = 1.4826 * median(
            np.abs(C_stack - median(C_stack, axis=0, keepdims=True)), axis=0
        )

    psf_area_pix = float(np.sum(kern))
    return {
        "cx": float(cx),
        "cy": float(cy),
        "star_ap_flux": float(star_ap_flux),
        "star_line_ew": float(star_line_ew),
        "pix_scale": float(pix_scale),
        "fwhm_arcsec": float(fwhm_arc),
        "psf_area_pix": float(psf_area_pix),
        "dv_pix": float(dv_pix),
        "sig_v": float(sig_v),
        "v_kms": v_kms,
        "v_scan_grid": v_scan_grid,
        "V_maps": V_maps,
        "C_stack": C_stack,
        "spec_mad_map": spec_mad_map,
        "S_cube": S_cube,
    }


def reference_radial(nod_results):
    n_nod = len(nod_results)
    pix_scale = nod_results[0]["pix_scale"]
    fwhm_arc = nod_results[0]["fwhm_arcsec"]
    _nv, gsize, _ = nod_results[0]["V_maps"].shape
    hc = gsize // 2
    gy, gx = np.mgrid[0:gsize, 0:gsize]
    dx_arc = (gx - hc) * pix_scale
    dy_arc = (gy - hc) * pix_scale
    rr_arc = np.hypot(dx_arc, dy_arc)

    V_all = np.array([nr["V_maps"] for nr in nod_results])  # (n_nod, nv, g, g)
    S_mad_all = np.array([nr["spec_mad_map"] for nr in nod_results])  # (n_nod, g, g)
    C_all = [nr["C_stack"] for nr in nod_results]
    n_cmin = min(c.shape[0] for c in C_all)
    C_arr = np.array([c[:n_cmin] for c in C_all])  # (n_nod, n_cmin, g, g)

    # 1. Per-nod radial + spectral noise maps
    r_edges = np.arange(0.10, 1.46, 0.10)
    sigma_nod = np.full((n_nod, gsize, gsize), np.nan, dtype=np.float64)
    for n in range(n_nod):
        for r0, r1 in zip(r_edges[:-1], r_edges[1:]):
            ann = (rr_arc >= max(0.10, r0 - 0.05)) & (rr_arc <= r1 + 0.05)
            vals = C_arr[n][:, ann]
            fin = vals[np.isfinite(vals)]
            if len(fin) < 20:
                continue
            az_mad = float(1.4826 * np.median(np.abs(fin - np.median(fin))))
            r_mid = 0.5 * (r0 + r1)
            n_res = max(2.0, 2.0 * math.pi * r_mid / fwhm_arc)
            t_corr = math.sqrt(1.0 + 1.0 / n_res)
            in_bin = (rr_arc >= r0) & (rr_arc < r1)
            local_sig = (
                np.maximum(
                    az_mad, np.where(np.isfinite(S_mad_all[n]), S_mad_all[n], az_mad)
                )
                * t_corr
            )
            sigma_nod[n, in_bin] = local_sig[in_bin]

    with np.errstate(all="ignore"):
        snr_nod_raw = V_all / sigma_nod[:, None, :, :]
    return snr_nod_raw


def host(x):
    return x if isinstance(x, np.ndarray) else x.get()


def kl_basis(jobs, backend):
    """Right singular modes via the smaller temporal covariance, padded per batch."""
    xp = array_module(backend)
    m = len(jobs)
    t = max(j[1].shape[0] for j in jobs)
    p = max(j[1].shape[1] for j in jobs)
    k = max(j[2] for j in jobs)
    a = np.zeros((m, t, p))
    for i, (_, x, _) in enumerate(jobs):
        a[i, : len(x), : x.shape[1]] = x
    if backend == "cpu":
        g = np.empty((m, t, t))
        fn = library("cube.cpp").covariance
        fn.restype = None
        fn(m, t, p, ct.c_void_p(a.ctypes.data), ct.c_void_p(g.ctypes.data))
    else:
        a = xp.asarray(a, dtype=xp.float64)
        g = a @ a.transpose(0, 2, 1)
    # Use per-matrix divide-and-conquer for large covariances.
    e, u = zip(*(xp.linalg.eigh(mat) for mat in g))
    e = xp.stack(e)
    u = xp.stack(u)
    v = u[:, :, -k:].transpose(0, 2, 1) @ a
    v = host(v / xp.sqrt(xp.maximum(e[:, -k:, None], 1.0e-30)))[:, ::-1]
    eig = host(e)
    result = []
    for i, (_, x, r) in enumerate(jobs):
        # A degenerate truncation boundary cannot be resolved from X X^T.
        if (
            not np.isfinite(eig[i]).all()
            or eig[i, -r] - eig[i, -r - 1] <= 1e-10 * eig[i, -1]
        ):
            result.append(np.linalg.svd(x, full_matrices=False)[2][:r])
        else:
            result.append(v[i, :r, : x.shape[1]])
    return result


def matched(jobs, backend):
    """Batched separable masked PSF filter and all velocity/continuum tests."""
    xp = array_module(backend)
    a = xp.asarray(np.stack([j[1] for j in jobs]))
    m, z, h, w = a.shape
    ker = jobs[0][2]
    r = len(ker) // 2
    dist = np.abs(np.subtract.outer(np.arange(h), np.arange(h)))
    mat = xp.asarray(np.where(dist <= r, ker[r, r + np.minimum(dist, r)], 0.0))
    fin = xp.isfinite(a)
    num = mat @ xp.where(fin, a, 0.0) @ mat
    den = (mat**2) @ fin.astype(float) @ (mat**2)
    good = (
        fin & (den > 0.35 * (ker**2).sum()) & (fin.sum((-2, -1), keepdims=True) >= 16)
    )
    s = xp.where(good, num / xp.maximum(den, 1e-30), xp.nan)
    weights = xp.asarray(np.stack([j[3] for j in jobs]))
    num = weights @ xp.where(good, s, 0.0).reshape(m, z, -1)
    den = weights**2 @ good.astype(float).reshape(m, z, -1)
    maps = host(
        xp.where(
            den > 0.35 * (weights**2).sum(-1, keepdims=True),
            num / xp.maximum(den, 1e-30),
            xp.nan,
        )
    ).reshape(m, -1, h, w)
    return [
        (
            sl,
            row[: j[4]],
            row[j[4] :] if len(row) > j[4] else np.full((1, h, w), np.nan),
        )
        for sl, row, j in zip(host(s), maps, jobs)
    ]


def radial(nods, backend):
    """Radial plus spectral MAD normalization, all nods, all velocities."""
    xp = array_module(backend)
    v = xp.asarray(np.stack([n["V_maps"] for n in nods]))
    c = xp.asarray(np.stack([n["C_stack"] for n in nods]))
    mad = xp.asarray(np.stack([n["spec_mad_map"] for n in nods]))
    h = v.shape[-1]
    pix = nods[0]["pix_scale"]
    fwhm = nods[0]["fwhm_arcsec"]
    y, x = (np.indices((h, h)) - h // 2) * pix
    rr = np.hypot(x, y).ravel()
    edges = np.arange(0.1, 1.46, 0.1)
    ann = [
        np.flatnonzero((rr >= max(0.1, l - 0.05)) & (rr <= u + 0.05))
        for l, u in zip(edges, edges[1:])
    ]
    idx = np.stack(
        [np.pad(q, (0, max(map(len, ann)) - len(q)), constant_values=-1) for q in ann]
    )
    vals = c.reshape(len(c), c.shape[1], -1)[:, :, xp.asarray(idx)]
    vals = (
        xp.where(xp.asarray(idx) >= 0, vals, xp.nan)
        .transpose(0, 2, 1, 3)
        .reshape(len(c), len(ann), -1)
    )
    med = xp.nanmedian(vals, axis=-1, keepdims=True)
    az = 1.4826 * xp.nanmedian(abs(vals - med), axis=-1)
    az = xp.where(xp.isfinite(vals).sum(-1) >= 20, az, xp.nan)
    corr = np.sqrt(1 + 1 / np.maximum(2.0, np.pi * (edges[1:] + edges[:-1]) / fwhm))
    b = np.searchsorted(edges, rr, side="right") - 1
    valid = xp.asarray(((b >= 0) & (b < len(ann))).reshape(h, h))
    b = xp.asarray(b.clip(0, len(ann) - 1).reshape(h, h))
    floor = az[:, b]
    sigma = (
        xp.maximum(floor, xp.where(xp.isfinite(mad), mad, floor)) * xp.asarray(corr)[b]
    )
    return host(v / xp.where(valid, sigma, xp.nan)[:, None])


def run_batch(inputs, backend="auto", **kwargs):
    """One instrument, same spectral grid, pixel scale and line per batch.
    inputs are tuples (cube, dq, wavelength_um, line_um, pixel_arcsec).
    Returns accepted nod dictionaries, radial SNR and original accepted indices.
    """
    return _run_batch(inputs, backend, **kwargs)


def _run_batch(inputs, backend, **kwargs):
    backend = resolve("cube.cpp", backend)
    native = backend != "numpy" and _has_medians()
    if not inputs:
        raise ValueError("empty batch")
    for a in inputs:
        if not np.array_equal(a[2], inputs[0][2]) or a[3:] != inputs[0][3:]:
            raise ValueError("group by wavelength grid/line/scale")
    gen = [_nod(*a, native=native, **kwargs) for a in inputs]
    pending = dict.fromkeys(range(len(gen)))
    out = {}
    while pending:
        groups = {"kl": [], "mf": []}
        for i, value in pending.items():
            try:
                job = gen[i].send(value)
                groups[job[0]].append((i, job))
            except StopIteration as stop:
                if stop.value is not None:
                    out[i] = stop.value
        pending = {}
        for kind, group in groups.items():
            if not group:
                continue
            ids, jobs = zip(*group)
            res = kl_basis(jobs, backend) if kind == "kl" else matched(jobs, backend)
            pending.update(zip(ids, res))
    ids = sorted(out)
    nods = [out[i] for i in ids]
    return nods, radial(nods, backend) if ids else None, ids


def _has_medians():
    try:
        library("cube.cpp")
    except Exception:
        return False
    return True
