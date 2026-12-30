"""Independent scalar and NumPy reference calculations for imaging tests."""

import math

import numpy as np
from scipy.ndimage import convolve1d

N_TH = 90
N_R = 128
R_MIN_RSUN = 4.0
R_MAX_RSUN = 17.6
DR_RSUN = (R_MAX_RSUN - R_MIN_RSUN) / (N_R - 1)  # 0.1070866 R_sun
DTH_DEG = 360.0 / N_TH  # 4.0 deg

# Frozen Expanding-Arc Kernel Parameters
KERNEL_PARAMS = {
    "r_min": R_MIN_RSUN,
    "inv_dr": 1.0 / DR_RSUN,
    "z_frame_cap": 4.5,
    "z_sec_cap": 3.5,
    "z_sec_min": 1.15,
    "pos_frame_thresh": 0.65,
    "min_fpos_arc": 0.55,
    "min_fpos_third": 0.35,
    "min_valid_frac": 0.70,
    "min_valid_frames": 3,
    "min_pos_frames": 3,
    "drop_top1_min": 4,
    "lookback_frames": 14,
    "max_lookback_hr": 3.75,
    "lead_offset_rsun": 2.80,
    "lead_weight": 0.70,
}


def get_sector_trig() -> tuple[np.ndarray, np.ndarray]:
    th_rad = np.deg2rad((np.arange(N_TH, dtype=np.float64) + 0.5) * DTH_DEG)
    return np.ascontiguousarray(np.cos(th_rad)), np.ascontiguousarray(np.sin(th_rad))


def reference_expanding_arc_full_fp64(
    psi: np.ndarray,  # [L, N_TH, N_R] float64
    phi: np.ndarray,  # [L, N_TH, N_R] float64
    dt_hr: np.ndarray,  # [L] float64
    cos_th: np.ndarray,  # [N_TH] float64
    sin_th: np.ndarray,  # [N_TH] float64
    hyp: np.ndarray,  # [K, 5] float64
    params: dict = KERNEL_PARAMS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact pure Python/NumPy FP64 reference implementation for <= 1e-12 parity verification."""
    L, nth, nr = psi.shape
    K = hyp.shape[0]
    r_min = float(params["r_min"])
    inv_dr = float(params["inv_dr"])
    z_fcap = float(params["z_frame_cap"])
    z_scap = float(params["z_sec_cap"])
    z_smin = float(params["z_sec_min"])
    pf_thr = float(params["pos_frame_thresh"])
    min_fpos_arc = float(params["min_fpos_arc"])
    min_fpos_third = float(params["min_fpos_third"])
    min_vfrac = float(params["min_valid_frac"])
    min_vf = int(params["min_valid_frames"])
    min_pf = int(params["min_pos_frames"])
    drop_min = int(params["drop_top1_min"])
    lead_off = float(params["lead_offset_rsun"])
    lead_w = float(params["lead_weight"])
    warcs = (30, 45, 60, 90)

    out_snr = np.zeros(K, dtype=np.float64)
    out_fpos = np.zeros(K, dtype=np.float64)
    out_warc = np.zeros(K, dtype=np.int32)
    out_th0 = np.full(K, -1, dtype=np.int32)

    for k in range(K):
        r_now, v_rph, a_rph2, ex, ey = hyp[k]
        v_sign = 1.0 if v_rph >= 0.0 else -1.0
        v_abs = abs(v_rph)

        s_c = np.zeros(nth, dtype=np.float64)
        s_dv = np.zeros(nth, dtype=np.uint8)
        s_pos = np.zeros(nth, dtype=np.uint8)

        for th in range(nth):
            r_ecc = ex * cos_th[th] + ey * sin_th[th]
            s_u = 0.0
            s_z = 0.0
            max1_u = -1e300
            max1_z = 0.0
            n_valid = 0
            n_pos = 0
            n_geom_in = 0
            n_below_occ = 0
            has_recent = False
            min_dt = 1e30
            max_dt = -1e30

            for l in range(L):
                dt = float(dt_hr[l])
                v_inst = v_rph + a_rph2 * dt
                if v_sign * v_inst < 0.25 * v_abs:
                    continue
                r_pos = r_now + r_ecc + v_rph * dt + 0.5 * a_rph2 * dt * dt
                rf = (r_pos - r_min) * inv_dr
                if rf < 0.0:
                    if v_rph > 0.0:
                        n_below_occ += 1
                    continue
                if rf > float(nr - 1):
                    if v_rph < 0.0:
                        n_below_occ += 1
                    continue
                n_geom_in += 1
                i = int(math.floor(rf))
                if i < 0:
                    i = 0
                if i > nr - 2:
                    i = nr - 2
                a = rf - float(i)
                z = float(phi[l, th, i]) * (1.0 - a) + float(phi[l, th, i + 1]) * a
                if z <= 1e-24:
                    continue
                u = float(psi[l, th, i]) * (1.0 - a) + float(psi[l, th, i + 1]) * a
                sz = math.sqrt(z)
                zf = u / sz

                r_ahead = r_pos + v_sign * lead_off
                rf_a = (r_ahead - r_min) * inv_dr
                if rf_a < 0.0:
                    rf_a = 0.0
                elif rf_a > float(nr - 1):
                    rf_a = float(nr - 1)
                if abs(rf_a - rf) >= 3.0:
                    ia = int(math.floor(rf_a))
                    if ia < 0:
                        ia = 0
                    if ia > nr - 2:
                        ia = nr - 2
                    aa = rf_a - float(ia)
                    za = (
                        float(phi[l, th, ia]) * (1.0 - aa)
                        + float(phi[l, th, ia + 1]) * aa
                    )
                    if za > 1e-24:
                        ua = (
                            float(psi[l, th, ia]) * (1.0 - aa)
                            + float(psi[l, th, ia + 1]) * aa
                        )
                        zfa = ua / math.sqrt(za)
                        if zfa > 0.0:
                            zf -= lead_w * zfa

                zf_cap = -z_fcap if zf < -z_fcap else (z_fcap if zf > z_fcap else zf)
                u_cap = zf_cap * sz

                s_u += u_cap
                s_z += z
                n_valid += 1
                if dt < min_dt:
                    min_dt = dt
                if dt > max_dt:
                    max_dt = dt
                if zf >= pf_thr:
                    n_pos += 1
                    if l >= L - 2:
                        has_recent = True
                if u_cap > max1_u:
                    max1_u = u_cap
                    max1_z = z

            req_vf = 2 if (n_geom_in == 2 and n_below_occ > 0) else min_vf
            req_pf = 2 if req_vf == 2 else min_pf

            if n_valid >= req_vf and s_z > 1e-24 and (max_dt - min_dt) >= 0.15:
                if n_valid >= drop_min and (s_z - max1_z) > 1e-24:
                    snr_sec = (s_u - max1_u) / math.sqrt(s_z - max1_z)
                else:
                    snr_sec = s_u / math.sqrt(s_z)
                s_dv[th] = 1
                abs_s = abs(snr_sec)
                soft_s = (
                    (1.0 if snr_sec >= 0.0 else -1.0)
                    * z_scap
                    * (abs_s / (abs_s + z_scap))
                )
                s_c[th] = 1.5 * soft_s
                s_pos[th] = (
                    1 if (n_pos >= req_pf and has_recent and snr_sec >= z_smin) else 0
                )

        g_snr = 0.0
        g_fpos = 0.0
        g_w = 0
        g_th0 = -1
        for th0 in range(nth):
            for W_arc in warcs:
                third = W_arc // 3
                sum_c = 0.0
                nv_tot = np_tot = 0
                nv0 = np0 = nv1 = np1 = nv2 = np2 = 0
                for j in range(W_arc):
                    idx = th0 + j
                    if idx >= nth:
                        idx -= nth
                    if s_dv[idx]:
                        sum_c += s_c[idx]
                        pv = int(s_pos[idx])
                        nv_tot += 1
                        np_tot += pv
                        if j < third:
                            nv0 += 1
                            np0 += pv
                        elif j < 2 * third:
                            nv1 += 1
                            np1 += pv
                        else:
                            nv2 += 1
                            np2 += pv
                if float(nv_tot) < min_vfrac * float(W_arc):
                    continue
                fpos = float(np_tot) / float(nv_tot)
                if fpos < min_fpos_arc:
                    continue
                if nv0 >= 4 and float(np0) < min_fpos_third * float(nv0):
                    continue
                if nv1 >= 4 and float(np1) < min_fpos_third * float(nv1):
                    continue
                if nv2 >= 4 and float(np2) < min_fpos_third * float(nv2):
                    continue
                arc_snr = sum_c / math.sqrt(float(nv_tot))
                if arc_snr > g_snr:
                    g_snr = arc_snr
                    g_fpos = fpos
                    g_w = W_arc
                    g_th0 = th0
        out_snr[k] = g_snr
        out_fpos[k] = g_fpos
        out_warc[k] = g_w
        out_th0[k] = g_th0

    return out_snr, out_fpos, out_warc, out_th0


def reference_kepler_stack_full_fp64(
    psi: np.ndarray,
    phi: np.ndarray,
    offsets: np.ndarray,
    min_valid: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact pure Python/NumPy/SciPy FP64 reference implementation matching CUDA & C++17 to <= 1e-12."""
    psi = np.asarray(psi, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    T, H, W = psi.shape
    K = offsets.shape[0]
    half = T // 2

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    out_raw = np.zeros((K, H, W), dtype=np.float64)
    out_trim2 = np.zeros((K, H, W), dtype=np.float64)
    out_nvalid = np.zeros((K, H, W), dtype=np.int32)
    out_halfmin = np.zeros((K, H, W), dtype=np.float64)

    for k in range(K):
        s = np.zeros((H, W), dtype=np.float64)
        f = np.zeros((H, W), dtype=np.float64)
        s1 = np.zeros((H, W), dtype=np.float64)
        f1 = np.zeros((H, W), dtype=np.float64)
        s2 = np.zeros((H, W), dtype=np.float64)
        f2 = np.zeros((H, W), dtype=np.float64)
        max1_u = np.full((H, W), -1e300, dtype=np.float64)
        max1_z = np.zeros((H, W), dtype=np.float64)
        max2_u = np.full((H, W), -1e300, dtype=np.float64)
        max2_z = np.zeros((H, W), dtype=np.float64)
        nvalid = np.zeros((H, W), dtype=np.int32)

        for t in range(T):
            xt = xx + offsets[k, t, 0]
            yt = yy + offsets[k, t, 1]
            inb = (xt >= 0.0) & (xt <= W - 1.0) & (yt >= 0.0) & (yt <= H - 1.0)
            ix = np.clip(np.floor(xt).astype(np.int64), 0, W - 2)
            iy = np.clip(np.floor(yt).astype(np.int64), 0, H - 2)
            a = xt - ix
            b = yt - iy

            p_z = phi[t]
            z = (
                p_z[iy, ix] * (1.0 - b) * (1.0 - a)
                + p_z[iy, ix + 1] * (1.0 - b) * a
                + p_z[iy + 1, ix] * b * (1.0 - a)
                + p_z[iy + 1, ix + 1] * b * a
            )
            valid = inb & (z > 0.0)

            p_u = psi[t]
            u = (
                p_u[iy, ix] * (1.0 - b) * (1.0 - a)
                + p_u[iy, ix + 1] * (1.0 - b) * a
                + p_u[iy + 1, ix] * b * (1.0 - a)
                + p_u[iy + 1, ix + 1] * b * a
            )

            s = np.where(valid, s + u, s)
            f = np.where(valid, f + z, f)
            nvalid = np.where(valid, nvalid + 1, nvalid)
            if t < half:
                s1 = np.where(valid, s1 + u, s1)
                f1 = np.where(valid, f1 + z, f1)
            else:
                s2 = np.where(valid, s2 + u, s2)
                f2 = np.where(valid, f2 + z, f2)

            gt1 = valid & (u > max1_u)
            gt2 = valid & (~gt1) & (u > max2_u)
            max2_u = np.where(gt1, max1_u, np.where(gt2, u, max2_u))
            max2_z = np.where(gt1, max1_z, np.where(gt2, z, max2_z))
            max1_u = np.where(gt1, u, max1_u)
            max1_z = np.where(gt1, z, max1_z)

        out_nvalid[k] = nvalid
        ok = (nvalid >= min_valid) & (f > 0.0)
        out_raw[k] = np.where(ok, s / np.sqrt(np.maximum(f, 1e-300)), 0.0)
        f_t2 = f - max1_z - max2_z
        ok2 = ok & (nvalid >= min_valid + 2) & (f_t2 > 1e-30)
        np.divide(
            s - max1_u - max2_u,
            np.sqrt(np.maximum(f_t2, 0.0)),
            out=out_trim2[k],
            where=ok2,
        )
        snr1 = np.where(f1 > 1e-30, s1 / np.sqrt(np.maximum(f1, 1e-300)), 0.0)
        snr2 = np.where(f2 > 1e-30, s2 / np.sqrt(np.maximum(f2, 1e-300)), 0.0)
        out_halfmin[k] = np.where(ok, np.minimum(snr1, snr2), 0.0)

    return out_raw, out_trim2, out_nvalid, out_halfmin


N_AZ = 32
N_STEPS = 16
RADII = np.array(
    [
        1.0,
        2.0,
        3.0,
        4.0,
        6.0,
        8.0,
        12.0,
        16.0,
        20.0,
        24.0,
        32.0,
        40.0,
        48.0,
        64.0,
        80.0,
        96.0,
    ],
    dtype=np.float64,
)
MIP_LVL = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3]
PIT_RADII = [3.0, 4.5, 7.0, 10.0, 15.0, 22.0, 32.0, 45.0]
PIT_MIP = [0, 0, 0, 0, 1, 1, 2, 2]
N_PIT_AZ = 16

CHANNELS = (
    "svf",
    "pos_open",
    "neg_open",
    "lrm",
    "slope",
    "pit_score",
    "pit_depth",
    "pit_radius_m",
    "pit_dd_ratio",
    "pit_wall_frac",
    "pit_rim_lip",
)


def _build_mip_py(dem: np.ndarray):
    z0 = np.asarray(dem, dtype=np.float64)
    v0 = np.isfinite(z0) & (z0 > -50000.0) & (z0 < 50000.0)
    d0 = np.where(v0, z0, 0.0)
    data = [d0]
    valid = [v0.astype(np.uint8)]
    for _ in range(1, 4):
        prev = data[-1]
        pval = valid[-1]
        ph, pw = prev.shape
        ch, cw = (ph + 1) // 2, (pw + 1) // 2
        cur = np.zeros((ch, cw), dtype=np.float64)
        cval = np.zeros((ch, cw), dtype=np.uint8)
        s = np.zeros((ch, cw), dtype=np.float64)
        c = np.zeros((ch, cw), dtype=np.int32)
        for dy in (0, 1):
            ys = np.arange(dy, ph, 2)
            for dx in (0, 1):
                xs = np.arange(dx, pw, 2)
                sub_v = pval[np.ix_(ys, xs)]
                sub_d = prev[np.ix_(ys, xs)]
                s[: len(ys), : len(xs)] += np.where(sub_v > 0, sub_d, 0.0)
                c[: len(ys), : len(xs)] += sub_v > 0
        ok = c > 0
        cur[ok] = s[ok] / c[ok]
        cval[ok] = 1
        data.append(cur)
        valid.append(cval)
    return data, valid


def _sample_mip_py(data, valid, lvl: int, gx: np.ndarray, gy: np.ndarray):
    scale = float(1 << lvl)
    fx = (gx + 0.5) / scale - 0.5
    fy = (gy + 0.5) / scale - 0.5
    H, W = data[lvl].shape
    inb = (fx >= 0.0) & (fy >= 0.0) & (fx <= W - 1) & (fy <= H - 1)
    fxc = np.clip(fx, 0.0, W - 1.0)
    fyc = np.clip(fy, 0.0, H - 1.0)
    x0 = np.floor(fxc).astype(np.int64)
    y0 = np.floor(fyc).astype(np.int64)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    tx = fxc - x0
    ty = fyc - y0
    d = data[lvl]
    v = valid[lvl]
    ok = inb & (v[y0, x0] > 0) & (v[y0, x1] > 0) & (v[y1, x0] > 0) & (v[y1, x1] > 0)
    v0 = d[y0, x0] * (1.0 - tx) + d[y0, x1] * tx
    v1 = d[y1, x0] * (1.0 - tx) + d[y1, x1] * tx
    val = v0 * (1.0 - ty) + v1 * ty
    return val, ok


def run_lunar_pit_python_reference(
    dem: np.ndarray,
    pixel_size: float = 2.0,
    lrm_sigma: float = 25.0,
) -> dict[str, np.ndarray]:
    H, W = dem.shape
    data, valid = _build_mip_py(dem)
    z0 = data[0]
    v0 = valid[0] > 0

    # 1. Separable Gaussian LRM
    radius = max(1, int(math.ceil(lrm_sigma * 3.0)))
    xs_k = np.arange(-radius, radius + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (xs_k / lrm_sigma) ** 2)
    kern /= kern.sum()
    zv = np.where(v0, z0, 0.0)
    wv = v0.astype(np.float64)
    tmp_v = np.where(v0, convolve1d(zv, kern, axis=1, mode="constant", cval=0.0), 0.0)
    tmp_w = np.where(v0, convolve1d(wv, kern, axis=1, mode="constant", cval=0.0), 0.0)
    sm_v = convolve1d(tmp_v, kern, axis=0, mode="constant", cval=0.0)
    sm_w = convolve1d(tmp_w, kern, axis=0, mode="constant", cval=0.0)
    lrm = np.where(
        v0 & (sm_w > 1e-12), z0 - sm_v / np.where(sm_w > 1e-12, sm_w, 1.0), 0.0
    )

    # 2. Horn 3x3 Slope
    slope = np.zeros((H, W), dtype=np.float64)
    if H > 2 and W > 2:
        ok3 = (
            v0[:-2, :-2]
            & v0[:-2, 1:-1]
            & v0[:-2, 2:]
            & v0[1:-1, :-2]
            & v0[1:-1, 1:-1]
            & v0[1:-1, 2:]
            & v0[2:, :-2]
            & v0[2:, 1:-1]
            & v0[2:, 2:]
        )
        dzdx = (
            (z0[:-2, 2:] + 2.0 * z0[1:-1, 2:] + z0[2:, 2:])
            - (z0[:-2, :-2] + 2.0 * z0[1:-1, :-2] + z0[2:, :-2])
        ) / (8.0 * pixel_size)
        dzdy = (
            (z0[2:, :-2] + 2.0 * z0[2:, 1:-1] + z0[2:, 2:])
            - (z0[:-2, :-2] + 2.0 * z0[:-2, 1:-1] + z0[:-2, 2:])
        ) / (8.0 * pixel_size)
        slope[1:-1, 1:-1] = np.where(
            ok3, np.arctan(np.sqrt(dzdx * dzdx + dzdy * dzdy)), 0.0
        )

    # 3. 32-azimuth mip-pyramid SVF + Openness
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    svf_sum = np.zeros((H, W), dtype=np.float64)
    pos_sum = np.zeros((H, W), dtype=np.float64)
    neg_sum = np.zeros((H, W), dtype=np.float64)
    valid_az = np.zeros((H, W), dtype=np.int32)
    half_pi = 0.5 * math.pi

    for a in range(N_AZ):
        th = (2.0 * math.pi * a) / N_AZ
        dx, dy = math.cos(th), math.sin(th)
        max_up = np.full((H, W), -1e30, dtype=np.float64)
        max_dn = np.full((H, W), -1e30, dtype=np.float64)
        any_s = np.zeros((H, W), dtype=bool)
        for k in range(N_STEPS):
            r = RADII[k]
            zv_s, ok = _sample_mip_py(data, valid, MIP_LVL[k], xx + dx * r, yy + dy * r)
            inv_r = 1.0 / (r * pixel_size)
            up = (zv_s - z0) * inv_r
            dn = (z0 - zv_s) * inv_r
            use = ok & v0
            max_up = np.where(use & (up > max_up), up, max_up)
            max_dn = np.where(use & (dn > max_dn), dn, max_dn)
            any_s |= use
        ang_up = np.arctan(np.where(any_s, max_up, 0.0))
        ang_dn = np.arctan(np.where(any_s, max_dn, 0.0))
        clamped_up = np.maximum(ang_up, 0.0)
        svf_sum += np.where(any_s, 1.0 - np.sin(clamped_up), 0.0)
        pos_sum += np.where(any_s, half_pi - ang_up, 0.0)
        neg_sum += np.where(any_s, half_pi - ang_dn, 0.0)
        valid_az += any_s.astype(np.int32)

    has_az = v0 & (valid_az > 0)
    inv_az = np.where(has_az, 1.0 / np.maximum(valid_az, 1), 0.0)
    svf = np.where(v0, np.where(has_az, svf_sum * inv_az, 1.0), 0.0)
    pos_open = np.where(v0, np.where(has_az, pos_sum * inv_az, half_pi), 0.0)
    neg_open = np.where(v0, np.where(has_az, neg_sum * inv_az, half_pi), 0.0)

    # 4. Multi-scale ring_pit_matched_cuda reference
    sky_occ = np.maximum(0.0, 1.0 - svf)
    best_score = np.zeros((H, W), dtype=np.float64)
    best_depth = np.zeros((H, W), dtype=np.float64)
    best_rad = np.zeros((H, W), dtype=np.float64)
    best_dd = np.zeros((H, W), dtype=np.float64)
    best_wfrac = np.zeros((H, W), dtype=np.float64)
    best_lip = np.zeros((H, W), dtype=np.float64)

    for ri, r in enumerate(PIT_RADII):
        ml = PIT_MIP[ri]
        r_in = 0.35 * r
        zi0, ok0 = _sample_mip_py(data, valid, ml, xx + r_in, yy)
        zi1, ok1 = _sample_mip_py(data, valid, ml, xx - r_in, yy)
        zi2, ok2 = _sample_mip_py(data, valid, ml, xx, yy + r_in)
        zi3, ok3 = _sample_mip_py(data, valid, ml, xx, yy - r_in)
        ok_all = v0 & (sky_occ > 0.02) & ok0 & ok1 & ok2 & ok3
        z_in_mean = 0.25 * (zi0 + zi1 + zi2 + zi3)
        z_floor = 0.5 * (z0 + z_in_mean)

        r_rim = 1.25 * r
        r_out = 1.85 * r
        z_rims = []
        z_rim_sum = np.zeros((H, W), dtype=np.float64)
        z_out_sum = np.zeros((H, W), dtype=np.float64)
        for a in range(N_PIT_AZ):
            th = (2.0 * math.pi * a) / N_PIT_AZ
            dx, dy = math.cos(th), math.sin(th)
            zr, okr = _sample_mip_py(data, valid, ml, xx + dx * r_rim, yy + dy * r_rim)
            zo, oko = _sample_mip_py(data, valid, ml, xx + dx * r_out, yy + dy * r_out)
            ok_all &= okr & oko
            z_rims.append(zr)
            z_rim_sum += zr
            z_out_sum += zo

        z_rim_mean = z_rim_sum / float(N_PIT_AZ)
        z_out_mean = z_out_sum / float(N_PIT_AZ)
        depth = z_rim_mean - z_floor
        ok_all &= (depth >= 2.0) & ((z_rim_mean - z_in_mean) >= 0.40 * depth)

        dz_min = np.full((H, W), 1e30, dtype=np.float64)
        cnt_wall = np.zeros((H, W), dtype=np.int32)
        rim_var = np.zeros((H, W), dtype=np.float64)
        for zr in z_rims:
            dza = zr - z_floor
            dz_min = np.minimum(dz_min, dza)
            cnt_wall += (dza >= 0.55 * depth).astype(np.int32)
            diff = zr - z_rim_mean
            rim_var += diff * diff
        ok_all &= dz_min > 0.0

        rim_rms = np.sqrt(rim_var / float(N_PIT_AZ))
        wall_frac = cnt_wall / float(N_PIT_AZ)
        rad_m = r * pixel_size
        dd = depth / (2.0 * rad_m)
        safe_d = np.where(ok_all, depth, 1.0)
        sym_w = np.clip(dz_min / (0.50 * safe_d), 0.0, 1.0)
        plateau_w = np.clip((z_out_mean - z_floor) / (0.75 * safe_d), 0.0, 1.0)
        flat_w = np.exp(-(rim_rms / (safe_d + 1.0)) * 1.2)
        depth_w = np.sqrt(np.minimum(np.maximum(safe_d, 0.0), 40.0) / 8.0)

        score = np.where(
            ok_all,
            (dd / 0.20)
            * (sky_occ / 0.25)
            * wall_frac
            * sym_w
            * plateau_w
            * flat_w
            * depth_w,
            0.0,
        )
        lip = np.where(ok_all, (z_rim_mean - z_out_mean) / safe_d, 0.0)

        better = score > best_score
        best_score = np.where(better, score, best_score)
        best_depth = np.where(better, depth, best_depth)
        best_rad = np.where(better, rad_m, best_rad)
        best_dd = np.where(better, dd, best_dd)
        best_wfrac = np.where(better, wall_frac, best_wfrac)
        best_lip = np.where(better, lip, best_lip)

    return {
        "svf": svf,
        "pos_open": pos_open,
        "neg_open": neg_open,
        "lrm": lrm,
        "slope": slope,
        "pit_score": best_score,
        "pit_depth": best_depth,
        "pit_radius_m": best_rad,
        "pit_dd_ratio": best_dd,
        "pit_wall_frac": best_wfrac,
        "pit_rim_lip": best_lip,
    }
