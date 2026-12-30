from __future__ import annotations

import math
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch

from .sed import SMOOTH_GALAXY_SED_BASIS

# =============================================================================
# VARIANT 1A: PORTABLE VECTORIZED PYTORCH ANALYTIC-JACOBIAN LM (CUDA/MPS/CPU)
# =============================================================================


def _catmull_rom_psf_and_grad_torch(
    psf_2d: torch.Tensor,
    x_px: torch.Tensor,
    y_px: torch.Tensor,
    xx_g: torch.Tensor,
    yy_g: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Catmull-Rom (Keys a=-0.5) shifted PSF and analytic (dP/dx_k, dP/dy_k).
    psf_2d: (P, P), x_px/y_px: (B,), xx_g/yy_g: (H, W) centered coordinates.
    Returns (P, dP_dx, dP_dy) each of shape (B, H, W).
    """
    B = x_px.shape[0]
    P = psf_2d.shape[0]
    ph = P // 2
    H, W = xx_g.shape

    sx = xx_g.unsqueeze(0) - x_px.view(B, 1, 1) + float(ph)
    sy = yy_g.unsqueeze(0) - y_px.view(B, 1, 1) + float(ph)

    ix = torch.floor(sx).long()
    iy = torch.floor(sy).long()
    fx = sx - ix.float()
    fy = sy - iy.float()

    fx2 = fx * fx
    fx3 = fx2 * fx
    fy2 = fy * fy
    fy3 = fy2 * fy

    wx = (
        -0.5 * fx + fx2 - 0.5 * fx3,
        1.0 - 2.5 * fx2 + 1.5 * fx3,
        0.5 * fx + 2.0 * fx2 - 1.5 * fx3,
        -0.5 * fx2 + 0.5 * fx3,
    )
    dwx = (
        -0.5 + 2.0 * fx - 1.5 * fx2,
        -5.0 * fx + 4.5 * fx2,
        0.5 + 4.0 * fx - 4.5 * fx2,
        -fx + 1.5 * fx2,
    )
    wy = (
        -0.5 * fy + fy2 - 0.5 * fy3,
        1.0 - 2.5 * fy2 + 1.5 * fy3,
        0.5 * fy + 2.0 * fy2 - 1.5 * fy3,
        -0.5 * fy2 + 0.5 * fy3,
    )
    dwy = (
        -0.5 + 2.0 * fy - 1.5 * fy2,
        -5.0 * fy + 4.5 * fy2,
        0.5 + 4.0 * fy - 4.5 * fy2,
        -fy + 1.5 * fy2,
    )

    val = torch.zeros((B, H, W), device=psf_2d.device, dtype=psf_2d.dtype)
    dv_dx = torch.zeros_like(val)
    dv_dy = torch.zeros_like(val)

    for m in range(4):
        ry = iy + (m - 1)
        vy = (ry >= 0) & (ry < P)
        ry_c = ry.clamp(0, P - 1)
        row_v = torch.zeros_like(val)
        row_dx = torch.zeros_like(val)
        for n in range(4):
            rx = ix + (n - 1)
            vxy = vy & (rx >= 0) & (rx < P)
            rx_c = rx.clamp(0, P - 1)
            pix = torch.where(vxy, psf_2d[ry_c, rx_c], torch.zeros_like(val))
            row_v = row_v + pix * wx[n]
            row_dx = row_dx + pix * dwx[n]
        val = val + row_v * wy[m]
        dv_dx = dv_dx + row_dx * wy[m]
        dv_dy = dv_dy + row_v * dwy[m]

    pos = val > 0.0
    # dsx/dx_k = -1, dsy/dy_k = -1
    return (
        torch.where(pos, val, torch.zeros_like(val)),
        torch.where(pos, -dv_dx, torch.zeros_like(val)),
        torch.where(pos, -dv_dy, torch.zeros_like(val)),
    )


def _sersic_and_grad_torch(
    xh: torch.Tensor,
    yh: torch.Tensor,
    log_re: torch.Tensor,
    n_s: torch.Tensor,
    e1: torch.Tensor,
    e2: torch.Tensor,
    xx_g: torch.Tensor,
    yy_g: torch.Tensor,
) -> torch.Tensor:
    """Compute unit-normalized intrinsic elliptical Sersic and all 6 analytic derivatives.
    Returns tensor of shape (B, 7, H, W): [G, dG/dxh, dG/dyh, dG/dlog_re, dG/dns, dG/de1, dG/de2].
    """
    B = xh.shape[0]
    re = torch.exp(log_re.clamp(math.log(2.4), math.log(22.0))).view(B, 1, 1)
    ns = n_s.clamp(0.8, 4.0).view(B, 1, 1)
    bn = 1.9992 * ns - 0.3271

    en2 = e1 * e1 + e2 * e2 + 1e-6
    en = torch.sqrt(en2)
    th = torch.tanh(en)
    sech2 = 1.0 - th * th
    scale = 0.55 * th / en
    dscale_den = (
        0.55 * (sech2 * en - th) / (en2 * en)
    )  # d(scale)/d(en) / en actually -> multiply by e_i

    e1c = (e1 * scale).view(B, 1, 1)
    e2c = (e2 * scale).view(B, 1, 1)
    # 2x2 Jacobian of (e1c, e2c) w.r.t (e1, e2):
    de1c_de1 = (scale + e1 * e1 * dscale_den).view(B, 1, 1)
    de1c_de2 = (e1 * e2 * dscale_den).view(B, 1, 1)
    de2c_de1 = de1c_de2
    de2c_de2 = (scale + e2 * e2 * dscale_den).view(B, 1, 1)

    det_raw = 1.0 - e1c * e1c - e2c * e2c
    det_clamped = det_raw.clamp(min=0.25)
    det_active = (det_raw > 0.25).to(xh.dtype)
    D2 = 1.0 / det_clamped

    dx = xx_g.unsqueeze(0) - xh.view(B, 1, 1)
    dy = yy_g.unsqueeze(0) - yh.view(B, 1, 1)
    u = (1.0 - e1c) * dx - e2c * dy
    v = -e2c * dx + (1.0 + e1c) * dy
    uv2 = u * u + v * v
    r2 = uv2 * D2 + 0.25
    rell = torch.sqrt(r2)

    ratio_raw = rell / re
    ratio = ratio_raw.clamp(min=1e-4, max=50.0)
    r_act = ((ratio_raw >= 1e-4) & (ratio_raw <= 50.0)).to(xh.dtype)
    inv_ns = 1.0 / ns
    q = torch.pow(ratio, inv_ns)
    expo_raw = -bn * (q - 1.0)
    expo = expo_raw.clamp(min=-30.0, max=6.0)
    e_act = ((expo_raw >= -30.0) & (expo_raw <= 6.0)).to(xh.dtype)
    G0 = torch.exp(expo)

    # dG0/dE = G0 * e_act
    G0_e = G0 * e_act
    dE_dr2 = (-0.5 * bn * inv_ns * q / r2) * r_act
    G0_r2 = G0_e * dE_dr2

    dr2_dxh = -2.0 * D2 * (u * (1.0 - e1c) - v * e2c)
    dr2_dyh = -2.0 * D2 * (-u * e2c + v * (1.0 + e1c))
    dG0_dxh = G0_r2 * dr2_dxh
    dG0_dyh = G0_r2 * dr2_dyh

    dG0_dlre = G0_e * (bn * inv_ns * q * r_act)
    dG0_dns = G0_e * (
        -1.9992 * (q - 1.0) + bn * (inv_ns * inv_ns) * q * torch.log(ratio)
    )

    duv2_de1c = 2.0 * (-u * dx + v * dy)
    duv2_de2c = -2.0 * (u * dy + v * dx)
    dD2_de1c = 2.0 * e1c * D2 * D2 * det_active
    dD2_de2c = 2.0 * e2c * D2 * D2 * det_active
    dr2_de1c = duv2_de1c * D2 + uv2 * dD2_de1c
    dr2_de2c = duv2_de2c * D2 + uv2 * dD2_de2c

    dG0_de1c = G0_r2 * dr2_de1c
    dG0_de2c = G0_r2 * dr2_de2c
    dG0_de1 = dG0_de1c * de1c_de1 + dG0_de2c * de2c_de1
    dG0_de2 = dG0_de1c * de1c_de2 + dG0_de2c * de2c_de2

    Z = G0.sum(dim=(-2, -1), keepdim=True) + 1e-8
    invZ = 1.0 / Z
    G = G0 * invZ

    raw_derivs = [dG0_dxh, dG0_dyh, dG0_dlre, dG0_dns, dG0_de1, dG0_de2]
    out_list = [G]
    for dG0 in raw_derivs:
        s_d = dG0.sum(dim=(-2, -1), keepdim=True)
        out_list.append((dG0 - G * s_d) * invZ)
    return torch.stack(out_list, dim=1)  # (B, 7, H, W)


def _solve_batched_nnls_torch(
    G: torch.Tensor, c: torch.Tensor, n_iter: int = 80
) -> torch.Tensor:
    """Fast portable batched convex NNLS solver: min_{x >= 0} 0.5 x^T G x - c^T x
    using coordinate-wise Gauss-Seidel / accelerated projected Newton for tiny n=9 systems.
    Works identically on CUDA, MPS, and CPU!
    G: (M, K, K), c: (M, K). Returns x: (M, K) >= 0.
    """
    M, K, _ = G.shape
    diag = torch.diagonal(G, dim1=-2, dim2=-1).clamp(min=1e-12)  # (M, K)
    inv_diag = 1.0 / diag
    # Warm-start from unconstrained Cholesky clipped to >= 0
    G_reg = G + 1e-9 * torch.eye(K, device=G.device, dtype=G.dtype).unsqueeze(0)
    L, info = torch.linalg.cholesky_ex(G_reg)
    x = torch.cholesky_solve(c.unsqueeze(-1), L).squeeze(-1).clamp(min=0.0)
    # Exact sequential cyclic coordinate descent (guaranteed global optimum for SPD G!)
    for _ in range(n_iter):
        for j in range(K):
            r_j = c[:, j] - (G[:, j, :] * x).sum(dim=-1) + diag[:, j] * x[:, j]
            x[:, j] = (r_j * inv_diag[:, j]).clamp(min=0.0)
    return x


def solve_psf_sersic_pytorch_lm(
    data: Dict[str, Any],
    device_str: str = "cuda",
    n_lm_iters: int = 18,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    """Variant 1A: Portable Vectorized PyTorch Analytic-Jacobian Levenberg-Marquardt
    (VIS 2-PSF + Elliptical Sersic) + Batched GPU Coupled 3-Band Smooth-Deflector NISP NNLS."""
    if device_str == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif (
        device_str == "mps"
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    vis_np = data["vis"]
    rms_np = data["vis_rms"]
    y_np = data["Y"]
    j_np = data["J"]
    h_np = data["H"]
    psfs = data["psfs"]
    init_np = data["truth"]["init_theta"]
    sky_rms_nisp = data["sky_rms_nisp"]

    B, fit_sz, _ = vis_np.shape
    half = fit_sz // 2
    psf_sz = psfs["VIS"].shape[0]
    ph = psf_sz // 2

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    vis_t = torch.from_numpy(vis_np).to(device=device, dtype=dtype)
    rms_t = torch.from_numpy(rms_np).to(device=device, dtype=dtype)
    y_t = torch.from_numpy(y_np).to(device=device, dtype=dtype)
    j_t = torch.from_numpy(j_np).to(device=device, dtype=dtype)
    h_t = torch.from_numpy(h_np).to(device=device, dtype=dtype)

    yy_g, xx_g = torch.meshgrid(
        torch.arange(fit_sz, device=device, dtype=dtype) - half,
        torch.arange(fit_sz, device=device, dtype=dtype) - half,
        indexing="ij",
    )
    rr_g = torch.sqrt(xx_g * xx_g + yy_g * yy_g + 1e-12)
    fit_mask = (rr_g <= 38.5).unsqueeze(0).expand(B, -1, -1)
    var_eff = rms_t * rms_t + (0.04 * vis_t.clamp(min=0.0)).pow(2) + 1e-8
    inv_var = torch.where(fit_mask, 1.0 / var_eff, torch.zeros_like(var_eff))

    psf_vis_small = torch.from_numpy(psfs["VIS"]).to(device=device, dtype=dtype)
    psf_pad = np.zeros((fit_sz, fit_sz), dtype=np.float32)
    psf_pad[half - ph : half + ph + 1, half - ph : half + ph + 1] = psfs["VIS"]
    psf_vis_fft = torch.fft.rfft2(
        torch.fft.ifftshift(torch.from_numpy(psf_pad).to(device=device, dtype=dtype))
    )

    lb = torch.tensor(
        [-24, -24, -34, -34, 0.0, 0.0, -24, -24, math.log(2.4), 0.8, -0.55, -0.55, 0.0],
        device=device,
        dtype=dtype,
    )
    ub = torch.tensor(
        [24, 24, 34, 34, 1e4, 1e4, 24, 24, math.log(22.0), 4.0, 0.55, 0.55, 1e4],
        device=device,
        dtype=dtype,
    )

    theta = (
        torch.from_numpy(init_np.astype(np.float32))
        .to(device=device, dtype=dtype)
        .clamp(lb, ub)
    )
    lam = torch.full((B,), 1e-2, device=device, dtype=dtype)

    with torch.no_grad():

        def eval_model_and_jac(th):
            p1, dp1x, dp1y = _catmull_rom_psf_and_grad_torch(
                psf_vis_small, th[:, 0], th[:, 1], xx_g, yy_g
            )
            p2, dp2x, dp2y = _catmull_rom_psf_and_grad_torch(
                psf_vis_small, th[:, 2], th[:, 3], xx_g, yy_g
            )
            g_all = _sersic_and_grad_torch(
                th[:, 6], th[:, 7], th[:, 8], th[:, 9], th[:, 10], th[:, 11], xx_g, yy_g
            )
            g_conv_all = torch.fft.irfft2(
                torch.fft.rfft2(g_all) * psf_vis_fft.view(1, 1, fit_sz, -1),
                s=(fit_sz, fit_sz),
            )
            g_c = g_conv_all[:, 0].clamp(min=0.0)
            g_pos = (g_conv_all[:, 0] > 0.0).to(dtype)

            f1 = th[:, 4].view(B, 1, 1)
            f2 = th[:, 5].view(B, 1, 1)
            fh = th[:, 12].view(B, 1, 1)
            mod = f1 * p1 + f2 * p2 + fh * g_c
            resid = vis_t - mod
            chi2 = (resid * resid * inv_var).sum(dim=(-2, -1))

            # Stack 13 Jacobian columns: (B, 13, N_pix)
            J = torch.stack(
                [
                    f1 * dp1x,
                    f1 * dp1y,
                    f2 * dp2x,
                    f2 * dp2y,
                    p1,
                    p2,
                    fh * g_conv_all[:, 1] * g_pos,
                    fh * g_conv_all[:, 2] * g_pos,
                    fh * g_conv_all[:, 3] * g_pos,
                    fh * g_conv_all[:, 4] * g_pos,
                    fh * g_conv_all[:, 5] * g_pos,
                    fh * g_conv_all[:, 6] * g_pos,
                    g_c,
                ],
                dim=1,
            ).reshape(B, 13, -1)
            return chi2, resid.reshape(B, -1), J

        def eval_chi2_only(th):
            p1, _, _ = _catmull_rom_psf_and_grad_torch(
                psf_vis_small, th[:, 0], th[:, 1], xx_g, yy_g
            )
            p2, _, _ = _catmull_rom_psf_and_grad_torch(
                psf_vis_small, th[:, 2], th[:, 3], xx_g, yy_g
            )
            # Intrinsic Sersic only
            re = torch.exp(th[:, 8].clamp(math.log(2.4), math.log(22.0))).view(B, 1, 1)
            ns = th[:, 9].clamp(0.8, 4.0).view(B, 1, 1)
            bn = 1.9992 * ns - 0.3271
            e1, e2 = th[:, 10], th[:, 11]
            en = torch.sqrt(e1 * e1 + e2 * e2 + 1e-6)
            sc = 0.55 * torch.tanh(en) / en
            e1c, e2c = (e1 * sc).view(B, 1, 1), (e2 * sc).view(B, 1, 1)
            D2 = 1.0 / (1.0 - e1c * e1c - e2c * e2c).clamp(min=0.25)
            dx = xx_g.unsqueeze(0) - th[:, 6].view(B, 1, 1)
            dy = yy_g.unsqueeze(0) - th[:, 7].view(B, 1, 1)
            u = (1.0 - e1c) * dx - e2c * dy
            v = -e2c * dx + (1.0 + e1c) * dy
            rell = torch.sqrt((u * u + v * v) * D2 + 0.25)
            ratio = (rell / re).clamp(min=1e-4, max=50.0)
            G0 = torch.exp(
                (-bn * (torch.pow(ratio, 1.0 / ns) - 1.0)).clamp(min=-30.0, max=6.0)
            )
            G = G0 / (G0.sum(dim=(-2, -1), keepdim=True) + 1e-8)
            g_c = torch.fft.irfft2(
                torch.fft.rfft2(G) * psf_vis_fft.unsqueeze(0), s=(fit_sz, fit_sz)
            ).clamp(min=0.0)
            mod = (
                th[:, 4].view(B, 1, 1) * p1
                + th[:, 5].view(B, 1, 1) * p2
                + th[:, 12].view(B, 1, 1) * g_c
            )
            r = vis_t - mod
            return (r * r * inv_var).sum(dim=(-2, -1))

        iv_flat = inv_var.reshape(B, 1, -1)
        eye13 = torch.eye(
            13,
            device=device,
            dtype=torch.float64 if device.type != "mps" else torch.float32,
        ).unsqueeze(0)
        sol_dtype = torch.float64 if device.type != "mps" else torch.float32

        chi2, resid_f, J = eval_model_and_jac(theta)
        for _ in range(n_lm_iters):
            JW = J * iv_flat
            H = torch.bmm(JW, J.transpose(1, 2)).to(sol_dtype)
            g = torch.bmm(JW, resid_f.unsqueeze(-1)).squeeze(-1).to(sol_dtype)
            diag_H = torch.diagonal(H, dim1=-2, dim2=-1).clamp(min=1e-6)
            A = H + (
                lam.to(sol_dtype).view(B, 1, 1) * torch.diag_embed(diag_H)
                + 1e-6 * eye13
            )
            L, _ = torch.linalg.cholesky_ex(A)
            delta = torch.cholesky_solve(g.unsqueeze(-1), L).squeeze(-1).to(dtype)
            delta = torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta))
            theta_try = (theta + delta).clamp(lb, ub)
            chi2_try = eval_chi2_only(theta_try)
            acc = chi2_try < chi2
            theta = torch.where(acc.unsqueeze(-1), theta_try, theta)
            chi2 = torch.where(acc, chi2_try, chi2)
            lam = torch.where(
                acc, (lam * 0.3).clamp(min=1e-6), (lam * 5.0).clamp(max=1e5)
            )
            if acc.any():
                chi2, resid_f, J = eval_model_and_jac(theta)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_vis = time.perf_counter() - t0

        # ===== BATCHED COUPLED 3-BAND NISP (Y+J+H) SMOOTH-DEFLECTOR NNLS ON GPU/MPS =====
        g_all_final = _sersic_and_grad_torch(
            theta[:, 6],
            theta[:, 7],
            theta[:, 8],
            theta[:, 9],
            theta[:, 10],
            theta[:, 11],
            xx_g,
            yy_g,
        )
        g_intr_fft = torch.fft.rfft2(g_all_final[:, 0])  # (B, fit_sz, fit_sz//2+1)

        nisp_psf_small = {}
        host_nisp = {}
        for b in ("Y", "J", "H"):
            nisp_psf_small[b] = torch.from_numpy(psfs[b]).to(device=device, dtype=dtype)
            pad = np.zeros((fit_sz, fit_sz), dtype=np.float32)
            pad[half - ph : half + ph + 1, half - ph : half + ph + 1] = psfs[b]
            pfft = torch.fft.rfft2(
                torch.fft.ifftshift(
                    torch.from_numpy(pad).to(device=device, dtype=dtype)
                )
            )
            hb = torch.fft.irfft2(
                g_intr_fft * pfft.unsqueeze(0), s=(fit_sz, fit_sz)
            ).clamp(min=0.0)
            host_nisp[b] = hb / hb.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-8)

        # Local aperture mask per cutout
        r1 = torch.sqrt(
            (xx_g.unsqueeze(0) - theta[:, 0].view(B, 1, 1)).pow(2)
            + (yy_g.unsqueeze(0) - theta[:, 1].view(B, 1, 1)).pow(2)
        )
        r2 = torch.sqrt(
            (xx_g.unsqueeze(0) - theta[:, 2].view(B, 1, 1)).pow(2)
            + (yy_g.unsqueeze(0) - theta[:, 3].view(B, 1, 1)).pow(2)
        )
        rh = torch.sqrt(
            (xx_g.unsqueeze(0) - theta[:, 6].view(B, 1, 1)).pow(2)
            + (yy_g.unsqueeze(0) - theta[:, 7].view(B, 1, 1)).pow(2)
        )
        loc_mask = (rr_g.unsqueeze(0) <= 38.5) & (
            torch.minimum(torch.minimum(r1, r2), rh) <= 11.0
        )

        band_t = {"Y": y_t, "J": j_t, "H": h_t}
        iv_nisp = {}
        for b in ("Y", "J", "H"):
            im_b = band_t[b]
            vb = (sky_rms_nisp[b] ** 2) + (0.06 * im_b.clamp(min=0.0)).pow(2) + 1e-8
            iv_nisp[b] = torch.where(loc_mask, 1.0 / vb, torch.zeros_like(vb))

        sed_t = torch.from_numpy(SMOOTH_GALAXY_SED_BASIS).to(
            device=device, dtype=sol_dtype
        )
        shifts = [
            (-0.35, -0.35),
            (-0.35, 0.0),
            (-0.35, 0.35),
            (0.0, -0.35),
            (0.0, 0.0),
            (0.0, 0.35),
            (0.35, -0.35),
            (0.35, 0.0),
            (0.35, 0.35),
        ]
        best_chi2_nisp = torch.full((B,), 1e30, device=device, dtype=sol_dtype)
        best_sol_nisp = torch.zeros((B, 9), device=device, dtype=sol_dtype)

        # Base grid for shifting host_nisp
        base_lin = torch.linspace(-1.0, 1.0, fit_sz, device=device, dtype=dtype)
        gy_b, gx_b = torch.meshgrid(base_lin, base_lin, indexing="ij")
        p2n = 2.0 / (fit_sz - 1.0)

        for sdx, sdy in shifts:
            G_mat = torch.zeros((B, 9, 9), device=device, dtype=sol_dtype)
            c_vec = torch.zeros((B, 9), device=device, dtype=sol_dtype)
            yty = torch.zeros((B,), device=device, dtype=sol_dtype)
            for bi, b in enumerate(("Y", "J", "H")):
                t1, _, _ = _catmull_rom_psf_and_grad_torch(
                    nisp_psf_small[b], theta[:, 0] + sdx, theta[:, 1] + sdy, xx_g, yy_g
                )
                t2, _, _ = _catmull_rom_psf_and_grad_torch(
                    nisp_psf_small[b], theta[:, 2] + sdx, theta[:, 3] + sdy, xx_g, yy_g
                )
                hb = host_nisp[b]
                if sdx != 0.0 or sdy != 0.0:
                    grid = (
                        torch.stack([gx_b - sdx * p2n, gy_b - sdy * p2n], dim=-1)
                        .unsqueeze(0)
                        .expand(B, -1, -1, -1)
                    )
                    hb = torch.nn.functional.grid_sample(
                        hb.unsqueeze(1),
                        grid,
                        mode="bicubic",
                        padding_mode="zeros",
                        align_corners=True,
                    )[:, 0].clamp(min=0.0)
                ivb = iv_nisp[b].reshape(B, -1)
                yb = band_t[b].reshape(B, -1)
                t1f = t1.reshape(B, -1)
                t2f = t2.reshape(B, -1)
                hbf = hb.reshape(B, -1)
                # 3 templates per band: [t1, t2, hb] -> compute 3x3 weighted dot products
                T = torch.stack([t1f, t2f, hbf], dim=1)  # (B, 3, N)
                TW = T * ivb.unsqueeze(1)
                M3 = torch.bmm(TW, T.transpose(1, 2)).to(sol_dtype)  # (B, 3, 3)
                r3 = torch.bmm(TW, yb.unsqueeze(-1)).squeeze(-1).to(sol_dtype)  # (B, 3)
                yty = yty + (yb * yb * ivb).sum(dim=-1).to(sol_dtype)

                # Scatter into coupled 9x9 system (psf cols: 2*bi, 2*bi+1; sed cols: 6,7,8)
                i0, i1 = 2 * bi, 2 * bi + 1
                G_mat[:, i0, i0] += M3[:, 0, 0]
                G_mat[:, i0, i1] += M3[:, 0, 1]
                G_mat[:, i1, i0] += M3[:, 1, 0]
                G_mat[:, i1, i1] += M3[:, 1, 1]
                c_vec[:, i0] += r3[:, 0]
                c_vec[:, i1] += r3[:, 1]
                sb = sed_t[:, bi]  # (3,)
                # Cross terms PSF-SED
                G_mat[:, i0, 6:9] += M3[:, 0, 2:3] * sb.unsqueeze(0)
                G_mat[:, 6:9, i0] += M3[:, 0, 2:3] * sb.unsqueeze(0)
                G_mat[:, i1, 6:9] += M3[:, 1, 2:3] * sb.unsqueeze(0)
                G_mat[:, 6:9, i1] += M3[:, 1, 2:3] * sb.unsqueeze(0)
                # SED-SED block
                G_mat[:, 6:9, 6:9] += M3[:, 2, 2].view(B, 1, 1) * torch.outer(
                    sb, sb
                ).unsqueeze(0)
                c_vec[:, 6:9] += r3[:, 2:3] * sb.unsqueeze(0)

            sol_s = _solve_batched_nnls_torch(G_mat, c_vec, n_iter=60)
            Gx = torch.bmm(G_mat, sol_s.unsqueeze(-1)).squeeze(-1)
            chi2_s = yty - 2.0 * (c_vec * sol_s).sum(dim=-1) + (sol_s * Gx).sum(dim=-1)
            better = chi2_s < best_chi2_nisp
            best_chi2_nisp = torch.where(better, chi2_s, best_chi2_nisp)
            best_sol_nisp = torch.where(better.unsqueeze(-1), sol_s, best_sol_nisp)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "elapsed_s": elapsed,
        "vis_elapsed_s": t_vis,
        "nisp_elapsed_s": elapsed - t_vis,
        "cutouts_per_s": B / elapsed,
        "vis_cutouts_per_s": B / t_vis,
        "theta": theta.cpu().numpy().astype(np.float64),
        "nisp_sol": best_sol_nisp.cpu().numpy().astype(np.float64),
        "chi2_vis": chi2.cpu().numpy().astype(np.float64),
        "chi2_nisp": best_chi2_nisp.cpu().numpy().astype(np.float64),
    }


# =============================================================================
# VARIANT 1B: FUSED CUDA C++ KERNELS (ANALYTIC SERSIC + LM + LAWSON-HANSON NNLS)
# =============================================================================

_CUDA_SRC = r"""
#include <math_constants.h>

__device__ __forceinline__ void catmull_rom_sample_and_grad(
    const float* __restrict__ psf, int P, int ph,
    float x_pix, float y_pix, float xk, float yk,
    float &val, float &dv_dxk, float &dv_dyk
) {
    float sx = x_pix - xk + (float)ph;
    float sy = y_pix - yk + (float)ph;
    if (sx < -2.0f || sx > (float)(P + 1) || sy < -2.0f || sy > (float)(P + 1)) {
        val = 0.0f; dv_dxk = 0.0f; dv_dyk = 0.0f;
        return;
    }
    int ix = (int)floorf(sx);
    int iy = (int)floorf(sy);
    float fx = sx - (float)ix;
    float fy = sy - (float)iy;
    float fx2 = fx * fx, fx3 = fx2 * fx;
    float fy2 = fy * fy, fy3 = fy2 * fy;

    float wx[4], dwx[4], wy[4], dwy[4];
    wx[0]  = -0.5f * fx + fx2 - 0.5f * fx3;
    wx[1]  =  1.0f - 2.5f * fx2 + 1.5f * fx3;
    wx[2]  =  0.5f * fx + 2.0f * fx2 - 1.5f * fx3;
    wx[3]  = -0.5f * fx2 + 0.5f * fx3;
    dwx[0] = -0.5f + 2.0f * fx - 1.5f * fx2;
    dwx[1] = -5.0f * fx + 4.5f * fx2;
    dwx[2] =  0.5f + 4.0f * fx - 4.5f * fx2;
    dwx[3] = -fx + 1.5f * fx2;

    wy[0]  = -0.5f * fy + fy2 - 0.5f * fy3;
    wy[1]  =  1.0f - 2.5f * fy2 + 1.5f * fy3;
    wy[2]  =  0.5f * fy + 2.0f * fy2 - 1.5f * fy3;
    wy[3]  = -0.5f * fy2 + 0.5f * fy3;
    dwy[0] = -0.5f + 2.0f * fy - 1.5f * fy2;
    dwy[1] = -5.0f * fy + 4.5f * fy2;
    dwy[2] =  0.5f + 4.0f * fy - 4.5f * fy2;
    dwy[3] = -fy + 1.5f * fy2;

    float acc_v = 0.0f, acc_dx = 0.0f, acc_dy = 0.0f;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int ry = iy + m - 1;
        if (ry >= 0 && ry < P) {
            float rv = 0.0f, rdx = 0.0f;
            int row_off = ry * P;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int rx = ix + n - 1;
                if (rx >= 0 && rx < P) {
                    float pv = psf[row_off + rx];
                    rv  += pv * wx[n];
                    rdx += pv * dwx[n];
                }
            }
            acc_v  += rv * wy[m];
            acc_dx += rdx * wy[m];
            acc_dy += rv * dwy[m];
        }
    }
    if (acc_v > 0.0f) {
        val = acc_v;
        dv_dxk = -acc_dx;
        dv_dyk = -acc_dy;
    } else {
        val = 0.0f;
        dv_dxk = 0.0f;
        dv_dyk = 0.0f;
    }
}

__device__ __forceinline__ float catmull_rom_sample_only(
    const float* __restrict__ psf, int P, int ph,
    float x_pix, float y_pix, float xk, float yk
) {
    float sx = x_pix - xk + (float)ph;
    float sy = y_pix - yk + (float)ph;
    if (sx < -2.0f || sx > (float)(P + 1) || sy < -2.0f || sy > (float)(P + 1)) return 0.0f;
    int ix = (int)floorf(sx);
    int iy = (int)floorf(sy);
    float fx = sx - (float)ix;
    float fy = sy - (float)iy;
    float fx2 = fx * fx, fx3 = fx2 * fx;
    float fy2 = fy * fy, fy3 = fy2 * fy;

    float wx[4], wy[4];
    wx[0] = -0.5f * fx + fx2 - 0.5f * fx3;
    wx[1] =  1.0f - 2.5f * fx2 + 1.5f * fx3;
    wx[2] =  0.5f * fx + 2.0f * fx2 - 1.5f * fx3;
    wx[3] = -0.5f * fx2 + 0.5f * fx3;
    wy[0] = -0.5f * fy + fy2 - 0.5f * fy3;
    wy[1] =  1.0f - 2.5f * fy2 + 1.5f * fy3;
    wy[2] =  0.5f * fy + 2.0f * fy2 - 1.5f * fy3;
    wy[3] = -0.5f * fy2 + 0.5f * fy3;

    float acc = 0.0f;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int ry = iy + m - 1;
        if (ry >= 0 && ry < P) {
            float rv = 0.0f;
            int row_off = ry * P;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int rx = ix + n - 1;
                if (rx >= 0 && rx < P) rv += psf[row_off + rx] * wx[n];
            }
            acc += rv * wy[m];
        }
    }
    return acc > 0.0f ? acc : 0.0f;
}

// Kernel 1: Fused intrinsic elliptical Sersic + 6 analytic derivatives -> (B, 7, H, W)
// One block (256 threads) per cutout b. Two-pass over pixels (registers/shared mem reduction for Z & sum(dG0)).
extern "C" __global__ void sersic_and_grad_kernel(
    const float* __restrict__ theta, // (B, 13)
    float* __restrict__ out_g,       // (B, 7, H, W)
    int B, int H, int W, int need_grad
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int n_pix = H * W;
    int half = H / 2;

    const float* th = theta + b * 13;
    float xh = th[6], yh = th[7];
    float lre = fminf(fmaxf(th[8], logf(2.4f)), logf(22.0f));
    float re = expf(lre);
    float ns = fminf(fmaxf(th[9], 0.8f), 4.0f);
    float inv_ns = 1.0f / ns;
    float bn = 1.9992f * ns - 0.3271f;
    float e1 = th[10], e2 = th[11];

    float en2 = e1 * e1 + e2 * e2 + 1e-6f;
    float en = sqrtf(en2);
    float th_e = tanhf(en);
    float sech2 = 1.0f - th_e * th_e;
    float sc = 0.55f * th_e / en;
    float dsc = 0.55f * (sech2 * en - th_e) / (en2 * en);
    float e1c = e1 * sc, e2c = e2 * sc;
    float de1c_de1 = sc + e1 * e1 * dsc;
    float de1c_de2 = e1 * e2 * dsc;
    float de2c_de2 = sc + e2 * e2 * dsc;

    float det_raw = 1.0f - e1c * e1c - e2c * e2c;
    float det_c = det_raw > 0.25f ? det_raw : 0.25f;
    float det_act = det_raw > 0.25f ? 1.0f : 0.0f;
    float D2 = 1.0f / det_c;

    float loc_sum[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int stride_c = n_pix;
    float* base_out = out_g + (size_t)b * (need_grad ? 7 : 1) * stride_c;

    for (int idx = tid; idx < n_pix; idx += blockDim.x) {
        int y = idx / W;
        int x = idx - y * W;
        float dx = (float)(x - half) - xh;
        float dy = (float)(y - half) - yh;
        float u = (1.0f - e1c) * dx - e2c * dy;
        float v = -e2c * dx + (1.0f + e1c) * dy;
        float uv2 = u * u + v * v;
        float r2 = uv2 * D2 + 0.25f;
        float rell = sqrtf(r2);
        float ratio_raw = rell / re;
        float ratio = fminf(fmaxf(ratio_raw, 1e-4f), 50.0f);
        float r_act = (ratio_raw >= 1e-4f && ratio_raw <= 50.0f) ? 1.0f : 0.0f;
        float q = powf(ratio, inv_ns);
        float expo_raw = -bn * (q - 1.0f);
        float expo = fminf(fmaxf(expo_raw, -30.0f), 6.0f);
        float e_act = (expo_raw >= -30.0f && expo_raw <= 6.0f) ? 1.0f : 0.0f;
        float G0 = expf(expo);
        base_out[idx] = G0;
        loc_sum[0] += G0;

        if (need_grad) {
            float G0_e = G0 * e_act;
            float G0_r2 = G0_e * (-0.5f * bn * inv_ns * q / r2) * r_act;
            float d0 = G0_r2 * (-2.0f * D2 * (u * (1.0f - e1c) - v * e2c));
            float d1 = G0_r2 * (-2.0f * D2 * (-u * e2c + v * (1.0f + e1c)));
            float d2 = G0_e * (bn * inv_ns * q * r_act);
            float d3 = G0_e * (-1.9992f * (q - 1.0f) + bn * (inv_ns * inv_ns) * q * logf(ratio));
            float dr2_de1c = (2.0f * (-u * dx + v * dy)) * D2 + uv2 * (2.0f * e1c * D2 * D2 * det_act);
            float dr2_de2c = (-2.0f * (u * dy + v * dx)) * D2 + uv2 * (2.0f * e2c * D2 * D2 * det_act);
            float g1c = G0_r2 * dr2_de1c;
            float g2c = G0_r2 * dr2_de2c;
            float d4 = g1c * de1c_de1 + g2c * de1c_de2;
            float d5 = g1c * de1c_de2 + g2c * de2c_de2;

            base_out[1 * stride_c + idx] = d0;
            base_out[2 * stride_c + idx] = d1;
            base_out[3 * stride_c + idx] = d2;
            base_out[4 * stride_c + idx] = d3;
            base_out[5 * stride_c + idx] = d4;
            base_out[6 * stride_c + idx] = d5;
            loc_sum[1] += d0; loc_sum[2] += d1; loc_sum[3] += d2;
            loc_sum[4] += d3; loc_sum[5] += d4; loc_sum[6] += d5;
        }
    }

    __shared__ float sm_sum[7][256];
    int n_ch = need_grad ? 7 : 1;
    for (int c = 0; c < n_ch; ++c) sm_sum[c][tid] = loc_sum[c];
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            for (int c = 0; c < n_ch; ++c) sm_sum[c][tid] += sm_sum[c][tid + s];
        }
        __syncthreads();
    }
    float invZ = 1.0f / (sm_sum[0][0] + 1e-8f);
    float s_d[6];
    if (need_grad) {
        for (int c = 0; c < 6; ++c) s_d[c] = sm_sum[c + 1][0];
    }
    for (int idx = tid; idx < n_pix; idx += blockDim.x) {
        float G = base_out[idx] * invZ;
        base_out[idx] = G;
        if (need_grad) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                float dG0 = base_out[(c + 1) * stride_c + idx];
                base_out[(c + 1) * stride_c + idx] = (dG0 - G * s_d[c]) * invZ;
            }
        }
    }
}

// Kernel 2: Fused Normal Equations (13x13 H + 13 g + chi2) + In-Kernel FP64 Cholesky LM Step!
// One block (256 threads) per cutout b.
extern "C" __global__ void lm_normal_eq_and_step_kernel(
    const float* __restrict__ vis,       // (B, H, W)
    const float* __restrict__ inv_var,   // (B, H, W)
    const float* __restrict__ psf_vis,   // (P, P)
    const float* __restrict__ g_conv,    // (B, 7, H, W)
    const float* __restrict__ theta,     // (B, 13)
    const float* __restrict__ lam,       // (B,)
    float* __restrict__ theta_try,       // (B, 13)
    float* __restrict__ chi2_out,        // (B,)
    int B, int H, int W, int P
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int n_pix = H * W;
    int half = H / 2;
    int ph = P / 2;

    // Load 25x25 PSF into shared memory (2.5 KB)
    __shared__ float s_psf[25 * 25];
    for (int i = tid; i < P * P; i += blockDim.x) s_psf[i] = psf_vis[i];
    __syncthreads();

    const float* th = theta + b * 13;
    float x1 = th[0], y1 = th[1], x2 = th[2], y2 = th[3];
    float f1 = th[4], f2 = th[5], fh = th[12];

    const float* vis_b = vis + (size_t)b * n_pix;
    const float* iv_b  = inv_var + (size_t)b * n_pix;
    const float* gc_b  = g_conv + (size_t)b * 7 * n_pix;

    // Thread-local accumulation: 91 upper-tri H + 13 g + 1 chi2 = 105 floats
    float H_loc[91];
    float g_loc[13];
    #pragma unroll
    for (int k = 0; k < 91; ++k) H_loc[k] = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) g_loc[k] = 0.0f;
    float chi2_loc = 0.0f;

    for (int idx = tid; idx < n_pix; idx += blockDim.x) {
        float w = iv_b[idx];
        if (w <= 0.0f) continue;
        int y = idx / W;
        int x = idx - y * W;
        float xp = (float)(x - half);
        float yp = (float)(y - half);

        float p1, dp1x, dp1y, p2, dp2x, dp2y;
        catmull_rom_sample_and_grad(s_psf, P, ph, xp, yp, x1, y1, p1, dp1x, dp1y);
        catmull_rom_sample_and_grad(s_psf, P, ph, xp, yp, x2, y2, p2, dp2x, dp2y);

        float gc0 = gc_b[idx];
        float gpos = gc0 > 0.0f ? 1.0f : 0.0f;
        float gc = gc0 > 0.0f ? gc0 : 0.0f;

        float mod = f1 * p1 + f2 * p2 + fh * gc;
        float r = vis_b[idx] - mod;
        float wr = w * r;
        chi2_loc += r * wr;

        float J[13];
        J[0]  = f1 * dp1x;
        J[1]  = f1 * dp1y;
        J[2]  = f2 * dp2x;
        J[3]  = f2 * dp2y;
        J[4]  = p1;
        J[5]  = p2;
        J[6]  = fh * gc_b[1 * n_pix + idx] * gpos;
        J[7]  = fh * gc_b[2 * n_pix + idx] * gpos;
        J[8]  = fh * gc_b[3 * n_pix + idx] * gpos;
        J[9]  = fh * gc_b[4 * n_pix + idx] * gpos;
        J[10] = fh * gc_b[5 * n_pix + idx] * gpos;
        J[11] = fh * gc_b[6 * n_pix + idx] * gpos;
        J[12] = gc;

        int pos = 0;
        #pragma unroll
        for (int a = 0; a < 13; ++a) {
            float Ja = J[a];
            float wJa = w * Ja;
            g_loc[a] += Ja * wr;
            #pragma unroll
            for (int c = a; c < 13; ++c) {
                H_loc[pos++] += wJa * J[c];
            }
        }
    }

    // Reduce 105 floats across 256 threads via warp shuffle + shared memory (8 warps)
    __shared__ double sm_red[8 * 105];
    int lane = tid & 31;
    int warp = tid >> 5;

    auto warp_reduce = [](float v) {
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        return v;
    };

    for (int k = 0; k < 91; ++k) {
        float v = warp_reduce(H_loc[k]);
        if (lane == 0) sm_red[warp * 105 + k] = (double)v;
    }
    for (int k = 0; k < 13; ++k) {
        float v = warp_reduce(g_loc[k]);
        if (lane == 0) sm_red[warp * 105 + 91 + k] = (double)v;
    }
    {
        float v = warp_reduce(chi2_loc);
        if (lane == 0) sm_red[warp * 105 + 104] = (double)v;
    }
    __syncthreads();

    if (tid == 0) {
        double A[13][13];
        double rhs[13];
        int pos = 0;
        for (int a = 0; a < 13; ++a) {
            for (int c = a; c < 13; ++c) {
                double s = 0.0;
                for (int w = 0; w < 8; ++w) s += sm_red[w * 105 + pos];
                A[a][c] = s;
                A[c][a] = s;
                pos++;
            }
        }
        for (int a = 0; a < 13; ++a) {
            double s = 0.0;
            for (int w = 0; w < 8; ++w) s += sm_red[w * 105 + 91 + a];
            rhs[a] = s;
        }
        double chi2_tot = 0.0;
        for (int w = 0; w < 8; ++w) chi2_tot += sm_red[w * 105 + 104];
        chi2_out[b] = (float)chi2_tot;

        double lm = (double)lam[b];
        for (int a = 0; a < 13; ++a) {
            double d = A[a][a] > 1e-6 ? A[a][a] : 1e-6;
            A[a][a] += lm * d + 1e-6;
        }

        // Exact FP64 Cholesky decomposition A = L L^T
        double L[13][13];
        bool ok = true;
        for (int i = 0; i < 13; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = A[i][j];
                for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
                if (i == j) {
                    if (s <= 1e-18) { ok = false; s = 1e-12; }
                    L[i][j] = sqrt(s);
                } else {
                    L[i][j] = s / L[j][j];
                }
            }
        }

        double delta[13];
        if (ok) {
            double yv[13];
            for (int i = 0; i < 13; ++i) {
                double s = rhs[i];
                for (int k = 0; k < i; ++k) s -= L[i][k] * yv[k];
                yv[i] = s / L[i][i];
            }
            for (int i = 12; i >= 0; --i) {
                double s = yv[i];
                for (int k = i + 1; k < 13; ++k) s -= L[k][i] * delta[k];
                delta[i] = s / L[i][i];
            }
        } else {
            for (int i = 0; i < 13; ++i) delta[i] = 0.0;
        }

        const float lb[13] = {-24.f, -24.f, -34.f, -34.f, 0.f, 0.f, -24.f, -24.f, logf(2.4f), 0.8f, -0.55f, -0.55f, 0.f};
        const float ub[13] = { 24.f,  24.f,  34.f,  34.f, 1e4f, 1e4f, 24.f, 24.f, logf(22.0f), 4.0f,  0.55f,  0.55f, 1e4f};
        float* out_t = theta_try + b * 13;
        for (int i = 0; i < 13; ++i) {
            float v = th[i] + (isfinite(delta[i]) ? (float)delta[i] : 0.0f);
            out_t[i] = fminf(fmaxf(v, lb[i]), ub[i]);
        }
    }
}

// Kernel 3: Fast chi2-only evaluation & LM accept/reject update
extern "C" __global__ void lm_eval_accept_kernel(
    const float* __restrict__ vis,
    const float* __restrict__ inv_var,
    const float* __restrict__ psf_vis,
    const float* __restrict__ g_conv_try, // (B, H, W)
    const float* __restrict__ theta_try,  // (B, 13)
    float* __restrict__ theta,            // (B, 13)
    float* __restrict__ chi2,             // (B,)
    float* __restrict__ lam,              // (B,)
    int B, int H, int W, int P
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int n_pix = H * W;
    int half = H / 2;
    int ph = P / 2;

    __shared__ float s_psf[25 * 25];
    for (int i = tid; i < P * P; i += blockDim.x) s_psf[i] = psf_vis[i];
    __syncthreads();

    const float* th = theta_try + b * 13;
    float x1 = th[0], y1 = th[1], x2 = th[2], y2 = th[3];
    float f1 = th[4], f2 = th[5], fh = th[12];
    const float* vis_b = vis + (size_t)b * n_pix;
    const float* iv_b  = inv_var + (size_t)b * n_pix;
    const float* gc_b  = g_conv_try + (size_t)b * n_pix;

    float c_loc = 0.0f;
    for (int idx = tid; idx < n_pix; idx += blockDim.x) {
        float w = iv_b[idx];
        if (w <= 0.0f) continue;
        int y = idx / W;
        int x = idx - y * W;
        float xp = (float)(x - half);
        float yp = (float)(y - half);
        float p1 = catmull_rom_sample_only(s_psf, P, ph, xp, yp, x1, y1);
        float p2 = catmull_rom_sample_only(s_psf, P, ph, xp, yp, x2, y2);
        float gc = gc_b[idx] > 0.0f ? gc_b[idx] : 0.0f;
        float r = vis_b[idx] - (f1 * p1 + f2 * p2 + fh * gc);
        c_loc += r * r * w;
    }

    __shared__ double sm_c[8];
    int lane = tid & 31, warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) c_loc += __shfl_down_sync(0xffffffff, c_loc, off);
    if (lane == 0) sm_c[warp] = (double)c_loc;
    __syncthreads();

    if (tid == 0) {
        double c_try = 0.0;
        for (int w = 0; w < 8; ++w) c_try += sm_c[w];
        if ((float)c_try < chi2[b]) {
            chi2[b] = (float)c_try;
            for (int k = 0; k < 13; ++k) theta[b * 13 + k] = th[k];
            lam[b] = fmaxf(lam[b] * 0.3f, 1e-6f);
        } else {
            lam[b] = fminf(lam[b] * 5.0f, 1e5f);
        }
    }
}

// Kernel 1b (Variant 1C): Radix-80 Zero-Padded Sersic + 6 Analytic Derivatives (eliminates prime-79 Bluestein cuFFT!)
// Writes directly into (B, n_ch, pad_sz, pad_sz) with zero-padding on border row/col, skipping converged cutouts!
extern "C" __global__ void sersic_and_grad_pad_kernel(
    const float* __restrict__ theta, // (B, 13)
    const int* __restrict__ conv_flag, // (B,) 1 if already converged
    float* __restrict__ out_g,       // (B, n_ch, pad_sz, pad_sz)
    int B, int H, int W, int pad_sz, int need_grad
) {
    int b = blockIdx.x;
    if (b >= B) return;
    if (conv_flag != nullptr && conv_flag[b] != 0) return;
    int tid = threadIdx.x;
    int n_pix = H * W;
    int half = H / 2;
    int stride_c = pad_sz * pad_sz;
    int n_ch = need_grad ? 7 : 1;
    float* base_out = out_g + (size_t)b * n_ch * stride_c;

    const float* th = theta + b * 13;
    float xh = th[6], yh = th[7];
    float lre = fminf(fmaxf(th[8], logf(2.4f)), logf(22.0f));
    float re = expf(lre);
    float ns = fminf(fmaxf(th[9], 0.8f), 4.0f);
    float inv_ns = 1.0f / ns;
    float bn = 1.9992f * ns - 0.3271f;
    float e1 = th[10], e2 = th[11];

    float en2 = e1 * e1 + e2 * e2 + 1e-6f;
    float en = sqrtf(en2);
    float th_e = tanhf(en);
    float sech2 = 1.0f - th_e * th_e;
    float sc = 0.55f * th_e / en;
    float dsc = 0.55f * (sech2 * en - th_e) / (en2 * en);
    float e1c = e1 * sc, e2c = e2 * sc;
    float de1c_de1 = sc + e1 * e1 * dsc;
    float de1c_de2 = e1 * e2 * dsc;
    float de2c_de2 = sc + e2 * e2 * dsc;

    float det_raw = 1.0f - e1c * e1c - e2c * e2c;
    float det_c = det_raw > 0.25f ? det_raw : 0.25f;
    float det_act = det_raw > 0.25f ? 1.0f : 0.0f;
    float D2 = 1.0f / det_c;

    float loc_sum[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Zero border pad pixels (row H..pad_sz-1 and col W..pad_sz-1)
    for (int idx = tid; idx < stride_c; idx += blockDim.x) {
        int y = idx / pad_sz;
        int x = idx - y * pad_sz;
        if (y >= H || x >= W) {
            for (int c = 0; c < n_ch; ++c) base_out[c * stride_c + idx] = 0.0f;
            continue;
        }
        float dx = (float)(x - half) - xh;
        float dy = (float)(y - half) - yh;
        float u = (1.0f - e1c) * dx - e2c * dy;
        float v = -e2c * dx + (1.0f + e1c) * dy;
        float uv2 = u * u + v * v;
        float r2 = uv2 * D2 + 0.25f;
        float rell = sqrtf(r2);
        float ratio_raw = rell / re;
        float ratio = fminf(fmaxf(ratio_raw, 1e-4f), 50.0f);
        float r_act = (ratio_raw >= 1e-4f && ratio_raw <= 50.0f) ? 1.0f : 0.0f;
        float q = powf(ratio, inv_ns);
        float expo_raw = -bn * (q - 1.0f);
        float expo = fminf(fmaxf(expo_raw, -30.0f), 6.0f);
        float e_act = (expo_raw >= -30.0f && expo_raw <= 6.0f) ? 1.0f : 0.0f;
        float G0 = expf(expo);
        base_out[idx] = G0;
        loc_sum[0] += G0;

        if (need_grad) {
            float G0_e = G0 * e_act;
            float G0_r2 = G0_e * (-0.5f * bn * inv_ns * q / r2) * r_act;
            float d0 = G0_r2 * (-2.0f * D2 * (u * (1.0f - e1c) - v * e2c));
            float d1 = G0_r2 * (-2.0f * D2 * (-u * e2c + v * (1.0f + e1c)));
            float d2 = G0_e * (bn * inv_ns * q * r_act);
            float d3 = G0_e * (-1.9992f * (q - 1.0f) + bn * (inv_ns * inv_ns) * q * logf(ratio));
            float dr2_de1c = (2.0f * (-u * dx + v * dy)) * D2 + uv2 * (2.0f * e1c * D2 * D2 * det_act);
            float dr2_de2c = (-2.0f * (u * dy + v * dx)) * D2 + uv2 * (2.0f * e2c * D2 * D2 * det_act);
            float g1c = G0_r2 * dr2_de1c;
            float g2c = G0_r2 * dr2_de2c;
            float d4 = g1c * de1c_de1 + g2c * de1c_de2;
            float d5 = g1c * de1c_de2 + g2c * de2c_de2;

            base_out[1 * stride_c + idx] = d0;
            base_out[2 * stride_c + idx] = d1;
            base_out[3 * stride_c + idx] = d2;
            base_out[4 * stride_c + idx] = d3;
            base_out[5 * stride_c + idx] = d4;
            base_out[6 * stride_c + idx] = d5;
            loc_sum[1] += d0; loc_sum[2] += d1; loc_sum[3] += d2;
            loc_sum[4] += d3; loc_sum[5] += d4; loc_sum[6] += d5;
        }
    }

    __shared__ float sm_sum[7][256];
    for (int c = 0; c < n_ch; ++c) sm_sum[c][tid] = loc_sum[c];
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            for (int c = 0; c < n_ch; ++c) sm_sum[c][tid] += sm_sum[c][tid + s];
        }
        __syncthreads();
    }
    float invZ = 1.0f / (sm_sum[0][0] + 1e-8f);
    float s_d[6];
    if (need_grad) {
        for (int c = 0; c < 6; ++c) s_d[c] = sm_sum[c + 1][0];
    }
    for (int idx = tid; idx < stride_c; idx += blockDim.x) {
        int y = idx / pad_sz;
        int x = idx - y * pad_sz;
        if (y >= H || x >= W) continue;
        float G = base_out[idx] * invZ;
        base_out[idx] = G;
        if (need_grad) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                float dG0 = base_out[(c + 1) * stride_c + idx];
                base_out[(c + 1) * stride_c + idx] = (dG0 - G * s_d[c]) * invZ;
            }
        }
    }
}

// Kernel 2b (Variant 1C): Reads strided pad_sz x pad_sz g_conv, skips converged cutouts, sets conv_flag!
extern "C" __global__ void lm_normal_eq_step_pad_kernel(
    const float* __restrict__ vis,       // (B, H, W)
    const float* __restrict__ inv_var,   // (B, H, W)
    const float* __restrict__ psf_vis,   // (P, P)
    const float* __restrict__ g_conv,    // (B, 7, pad_sz, pad_sz)
    const float* __restrict__ theta,     // (B, 13)
    const float* __restrict__ lam,       // (B,)
    int* __restrict__ conv_flag,         // (B,)
    float* __restrict__ theta_try,       // (B, 13)
    double* __restrict__ chi2_out,       // (B,) FP64 chi2 avoids 5000-ULP FP32 stall!
    int B, int H, int W, int pad_sz, int P
) {
    int b = blockIdx.x;
    if (b >= B || conv_flag[b] != 0) return;
    int tid = threadIdx.x;
    int n_pix = H * W;
    int stride_c = pad_sz * pad_sz;
    int half = H / 2;
    int ph = P / 2;

    __shared__ float s_psf[25 * 25];
    for (int i = tid; i < P * P; i += blockDim.x) s_psf[i] = psf_vis[i];
    __syncthreads();

    const float* th = theta + b * 13;
    float x1 = th[0], y1 = th[1], x2 = th[2], y2 = th[3];
    float f1 = th[4], f2 = th[5], fh = th[12];
    const float* vis_b = vis + (size_t)b * n_pix;
    const float* iv_b  = inv_var + (size_t)b * n_pix;
    const float* gc_b  = g_conv + (size_t)b * 7 * stride_c;

    float H_loc[91];
    float g_loc[13];
    #pragma unroll
    for (int k = 0; k < 91; ++k) H_loc[k] = 0.0f;
    #pragma unroll
    for (int k = 0; k < 13; ++k) g_loc[k] = 0.0f;
    double chi2_loc = 0.0;

    for (int idx = tid; idx < n_pix; idx += blockDim.x) {
        float w = iv_b[idx];
        if (w <= 0.0f) continue;
        int y = idx / W;
        int x = idx - y * W;
        int pidx = y * pad_sz + x;
        float xp = (float)(x - half);
        float yp = (float)(y - half);

        float p1, dp1x, dp1y, p2, dp2x, dp2y;
        catmull_rom_sample_and_grad(s_psf, P, ph, xp, yp, x1, y1, p1, dp1x, dp1y);
        catmull_rom_sample_and_grad(s_psf, P, ph, xp, yp, x2, y2, p2, dp2x, dp2y);

        float gc0 = gc_b[pidx];
        float gpos = gc0 > 0.0f ? 1.0f : 0.0f;
        float gc = gc0 > 0.0f ? gc0 : 0.0f;
        float r = vis_b[idx] - (f1 * p1 + f2 * p2 + fh * gc);
        float wr = w * r;
        chi2_loc += (double)r * (double)wr;

        float J[13];
        J[0]  = f1 * dp1x; J[1] = f1 * dp1y; J[2] = f2 * dp2x; J[3] = f2 * dp2y;
        J[4]  = p1; J[5] = p2;
        J[6]  = fh * gc_b[1 * stride_c + pidx] * gpos;
        J[7]  = fh * gc_b[2 * stride_c + pidx] * gpos;
        J[8]  = fh * gc_b[3 * stride_c + pidx] * gpos;
        J[9]  = fh * gc_b[4 * stride_c + pidx] * gpos;
        J[10] = fh * gc_b[5 * stride_c + pidx] * gpos;
        J[11] = fh * gc_b[6 * stride_c + pidx] * gpos;
        J[12] = gc;

        int pos = 0;
        #pragma unroll
        for (int a = 0; a < 13; ++a) {
            float Ja = J[a], wJa = w * Ja;
            g_loc[a] += Ja * wr;
            #pragma unroll
            for (int c = a; c < 13; ++c) H_loc[pos++] += wJa * J[c];
        }
    }

    __shared__ double sm_red[8 * 105];
    int lane = tid & 31, warp = tid >> 5;
    auto warp_reduce = [](float v) {
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        return v;
    };
    for (int k = 0; k < 91; ++k) {
        float v = warp_reduce(H_loc[k]);
        if (lane == 0) sm_red[warp * 105 + k] = (double)v;
    }
    for (int k = 0; k < 13; ++k) {
        float v = warp_reduce(g_loc[k]);
        if (lane == 0) sm_red[warp * 105 + 91 + k] = (double)v;
    }
    {
        double v = chi2_loc;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) sm_red[warp * 105 + 104] = v;
    }
    __syncthreads();

    if (tid == 0) {
        double A[13][13], rhs[13];
        int pos = 0;
        for (int a = 0; a < 13; ++a) {
            for (int c = a; c < 13; ++c) {
                double s = 0.0;
                for (int w = 0; w < 8; ++w) s += sm_red[w * 105 + pos];
                A[a][c] = s; A[c][a] = s; pos++;
            }
        }
        for (int a = 0; a < 13; ++a) {
            double s = 0.0;
            for (int w = 0; w < 8; ++w) s += sm_red[w * 105 + 91 + a];
            rhs[a] = s;
        }
        double chi2_tot = 0.0;
        for (int w = 0; w < 8; ++w) chi2_tot += sm_red[w * 105 + 104];
        chi2_out[b] = chi2_tot;

        const float lb[13] = {-24.f, -24.f, -34.f, -34.f, 0.f, 0.f, -24.f, -24.f, logf(2.4f), 0.8f, -0.55f, -0.55f, 0.f};
        const float ub[13] = { 24.f,  24.f,  34.f,  34.f, 1e4f, 1e4f, 24.f, 24.f, logf(22.0f), 4.0f,  0.55f,  0.55f, 1e4f};

        // Projected Active-Set Box-Constraint Handling (exact TRF/Projected-LM equivalence!)
        // If parameter i is on a bound and gradient rhs[i] pushes outward, freeze coordinate i in A & rhs!
        bool fixed[13];
        for (int a = 0; a < 13; ++a) {
            fixed[a] = ((th[a] <= lb[a] + 1e-6f && rhs[a] < 0.0) || (th[a] >= ub[a] - 1e-6f && rhs[a] > 0.0));
        }
        double lm = (double)lam[b];
        for (int a = 0; a < 13; ++a) {
            if (fixed[a]) {
                for (int c = 0; c < 13; ++c) { A[a][c] = 0.0; A[c][a] = 0.0; }
                A[a][a] = 1.0;
                rhs[a] = 0.0;
            } else {
                double d = A[a][a] > 1e-6 ? A[a][a] : 1e-6;
                A[a][a] += lm * d + 1e-9;
            }
        }
        double L[13][13];
        bool ok = true;
        for (int i = 0; i < 13; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = A[i][j];
                for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
                if (i == j) {
                    if (s <= 1e-18) { ok = false; s = 1e-12; }
                    L[i][j] = sqrt(s);
                } else L[i][j] = s / L[j][j];
            }
        }
        double delta[13];
        if (ok) {
            double yv[13];
            for (int i = 0; i < 13; ++i) {
                double s = rhs[i];
                for (int k = 0; k < i; ++k) s -= L[i][k] * yv[k];
                yv[i] = s / L[i][i];
            }
            for (int i = 12; i >= 0; --i) {
                double s = yv[i];
                for (int k = i + 1; k < 13; ++k) s -= L[k][i] * delta[k];
                delta[i] = s / L[i][i];
            }
        } else {
            for (int i = 0; i < 13; ++i) delta[i] = 0.0;
        }
        float* out_t = theta_try + b * 13;
        double max_rel = 0.0;
        for (int i = 0; i < 13; ++i) {
            double d = isfinite(delta[i]) ? delta[i] : 0.0;
            float v = fminf(fmaxf(th[i] + (float)d, lb[i]), ub[i]);
            out_t[i] = v;
            double rel = fabs((double)(v - th[i])) / fmax(1.0, fabs((double)th[i]));
            if (rel > max_rel) max_rel = rel;
        }
        if (max_rel < 5e-6 && lm < 1.0) conv_flag[b] = 1;
    }
}

extern "C" __global__ void lm_eval_accept_pad_kernel(
    const float* __restrict__ vis,
    const float* __restrict__ inv_var,
    const float* __restrict__ psf_vis,
    const float* __restrict__ g_conv_try, // (B, pad_sz, pad_sz)
    const float* __restrict__ theta_try,
    int* __restrict__ conv_flag,
    float* __restrict__ theta,
    double* __restrict__ chi2,
    float* __restrict__ lam,
    int B, int H, int W, int pad_sz, int P
) {
    int b = blockIdx.x;
    if (b >= B || conv_flag[b] != 0) return;
    int tid = threadIdx.x;
    int n_pix = H * W;
    int stride_c = pad_sz * pad_sz;
    int half = H / 2;
    int ph = P / 2;

    __shared__ float s_psf[25 * 25];
    for (int i = tid; i < P * P; i += blockDim.x) s_psf[i] = psf_vis[i];
    __syncthreads();

    const float* th = theta_try + b * 13;
    float x1 = th[0], y1 = th[1], x2 = th[2], y2 = th[3];
    float f1 = th[4], f2 = th[5], fh = th[12];
    const float* vis_b = vis + (size_t)b * n_pix;
    const float* iv_b  = inv_var + (size_t)b * n_pix;
    const float* gc_b  = g_conv_try + (size_t)b * stride_c;

    double c_loc = 0.0;
    for (int idx = tid; idx < n_pix; idx += blockDim.x) {
        float w = iv_b[idx];
        if (w <= 0.0f) continue;
        int y = idx / W;
        int x = idx - y * W;
        float xp = (float)(x - half);
        float yp = (float)(y - half);
        float p1 = catmull_rom_sample_only(s_psf, P, ph, xp, yp, x1, y1);
        float p2 = catmull_rom_sample_only(s_psf, P, ph, xp, yp, x2, y2);
        float gc = gc_b[y * pad_sz + x];
        if (gc < 0.0f) gc = 0.0f;
        float r = vis_b[idx] - (f1 * p1 + f2 * p2 + fh * gc);
        c_loc += (double)(r * r * w);
    }

    __shared__ double sm_c[8];
    int lane = tid & 31, warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) c_loc += __shfl_down_sync(0xffffffff, c_loc, off);
    if (lane == 0) sm_c[warp] = c_loc;
    __syncthreads();

    if (tid == 0) {
        double c_try = 0.0;
        for (int w = 0; w < 8; ++w) c_try += sm_c[w];
        if (c_try < chi2[b]) {
            double dchi = chi2[b] - c_try;
            chi2[b] = c_try;
            for (int k = 0; k < 13; ++k) theta[b * 13 + k] = th[k];
            lam[b] = fmaxf(lam[b] * 0.25f, 1e-7f);
            if (dchi < 1e-5 * fmax(1.0, c_try) && lam[b] < 0.02f) {
                // Keep refining down to 1e-7 relative chi2
                if (dchi < 1e-7 * fmax(1.0, c_try)) conv_flag[b] = 1;
            }
        } else {
            lam[b] = fminf(lam[b] * 4.0f, 1e5f);
        }
    }
}

// Device helper: exact FP64 Lawson-Hanson Active-Set NNLS for K=9 SPD normal equations G x = c
__device__ void lawson_hanson_nnls9(const double G[9][9], const double c[9], double x[9]) {
    bool passive[9];
    for (int i = 0; i < 9; ++i) { x[i] = 0.0; passive[i] = false; }

    for (int outer = 0; outer < 36; ++outer) {
        // Gradient w = c - G x
        double w[9];
        int best_j = -1;
        double best_w = 1e-11;
        for (int i = 0; i < 9; ++i) {
            double gx = 0.0;
            for (int j = 0; j < 9; ++j) gx += G[i][j] * x[j];
            w[i] = c[i] - gx;
            if (!passive[i] && w[i] > best_w) {
                best_w = w[i];
                best_j = i;
            }
        }
        if (best_j < 0) break;
        passive[best_j] = true;

        for (int inner = 0; inner < 18; ++inner) {
            // Solve reduced SPD system G_PP s_P = c_P via Cholesky
            int idx[9], np = 0;
            for (int i = 0; i < 9; ++i) if (passive[i]) idx[np++] = i;
            if (np == 0) break;

            double L[9][9], rhs[9], yv[9], sp[9];
            for (int a = 0; a < np; ++a) {
                rhs[a] = c[idx[a]];
                for (int b = 0; b <= a; ++b) {
                    double s = G[idx[a]][idx[b]] + (a == b ? 1e-12 : 0.0);
                    for (int k = 0; k < b; ++k) s -= L[a][k] * L[b][k];
                    if (a == b) L[a][b] = sqrt(s > 1e-18 ? s : 1e-18);
                    else L[a][b] = s / L[b][b];
                }
            }
            for (int a = 0; a < np; ++a) {
                double s = rhs[a];
                for (int k = 0; k < a; ++k) s -= L[a][k] * yv[k];
                yv[a] = s / L[a][a];
            }
            for (int a = np - 1; a >= 0; --a) {
                double s = yv[a];
                for (int k = a + 1; k < np; ++k) s -= L[k][a] * sp[k];
                sp[a] = s / L[a][a];
            }

            double s_full[9];
            for (int i = 0; i < 9; ++i) s_full[i] = 0.0;
            bool all_pos = true;
            for (int a = 0; a < np; ++a) {
                s_full[idx[a]] = sp[a];
                if (sp[a] <= 0.0) all_pos = false;
            }
            if (all_pos) {
                for (int i = 0; i < 9; ++i) x[i] = s_full[i];
                break;
            }
            double alpha = 1.0;
            for (int a = 0; a < np; ++a) {
                int ii = idx[a];
                if (s_full[ii] <= 0.0) {
                    double denom = x[ii] - s_full[ii];
                    if (denom > 1e-18) {
                        double ratio = x[ii] / denom;
                        if (ratio < alpha) alpha = ratio;
                    }
                }
            }
            for (int i = 0; i < 9; ++i) {
                x[i] += alpha * (s_full[i] - x[i]);
                if (passive[i] && x[i] <= 1e-13) {
                    x[i] = 0.0;
                    passive[i] = false;
                }
            }
        }
    }
}

// Kernel 4: Fused Coupled 3-Band NISP Gram-Matrix + Exact Lawson-Hanson 9x9 NNLS!
// Grid = (B, 9) blocks (one block of 256 threads per cutout x shift_idx).
extern "C" __global__ void coupled_nisp_nnls_kernel(
    const float* __restrict__ y_im,        // (B, H, W)
    const float* __restrict__ j_im,        // (B, H, W)
    const float* __restrict__ h_im,        // (B, H, W)
    const float* __restrict__ host_y,      // (B, H, W)
    const float* __restrict__ host_j,      // (B, H, W)
    const float* __restrict__ host_h,      // (B, H, W)
    const float* __restrict__ psf_yjh,     // (3, P, P)
    const float* __restrict__ theta,       // (B, 13)
    const float* __restrict__ sky_rms_yjh, // (3,)
    float* __restrict__ sol_all,           // (B, 9, 9)
    float* __restrict__ chi2_all,          // (B, 9)
    int B, int H, int W, int P
) {
    int b = blockIdx.x;
    int sidx = blockIdx.y;
    if (b >= B || sidx >= 9) return;
    int tid = threadIdx.x;
    int n_pix = H * W;
    int half = H / 2;
    int ph = P / 2;

    const float shifts[3] = {-0.35f, 0.0f, 0.35f};
    float sdx = shifts[sidx / 3];
    float sdy = shifts[sidx % 3];

    // Load all 3 NISP PSFs (3 * 25 * 25 = 1875 floats = 7.5 KB) into shared memory
    __shared__ float s_psfs[3 * 25 * 25];
    for (int i = tid; i < 3 * P * P; i += blockDim.x) s_psfs[i] = psf_yjh[i];
    __syncthreads();

    const float* th = theta + b * 13;
    float x1 = th[0], y1 = th[1], x2 = th[2], y2 = th[3], xh = th[6], yh = th[7];
    const float sed[3][3] = {
        {1.00f, 1.00f, 1.00f},
        {1.00f, 1.38f, 1.82f},
        {1.00f, 1.90f, 3.31f}
    };

    const float* ims[3] = {y_im + (size_t)b * n_pix, j_im + (size_t)b * n_pix, h_im + (size_t)b * n_pix};
    const float* hosts[3] = {host_y + (size_t)b * n_pix, host_j + (size_t)b * n_pix, host_h + (size_t)b * n_pix};
    float srms2[3] = {sky_rms_yjh[0]*sky_rms_yjh[0], sky_rms_yjh[1]*sky_rms_yjh[1], sky_rms_yjh[2]*sky_rms_yjh[2]};

    // Accumulate 3 bands x (6 upper-tri M3 + 3 r3 + 1 yty) = 30 floats!
    double acc[30];
    #pragma unroll
    for (int k = 0; k < 30; ++k) acc[k] = 0.0;

    for (int idx = tid; idx < n_pix; idx += blockDim.x) {
        int y = idx / W;
        int x = idx - y * W;
        float xp = (float)(x - half);
        float yp = (float)(y - half);
        if (xp * xp + yp * yp > 38.5f * 38.5f) continue;
        float d1 = (xp - x1)*(xp - x1) + (yp - y1)*(yp - y1);
        float d2 = (xp - x2)*(xp - x2) + (yp - y2)*(yp - y2);
        float dh = (xp - xh)*(xp - xh) + (yp - yh)*(yp - yh);
        if (fminf(fminf(d1, d2), dh) > 121.0f) continue;

        #pragma unroll
        for (int bi = 0; bi < 3; ++bi) {
            float yv = ims[bi][idx];
            float yclip = yv > 0.0f ? yv : 0.0f;
            float w = 1.0f / (srms2[bi] + (0.06f * yclip) * (0.06f * yclip) + 1e-8f);
            const float* pb = s_psfs + bi * P * P;
            float t1 = catmull_rom_sample_only(pb, P, ph, xp, yp, x1 + sdx, y1 + sdy);
            float t2 = catmull_rom_sample_only(pb, P, ph, xp, yp, x2 + sdx, y2 + sdy);
            float hb;
            if (sdx == 0.0f && sdy == 0.0f) {
                hb = hosts[bi][idx];
            } else {
                // Exact Catmull-Rom shift of host image
                hb = catmull_rom_sample_only(hosts[bi], H, half, xp, yp, sdx, sdy);
            }
            int off = bi * 10;
            double dw = (double)w;
            acc[off + 0] += dw * t1 * t1;
            acc[off + 1] += dw * t1 * t2;
            acc[off + 2] += dw * t1 * hb;
            acc[off + 3] += dw * t2 * t2;
            acc[off + 4] += dw * t2 * hb;
            acc[off + 5] += dw * hb * hb;
            acc[off + 6] += dw * t1 * yv;
            acc[off + 7] += dw * t2 * yv;
            acc[off + 8] += dw * hb * yv;
            acc[off + 9] += dw * yv * yv;
        }
    }

    __shared__ double sm[8 * 30];
    int lane = tid & 31, warp = tid >> 5;
    for (int k = 0; k < 30; ++k) {
        double v = acc[k];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) sm[warp * 30 + k] = v;
    }
    __syncthreads();

    if (tid == 0) {
        double tot[30];
        for (int k = 0; k < 30; ++k) {
            double s = 0.0;
            for (int w = 0; w < 8; ++w) s += sm[w * 30 + k];
            tot[k] = s;
        }
        double G[9][9], c[9];
        for (int i = 0; i < 9; ++i) {
            c[i] = 0.0;
            for (int j = 0; j < 9; ++j) G[i][j] = 0.0;
        }
        double yty = 0.0;
        for (int bi = 0; bi < 3; ++bi) {
            int o = bi * 10;
            int i0 = 2 * bi, i1 = 2 * bi + 1;
            G[i0][i0] += tot[o + 0];
            G[i0][i1] += tot[o + 1]; G[i1][i0] += tot[o + 1];
            G[i1][i1] += tot[o + 3];
            c[i0] += tot[o + 6];
            c[i1] += tot[o + 7];
            for (int m = 0; m < 3; ++m) {
                double sbm = (double)sed[m][bi];
                G[i0][6 + m] += tot[o + 2] * sbm; G[6 + m][i0] += tot[o + 2] * sbm;
                G[i1][6 + m] += tot[o + 4] * sbm; G[6 + m][i1] += tot[o + 4] * sbm;
                c[6 + m] += tot[o + 8] * sbm;
                for (int n = 0; n < 3; ++n) {
                    G[6 + m][6 + n] += tot[o + 5] * sbm * (double)sed[n][bi];
                }
            }
            yty += tot[o + 9];
        }
        double x[9];
        lawson_hanson_nnls9(G, c, x);
        double xGx = 0.0, cx = 0.0;
        for (int i = 0; i < 9; ++i) {
            cx += c[i] * x[i];
            for (int j = 0; j < 9; ++j) xGx += x[i] * G[i][j] * x[j];
        }
        double chi2_val = yty - 2.0 * cx + xGx;
        float* s_out = sol_all + ((size_t)b * 9 + sidx) * 9;
        for (int i = 0; i < 9; ++i) s_out[i] = (float)x[i];
        chi2_all[b * 9 + sidx] = (float)(chi2_val > 0.0 ? chi2_val : 0.0);
    }
}
"""

_MOD = None


def _get_cuda_module():
    global _MOD
    if _MOD is None:
        import cupy as cp

        _MOD = cp.RawModule(code=_CUDA_SRC, options=("--std=c++17", "--use_fast_math"))
    return _MOD


def solve_psf_sersic_cuda_radix80(
    data: Dict[str, Any],
    n_lm_iters: int = 24,
    pad_sz: int = 80,
) -> Dict[str, Any]:
    """Variant 1C (): Zero-Padded Radix-80 (2^4 * 5) Stockham cuFFT (eliminating prime-79
    Bluestein chirp-Z FFT!) + Per-Cutout Early-Exit Convergence Mask + Fused CUDA Lawson-Hanson NNLS."""
    import cupy as cp

    mod = _get_cuda_module()
    k_sersic_pad = mod.get_function("sersic_and_grad_pad_kernel")
    k_lm_step_pad = mod.get_function("lm_normal_eq_step_pad_kernel")
    k_lm_acc_pad = mod.get_function("lm_eval_accept_pad_kernel")
    mod.get_function("sersic_and_grad_kernel")
    k_nisp = mod.get_function("coupled_nisp_nnls_kernel")

    vis_np = data["vis"]
    rms_np = data["vis_rms"]
    y_np = data["Y"]
    j_np = data["J"]
    h_np = data["H"]
    psfs = data["psfs"]
    init_np = data["truth"]["init_theta"]
    sky_rms_nisp = data["sky_rms_nisp"]

    B, fit_sz, _ = vis_np.shape
    half = fit_sz // 2
    psf_sz = psfs["VIS"].shape[0]
    ph = psf_sz // 2

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    vis_t = torch.from_numpy(vis_np).cuda().contiguous()
    rms_t = torch.from_numpy(rms_np).cuda().contiguous()
    y_t = torch.from_numpy(y_np).cuda().contiguous()
    j_t = torch.from_numpy(j_np).cuda().contiguous()
    h_t = torch.from_numpy(h_np).cuda().contiguous()

    yy_g, xx_g = torch.meshgrid(
        torch.arange(fit_sz, device="cuda", dtype=torch.float32) - half,
        torch.arange(fit_sz, device="cuda", dtype=torch.float32) - half,
        indexing="ij",
    )
    fit_mask = (xx_g * xx_g + yy_g * yy_g <= 38.5 * 38.5).unsqueeze(0).expand(B, -1, -1)
    var_eff = rms_t * rms_t + (0.04 * vis_t.clamp(min=0.0)).pow(2) + 1e-8
    inv_var = torch.where(
        fit_mask, 1.0 / var_eff, torch.zeros_like(var_eff)
    ).contiguous()

    psf_vis_small = torch.from_numpy(psfs["VIS"].astype(np.float32)).cuda().contiguous()
    # Place 25x25 PSF centered at (0,0) of pad_sz x pad_sz circular FFT!
    psf_pad = np.zeros((pad_sz, pad_sz), dtype=np.float32)
    psf_pad[:psf_sz, :psf_sz] = psfs["VIS"]
    psf_pad = np.roll(np.roll(psf_pad, -ph, axis=0), -ph, axis=1)
    psf_vis_fft = torch.fft.rfft2(torch.from_numpy(psf_pad).cuda()).contiguous()

    lb = torch.tensor(
        [-24, -24, -34, -34, 0.0, 0.0, -24, -24, math.log(2.4), 0.8, -0.55, -0.55, 0.0],
        device="cuda",
        dtype=torch.float32,
    )
    ub = torch.tensor(
        [24, 24, 34, 34, 1e4, 1e4, 24, 24, math.log(22.0), 4.0, 0.55, 0.55, 1e4],
        device="cuda",
        dtype=torch.float32,
    )

    theta = (
        torch.from_numpy(init_np.astype(np.float32)).cuda().clamp(lb, ub).contiguous()
    )
    theta_try = torch.empty_like(theta)
    chi2 = torch.full((B,), 1e30, device="cuda", dtype=torch.float64)
    lam = torch.full((B,), 1e-2, device="cuda", dtype=torch.float32)
    conv_flag = torch.zeros((B,), device="cuda", dtype=torch.int32)

    g_buf = torch.empty((B, 7, pad_sz, pad_sz), device="cuda", dtype=torch.float32)
    g_try_buf = torch.empty((B, pad_sz, pad_sz), device="cuda", dtype=torch.float32)

    stream_ptr = torch.cuda.current_stream().cuda_stream
    with cp.cuda.ExternalStream(stream_ptr):
        for it in range(n_lm_iters):
            k_sersic_pad(
                (B,),
                (256,),
                (
                    theta.data_ptr(),
                    conv_flag.data_ptr(),
                    g_buf.data_ptr(),
                    np.int32(B),
                    np.int32(fit_sz),
                    np.int32(fit_sz),
                    np.int32(pad_sz),
                    np.int32(1),
                ),
            )
            g_conv = torch.fft.irfft2(
                torch.fft.rfft2(g_buf) * psf_vis_fft.view(1, 1, pad_sz, -1),
                s=(pad_sz, pad_sz),
            ).contiguous()
            k_lm_step_pad(
                (B,),
                (256,),
                (
                    vis_t.data_ptr(),
                    inv_var.data_ptr(),
                    psf_vis_small.data_ptr(),
                    g_conv.data_ptr(),
                    theta.data_ptr(),
                    lam.data_ptr(),
                    conv_flag.data_ptr(),
                    theta_try.data_ptr(),
                    chi2.data_ptr(),
                    np.int32(B),
                    np.int32(fit_sz),
                    np.int32(fit_sz),
                    np.int32(pad_sz),
                    np.int32(psf_sz),
                ),
            )
            k_sersic_pad(
                (B,),
                (256,),
                (
                    theta_try.data_ptr(),
                    conv_flag.data_ptr(),
                    g_try_buf.data_ptr(),
                    np.int32(B),
                    np.int32(fit_sz),
                    np.int32(fit_sz),
                    np.int32(pad_sz),
                    np.int32(0),
                ),
            )
            g_conv_try = torch.fft.irfft2(
                torch.fft.rfft2(g_try_buf) * psf_vis_fft.unsqueeze(0),
                s=(pad_sz, pad_sz),
            ).contiguous()
            k_lm_acc_pad(
                (B,),
                (256,),
                (
                    vis_t.data_ptr(),
                    inv_var.data_ptr(),
                    psf_vis_small.data_ptr(),
                    g_conv_try.data_ptr(),
                    theta_try.data_ptr(),
                    conv_flag.data_ptr(),
                    theta.data_ptr(),
                    chi2.data_ptr(),
                    lam.data_ptr(),
                    np.int32(B),
                    np.int32(fit_sz),
                    np.int32(fit_sz),
                    np.int32(pad_sz),
                    np.int32(psf_sz),
                ),
            )
            # Check all-converged every 4 iterations after iter 7
            if it >= 7 and (it + 1) % 4 == 0:
                if int(conv_flag.sum().item()) == B:
                    break

        torch.cuda.synchronize()
        t_vis = time.perf_counter() - t0

        # Coupled 3-Band NISP NNLS using radix-80 cuFFT for host_y/j/h too!
        zero_conv = torch.zeros((B,), device="cuda", dtype=torch.int32)
        k_sersic_pad(
            (B,),
            (256,),
            (
                theta.data_ptr(),
                zero_conv.data_ptr(),
                g_try_buf.data_ptr(),
                np.int32(B),
                np.int32(fit_sz),
                np.int32(fit_sz),
                np.int32(pad_sz),
                np.int32(0),
            ),
        )
        g_intr_fft = torch.fft.rfft2(g_try_buf)

        nisp_psf_stack = (
            torch.from_numpy(
                np.stack([psfs["Y"], psfs["J"], psfs["H"]], axis=0).astype(np.float32)
            )
            .cuda()
            .contiguous()
        )
        psf_yjh_ffts = []
        for b in ("Y", "J", "H"):
            pp = np.zeros((pad_sz, pad_sz), dtype=np.float32)
            pp[:psf_sz, :psf_sz] = psfs[b]
            pp = np.roll(np.roll(pp, -ph, axis=0), -ph, axis=1)
            psf_yjh_ffts.append(torch.fft.rfft2(torch.from_numpy(pp).cuda()))
        psf_yjh_fft = torch.stack(psf_yjh_ffts, dim=0)

        hosts_yjh_pad = torch.fft.irfft2(
            g_intr_fft.unsqueeze(1) * psf_yjh_fft.unsqueeze(0), s=(pad_sz, pad_sz)
        )[:, :, :fit_sz, :fit_sz].clamp(min=0.0)
        hosts_yjh_pad = hosts_yjh_pad / hosts_yjh_pad.sum(
            dim=(-2, -1), keepdim=True
        ).clamp(min=1e-8)
        host_y = hosts_yjh_pad[:, 0].contiguous()
        host_j = hosts_yjh_pad[:, 1].contiguous()
        host_h = hosts_yjh_pad[:, 2].contiguous()

        sky_rms_t = torch.tensor(
            [sky_rms_nisp["Y"], sky_rms_nisp["J"], sky_rms_nisp["H"]],
            device="cuda",
            dtype=torch.float32,
        )
        sol_all = torch.empty((B, 9, 9), device="cuda", dtype=torch.float32)
        chi2_all = torch.empty((B, 9), device="cuda", dtype=torch.float32)

        k_nisp(
            (B, 9),
            (256,),
            (
                y_t.data_ptr(),
                j_t.data_ptr(),
                h_t.data_ptr(),
                host_y.data_ptr(),
                host_j.data_ptr(),
                host_h.data_ptr(),
                nisp_psf_stack.data_ptr(),
                theta.data_ptr(),
                sky_rms_t.data_ptr(),
                sol_all.data_ptr(),
                chi2_all.data_ptr(),
                np.int32(B),
                np.int32(fit_sz),
                np.int32(fit_sz),
                np.int32(psf_sz),
            ),
        )
        best_s = chi2_all.argmin(dim=1)
        b_idx = torch.arange(B, device="cuda")
        best_sol = sol_all[b_idx, best_s]
        best_chi2_nisp = chi2_all[b_idx, best_s]

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "elapsed_s": elapsed,
        "vis_elapsed_s": t_vis,
        "nisp_elapsed_s": elapsed - t_vis,
        "cutouts_per_s": B / elapsed,
        "vis_cutouts_per_s": B / t_vis,
        "theta": theta.cpu().numpy().astype(np.float64),
        "nisp_sol": best_sol.cpu().numpy().astype(np.float64),
        "chi2_vis": chi2.cpu().numpy().astype(np.float64),
        "chi2_nisp": best_chi2_nisp.cpu().numpy().astype(np.float64),
        "iters_used": it + 1,
        "n_converged": int(conv_flag.sum().item()),
    }
