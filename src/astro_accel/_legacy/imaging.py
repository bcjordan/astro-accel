"""Compatibility routines for imaging."""

from __future__ import annotations

import ctypes
import math
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .._cache import workspace

try:
    from scipy.fft import irfft2, rfft2
except ModuleNotFoundError:
    # The rolling sky kernel only needs NumPy. Defer SciPy for legacy FFTs.
    def _missing_fft(*args, **kwargs):
        raise ImportError("Install scipy to run image FFTs")

    irfft2 = rfft2 = _missing_fft

_SRC_DIR = Path(__file__).resolve().parent
_CPP_SRC = _SRC_DIR / "astro_image_accel_cpu.cpp"
_CPP_LIB: Optional[ctypes.CDLL] = None
_CPP_BUILD_TRIED = False


def _load_or_build_cpp_lib() -> Optional[ctypes.CDLL]:
    """Compile (once, cached per process) and load the C++17 OpenMP + SIMD shared library."""
    global _CPP_LIB, _CPP_BUILD_TRIED
    if _CPP_LIB is not None:
        return _CPP_LIB
    if _CPP_BUILD_TRIED:
        return None
    _CPP_BUILD_TRIED = True

    is_mac = platform.system() == "Darwin"
    ext = ".dylib" if is_mac else ".so"
    arch = platform.machine()
    lib_path = workspace() / f"libastro_image_accel_{arch}{ext}"

    need_build = (not lib_path.exists()) or (
        lib_path.stat().st_mtime < _CPP_SRC.stat().st_mtime
    )
    if need_build:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            return None
        if is_mac:
            cmd = [
                cxx,
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(_CPP_SRC),
                "-o",
                str(lib_path),
            ]
            # Enable OpenMP if libomp is present on macOS
            if Path("/opt/homebrew/opt/libomp/include").exists():
                cmd = [
                    cxx,
                    "-O3",
                    "-std=c++17",
                    "-Xpreprocessor",
                    "-fopenmp",
                    "-I/opt/homebrew/opt/libomp/include",
                    "-L/opt/homebrew/opt/libomp/lib",
                    "-lomp",
                    "-shared",
                    "-fPIC",
                    str(_CPP_SRC),
                    "-o",
                    str(lib_path),
                ]
        else:
            cmd = [
                cxx,
                "-O3",
                "-march=native",
                "-fopenmp",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(_CPP_SRC),
                "-o",
                str(lib_path),
            ]
        try:
            subprocess.run(
                cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
        except subprocess.CalledProcessError:
            # Portable fallback without -march=native
            cmd_fb = [
                cxx,
                "-O3",
                "-fopenmp",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(_CPP_SRC),
                "-o",
                str(lib_path),
            ]
            try:
                subprocess.run(
                    cmd_fb, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
            except Exception:
                return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        _c_fp = ctypes.POINTER(ctypes.c_float)
        _c_ip = ctypes.POINTER(ctypes.c_int)
        _c_i = ctypes.c_int
        _c_f = ctypes.c_float

        lib.cpp_sersic_and_grad_batch.argtypes = [_c_fp, _c_fp, _c_i, _c_i, _c_i, _c_i]
        lib.cpp_lm_normal_eq_step_batch.argtypes = [
            _c_fp,
            _c_fp,
            _c_fp,
            _c_fp,
            _c_fp,
            _c_fp,
            _c_fp,
            _c_fp,
            _c_i,
            _c_i,
            _c_i,
            _c_i,
        ]
        lib.cpp_lm_eval_accept_batch.argtypes = [
            _c_fp,
            _c_fp,
            _c_fp,
            _c_fp,
            _c_fp,
            _c_fp,
            _c_fp,
            _c_fp,
            _c_i,
            _c_i,
            _c_i,
            _c_i,
        ]
        lib.cpp_coupled_nisp_nnls_batch.argtypes = [_c_fp] * 9 + [
            _c_fp,
            _c_fp,
            _c_i,
            _c_i,
            _c_i,
            _c_i,
        ]
        lib.cpp_shift_stack_trim2.argtypes = [
            _c_fp,
            _c_fp,
            _c_fp,
            _c_fp,
            _c_fp,
            _c_ip,
            _c_i,
            _c_i,
            _c_i,
            _c_i,
            _c_f,
        ]
        lib.cpp_icl_background_sub.argtypes = [
            _c_fp,
            _c_fp,
            _c_fp,
            _c_i,
            _c_i,
            _c_i,
            _c_i,
        ]
        lib.cpp_zogy_freq_fused.argtypes = [_c_fp] * 8 + [_c_i, _c_i, _c_i] + [_c_f] * 5
        _CPP_LIB = lib
        return lib
    except Exception:
        return None


def detect_best_backend() -> str:
    """Detect fastest available compute backend on the current platform."""
    try:
        import torch

        if torch.cuda.is_available():
            try:
                import cupy  # noqa: F401

                return "cuda"
            except Exception:
                return "torch_cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    if _load_or_build_cpp_lib() is not None:
        return "cpp_openmp"
    return "numpy"


def _fp(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _ip(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


# =============================================================================
# C++17 OpenMP + SIMD Python Wrappers
# =============================================================================


def _fit_psf_sersic_cpp(data: Dict[str, Any], n_lm_iters: int = 18) -> Dict[str, Any]:
    lib = _load_or_build_cpp_lib()
    if lib is None:
        raise RuntimeError("C++17 OpenMP library unavailable")

    vis = np.ascontiguousarray(data["vis"], dtype=np.float32)
    rms = np.ascontiguousarray(data["vis_rms"], dtype=np.float32)
    y_im = np.ascontiguousarray(data["Y"], dtype=np.float32)
    j_im = np.ascontiguousarray(data["J"], dtype=np.float32)
    h_im = np.ascontiguousarray(data["H"], dtype=np.float32)
    psfs = data["psfs"]
    init_theta = np.ascontiguousarray(data["truth"]["init_theta"], dtype=np.float32)
    sky_rms_nisp = data["sky_rms_nisp"]

    B, fit_sz, _ = vis.shape
    half = fit_sz // 2
    psf_sz = psfs["VIS"].shape[0]
    ph = psf_sz // 2

    t0 = time.perf_counter()
    yy, xx = np.mgrid[0:fit_sz, 0:fit_sz].astype(np.float32) - half
    fit_mask = (xx * xx + yy * yy) <= (38.5**2)
    var_eff = rms * rms + (0.04 * np.maximum(vis, 0.0)) ** 2 + 1e-8
    inv_var = np.ascontiguousarray(
        np.where(fit_mask[None, :, :], 1.0 / var_eff, 0.0), dtype=np.float32
    )

    psf_vis_small = np.ascontiguousarray(psfs["VIS"], dtype=np.float32)
    psf_pad = np.zeros((fit_sz, fit_sz), dtype=np.float32)
    psf_pad[half - ph : half + ph + 1, half - ph : half + ph + 1] = psf_vis_small
    psf_vis_fft = rfft2(np.fft.ifftshift(psf_pad), workers=-1).astype(np.complex64)

    lb = np.array(
        [-24, -24, -34, -34, 0, 0, -24, -24, math.log(2.4), 0.8, -0.55, -0.55, 0],
        dtype=np.float32,
    )
    ub = np.array(
        [24, 24, 34, 34, 1e4, 1e4, 24, 24, math.log(22.0), 4.0, 0.55, 0.55, 1e4],
        dtype=np.float32,
    )
    theta = np.ascontiguousarray(np.clip(init_theta, lb, ub), dtype=np.float32)
    theta_try = np.empty_like(theta)
    chi2 = np.full(B, 1e30, dtype=np.float32)
    lam = np.full(B, 1e-2, dtype=np.float32)
    g_buf = np.empty((B, 7, fit_sz, fit_sz), dtype=np.float32)
    g_try = np.empty((B, fit_sz, fit_sz), dtype=np.float32)

    for _ in range(n_lm_iters):
        lib.cpp_sersic_and_grad_batch(_fp(theta), _fp(g_buf), B, fit_sz, fit_sz, 1)
        g_conv = np.ascontiguousarray(
            irfft2(
                rfft2(g_buf, axes=(-2, -1), workers=-1) * psf_vis_fft[None, None, :, :],
                s=(fit_sz, fit_sz),
                axes=(-2, -1),
                workers=-1,
            ),
            dtype=np.float32,
        )
        lib.cpp_lm_normal_eq_step_batch(
            _fp(vis),
            _fp(inv_var),
            _fp(psf_vis_small),
            _fp(g_conv),
            _fp(theta),
            _fp(lam),
            _fp(theta_try),
            _fp(chi2),
            B,
            fit_sz,
            fit_sz,
            psf_sz,
        )
        lib.cpp_sersic_and_grad_batch(_fp(theta_try), _fp(g_try), B, fit_sz, fit_sz, 0)
        g_conv_try = np.ascontiguousarray(
            irfft2(
                rfft2(g_try, axes=(-2, -1), workers=-1) * psf_vis_fft[None, :, :],
                s=(fit_sz, fit_sz),
                axes=(-2, -1),
                workers=-1,
            ),
            dtype=np.float32,
        )
        lib.cpp_lm_eval_accept_batch(
            _fp(vis),
            _fp(inv_var),
            _fp(psf_vis_small),
            _fp(g_conv_try),
            _fp(theta_try),
            _fp(theta),
            _fp(chi2),
            _fp(lam),
            B,
            fit_sz,
            fit_sz,
            psf_sz,
        )

    t_vis = time.perf_counter() - t0

    # Coupled 3-Band NISP NNLS in C++17 OpenMP
    lib.cpp_sersic_and_grad_batch(_fp(theta), _fp(g_try), B, fit_sz, fit_sz, 0)
    g_intr_fft = rfft2(g_try, axes=(-2, -1), workers=-1)
    psf_yjh = np.ascontiguousarray(
        np.stack([psfs["Y"], psfs["J"], psfs["H"]], axis=0), dtype=np.float32
    )
    hosts = []
    for b in ("Y", "J", "H"):
        pad = np.zeros((fit_sz, fit_sz), dtype=np.float32)
        pad[half - ph : half + ph + 1, half - ph : half + ph + 1] = psfs[b]
        pf = rfft2(np.fft.ifftshift(pad), workers=-1).astype(np.complex64)
        hb = np.maximum(
            irfft2(
                g_intr_fft * pf[None, :, :],
                s=(fit_sz, fit_sz),
                axes=(-2, -1),
                workers=-1,
            ),
            0.0,
        ).astype(np.float32)
        hb /= np.maximum(hb.sum(axis=(-2, -1), keepdims=True), 1e-8)
        hosts.append(np.ascontiguousarray(hb, dtype=np.float32))

    sky_rms_arr = np.ascontiguousarray(
        [sky_rms_nisp["Y"], sky_rms_nisp["J"], sky_rms_nisp["H"]], dtype=np.float32
    )
    best_sol = np.empty((B, 9), dtype=np.float32)
    best_chi2_nisp = np.empty(B, dtype=np.float32)
    lib.cpp_coupled_nisp_nnls_batch(
        _fp(y_im),
        _fp(j_im),
        _fp(h_im),
        _fp(hosts[0]),
        _fp(hosts[1]),
        _fp(hosts[2]),
        _fp(psf_yjh),
        _fp(theta),
        _fp(sky_rms_arr),
        _fp(best_sol),
        _fp(best_chi2_nisp),
        B,
        fit_sz,
        fit_sz,
        psf_sz,
    )
    elapsed = time.perf_counter() - t0
    return {
        "backend": "cpp_openmp",
        "elapsed_s": elapsed,
        "vis_elapsed_s": t_vis,
        "nisp_elapsed_s": elapsed - t_vis,
        "cutouts_per_s": B / elapsed,
        "vis_cutouts_per_s": B / t_vis,
        "theta": theta.astype(np.float64),
        "nisp_sol": best_sol.astype(np.float64),
        "chi2_vis": chi2.astype(np.float64),
        "chi2_nisp": best_chi2_nisp.astype(np.float64),
    }


def _shift_stack_cpp(
    frames: np.ndarray, dt: np.ndarray, vx: np.ndarray, vy: np.ndarray, k_trim: int = 2
) -> Dict[str, Any]:
    from .image_reference import trimmed_mean_snr_scale

    lib = _load_or_build_cpp_lib()
    if lib is None:
        raise RuntimeError("C++17 OpenMP library unavailable")
    f_c = np.ascontiguousarray(frames, dtype=np.float32)
    dt_c = np.ascontiguousarray(dt, dtype=np.float32)
    vx_c = np.ascontiguousarray(vx, dtype=np.float32)
    vy_c = np.ascontiguousarray(vy, dtype=np.float32)
    n_exp, H, W = f_c.shape
    n_vel = len(vx_c)
    scale = float(trimmed_mean_snr_scale(n_exp, k_trim))
    best_snr = np.empty((H, W), dtype=np.float32)
    best_vid = np.empty((H, W), dtype=np.int32)

    t0 = time.perf_counter()
    lib.cpp_shift_stack_trim2(
        _fp(f_c),
        _fp(dt_c),
        _fp(vx_c),
        _fp(vy_c),
        _fp(best_snr),
        _ip(best_vid),
        n_exp,
        H,
        W,
        n_vel,
        scale,
    )
    elapsed = time.perf_counter() - t0
    return {
        "backend": "cpp_openmp",
        "elapsed_s": elapsed,
        "n_vel": n_vel,
        "vel_per_s": n_vel / elapsed,
        "gpix_samples_per_s": (n_vel * n_exp * H * W) / (elapsed * 1e9),
        "best_snr": best_snr,
        "best_vid": best_vid,
    }


def _icl_cpp(
    sci_tiles: np.ndarray,
    wht_tiles: np.ndarray,
    pix_arcsec: float = 0.03,
    box_arcsec: float = 1.92,
) -> Dict[str, Any]:
    lib = _load_or_build_cpp_lib()
    if lib is None:
        raise RuntimeError("C++17 OpenMP library unavailable")
    sci_c = np.ascontiguousarray(sci_tiles, dtype=np.float32)
    wht_c = np.ascontiguousarray(wht_tiles, dtype=np.float32)
    B, ny, nx = sci_c.shape
    box = max(24, min(64, int(round(box_arcsec / pix_arcsec))))
    out = np.empty_like(sci_c)
    t0 = time.perf_counter()
    lib.cpp_icl_background_sub(_fp(sci_c), _fp(wht_c), _fp(out), B, ny, nx, box)
    elapsed = time.perf_counter() - t0
    mpix = (B * ny * nx) / 1e6
    return {
        "backend": "cpp_openmp",
        "elapsed_s": elapsed,
        "mpix_per_s": mpix / elapsed,
        "sub_tiles": out,
    }


def _zogy_cpp(
    ref_tiles: np.ndarray,
    new_tiles: np.ndarray,
    wht_tiles: np.ndarray,
    psf_r: np.ndarray,
    psf_n: np.ndarray,
    sigma_r: float,
    sigma_n: float,
    fr: float = 1.0,
    fn: float = 1.0,
    hom_sigma_pix: float = 1.35,
) -> Dict[str, Any]:
    lib = _load_or_build_cpp_lib()
    if lib is None:
        raise RuntimeError("C++17 OpenMP library unavailable")
    B, ny, nx = ref_tiles.shape
    nx_r = nx // 2 + 1
    psf_sz = psf_r.shape[0]
    ph = psf_sz // 2
    pr_pad = np.zeros((ny, nx), dtype=np.float32)
    pn_pad = np.zeros((ny, nx), dtype=np.float32)
    pr_pad[:psf_sz, :psf_sz] = psf_r
    pn_pad[:psf_sz, :psf_sz] = psf_n
    pr_pad = np.roll(np.roll(pr_pad, -ph, axis=0), -ph, axis=1)
    pn_pad = np.roll(np.roll(pn_pad, -ph, axis=0), -ph, axis=1)

    fy = np.fft.fftfreq(ny).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(nx).astype(np.float32)[None, :]
    g_hom = np.ascontiguousarray(
        np.exp(-2.0 * (math.pi**2) * (hom_sigma_pix**2) * (fx * fx + fy * fy)),
        dtype=np.float32,
    )

    t0 = time.perf_counter()
    valid = wht_tiles > 0
    r_clean = np.where(valid, ref_tiles, 0.0).astype(np.float32)
    n_clean = np.where(valid, new_tiles, 0.0).astype(np.float32)

    Pr_hat = np.ascontiguousarray(rfft2(pr_pad, workers=-1), dtype=np.complex64)
    Pn_hat = np.ascontiguousarray(rfft2(pn_pad, workers=-1), dtype=np.complex64)
    denom_var = (
        (sigma_n**2) * (fr**2) * (Pr_hat.real**2 + Pr_hat.imag**2)
        + (sigma_r**2) * (fn**2) * (Pn_hat.real**2 + Pn_hat.imag**2)
        + 1e-18
    )
    Fd = (fr * fn) / math.sqrt((sigma_n**2) * (fr**2) + (sigma_r**2) * (fn**2))
    Pd_abs2 = (
        ((fr * fn) ** 2)
        * (Pr_hat.real**2 + Pr_hat.imag**2)
        * (Pn_hat.real**2 + Pn_hat.imag**2)
        / ((Fd**2) * denom_var)
    )
    w_rfft = np.full((ny, nx_r), 2.0, dtype=np.float64)
    w_rfft[:, 0] = 1.0
    if nx % 2 == 0:
        w_rfft[:, -1] = 1.0
    s_var = float(np.sum(w_rfft * Pd_abs2) / (ny * nx))
    s_norm = 1.0 / math.sqrt(max(s_var, 1e-18))
    inv_fd_snorm = float((fr * fn * s_norm) / Fd)

    R_hat = np.ascontiguousarray(
        rfft2(r_clean, axes=(-2, -1), workers=-1), dtype=np.complex64
    )
    N_hat = np.ascontiguousarray(
        rfft2(n_clean, axes=(-2, -1), workers=-1), dtype=np.complex64
    )
    D_hat = np.empty_like(R_hat)
    S_hat = np.empty_like(R_hat)
    H_hat = np.empty_like(R_hat)

    lib.cpp_zogy_freq_fused(
        _fp(R_hat.view(np.float32)),
        _fp(N_hat.view(np.float32)),
        _fp(Pr_hat.view(np.float32)),
        _fp(Pn_hat.view(np.float32)),
        _fp(g_hom),
        _fp(D_hat.view(np.float32)),
        _fp(S_hat.view(np.float32)),
        _fp(H_hat.view(np.float32)),
        B,
        ny,
        nx_r,
        float(sigma_r**2),
        float(sigma_n**2),
        float(fr),
        float(fn),
        inv_fd_snorm,
    )
    diff = irfft2(D_hat, s=(ny, nx), axes=(-2, -1), workers=-1).astype(np.float32)
    snr = np.where(
        valid, irfft2(S_hat, s=(ny, nx), axes=(-2, -1), workers=-1), 0.0
    ).astype(np.float32)
    hom_num = irfft2(H_hat, s=(ny, nx), axes=(-2, -1), workers=-1).astype(np.float32)
    hom_den = irfft2(
        rfft2(valid.astype(np.float32), axes=(-2, -1), workers=-1) * g_hom[None, :, :],
        s=(ny, nx),
        axes=(-2, -1),
        workers=-1,
    ).astype(np.float32)
    hom = np.where(
        (hom_den > 0.2) & valid, hom_num / np.maximum(hom_den, 1e-6), 0.0
    ).astype(np.float32)

    elapsed = time.perf_counter() - t0
    mpix = (B * ny * nx) / 1e6
    return {
        "backend": "cpp_openmp",
        "elapsed_s": elapsed,
        "mpix_per_s": mpix / elapsed,
        "diff": diff,
        "snr": snr,
        "hom": hom,
        "Fd": Fd,
    }


# =============================================================================
# PUBLIC UNIFIED AUTO-DISPATCH API
# =============================================================================


def fit_psf_sersic_multiband(
    data: Dict[str, Any],
    backend: str = "auto",
    n_lm_iters: int = 18,
) -> Dict[str, Any]:
    """Unified batched multi-band coupled PSF + elliptical Sersic + 3-band NISP NNLS solver."""
    be = detect_best_backend() if backend == "auto" else backend
    if be == "cuda":
        from .psf_sersic import solve_psf_sersic_cuda_radix80

        res = solve_psf_sersic_cuda_radix80(data, n_lm_iters=n_lm_iters, pad_sz=80)
        res["backend"] = "cuda"
        return res
    if be in ("torch_cuda", "mps", "torch_cpu"):
        from .psf_sersic import solve_psf_sersic_pytorch_lm

        dev = "cuda" if be == "torch_cuda" else ("mps" if be == "mps" else "cpu")
        res = solve_psf_sersic_pytorch_lm(data, device_str=dev, n_lm_iters=n_lm_iters)
        res["backend"] = be
        return res
    if be == "cpp_openmp":
        return _fit_psf_sersic_cpp(data, n_lm_iters=n_lm_iters)
    from .image_reference import baseline_psf_sersic_scipy_cpu

    res = baseline_psf_sersic_scipy_cpu(data, n_eval=len(data["vis"]))
    res["backend"] = "numpy"
    return res


def shift_and_stack(
    frames: np.ndarray,
    dt: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    backend: str = "auto",
    precision: str = "fp16",
    k_trim: int = 2,
) -> Dict[str, Any]:
    """Unified CR-immune k=2 trimmed-mean shift-and-stack moving-object search."""
    be = detect_best_backend() if backend == "auto" else backend
    if be == "cuda":
        from .shiftstack import run_shift_stack_cuda

        var = (
            f"uniform8_{precision}"
            if precision in ("fp32", "fp16")
            else "uniform8_fp16"
        )
        res = run_shift_stack_cuda(frames, dt, vx, vy, variant=var, k_trim=k_trim)
        res["backend"] = f"cuda_{var}"
        return res
    if be in ("torch_cuda", "mps", "torch_cpu"):
        from .image_reference import baseline_shift_stack_pytorch_gpu

        dev = "cuda" if be == "torch_cuda" else ("mps" if be == "mps" else "cpu")
        res = baseline_shift_stack_pytorch_gpu(
            frames, dt, vx, vy, n_vel_eval=len(vx), k_trim=k_trim, device_str=dev
        )
        res["backend"] = be
        return res
    if be == "cpp_openmp":
        return _shift_stack_cpp(frames, dt, vx, vy, k_trim=k_trim)
    from .image_reference import baseline_shift_stack_numpy_cpu

    res = baseline_shift_stack_numpy_cpu(
        frames, dt, vx, vy, n_vel_eval=len(vx), k_trim=k_trim
    )
    res["backend"] = "numpy"
    return res


def subtract_2d_icl_background(
    sci_tiles: np.ndarray,
    wht_tiles: np.ndarray,
    pix_arcsec: float = 0.03,
    box_arcsec: float = 1.92,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Unified 2D sigma-clipped MAD + separable PCHIP ICL background subtraction."""
    be = detect_best_backend() if backend == "auto" else backend
    if be == "cuda":
        from .zogy_icl import subtract_2d_icl_cuda

        res = subtract_2d_icl_cuda(
            sci_tiles, wht_tiles, pix_arcsec=pix_arcsec, box_arcsec=box_arcsec
        )
        res["backend"] = "cuda"
        return res
    if be == "cpp_openmp":
        return _icl_cpp(
            sci_tiles, wht_tiles, pix_arcsec=pix_arcsec, box_arcsec=box_arcsec
        )
    from .image_reference import baseline_icl_mesh_cpu

    res = baseline_icl_mesh_cpu(
        sci_tiles, wht_tiles, pix_arcsec=pix_arcsec, box_arcsec=box_arcsec
    )
    res["backend"] = "numpy"
    return res


def zogy_diff_and_homogenize(
    ref_tiles: np.ndarray,
    new_tiles: np.ndarray,
    wht_tiles: np.ndarray,
    psf_r: np.ndarray,
    psf_n: np.ndarray,
    sigma_r: float,
    sigma_n: float,
    fr: float = 1.0,
    fn: float = 1.0,
    hom_sigma_pix: float = 1.35,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Unified ZOGY optimal image differencing + PSF homogenization."""
    be = detect_best_backend() if backend == "auto" else backend
    if be == "cuda":
        from .zogy_icl import zogy_psfmatch_cuda

        res = zogy_psfmatch_cuda(
            ref_tiles,
            new_tiles,
            wht_tiles,
            psf_r,
            psf_n,
            sigma_r,
            sigma_n,
            fr,
            fn,
            hom_sigma_pix,
        )
        res["backend"] = "cuda"
        return res
    if be in ("torch_cuda", "mps", "torch_cpu"):
        from .zogy_icl import zogy_psfmatch_pytorch_portable

        dev = "cuda" if be == "torch_cuda" else ("mps" if be == "mps" else "cpu")
        res = zogy_psfmatch_pytorch_portable(
            ref_tiles,
            new_tiles,
            wht_tiles,
            psf_r,
            psf_n,
            sigma_r,
            sigma_n,
            fr,
            fn,
            hom_sigma_pix,
            device_str=dev,
        )
        res["backend"] = be
        return res
    if be == "cpp_openmp":
        return _zogy_cpp(
            ref_tiles,
            new_tiles,
            wht_tiles,
            psf_r,
            psf_n,
            sigma_r,
            sigma_n,
            fr,
            fn,
            hom_sigma_pix,
        )
    from .image_reference import baseline_zogy_psfmatch_cpu

    res = baseline_zogy_psfmatch_cpu(
        ref_tiles,
        new_tiles,
        wht_tiles,
        psf_r,
        psf_n,
        sigma_r,
        sigma_n,
        fr,
        fn,
        hom_sigma_pix,
    )
    res["backend"] = "numpy"
    return res
