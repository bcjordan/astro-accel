"""Compatibility routines for spectral."""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .._cache import workspace

_PKG_DIR = Path(__file__).resolve().parent
_CSRC_DIR = _PKG_DIR / "csrc"
_CACHE_DIR = workspace()

_CPU_LIB: ctypes.CDLL | None = None
_CUDA_LIB: ctypes.CDLL | None = None


def _file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available() and shutil.which("nvcc"))
    except Exception:
        return False


def _has_mps() -> bool:
    try:
        import torch

        return bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
    except Exception:
        return False


def detect_best_backend() -> str:
    """Detect fastest available compute backend on the current host."""
    if _has_cuda():
        return "cuda"
    if _has_mps():
        return "mps"
    if shutil.which("g++") or shutil.which("clang++"):
        return "cpp"
    return "numpy"


def _load_cpu_lib() -> ctypes.CDLL:
    global _CPU_LIB
    if _CPU_LIB is not None:
        return _CPU_LIB
    src = _CSRC_DIR / "spec_cpu_kernels.cpp"
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    arch = platform.machine().lower()
    so_path = _CACHE_DIR / f"libspec_cpu_{arch}_{_file_hash(src)}.so"
    if not so_path.exists():
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            raise RuntimeError(
                "No C++17 compiler (g++ or clang++) found for cpu backend."
            )
        sys_name = platform.system().lower()
        flags = ["-O3", "-std=c++17", "-fno-math-errno", "-shared", "-fPIC"]
        if sys_name == "darwin":
            flags += ["-mcpu=native"]
            # Try OpenMP via Homebrew libomp if available; gracefully fall back to single-threaded C++17 if absent
            omp_cmd = [
                cxx,
                *flags,
                "-Xpreprocessor",
                "-fopenmp",
                "-lomp",
                str(src),
                "-o",
                str(so_path),
            ]
            try:
                subprocess.check_call(omp_cmd, stderr=subprocess.DEVNULL)
            except subprocess.CalledProcessError:
                subprocess.check_call([cxx, *flags, str(src), "-o", str(so_path)])
        else:
            flags += ["-march=native", "-fopenmp"]
            subprocess.check_call([cxx, *flags, str(src), "-o", str(so_path)])

    lib = ctypes.CDLL(str(so_path))
    lib.cpu_fused_sed_chi2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.cpu_batched_lm_qso12.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.cpu_vgw92_lm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.cpu_matched_filter_1d.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    _CPU_LIB = lib
    return lib


def _load_cuda_lib() -> ctypes.CDLL:
    global _CUDA_LIB
    if _CUDA_LIB is not None:
        return _CUDA_LIB
    import torch

    src = _CSRC_DIR / "spec_cuda_kernels.cu"
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}"
    so_path = _CACHE_DIR / f"libspec_cuda_{arch}_{_file_hash(src)}.so"
    if not so_path.exists():
        subprocess.check_call(
            [
                "nvcc",
                "-O3",
                f"-arch={arch}",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                str(src),
                "-o",
                str(so_path),
            ]
        )
    lib = ctypes.CDLL(str(so_path))
    lib.launch_fused_sed_chi2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.launch_batched_lm_qso12.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.launch_vgw92_cuda.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.launch_matched_filter_cuda.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    _CUDA_LIB = lib
    return lib


# ============================================================================
# 1. Exact Optimal-Scale SED / Spectral Template Chi2 Matching
# ============================================================================
def gemm_template_chi2(
    flux: np.ndarray,
    ivar: np.ndarray,
    templates: np.ndarray,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find exact optimal non-negative scale s_it and minimum chi2 across templates.

    Parameters
    ----------
    flux : (N_gal, N_bands) float64
    ivar : (N_gal, N_bands) float64  (masked/invalid bands have ivar = 0)
    templates : (N_tpl, N_bands) float64
    backend : 'auto' | 'cuda' | 'mps' | 'cpp' | 'numpy'

    Returns
    -------
    best_idx : (N_gal,) int32
    best_chi2 : (N_gal,) float64
    best_scale : (N_gal,) float64
    """
    F = np.ascontiguousarray(flux, dtype=np.float64)
    W = np.ascontiguousarray(ivar, dtype=np.float64)
    T = np.ascontiguousarray(templates, dtype=np.float64)
    N, B = F.shape
    M = T.shape[0]
    bk = detect_best_backend() if backend == "auto" else backend

    if bk == "cuda":
        import torch

        lib = _load_cuda_lib()
        dev = torch.device("cuda")
        F_d = torch.from_numpy(F).to(dev)
        W_d = torch.from_numpy(W).to(dev)
        T_d = torch.from_numpy(T).to(dev)
        fs = torch.clamp(F_d.abs().amax(dim=1, keepdim=True), min=1e-30)
        ws = torch.clamp(W_d.amax(dim=1, keepdim=True), min=1e-30)
        W_n = (W_d / ws).to(torch.float32).contiguous()
        WF_n = ((W_d / ws) * (F_d / fs)).to(torch.float32).contiguous()
        T_f = T_d.to(torch.float32).contiguous()
        T2_f = (T_d * T_d).to(torch.float32).contiguous()
        out_idx = torch.empty(N, device=dev, dtype=torch.int32)
        out_chi2 = torch.empty(N, device=dev, dtype=torch.float64)
        out_scale = torch.empty(N, device=dev, dtype=torch.float64)
        lib.launch_fused_sed_chi2(
            F_d.data_ptr(),
            W_d.data_ptr(),
            WF_n.data_ptr(),
            W_n.data_ptr(),
            T_f.data_ptr(),
            T2_f.data_ptr(),
            T_d.data_ptr(),
            N,
            M,
            B,
            out_idx.data_ptr(),
            out_chi2.data_ptr(),
            out_scale.data_ptr(),
        )
        torch.cuda.synchronize()
        return out_idx.cpu().numpy(), out_chi2.cpu().numpy(), out_scale.cpu().numpy()

    if bk == "mps":
        import torch

        dev = torch.device("mps")
        fs = np.maximum(np.max(np.abs(F), axis=1, keepdims=True), 1e-30)
        ws = np.maximum(np.max(W, axis=1, keepdims=True), 1e-30)
        W_n = torch.from_numpy((W / ws).astype(np.float32)).to(dev)
        WF_n = torch.from_numpy(((W / ws) * (F / fs)).astype(np.float32)).to(dev)
        T_fT = torch.from_numpy(T.T.astype(np.float32)).to(dev)
        T2_fT = torch.from_numpy((T * T).T.astype(np.float32)).to(dev)
        best_idx = np.empty(N, dtype=np.int32)
        best_chi2 = np.empty(N, dtype=np.float64)
        best_scale = np.empty(N, dtype=np.float64)
        topk = min(32, M)
        for s0 in range(0, N, 4096):
            s1 = min(N, s0 + 4096)
            num = WF_n[s0:s1] @ T_fT
            den = W_n[s0:s1] @ T2_fT
            gain = (torch.clamp(num, min=0.0) ** 2) / torch.clamp(den, min=1e-30)
            top_i = torch.topk(gain, k=topk, dim=1, sorted=False).indices.cpu().numpy()
            # Exact FP64 residual re-score on CPU (MPS lacks native FP64)
            Tk = T[top_i]  # (G, K, B)
            Fk = F[s0:s1, None, :]
            Wk = W[s0:s1, None, :]
            n64 = np.sum(Wk * Fk * Tk, axis=2)
            d64 = np.sum(Wk * Tk * Tk, axis=2)
            sc64 = np.maximum(0.0, n64 / np.maximum(d64, 1e-30))
            r64 = Fk - sc64[:, :, None] * Tk
            c64 = np.sum(Wk * r64 * r64, axis=2)
            mk = np.argmin(c64, axis=1)
            row = np.arange(s1 - s0)
            best_idx[s0:s1] = top_i[row, mk]
            best_chi2[s0:s1] = c64[row, mk]
            best_scale[s0:s1] = sc64[row, mk]
        return best_idx, best_chi2, best_scale

    if bk == "cpp":
        lib = _load_cpu_lib()
        fs = np.maximum(np.max(np.abs(F), axis=1, keepdims=True), 1e-30)
        ws = np.maximum(np.max(W, axis=1, keepdims=True), 1e-30)
        W_n = np.ascontiguousarray((W / ws).astype(np.float32))
        WF_n = np.ascontiguousarray(((W / ws) * (F / fs)).astype(np.float32))
        T_t = np.ascontiguousarray(T.T.astype(np.float32))
        T2_t = np.ascontiguousarray((T * T).T.astype(np.float32))
        out_idx = np.empty(N, dtype=np.int32)
        out_chi2 = np.empty(N, dtype=np.float64)
        out_scale = np.empty(N, dtype=np.float64)
        lib.cpu_fused_sed_chi2(
            F.ctypes.data,
            W.ctypes.data,
            WF_n.ctypes.data,
            W_n.ctypes.data,
            T_t.ctypes.data,
            T2_t.ctypes.data,
            T.ctypes.data,
            N,
            M,
            B,
            out_idx.ctypes.data,
            out_chi2.ctypes.data,
            out_scale.ctypes.data,
        )
        return out_idx, out_chi2, out_scale

    # Zero-compiler OpenBLAS FP64 GEMM fallback
    WF = W * F
    T_T = np.ascontiguousarray(T.T)
    T2_T = np.ascontiguousarray((T * T).T)
    best_idx = np.empty(N, dtype=np.int32)
    best_chi2 = np.empty(N, dtype=np.float64)
    best_scale = np.empty(N, dtype=np.float64)
    for s0 in range(0, N, 1024):
        s1 = min(N, s0 + 1024)
        num = np.maximum(WF[s0:s1] @ T_T, 0.0)
        den = np.maximum(W[s0:s1] @ T2_T, 1e-30)
        idx_b = np.argmax((num * num) / den, axis=1)
        t_win = T[idx_b]
        n_w = np.sum(WF[s0:s1] * t_win, axis=1)
        d_w = np.sum(W[s0:s1] * t_win * t_win, axis=1)
        sc = np.maximum(0.0, n_w / np.maximum(d_w, 1e-30))
        r = F[s0:s1] - sc[:, None] * t_win
        best_idx[s0:s1] = idx_b
        best_chi2[s0:s1] = np.sum(W[s0:s1] * r * r, axis=1)
        best_scale[s0:s1] = sc
    return best_idx, best_chi2, best_scale


# ============================================================================
# 2. Batched 12-Param Nonlinear Spectral Levenberg-Marquardt Fitter
# ============================================================================
def batched_lm_spectral_fit(
    flux: np.ndarray,
    ivar: np.ndarray,
    p_init: np.ndarray,
    x: np.ndarray,
    fe_tpl: np.ndarray,
    vhb: np.ndarray,
    vo3a: np.ndarray,
    vo3b: np.ndarray,
    max_iter: int = 60,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Simultaneous 12-parameter nonlinear spectral fit for QSO Hbeta + [O III] + Fe II + continuum."""
    F = np.ascontiguousarray(flux, dtype=np.float64)
    W = np.ascontiguousarray(ivar, dtype=np.float64)
    P0 = np.ascontiguousarray(p_init, dtype=np.float64)
    xa = np.ascontiguousarray(x, dtype=np.float64)
    fe = np.ascontiguousarray(fe_tpl, dtype=np.float64)
    vh = np.ascontiguousarray(vhb, dtype=np.float64)
    v5 = np.ascontiguousarray(vo3a, dtype=np.float64)
    v4 = np.ascontiguousarray(vo3b, dtype=np.float64)
    N_spec, N_pix = F.shape
    bk = detect_best_backend() if backend == "auto" else backend

    if bk == "cuda":
        import torch

        lib = _load_cuda_lib()
        dev = torch.device("cuda")
        ft, wt, pt = (
            torch.from_numpy(F).to(dev),
            torch.from_numpy(W).to(dev),
            torch.from_numpy(P0).to(dev),
        )
        xt, fet, vht = (
            torch.from_numpy(xa).to(dev),
            torch.from_numpy(fe).to(dev),
            torch.from_numpy(vh).to(dev),
        )
        v5t, v4t = torch.from_numpy(v5).to(dev), torch.from_numpy(v4).to(dev)
        p_out = torch.empty_like(pt)
        c_out = torch.empty(N_spec, device=dev, dtype=torch.float64)
        lib.launch_batched_lm_qso12(
            ft.data_ptr(),
            wt.data_ptr(),
            pt.data_ptr(),
            xt.data_ptr(),
            fet.data_ptr(),
            vht.data_ptr(),
            v5t.data_ptr(),
            v4t.data_ptr(),
            N_spec,
            N_pix,
            max_iter,
            p_out.data_ptr(),
            c_out.data_ptr(),
        )
        torch.cuda.synchronize()
        return p_out.cpu().numpy(), c_out.cpu().numpy()

    # On Apple Silicon (mps) or x86_64/ARM64 CPU, C++17 OpenMP+SIMD executes exact FP64 LM cleanly
    if bk in ("cpp", "mps"):
        lib = _load_cpu_lib()
        p_out = np.empty_like(P0)
        c_out = np.empty(N_spec, dtype=np.float64)
        lib.cpu_batched_lm_qso12(
            F.ctypes.data,
            W.ctypes.data,
            P0.ctypes.data,
            xa.ctypes.data,
            fe.ctypes.data,
            vh.ctypes.data,
            v5.ctypes.data,
            v4.ctypes.data,
            N_spec,
            N_pix,
            max_iter,
            p_out.ctypes.data,
            c_out.ctypes.data,
        )
        return p_out, c_out

    raise ValueError(f"Unsupported backend for batched_lm_spectral_fit: {bk}")


# ============================================================================
# 3. Fused van Groningen & Wanders (1992) [O III] Differential Rescaling
# ============================================================================
def vgw92_differential_rescale(
    flux_a: np.ndarray,
    ivar_a: np.ndarray,
    flux_b: np.ndarray,
    lam: np.ndarray,
    p_init: np.ndarray | None = None,
    max_iter: int = 60,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact van Groningen & Wanders (1992) [O III] differential rescaling (s, dlam, sig_k, b0, b1)."""
    FA = np.ascontiguousarray(flux_a, dtype=np.float64)
    WA = np.ascontiguousarray(ivar_a, dtype=np.float64)
    FB = np.ascontiguousarray(flux_b, dtype=np.float64)
    L = np.ascontiguousarray(lam, dtype=np.float64)
    N_pairs, N_pix = FA.shape
    x = np.ascontiguousarray(
        (L - 0.5 * (L[0] + L[-1])) / max(0.5 * (L[-1] - L[0]), 1e-9), dtype=np.float64
    )
    dlam_pix = float(L[1] - L[0])
    if p_init is None:
        P0 = np.tile(
            np.array([1.0, 0.0, 1.5, 0.0, 0.0], dtype=np.float64), (N_pairs, 1)
        )
    else:
        P0 = np.ascontiguousarray(p_init, dtype=np.float64)

    bk = detect_best_backend() if backend == "auto" else backend
    if bk == "cuda":
        import torch

        lib = _load_cuda_lib()
        dev = torch.device("cuda")
        fat, wat, fbt, pt = (
            torch.from_numpy(FA).to(dev),
            torch.from_numpy(WA).to(dev),
            torch.from_numpy(FB).to(dev),
            torch.from_numpy(P0).to(dev),
        )
        xt = torch.from_numpy(x).to(dev)
        p_out = torch.empty_like(pt)
        c_out = torch.empty(N_pairs, device=dev, dtype=torch.float64)
        lib.launch_vgw92_cuda(
            fat.data_ptr(),
            wat.data_ptr(),
            fbt.data_ptr(),
            pt.data_ptr(),
            xt.data_ptr(),
            dlam_pix,
            N_pairs,
            N_pix,
            max_iter,
            p_out.data_ptr(),
            c_out.data_ptr(),
        )
        torch.cuda.synchronize()
        return p_out.cpu().numpy(), c_out.cpu().numpy()

    lib = _load_cpu_lib()
    p_out = np.empty_like(P0)
    c_out = np.empty(N_pairs, dtype=np.float64)
    lib.cpu_vgw92_lm(
        FA.ctypes.data,
        WA.ctypes.data,
        FB.ctypes.data,
        P0.ctypes.data,
        x.ctypes.data,
        dlam_pix,
        N_pairs,
        N_pix,
        max_iter,
        p_out.ctypes.data,
        c_out.ctypes.data,
    )
    return p_out, c_out


# ============================================================================
# 4. Parallel 1D Matched-Filter Emission-Line Scanner
# ============================================================================
def matched_filter_1d_scan(
    flux: np.ndarray,
    ivar: np.ndarray,
    templates: np.ndarray,
    c_idx: np.ndarray,
    x_win: np.ndarray,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact weighted Gram-Schmidt [1, x] orthogonalized 1D emission-line scanner."""
    F = np.ascontiguousarray(flux, dtype=np.float32)
    I = np.ascontiguousarray(ivar, dtype=np.float32)
    T = np.ascontiguousarray(templates, dtype=np.float32)
    ci = np.ascontiguousarray(c_idx, dtype=np.int32)
    xw = np.ascontiguousarray(x_win, dtype=np.float32)
    N_spec, N_pix = F.shape
    N_z, N_w, win_len = T.shape
    bk = detect_best_backend() if backend == "auto" else backend

    if bk == "cuda":
        import torch

        lib = _load_cuda_lib()
        dev = torch.device("cuda")
        ft, it, tt = (
            torch.from_numpy(F).to(dev),
            torch.from_numpy(I).to(dev),
            torch.from_numpy(T).to(dev),
        )
        cit, xwt = torch.from_numpy(ci).to(dev), torch.from_numpy(xw).to(dev)
        osnr = torch.empty(N_spec, device=dev, dtype=torch.float32)
        oiz = torch.empty(N_spec, device=dev, dtype=torch.int32)
        oiw = torch.empty(N_spec, device=dev, dtype=torch.int32)
        lib.launch_matched_filter_cuda(
            ft.data_ptr(),
            it.data_ptr(),
            tt.data_ptr(),
            cit.data_ptr(),
            xwt.data_ptr(),
            N_spec,
            N_pix,
            N_z,
            N_w,
            win_len,
            osnr.data_ptr(),
            oiz.data_ptr(),
            oiw.data_ptr(),
        )
        torch.cuda.synchronize()
        return osnr.cpu().numpy(), oiz.cpu().numpy(), oiw.cpu().numpy()

    if bk == "mps":
        import torch

        dev = torch.device("mps")
        ft, it, tt = (
            torch.from_numpy(F).to(dev),
            torch.from_numpy(I).to(dev),
            torch.from_numpy(T).to(dev),
        )
        cit = torch.from_numpy(ci.astype(np.int64)).to(dev)
        xwt = torch.from_numpy(xw).to(dev).view(1, 1, win_len)
        hw = win_len // 2
        pix_idx = (
            cit.unsqueeze(1) + torch.arange(-hw, hw + 1, device=dev).unsqueeze(0)
        ).reshape(-1)
        osnr = torch.empty(N_spec, device=dev, dtype=torch.float32)
        oiz = torch.empty(N_spec, device=dev, dtype=torch.int32)
        oiw = torch.empty(N_spec, device=dev, dtype=torch.int32)
        for s0 in range(0, N_spec, 32):
            s1 = min(N_spec, s0 + 32)
            B = s1 - s0
            y = ft[s0:s1][:, pix_idx].reshape(B, N_z, win_len)
            wt = it[s0:s1][:, pix_idx].reshape(B, N_z, win_len)
            w0 = wt.sum(dim=-1, keepdim=True)
            w0s = torch.clamp(w0, min=1e-12)
            mx = (wt * xwt).sum(dim=-1, keepdim=True) / w0s
            x0 = xwt - mx
            w1 = (wt * x0 * x0).sum(dim=-1, keepdim=True)
            w1s = torch.clamp(w1, min=1e-12)
            win_ok = (
                ((wt > 0.0).sum(dim=-1) >= 10)
                & (w0.squeeze(-1) > 1e-10)
                & (w1.squeeze(-1) > 1e-10)
            )
            wt4, x04, T4 = wt.unsqueeze(2), x0.unsqueeze(2), tt.unsqueeze(0)
            c0 = (wt4 * T4).sum(dim=-1, keepdim=True) / w0s.unsqueeze(2)
            c1 = (wt4 * x04 * T4).sum(dim=-1, keepdim=True) / w1s.unsqueeze(2)
            tp = T4 - c0 - c1 * x04
            Il = (wt4 * tp * tp).sum(dim=-1)
            Sl = (wt4 * tp * y.unsqueeze(2)).sum(dim=-1)
            ok = win_ok.unsqueeze(2) & (Il > 1e-10)
            snr = torch.where(
                ok,
                Sl / torch.sqrt(torch.clamp(Il, min=1e-30)),
                torch.full_like(Sl, -1e30),
            )
            mv, mk = snr.reshape(B, -1).max(dim=1)
            osnr[s0:s1] = mv
            oiz[s0:s1] = (mk // N_w).to(torch.int32)
            oiw[s0:s1] = (mk % N_w).to(torch.int32)
        return osnr.cpu().numpy(), oiz.cpu().numpy(), oiw.cpu().numpy()

    lib = _load_cpu_lib()
    osnr = np.empty(N_spec, dtype=np.float32)
    oiz = np.empty(N_spec, dtype=np.int32)
    oiw = np.empty(N_spec, dtype=np.int32)
    lib.cpu_matched_filter_1d(
        F.ctypes.data,
        I.ctypes.data,
        T.ctypes.data,
        ci.ctypes.data,
        xw.ctypes.data,
        N_spec,
        N_pix,
        N_z,
        N_w,
        win_len,
        osnr.ctypes.data,
        oiz.ctypes.data,
        oiw.ctypes.data,
    )
    return osnr, oiz, oiw


# ============================================================================
# 5. High-Throughput Async Partial-HDU S3 Byte-Range FITS Reader
# ============================================================================
def _parse_fits_hdr(buf: bytes) -> tuple[dict[str, str], int]:
    n_cards = len(buf) // 80
    end_pos = -1
    for i in range(n_cards):
        card = buf[i * 80 : (i + 1) * 80]
        if card[:3] == b"END" and card[3:].strip() == b"":
            end_pos = i * 80
            break
    if end_pos < 0:
        return {}, -1
    kv: dict[str, str] = {}
    for i in range(0, end_pos, 80):
        c = buf[i : i + 80].decode("latin1")
        if c[8:10] == "= ":
            val = c[10:].split(" /")[0].strip()
            if val.startswith("'"):
                val = c[10:].split("'")[1].strip()
            kv[c[:8].strip()] = val
    return kv, ((end_pos // 2880) + 1) * 2880


def _hdu_nbytes(kv: dict[str, str]) -> int:
    na = int(kv.get("NAXIS", 0))
    if na == 0:
        return 0
    sz = abs(int(kv.get("BITPIX", 8))) // 8
    for a in range(1, na + 1):
        sz *= int(kv[f"NAXIS{a}"])
    return sz + int(kv.get("PCOUNT", 0))


def _fibermap_col(kv: dict[str, str], colname: str = "TARGETID") -> tuple[int, int]:
    sz_map = {"L": 1, "B": 1, "I": 2, "J": 4, "K": 8, "E": 4, "D": 8, "A": 1}
    off = 0
    for i in range(1, int(kv.get("TFIELDS", 0)) + 1):
        tf = kv[f"TFORM{i}"].strip()
        j = 0
        while j < len(tf) and tf[j].isdigit():
            j += 1
        cb = (int(tf[:j]) if j > 0 else 1) * sz_map[tf[j:]]
        if kv[f"TTYPE{i}"].strip() == colname:
            return off, cb
        off += cb
    raise KeyError(f"Column {colname} not found in FIBERMAP")


def s3_partial_fits_read(
    bucket: str,
    keys_and_targetids: list[tuple[str, list[int]]],
    region: str = "us-west-2",
    max_connections: int = 128,
    gap_threshold: int = 65536,
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Read ONLY requested TARGETID rows (B/R/Z WAVELENGTH, FLUX, IVAR, MASK) from DESI FITS on S3.

    Uses async 128-socket HTTP/1.1 keep-alive `aiohttp` with 3-RTT speculative layout prediction
    (verified against Z_MASK EXTNAME header) + coalesced row-range merging + automatic fallback
    to exact 2880-byte FITS header walking if any HDU header differs.
    """
    import aiohttp

    base_url = f"https://{bucket}.s3.{region}.amazonaws.com"

    def _coalesce(
        data_off: int, row_indices: list[int], row_bytes: int
    ) -> list[tuple[int, int, list[tuple[int, int]]]]:
        pairs = sorted((ri, pos) for pos, ri in enumerate(row_indices))
        groups: list[tuple[int, int, list[tuple[int, int]]]] = []
        for ri, pos in pairs:
            s = data_off + ri * row_bytes
            e = s + row_bytes
            if not groups or s - groups[-1][1] > gap_threshold:
                groups.append((s, e, [(pos, 0)]))
            else:
                gs, ge, items = groups[-1]
                items.append((pos, s - gs))
                groups[-1] = (gs, max(ge, e), items)
        return groups

    async def _run() -> dict[str, Any]:
        if not keys_and_targetids:
            return {}
        conn = aiohttp.TCPConnector(
            limit=max_connections, limit_per_host=max_connections, ttl_dns_cache=300
        )
        timeout = aiohttp.ClientTimeout(total=60)
        async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:

            async def fetch_range(url: str, a: int, b_excl: int) -> bytes:
                headers = {"Range": f"bytes={a}-{b_excl - 1}"}
                for attempt in range(4):
                    try:
                        async with session.get(url, headers=headers) as resp:
                            if resp.status in (200, 206):
                                return await resp.read()
                    except Exception:
                        if attempt == 3:
                            raise
                        await asyncio.sleep(0.1 * (attempt + 1))
                raise RuntimeError(f"Range GET failed: {url} [{a}:{b_excl}]")

            async def walk_layout(url: str) -> dict[str, dict[str, Any]]:
                async with session.head(url) as hr:
                    fsize = int(hr.headers["Content-Length"])
                off, hdus = 0, {}
                while off < fsize:
                    b = await fetch_range(
                        url, off, min(off + (23040 if off == 0 else 5760), fsize)
                    )
                    kv, hl = _parse_fits_hdr(b)
                    while hl < 0:
                        b += await fetch_range(
                            url, off + len(b), min(off + len(b) + 11520, fsize)
                        )
                        kv, hl = _parse_fits_hdr(b)
                    nb = _hdu_nbytes(kv)
                    name = kv.get("EXTNAME", "PRIMARY").strip()
                    shape = [
                        int(kv[f"NAXIS{a}"])
                        for a in range(1, int(kv.get("NAXIS", 0)) + 1)
                    ]
                    hdus[name] = {
                        "hdr_off": off,
                        "hdr_len": hl,
                        "data_off": off + hl,
                        "nbytes": nb,
                        "shape": shape,
                        "kv": kv,
                    }
                    if name == "Z_MASK":
                        break
                    off = off + hl + ((nb + 2879) // 2880) * 2880
                return hdus

            ref_url = f"{base_url}/{keys_and_targetids[0][0]}"
            ref_hdus = await walk_layout(ref_url)
            hdu_order = list(ref_hdus.keys())
            hdr_lens = {k: ref_hdus[k]["hdr_len"] for k in hdu_order}
            arm_nwav = {
                arm: ref_hdus[f"{arm}_WAVELENGTH"]["shape"][0]
                for arm in ("B", "R", "Z")
            }
            w_blobs = await asyncio.gather(
                *[
                    fetch_range(
                        ref_url,
                        ref_hdus[f"{arm}_WAVELENGTH"]["data_off"],
                        ref_hdus[f"{arm}_WAVELENGTH"]["data_off"]
                        + ref_hdus[f"{arm}_WAVELENGTH"]["nbytes"],
                    )
                    for arm in ("B", "R", "Z")
                ]
            )
            cached_waves = {
                arm: np.frombuffer(wb, dtype=">f8").astype(np.float64)
                for arm, wb in zip(("B", "R", "Z"), w_blobs)
            }
            scores_rl = ref_hdus["SCORES"]["shape"][0] if "SCORES" in ref_hdus else 0

            async def fetch_one(
                key: str, want_tids: list[int]
            ) -> tuple[str, dict[str, tuple]]:
                url = f"{base_url}/{key}"
                # RTT 1: PRIMARY + FIBERMAP headers
                buf0 = await fetch_range(url, 0, 23040)
                kv0, hl0 = _parse_fits_hdr(buf0)
                pos1 = hl0 + ((_hdu_nbytes(kv0) + 2879) // 2880) * 2880
                kv1, hl1 = _parse_fits_hdr(buf0[pos1:])
                while hl1 < 0:
                    buf0 += await fetch_range(url, len(buf0), len(buf0) + 11520)
                    kv1, hl1 = _parse_fits_hdr(buf0[pos1:])
                fm_off, fm_nb = pos1 + hl1, _hdu_nbytes(kv1)
                rowlen, nrows = int(kv1["NAXIS1"]), int(kv1["NAXIS2"])
                tid_off, tid_sz = _fibermap_col(kv1, "TARGETID")
                exp_hdr_off = fm_off + ((fm_nb + 2879) // 2880) * 2880

                # RTT 2: FIBERMAP data + EXP_FIBERMAP header in parallel
                raw_fm, raw_eh = await asyncio.gather(
                    fetch_range(url, fm_off, fm_off + fm_nb),
                    fetch_range(url, exp_hdr_off, exp_hdr_off + 11520),
                )
                arr_fm = np.frombuffer(raw_fm, dtype=np.uint8).reshape(nrows, rowlen)
                tids = (
                    np.ascontiguousarray(arr_fm[:, tid_off : tid_off + tid_sz])
                    .view(">i8")
                    .ravel()
                    .astype(np.int64)
                )
                pos_map = {int(t): i for i, t in enumerate(tids)}
                rows = [pos_map[int(t)] for t in want_tids if int(t) in pos_map]

                kv_e, hl_e = _parse_fits_hdr(raw_eh)
                while hl_e < 0:
                    raw_eh += await fetch_range(
                        url,
                        exp_hdr_off + len(raw_eh),
                        exp_hdr_off + len(raw_eh) + 11520,
                    )
                    kv_e, hl_e = _parse_fits_hdr(raw_eh)

                off = exp_hdr_off + hl_e + ((_hdu_nbytes(kv_e) + 2879) // 2880) * 2880
                pred: dict[str, tuple[int, int]] = {}
                for name in hdu_order:
                    if name in ("PRIMARY", "FIBERMAP", "EXP_FIBERMAP"):
                        continue
                    hl = hdr_lens[name]
                    if name == "SCORES":
                        nb = scores_rl * nrows
                    elif name.endswith("_WAVELENGTH"):
                        nb = arm_nwav[name[0]] * 8
                    elif name.endswith(("_FLUX", "_IVAR", "_MASK")):
                        nb = arm_nwav[name[0]] * nrows * 4
                    elif name.endswith("_RESOLUTION"):
                        nb = arm_nwav[name[0]] * ref_hdus[name]["shape"][1] * nrows * 4
                    else:
                        nb = ref_hdus[name]["nbytes"]
                    pred[name] = (off, off + hl)
                    off = off + hl + ((nb + 2879) // 2880) * 2880

                # RTT 3: Z_MASK header verification + ALL coalesced B/R/Z FLUX/IVAR/MASK target rows in parallel!
                zm_hdr_off, _ = pred["Z_MASK"]
                req_coros = [fetch_range(url, zm_hdr_off, zm_hdr_off + 2880)]
                req_meta = []
                for arm in ("B", "R", "Z"):
                    nwav, row_b = arm_nwav[arm], arm_nwav[arm] * 4
                    for kind in ("FLUX", "IVAR", "MASK"):
                        d_off = pred[f"{arm}_{kind}"][1]
                        for gs, ge, items in _coalesce(d_off, rows, row_b):
                            req_coros.append(fetch_range(url, gs, ge))
                            req_meta.append((arm, kind, nwav, items))

                blobs_all = await asyncio.gather(*req_coros)
                kv_zm, _ = _parse_fits_hdr(blobs_all[0])
                if kv_zm.get("EXTNAME", "").strip() != "Z_MASK":
                    hdus_fb = await walk_layout(url)
                    req_coros, req_meta = [], []
                    for arm in ("B", "R", "Z"):
                        nwav, row_b = (
                            hdus_fb[f"{arm}_WAVELENGTH"]["shape"][0],
                            hdus_fb[f"{arm}_WAVELENGTH"]["shape"][0] * 4,
                        )
                        for kind in ("FLUX", "IVAR", "MASK"):
                            d_off = hdus_fb[f"{arm}_{kind}"]["data_off"]
                            for gs, ge, items in _coalesce(d_off, rows, row_b):
                                req_coros.append(fetch_range(url, gs, ge))
                                req_meta.append((arm, kind, nwav, items))
                    blobs = await asyncio.gather(*req_coros)
                else:
                    blobs = blobs_all[1:]

                out_arms: dict[str, Any] = {
                    arm: [
                        cached_waves[arm],
                        np.empty((len(rows), arm_nwav[arm]), dtype=np.float32),
                        np.empty((len(rows), arm_nwav[arm]), dtype=np.float32),
                        np.empty((len(rows), arm_nwav[arm]), dtype=np.int32),
                    ]
                    for arm in ("B", "R", "Z")
                }
                slot_dt = {"FLUX": (1, ">f4"), "IVAR": (2, ">f4"), "MASK": (3, ">i4")}
                for (arm, kind, nwav, items), bl in zip(req_meta, blobs):
                    sl, dt = slot_dt[kind]
                    for pos_i, loc_off in items:
                        out_arms[arm][sl][pos_i] = np.frombuffer(
                            bl, dtype=dt, count=nwav, offset=loc_off
                        )
                return key, {arm: tuple(v) for arm, v in out_arms.items()}

            pairs = await asyncio.gather(
                *[fetch_one(k, tids) for k, tids in keys_and_targetids]
            )
            return dict(pairs)

    return asyncio.run(_run())
