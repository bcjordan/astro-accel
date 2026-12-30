"""Compatibility routines for timeseries."""

from __future__ import annotations

import ctypes
import math
import os
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .._cache import workspace

PKG_ROOT = Path(__file__).resolve().parent
CSRC_DIR = PKG_ROOT / "csrc"

_CUDA_LS_EXTRA_SRC = r"""
extern "C" __global__
void spread_es10_batched_real(
    const double* __restrict__ t_batch,
    const float*  __restrict__ w_batch,
    const float*  __restrict__ wy_batch,
    const int B,
    const int N_t,
    const double df,
    const int M_grid,
    const float beta,
    float* __restrict__ grids
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N_t;
    if (idx >= total) return;
    int b = idx / N_t;
    double frac = df * t_batch[idx];
    frac = frac - floor(frac);
    double u = frac * (double)M_grid;
    int m0 = (int)floor(u) - 4;
    float wi = w_batch[idx];
    float wyi = wy_batch[idx];
    float* gw = grids + ((long long)(2 * b) * M_grid);
    float* gwy = grids + ((long long)(2 * b + 1) * M_grid);
    const float inv_hw = 0.2f;
    #pragma unroll
    for (int d = 0; d < 10; ++d) {
        int mg = m0 + d;
        float z = (float)((double)mg - u) * inv_hw;
        float a = 1.0f - z * z;
        float kw = (a > 0.0f) ? __expf(beta * (sqrtf(a) - 1.0f)) : 0.0f;
        if (mg < 0) mg += M_grid;
        else if (mg >= M_grid) mg -= M_grid;
        atomicAdd(&gw[mg], kw * wi);
        atomicAdd(&gwy[mg], kw * wyi);
    }
}

extern "C" __global__
void score_es_batched_rfft(
    const float2* __restrict__ Fgrids,
    const float*  __restrict__ inv_psi,
    const float*  __restrict__ yy_batch,
    const int B,
    const int M_rfft,
    const int k_min,
    const int k_max,
    float* __restrict__ out_max_ls1,
    int*   __restrict__ out_k_ls1,
    float* __restrict__ out_max_h4,
    int*   __restrict__ out_k_h4
) {
    __shared__ float s_ls1[256], s_h4[256];
    __shared__ int   i_ls1[256], i_h4[256];

    int b = blockIdx.y;
    int blk = blockIdx.x;
    int n_blk = gridDim.x;
    int tid = threadIdx.x;
    int n_f = k_max - k_min;

    const float2* Fw  = Fgrids + ((long long)(2 * b) * M_rfft);
    const float2* Fwy = Fgrids + ((long long)(2 * b + 1) * M_rfft);
    float inv_yy = 1.0f / fmaxf(yy_batch[b], 1e-18f);

    float best_ls1 = -1.0f, best_h4 = -1.0f;
    int best_k1 = k_min, best_k4 = k_min;

    int idx0 = blk * 256 + tid;
    int stride = n_blk * 256;
    for (int i = idx0; i < n_f; i += stride) {
        int k = k_min + i;
        float d1 = inv_psi[k], d2 = inv_psi[2 * k], d3 = inv_psi[3 * k], d4 = inv_psi[4 * k];
        float2 y1 = Fwy[k], w1 = Fw[k], w2 = Fw[2 * k];
        float YC = y1.x * d1, YS = -y1.y * d1;
        float C  = w1.x * d1, S  = -w1.y * d1;
        float C2 = w2.x * d2, S2 = -w2.y * d2;
        float CC = 0.5f * (1.0f + C2) - C * C;
        float SS = 0.5f * (1.0f - C2) - S * S;
        float CS = 0.5f * S2 - C * S;
        float D  = fmaxf(CC * SS - CS * CS, 1e-12f);
        float p_ls1 = (SS * YC * YC + CC * YS * YS - 2.0f * CS * YC * YS) * inv_yy / D;

        float2 y2 = Fwy[2 * k], y3 = Fwy[3 * k], y4 = Fwy[4 * k];
        float p1 = (y1.x * y1.x + y1.y * y1.y) * (d1 * d1);
        float p2 = (y2.x * y2.x + y2.y * y2.y) * (d2 * d2);
        float p3 = (y3.x * y3.x + y3.y * y3.y) * (d3 * d3);
        float p4 = (y4.x * y4.x + y4.y * y4.y) * (d4 * d4);
        float p_h4 = (p1 + p2 + 0.85f * p3 + 0.70f * p4) * inv_yy;

        if (p_ls1 > best_ls1) { best_ls1 = p_ls1; best_k1 = k; }
        if (p_h4  > best_h4)  { best_h4  = p_h4;  best_k4 = k; }
    }

    s_ls1[tid] = best_ls1; i_ls1[tid] = best_k1;
    s_h4[tid]  = best_h4;  i_h4[tid]  = best_k4;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            if (s_ls1[tid + off] > s_ls1[tid]) { s_ls1[tid] = s_ls1[tid + off]; i_ls1[tid] = i_ls1[tid + off]; }
            if (s_h4[tid + off]  > s_h4[tid])  { s_h4[tid]  = s_h4[tid + off];  i_h4[tid]  = i_h4[tid + off];  }
        }
        __syncthreads();
    }
    if (tid == 0) {
        int oidx = b * n_blk + blk;
        out_max_ls1[oidx] = s_ls1[0]; out_k_ls1[oidx] = i_ls1[0];
        out_max_h4[oidx]  = s_h4[0];  out_k_h4[oidx]  = i_h4[0];
    }
}
"""


def _split_dekker_f32(arr_f64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hi = np.ascontiguousarray(arr_f64, dtype=np.float32)
    lo = np.ascontiguousarray(arr_f64 - hi.astype(np.float64), dtype=np.float32)
    return hi, lo


def _next_smooth_235(n: int) -> int:
    """Return smallest 2^a * 3^b * 5^c >= n (always even for RFFT)."""
    best = 1 << 30
    p2 = 2
    while p2 < best:
        p3 = p2
        while p3 < best:
            p5 = p3
            while p5 < n:
                p5 *= 5
            if p5 < best:
                best = p5
            if p3 >= n:
                break
            p3 *= 3
        if p2 >= n:
            break
        p2 *= 2
    return best


def _compute_es10_inv_psi(m_grid: int, k_limit: int, beta: float) -> np.ndarray:
    from numpy.polynomial.legendre import leggauss

    u, w_gl = leggauss(64)
    pos = u > 0
    u_p = u[pos]
    w_p = 2.0 * 5.0 * w_gl[pos]
    psi_u = np.exp(beta * (np.sqrt(1.0 - u_p * u_p) - 1.0)) * w_p
    ks = np.arange(k_limit + 1, dtype=np.float64)
    ang = (2.0 * np.pi * 5.0 / float(m_grid)) * ks[:, None] * u_p[None, :]
    psi_hat = np.cos(ang) @ psi_u
    return (1.0 / psi_hat).astype(np.float32)


def compile_or_load_cpp_lib(build_dir: Path | None = None) -> ctypes.CDLL:
    """Compile astro_timeseries_cpu.cpp with -O3 -march=native -fopenmp and load via ctypes."""
    src_cpp = CSRC_DIR / "astro_timeseries_cpu.cpp"
    out_dir = build_dir or workspace()
    out_dir.mkdir(parents=True, exist_ok=True)

    sys_name = platform.system()
    ext = ".dylib" if sys_name == "Darwin" else ".so"
    lib_path = out_dir / f"libastro_timeseries_cpu{ext}"

    if (not lib_path.exists()) or (src_cpp.stat().st_mtime > lib_path.stat().st_mtime):
        if sys_name == "Darwin":
            cmd = [
                "clang++",
                "-std=c++17",
                "-O3",
                "-mcpu=native",
                "-Xpreprocessor",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(src_cpp),
                "-lomp",
                "-o",
                str(lib_path),
            ]
        else:
            cmd = [
                "g++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(src_cpp),
                "-o",
                str(lib_path),
            ]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(lib_path))
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_ip = ctypes.POINTER(ctypes.c_int)

    lib.bls_cpu_openmp.argtypes = [
        c_dp,
        c_fp,
        c_fp,
        c_fp,
        c_dp,
        c_ip,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_dp,
        c_fp,
        c_fp,
        ctypes.c_int,
    ]
    lib.ce_cpu_openmp.argtypes = [
        c_dp,
        c_ip,
        c_dp,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_dp,
        c_fp,
        c_fp,
        ctypes.c_int,
    ]
    lib.score_packed_nufft_cpu_f64.argtypes = [
        c_dp,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        c_ip,
        c_dp,
        c_ip,
        c_dp,
    ]
    lib.chirp_2d_refine_cpu_openmp.argtypes = [
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        c_dp,
        c_dp,
        c_dp,
    ]
    return lib


class TimeSeriesAccel:
    """Unified drop-in cross-platform accelerator for LS1/H4, BLS, CE, and 2D (f, f_dot) Chirp."""

    def __init__(
        self,
        device: str = "auto",
        backend: str = "auto",
        num_threads: int | None = None,
    ):
        self.num_threads = num_threads or min(os.cpu_count() or 8, 16)
        self._cpp_lib = None
        self._cuda_mod = None
        self._cuda_ls_mod = None
        self._inv_psi_cache: dict[tuple[int, int, float], Any] = {}

        if device == "auto":
            has_cuda = False
            has_mps = False
            try:
                import torch

                has_cuda = torch.cuda.is_available()
                has_mps = (
                    hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                )
            except Exception:
                try:
                    import cupy as cp

                    has_cuda = cp.cuda.runtime.getDeviceCount() > 0
                except Exception:
                    pass
            device = "cuda" if has_cuda else ("mps" if has_mps else "cpu")

        if backend == "auto":
            if device == "cuda":
                try:
                    import cupy  # noqa: F401

                    backend = "cuda"
                except Exception:
                    backend = "torch"
            elif device == "mps":
                backend = "torch"
            else:
                backend = "cpp"

        self.device = device
        self.backend = backend

        if self.backend == "cuda":
            self._init_cuda()
        elif self.backend == "cpp":
            self._cpp_lib = compile_or_load_cpp_lib()

    def _init_cuda(self):
        import cupy as cp

        cu_path = CSRC_DIR / "astro_timeseries_cuda.cu"
        cu_src = cu_path.read_text()
        self._cuda_mod = cp.RawModule(
            code=cu_src, backend="nvcc", options=("-O3", "--use_fast_math")
        )
        self._cuda_ls_mod = cp.RawModule(
            code=_CUDA_LS_EXTRA_SRC, backend="nvcc", options=("-O3", "--use_fast_math")
        )
        self._k_bls_v2 = self._cuda_mod.get_function("bls_zero_atomic_warp_v2_f2")
        self._k_bls_res = self._cuda_mod.get_function(
            "bls_zero_atomic_warp_resident_1024"
        )
        self._k_ce_res = self._cuda_mod.get_function(
            "ce_zero_atomic_warp_resident_1024"
        )
        self._k_chirp_spread = self._cuda_mod.get_function(
            "spread_es10_chirp_sheared_c2c"
        )
        self._k_chirp_score = self._cuda_mod.get_function("score_chirp_c2c_blocks")
        self._k_chirp_refine = self._cuda_mod.get_function(
            "chirp_2d_refine_recurrence_cuda"
        )
        self._k_ls_spread = self._cuda_ls_mod.get_function("spread_es10_batched_real")
        self._k_ls_score = self._cuda_ls_mod.get_function("score_es_batched_rfft")

    def _get_inv_psi(self, m_grid: int, k_lim: int, beta: float, as_cupy: bool = False):
        key = (m_grid, k_lim, beta, as_cupy)
        if key not in self._inv_psi_cache:
            arr = _compute_es10_inv_psi(m_grid, k_lim, beta)
            if as_cupy:
                import cupy as cp

                self._inv_psi_cache[key] = cp.asarray(arr)
            else:
                self._inv_psi_cache[key] = arr
        return self._inv_psi_cache[key]

    # =====================================================================
    # 1. Multi-Harmonic Lomb-Scargle (Exact Floating-Mean LS1 + H4)
    # =====================================================================
    def lomb_scargle_h4(
        self,
        t_arr: np.ndarray,
        y_arr: np.ndarray,
        e_arr: np.ndarray,
        f_min: float,
        f_max: float,
        n_freqs: int,
        batch_stars: int = 64,
    ) -> dict[str, np.ndarray]:
        t_arr = np.ascontiguousarray(t_arr, dtype=np.float64)
        y_arr = np.ascontiguousarray(y_arr, dtype=np.float64)
        e_arr = np.ascontiguousarray(e_arr, dtype=np.float64)
        n_stars, n_t = t_arr.shape

        df = (f_max - f_min) / n_freqs
        k_min = int(round(f_min / df))
        k_max = k_min + n_freqs

        t_rel = t_arr - t_arr[:, :1]
        w_all = 1.0 / (e_arr * e_arr)
        w_all /= np.sum(w_all, axis=1, keepdims=True)
        y0_all = y_arr - np.sum(w_all * y_arr, axis=1, keepdims=True)
        wy_all = w_all * y0_all
        yy_all = np.maximum(np.sum(w_all * y0_all * y0_all, axis=1), 1e-18)

        if self.backend == "cuda":
            return self._ls_h4_cuda(
                t_rel, w_all, wy_all, yy_all, df, k_min, k_max, batch_stars
            )
        elif self.backend == "cpp":
            return self._ls_h4_cpp_finufft(
                t_rel, w_all, wy_all, yy_all, df, k_min, k_max
            )
        else:
            return self._ls_h4_torch(
                t_rel,
                w_all,
                wy_all,
                yy_all,
                df,
                k_min,
                k_max,
                batch_stars=min(batch_stars, 32),
            )

    def _ls_h4_cuda(self, t_rel, w_all, wy_all, yy_all, df, k_min, k_max, batch_stars):
        import cupy as cp
        import cupyx.scipy.fft as cp_fft

        n_stars, n_t = t_rel.shape
        m_grid = _next_smooth_235(int(math.ceil(2.0 * 1.40 * (4 * k_max))))
        m_rfft = m_grid // 2 + 1
        upsamp = m_grid / float(2 * 4 * k_max)
        beta = float(2.30 * 10.0 * (1.0 - 0.5 / upsamp))
        d_inv_psi = self._get_inv_psi(m_grid, 4 * k_max, beta, as_cupy=True)

        bsz_max = min(batch_stars, n_stars)
        n_blk = 16
        grids = cp.zeros((2 * bsz_max, m_grid), dtype=cp.float32)
        rfft_plan = cp_fft.get_fft_plan(grids, axes=(1,), value_type="R" + "2C")
        out_m1 = cp.empty((bsz_max, n_blk), dtype=cp.float32)
        out_k1 = cp.empty((bsz_max, n_blk), dtype=cp.int32)
        out_m4 = cp.empty((bsz_max, n_blk), dtype=cp.float32)
        out_k4 = cp.empty((bsz_max, n_blk), dtype=cp.int32)

        best_f_ls1 = np.empty(n_stars, dtype=np.float64)
        best_p_ls1 = np.empty(n_stars, dtype=np.float64)
        best_f_h4 = np.empty(n_stars, dtype=np.float64)
        best_p_h4 = np.empty(n_stars, dtype=np.float64)

        w_f32 = w_all.astype(np.float32)
        wy_f32 = wy_all.astype(np.float32)
        yy_f32 = yy_all.astype(np.float32)

        for b0 in range(0, n_stars, bsz_max):
            b1 = min(n_stars, b0 + bsz_max)
            bsz = b1 - b0
            g_view = grids[: 2 * bsz]
            g_view.fill(0.0)
            d_tb = cp.asarray(t_rel[b0:b1], dtype=cp.float64)
            d_wb = cp.asarray(w_f32[b0:b1])
            d_wyb = cp.asarray(wy_f32[b0:b1])
            d_yyb = cp.asarray(yy_f32[b0:b1])
            tot_pts = bsz * n_t
            self._k_ls_spread(
                ((tot_pts + 255) // 256,),
                (256,),
                (
                    d_tb,
                    d_wb,
                    d_wyb,
                    np.int32(bsz),
                    np.int32(n_t),
                    np.float64(df),
                    np.int32(m_grid),
                    np.float32(beta),
                    g_view,
                ),
            )
            Fg = (
                cp_fft.rfft(g_view, axis=1, plan=rfft_plan)
                if bsz == bsz_max
                else cp.fft.rfft(g_view, axis=1)
            )
            self._k_ls_score(
                (n_blk, bsz),
                (256,),
                (
                    Fg,
                    d_inv_psi,
                    d_yyb,
                    np.int32(bsz),
                    np.int32(m_rfft),
                    np.int32(k_min),
                    np.int32(k_max),
                    out_m1,
                    out_k1,
                    out_m4,
                    out_k4,
                ),
            )
            m1 = out_m1[:bsz].get()
            k1 = out_k1[:bsz].get()
            m4 = out_m4[:bsz].get()
            k4 = out_k4[:bsz].get()
            j1 = np.argmax(m1, axis=1)
            j4 = np.argmax(m4, axis=1)
            ar = np.arange(bsz)
            best_f_ls1[b0:b1] = k1[ar, j1] * df
            best_p_ls1[b0:b1] = m1[ar, j1]
            best_f_h4[b0:b1] = k4[ar, j4] * df
            best_p_h4[b0:b1] = m4[ar, j4]

        return {
            "best_f_ls1": best_f_ls1,
            "best_p_ls1": best_p_ls1,
            "best_f_h4": best_f_h4,
            "best_p_h4": best_p_h4,
        }

    def _ls_h4_cpp_finufft(self, t_rel, w_all, wy_all, yy_all, df, k_min, k_max):
        import finufft

        n_stars = t_rel.shape[0]
        n_modes = 2 * (4 * k_max + 16)
        half_m = n_modes // 2
        lib = self._cpp_lib

        def work_one(i: int):
            xi = ((df * t_rel[i]) % 1.0) * (2.0 * np.pi)
            xi = np.where(xi >= np.pi, xi - 2.0 * np.pi, xi)
            c = wy_all[i] + 1j * w_all[i]
            Z = np.ascontiguousarray(
                finufft.nufft1d1(
                    xi, c, n_modes, isign=-1, eps=1e-9, nthreads=1, upsampfac=1.25
                ),
                dtype=np.complex128,
            )
            k1 = ctypes.c_int(0)
            p1 = ctypes.c_double(0.0)
            k4 = ctypes.c_int(0)
            p4 = ctypes.c_double(0.0)
            z_ptr = Z.view(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            lib.score_packed_nufft_cpu_f64(
                z_ptr,
                half_m,
                k_min,
                k_max,
                float(yy_all[i]),
                ctypes.byref(k1),
                ctypes.byref(p1),
                ctypes.byref(k4),
                ctypes.byref(p4),
            )
            return k1.value * df, p1.value, k4.value * df, p4.value

        with ThreadPoolExecutor(max_workers=self.num_threads) as ex:
            outs = list(ex.map(work_one, range(n_stars)))
        return {
            "best_f_ls1": np.array([o[0] for o in outs]),
            "best_p_ls1": np.array([o[1] for o in outs]),
            "best_f_h4": np.array([o[2] for o in outs]),
            "best_p_h4": np.array([o[3] for o in outs]),
        }

    def _ls_h4_torch(
        self, t_rel, w_all, wy_all, yy_all, df, k_min, k_max, batch_stars=32
    ):
        """Portable PyTorch (CUDA / Apple Silicon MPS / CPU) Batched ES-NUFFT RFFT LS1+H4!"""
        import torch

        dev = torch.device(self.device)
        n_stars, n_t = t_rel.shape
        m_grid = _next_smooth_235(int(math.ceil(2.0 * 1.40 * (4 * k_max))))
        upsamp = m_grid / float(2 * 4 * k_max)
        beta = float(2.30 * 10.0 * (1.0 - 0.5 / upsamp))
        inv_psi_np = self._get_inv_psi(m_grid, 4 * k_max, beta, as_cupy=False)

        inv_psi = torch.tensor(inv_psi_np, dtype=torch.float32, device=dev)
        ks = torch.arange(k_min, k_max, dtype=torch.int64, device=dev)
        d1 = inv_psi[ks]
        d2 = inv_psi[2 * ks]
        d3 = inv_psi[3 * ks]
        d4 = inv_psi[4 * ks]
        offsets = torch.arange(
            -4, 6, dtype=torch.int64, device=dev
        )  # 10-point ES stencil

        best_f_ls1 = np.empty(n_stars, dtype=np.float64)
        best_p_ls1 = np.empty(n_stars, dtype=np.float64)
        best_f_h4 = np.empty(n_stars, dtype=np.float64)
        best_p_h4 = np.empty(n_stars, dtype=np.float64)

        with torch.no_grad():
            for b0 in range(0, n_stars, batch_stars):
                b1 = min(n_stars, b0 + batch_stars)
                bsz = b1 - b0
                # Exact FP64 modular phase reduction on CPU before casting fractional grid coord to FP32 (MPS-safe!)
                u_f64 = ((df * t_rel[b0:b1]) % 1.0) * float(m_grid)
                m0_np = np.floor(u_f64).astype(np.int64)
                frac_np = (u_f64 - m0_np).astype(np.float32)

                m0 = torch.tensor(m0_np, dtype=torch.int64, device=dev)  # (B, N_t)
                frac = torch.tensor(
                    frac_np, dtype=torch.float32, device=dev
                )  # (B, N_t)
                wb = torch.tensor(w_all[b0:b1], dtype=torch.float32, device=dev)
                wyb = torch.tensor(wy_all[b0:b1], dtype=torch.float32, device=dev)
                inv_yy = torch.tensor(
                    1.0 / yy_all[b0:b1], dtype=torch.float32, device=dev
                ).unsqueeze(1)

                # Vectorized 10-point ES kernel weights (B, N_t, 10)
                z = (offsets.view(1, 1, 10).to(torch.float32) - frac.unsqueeze(2)) * 0.2
                a = (1.0 - z * z).clamp(min=0.0)
                kw = torch.where(
                    a > 0.0,
                    torch.exp(beta * (torch.sqrt(a) - 1.0)),
                    torch.zeros_like(a),
                )
                mg = (m0.unsqueeze(2) + offsets.view(1, 1, 10)) % m_grid

                gw = torch.zeros((bsz, m_grid), dtype=torch.float32, device=dev)
                gwy = torch.zeros((bsz, m_grid), dtype=torch.float32, device=dev)
                mg_flat = mg.reshape(bsz, -1)
                gw.scatter_add_(1, mg_flat, (kw * wb.unsqueeze(2)).reshape(bsz, -1))
                gwy.scatter_add_(1, mg_flat, (kw * wyb.unsqueeze(2)).reshape(bsz, -1))

                Fw = torch.fft.rfft(gw, dim=1)
                Fwy = torch.fft.rfft(gwy, dim=1)

                y1 = Fwy[:, ks]
                w1 = Fw[:, ks]
                w2 = Fw[:, 2 * ks]
                YC = y1.real * d1
                YS = -y1.imag * d1
                C = w1.real * d1
                S = -w1.imag * d1
                C2 = w2.real * d2
                S2 = -w2.imag * d2
                CC = 0.5 * (1.0 + C2) - C * C
                SS = 0.5 * (1.0 - C2) - S * S
                CS = 0.5 * S2 - C * S
                D = (CC * SS - CS * CS).clamp(min=1e-12)
                p_ls1 = (SS * YC * YC + CC * YS * YS - 2.0 * CS * YC * YS) * inv_yy / D

                y2 = Fwy[:, 2 * ks]
                y3 = Fwy[:, 3 * ks]
                y4 = Fwy[:, 4 * ks]
                p1 = (y1.real * y1.real + y1.imag * y1.imag) * (d1 * d1)
                p2 = (y2.real * y2.real + y2.imag * y2.imag) * (d2 * d2)
                p3 = (y3.real * y3.real + y3.imag * y3.imag) * (d3 * d3)
                p4 = (y4.real * y4.real + y4.imag * y4.imag) * (d4 * d4)
                p_h4 = (p1 + p2 + 0.85 * p3 + 0.70 * p4) * inv_yy

                v1, idx1 = p_ls1.max(dim=1)
                v4, idx4 = p_h4.max(dim=1)
                best_f_ls1[b0:b1] = (k_min + idx1.cpu().numpy()) * df
                best_p_ls1[b0:b1] = v1.cpu().numpy()
                best_f_h4[b0:b1] = (k_min + idx4.cpu().numpy()) * df
                best_p_h4[b0:b1] = v4.cpu().numpy()

        return {
            "best_f_ls1": best_f_ls1,
            "best_p_ls1": best_p_ls1,
            "best_f_h4": best_f_h4,
            "best_p_h4": best_p_h4,
        }

    # =====================================================================
    # 2. Box Least Squares (BLS) — Zero-Atomic CUDA / C++17 OpenMP / PyTorch Prefix-Sum
    # =====================================================================
    def bls(
        self,
        t_arr: np.ndarray,
        y_arr: np.ndarray,
        sigma_arr: np.ndarray,
        freqs: np.ndarray,
        n_bins: int = 128,
        box_widths: tuple[int, ...] = (2, 3, 4, 6, 8, 11, 15, 20),
        return_full: bool = False,
    ) -> dict[str, np.ndarray]:
        t_arr = np.ascontiguousarray(t_arr, dtype=np.float64)
        y_arr = np.ascontiguousarray(y_arr, dtype=np.float64)
        sigma_arr = np.ascontiguousarray(sigma_arr, dtype=np.float64)
        freqs = np.ascontiguousarray(freqs, dtype=np.float64)

        n_stars, n_t = t_arr.shape
        len(freqs)
        t_rel = np.ascontiguousarray(t_arr - t_arr[:, :1], dtype=np.float64)
        y0 = np.ascontiguousarray(
            y_arr - np.mean(y_arr, axis=1, keepdims=True), dtype=np.float32
        )
        sum_y = np.ascontiguousarray(np.sum(y0, axis=1), dtype=np.float32)
        inv_sig = np.ascontiguousarray(1.0 / sigma_arr, dtype=np.float32)
        bw_arr = np.ascontiguousarray(box_widths, dtype=np.int32)

        if self.backend == "cuda" and n_bins == 128:
            return self._bls_cuda(t_rel, y0, inv_sig, sum_y, freqs, bw_arr, return_full)
        elif self.backend == "cpp":
            return self._bls_cpp(
                t_rel, y0, inv_sig, sum_y, freqs, bw_arr, n_bins, return_full
            )
        else:
            return self._bls_torch(t_rel, y0, inv_sig, sum_y, freqs, box_widths, n_bins)

    def _bls_cuda(self, t_rel, y0, inv_sig, sum_y, freqs, bw_arr, return_full):
        import cupy as cp

        n_stars, n_t = t_rel.shape
        n_freqs = len(freqs)
        t_hi, t_lo = _split_dekker_f32(t_rel)
        f_hi, f_lo = _split_dekker_f32(freqs)

        d_thi = cp.asarray(t_hi)
        d_tlo = cp.asarray(t_lo)
        d_y = cp.asarray(y0)
        d_isig = cp.asarray(inv_sig)
        d_sumy = cp.asarray(sum_y)
        d_fhi = cp.asarray(f_hi)
        d_flo = cp.asarray(f_lo)
        d_bw = cp.asarray(bw_arr)

        use_resident = n_t <= 1024
        n_blk_x = 32 if use_resident else 128
        kern = self._k_bls_res if use_resident else self._k_bls_v2

        # Batch stars so gridDim.y stays clean & memory bounded
        max_b = 512 if use_resident else 64
        best_f = np.empty(n_stars, dtype=np.float64)
        best_snr = np.empty(n_stars, dtype=np.float64)
        full_out = (
            np.empty((n_stars, n_freqs), dtype=np.float32) if return_full else None
        )

        d_bmax = cp.empty((min(max_b, n_stars), n_blk_x), dtype=cp.float32)
        d_bf = cp.empty((min(max_b, n_stars), n_blk_x), dtype=cp.int32)
        d_full = (
            cp.empty((min(max_b, n_stars), n_freqs), dtype=cp.float32)
            if return_full
            else cp.empty(1, dtype=cp.float32)
        )

        for b0 in range(0, n_stars, max_b):
            b1 = min(n_stars, b0 + max_b)
            bsz = b1 - b0
            kern(
                (n_blk_x, bsz),
                (256,),
                (
                    d_thi[b0:b1],
                    d_tlo[b0:b1],
                    d_y[b0:b1],
                    d_isig[b0:b1],
                    d_sumy[b0:b1],
                    d_fhi,
                    d_flo,
                    d_bw,
                    np.int32(bsz),
                    np.int32(n_t),
                    np.int32(n_freqs),
                    np.int32(len(bw_arr)),
                    np.int32(1),
                    np.int32(1 if return_full else 0),
                    d_bmax[:bsz],
                    d_bf[:bsz],
                    d_full,
                ),
            )
            bm = d_bmax[:bsz].get()
            bf = d_bf[:bsz].get()
            j = np.argmax(bm, axis=1)
            ar = np.arange(bsz)
            best_f[b0:b1] = freqs[bf[ar, j]]
            best_snr[b0:b1] = bm[ar, j]
            if return_full:
                full_out[b0:b1] = d_full[:bsz].get()

        out = {"best_f": best_f, "best_snr": best_snr}
        if return_full:
            out["full_snr"] = full_out
        return out

    def _bls_cpp(self, t_rel, y0, inv_sig, sum_y, freqs, bw_arr, n_bins, return_full):
        n_stars, n_t = t_rel.shape
        n_freqs = len(freqs)
        best_f = np.empty(n_stars, dtype=np.float64)
        best_snr = np.empty(n_stars, dtype=np.float32)
        full_snr = (
            np.empty((n_stars, n_freqs), dtype=np.float32)
            if return_full
            else np.empty(1, dtype=np.float32)
        )

        c_dp = ctypes.POINTER(ctypes.c_double)
        c_fp = ctypes.POINTER(ctypes.c_float)
        c_ip = ctypes.POINTER(ctypes.c_int)
        self._cpp_lib.bls_cpu_openmp(
            t_rel.ctypes.data_as(c_dp),
            y0.ctypes.data_as(c_fp),
            inv_sig.ctypes.data_as(c_fp),
            sum_y.ctypes.data_as(c_fp),
            freqs.ctypes.data_as(c_dp),
            bw_arr.ctypes.data_as(c_ip),
            n_stars,
            n_t,
            n_freqs,
            len(bw_arr),
            n_bins,
            best_f.ctypes.data_as(c_dp),
            best_snr.ctypes.data_as(c_fp),
            full_snr.ctypes.data_as(c_fp),
            1 if return_full else 0,
        )
        out = {"best_f": best_f, "best_snr": best_snr.astype(np.float64)}
        if return_full:
            out["full_snr"] = full_snr
        return out

    def _bls_torch(self, t_rel, y0, inv_sig, sum_y, freqs, box_widths, n_bins):
        """Portable PyTorch (CUDA / Apple Silicon MPS / CPU) BLS using O(M) circular cumsum (NO conv1d!)."""
        import torch

        dev = torch.device(self.device)
        n_stars, n_t = t_rel.shape
        n_freqs = len(freqs)
        M = n_bins
        max_bw = max(box_widths)

        # Dekker 48-bit float2 phase split for MPS/CUDA FP32 safety!
        t_hi_np, t_lo_np = _split_dekker_f32(t_rel)
        f_hi_np, f_lo_np = _split_dekker_f32(freqs)
        f_hi = torch.tensor(f_hi_np, dtype=torch.float32, device=dev)
        f_lo = torch.tensor(f_lo_np, dtype=torch.float32, device=dev)
        n_tot = float(n_t)

        # Precompute (n_q, M) vectorized gather indices for O(1) prefix-sum lookup across ALL durations at once!
        bw_t = torch.tensor(box_widths, dtype=torch.int64, device=dev)  # (n_q,)
        m_idx = torch.arange(M, dtype=torch.int64, device=dev)  # (M,)
        end_idx = m_idx[None, :] + bw_t[:, None]  # (n_q, M)

        batch_freqs = 4096 if n_t <= 1024 else 1024
        best_f = np.empty(n_stars, dtype=np.float64)
        best_snr = np.empty(n_stars, dtype=np.float64)
        ones = torch.ones((n_t,), dtype=torch.float32, device=dev)
        zero_col = torch.zeros((batch_freqs, 1), dtype=torch.float32, device=dev)

        with torch.no_grad():
            for s in range(n_stars):
                thi = torch.tensor(t_hi_np[s], dtype=torch.float32, device=dev)
                tlo = torch.tensor(t_lo_np[s], dtype=torch.float32, device=dev)
                yg = torch.tensor(y0[s], dtype=torch.float32, device=dev)
                isig = float(inv_sig[s])
                sy_tot = float(sum_y[s])

                s_best = -1e9
                s_idx = 0
                for i0 in range(0, n_freqs, batch_freqs):
                    i1 = min(n_freqs, i0 + batch_freqs)
                    B = i1 - i0
                    fh = f_hi[i0:i1, None]
                    fl = f_lo[i0:i1, None]
                    p_hi = fh * thi[None, :]
                    frac = (
                        p_hi - torch.floor(p_hi) + fh * tlo[None, :] + fl * thi[None, :]
                    )
                    phi = frac - torch.floor(frac)
                    bins = (phi * M).to(torch.int64).clamp_(0, M - 1)

                    Sy = torch.zeros((B, M), dtype=torch.float32, device=dev)
                    Sn = torch.zeros((B, M), dtype=torch.float32, device=dev)
                    Sy.scatter_add_(1, bins, yg.expand(B, -1))
                    Sn.scatter_add_(1, bins, ones.expand(B, -1))

                    # Vectorized O(M) circular prefix-sum across ALL durations simultaneously!
                    zc = zero_col[:B]
                    ps_y = torch.cumsum(
                        torch.cat([zc, Sy, Sy[:, :max_bw]], dim=1), dim=1
                    )
                    ps_n = torch.cumsum(
                        torch.cat([zc, Sn, Sn[:, :max_bw]], dim=1), dim=1
                    )

                    a = ps_y[:, end_idx] - ps_y[:, None, :M]  # (B, n_q, M)
                    b = ps_n[:, end_idx] - ps_n[:, None, :M]
                    oot = (n_tot - b).clamp(min=1.0)
                    valid = (b >= 8.0) & (oot >= 20.0)
                    num = a - b * ((sy_tot - a) / oot)
                    var = b + (b * b) / oot
                    snr = torch.where(
                        valid,
                        num * isig * torch.rsqrt(var.clamp(min=1e-6)),
                        torch.full_like(num, -1e9),
                    )
                    b_max = snr.amax(dim=(1, 2))

                    val, idx = b_max.max(dim=0)
                    v = float(val)
                    if v > s_best:
                        s_best = v
                        s_idx = i0 + int(idx)
                best_f[s] = float(freqs[s_idx])
                best_snr[s] = s_best

        return {"best_f": best_f, "best_snr": best_snr}

    # =====================================================================
    # 3. Conditional Entropy (CE)
    # =====================================================================
    def conditional_entropy(
        self,
        t_arr: np.ndarray,
        y_arr: np.ndarray,
        freqs: np.ndarray,
        n_phi: int = 12,
        n_mag: int = 6,
        return_full: bool = False,
    ) -> dict[str, np.ndarray]:
        t_arr = np.ascontiguousarray(t_arr, dtype=np.float64)
        y_arr = np.ascontiguousarray(y_arr, dtype=np.float64)
        freqs = np.ascontiguousarray(freqs, dtype=np.float64)
        n_stars, n_t = t_arr.shape
        n_freqs = len(freqs)
        t_rel = np.ascontiguousarray(t_arr - t_arr[:, :1], dtype=np.float64)

        # Pre-bin magnitude indices once per star (matches exact lisa_gpu_core_v2.py percentile normalization)
        lo = np.percentile(y_arr, 1.0, axis=1, keepdims=True)
        hi = np.percentile(y_arr, 99.0, axis=1, keepdims=True)
        yn = np.clip((y_arr - lo) / np.maximum(hi - lo, 1e-9), 0.0, 0.999999)
        im_all = np.ascontiguousarray(
            np.clip((yn * n_mag).astype(np.int32), 0, n_mag - 1)
        )

        if self.backend == "cuda" and n_phi == 12 and n_mag == 6 and n_t <= 1024:
            import cupy as cp

            t_hi, t_lo = _split_dekker_f32(t_rel)
            f_hi, f_lo = _split_dekker_f32(freqs)
            d_thi = cp.asarray(t_hi)
            d_tlo = cp.asarray(t_lo)
            d_im = cp.asarray(im_all)
            d_fhi = cp.asarray(f_hi)
            d_flo = cp.asarray(f_lo)
            n_blk_z = 32
            max_b = 512
            d_bmin = cp.empty((min(max_b, n_stars), n_blk_z), dtype=cp.float32)
            d_bf = cp.empty((min(max_b, n_stars), n_blk_z), dtype=cp.int32)
            d_full = (
                cp.empty((min(max_b, n_stars), n_freqs), dtype=cp.float32)
                if return_full
                else cp.empty(1, dtype=cp.float32)
            )

            best_f = np.empty(n_stars, dtype=np.float64)
            min_ce = np.empty(n_stars, dtype=np.float64)
            full_ce = (
                np.empty((n_stars, n_freqs), dtype=np.float32) if return_full else None
            )

            for b0 in range(0, n_stars, max_b):
                b1 = min(n_stars, b0 + max_b)
                bsz = b1 - b0
                self._k_ce_res(
                    (n_blk_z, bsz),
                    (256,),
                    (
                        d_thi[b0:b1],
                        d_tlo[b0:b1],
                        d_im[b0:b1],
                        d_fhi,
                        d_flo,
                        np.int32(bsz),
                        np.int32(n_t),
                        np.int32(n_freqs),
                        np.int32(1),
                        np.int32(1 if return_full else 0),
                        d_bmin[:bsz],
                        d_bf[:bsz],
                        d_full,
                    ),
                )
                bm = d_bmin[:bsz].get()
                bf = d_bf[:bsz].get()
                j = np.argmin(bm, axis=1)
                ar = np.arange(bsz)
                best_f[b0:b1] = freqs[bf[ar, j]]
                min_ce[b0:b1] = bm[ar, j]
                if return_full:
                    full_ce[b0:b1] = d_full[:bsz].get()
            out = {"best_f": best_f, "min_ce": min_ce}
            if return_full:
                out["full_ce"] = full_ce
            return out

        elif self.backend == "cpp":
            best_f = np.empty(n_stars, dtype=np.float64)
            min_ce = np.empty(n_stars, dtype=np.float32)
            full_ce = (
                np.empty((n_stars, n_freqs), dtype=np.float32)
                if return_full
                else np.empty(1, dtype=np.float32)
            )
            c_dp = ctypes.POINTER(ctypes.c_double)
            c_fp = ctypes.POINTER(ctypes.c_float)
            c_ip = ctypes.POINTER(ctypes.c_int)
            self._cpp_lib.ce_cpu_openmp(
                t_rel.ctypes.data_as(c_dp),
                im_all.ctypes.data_as(c_ip),
                freqs.ctypes.data_as(c_dp),
                n_stars,
                n_t,
                n_freqs,
                n_phi,
                n_mag,
                best_f.ctypes.data_as(c_dp),
                min_ce.ctypes.data_as(c_fp),
                full_ce.ctypes.data_as(c_fp),
                1 if return_full else 0,
            )
            out = {"best_f": best_f, "min_ce": min_ce.astype(np.float64)}
            if return_full:
                out["full_ce"] = full_ce
            return out

        else:
            import torch

            dev = torch.device(self.device)
            t_hi_np, t_lo_np = _split_dekker_f32(t_rel)
            f_hi_np, f_lo_np = _split_dekker_f32(freqs)
            f_hi = torch.tensor(f_hi_np, dtype=torch.float32, device=dev)
            f_lo = torch.tensor(f_lo_np, dtype=torch.float32, device=dev)
            ones = torch.ones((n_t,), dtype=torch.float32, device=dev)
            n_cells = n_phi * n_mag
            batch_freqs = 1024
            best_f = np.empty(n_stars, dtype=np.float64)
            min_ce = np.empty(n_stars, dtype=np.float64)
            with torch.no_grad():
                for s in range(n_stars):
                    thi = torch.tensor(t_hi_np[s], dtype=torch.float32, device=dev)
                    tlo = torch.tensor(t_lo_np[s], dtype=torch.float32, device=dev)
                    im_g = torch.tensor(im_all[s], dtype=torch.int64, device=dev)
                    s_min = 1e9
                    s_idx = 0
                    for i0 in range(0, n_freqs, batch_freqs):
                        i1 = min(n_freqs, i0 + batch_freqs)
                        B = i1 - i0
                        fh = f_hi[i0:i1, None]
                        fl = f_lo[i0:i1, None]
                        p_hi = fh * thi[None, :]
                        frac = (
                            p_hi
                            - torch.floor(p_hi)
                            + fh * tlo[None, :]
                            + fl * thi[None, :]
                        )
                        phi = frac - torch.floor(frac)
                        ip = (phi * n_phi).to(torch.int64).clamp_(0, n_phi - 1)
                        cell = ip * n_mag + im_g[None, :]
                        hist = torch.zeros(
                            (B, n_cells), dtype=torch.float32, device=dev
                        )
                        hist.scatter_add_(1, cell, ones.expand(B, -1))
                        hist = hist.view(B, n_phi, n_mag)
                        col = hist.sum(dim=2, keepdim=True).clamp(min=1.0)
                        p = hist / col
                        ent = -(hist * torch.log(p.clamp(min=1e-12))).sum(
                            dim=(1, 2)
                        ) / float(n_t)
                        val, idx = ent.min(dim=0)
                        v = float(val)
                        if v < s_min:
                            s_min = v
                            s_idx = i0 + int(idx)
                    best_f[s] = float(freqs[s_idx])
                    min_ce[s] = s_min
            return {"best_f": best_f, "min_ce": min_ce}

    # =====================================================================
    # 4. 2D (f, f_dot) Orbital-Decay Chirp (2-Stage Coarse-to-Fine)
    # =====================================================================
    def chirp_2d(
        self,
        t_arr: np.ndarray,
        y_arr: np.ndarray,
        e_arr: np.ndarray,
        f_min: float,
        f_max: float,
        n_freqs: int,
        fdot_min: float = -1.0e-6,
        fdot_max: float = 6.0e-6,
        n_fdots_coarse: int = 8,
        k_top: int = 8,
    ) -> dict[str, np.ndarray]:
        t_arr = np.ascontiguousarray(t_arr, dtype=np.float64)
        y_arr = np.ascontiguousarray(y_arr, dtype=np.float64)
        e_arr = np.ascontiguousarray(e_arr, dtype=np.float64)
        n_stars, n_t = t_arr.shape

        df = (f_max - f_min) / n_freqs
        f_center = 0.5 * (f_min + f_max)
        half_nf = n_freqs // 2
        freqs = f_center + (np.arange(n_freqs, dtype=np.float64) - half_nf) * df
        fdots_c = np.linspace(fdot_min, fdot_max, n_fdots_coarse, dtype=np.float64)

        t_mid = 0.5 * (t_arr[:, :1] + t_arr[:, -1:])
        dt_all = np.ascontiguousarray(t_arr - t_mid, dtype=np.float64)
        w_all = 1.0 / (e_arr * e_arr)
        w_all /= np.sum(w_all, axis=1, keepdims=True)
        y0_all = y_arr - np.sum(w_all * y_arr, axis=1, keepdims=True)
        wy_all = np.ascontiguousarray(w_all * y0_all, dtype=np.float64)
        yy_all = np.ascontiguousarray(
            np.maximum(np.sum(w_all * y0_all * y0_all, axis=1), 1e-18), dtype=np.float64
        )

        if self.backend == "cuda":
            return self._chirp_2d_cuda(
                dt_all, wy_all, yy_all, freqs, f_center, df, fdots_c, k_top
            )
        elif self.backend == "cpp":
            return self._chirp_2d_cpp_finufft(
                dt_all, wy_all, yy_all, freqs, f_center, df, fdots_c, k_top
            )
        else:
            return self._chirp_2d_torch(
                dt_all, wy_all, yy_all, freqs, f_center, df, fdots_c, k_top
            )

    def _chirp_2d_cuda(
        self, dt_all, wy_all, yy_all, freqs, f_center, df, fdots_c, k_top
    ):
        import cupy as cp
        import cupyx.scipy.fft as cp_fft

        n_stars, n_t = dt_all.shape
        n_f = len(freqs)
        half_nf = n_f // 2
        n_fd_c = len(fdots_c)
        m_grid = _next_smooth_235(int(math.ceil(1.31 * n_f)))
        upsamp = m_grid / float(n_f)
        beta = float(2.30 * 10.0 * (1.0 - 0.5 / upsamp))
        d_inv_psi = self._get_inv_psi(m_grid, half_nf + 2, beta, as_cupy=True)
        d_fdc = cp.asarray(fdots_c)

        bsz_max = min(32, n_stars)
        n_blk_c = 8
        g1_buf = cp.zeros((bsz_max * n_fd_c, m_grid), dtype=cp.complex64)
        plan_c = cp_fft.get_fft_plan(g1_buf, axes=(1,), value_type="C2C")
        bm_buf = cp.empty((bsz_max, n_fd_c, n_blk_c), dtype=cp.float32)
        bi_buf = cp.empty((bsz_max, n_fd_c, n_blk_c), dtype=cp.int32)
        d_null = cp.empty(1, dtype=cp.complex64)

        out_rp = cp.empty((bsz_max, k_top), dtype=cp.float32)
        out_rf = cp.empty((bsz_max, k_top), dtype=cp.float64)
        out_rfd = cp.empty((bsz_max, k_top), dtype=cp.float64)

        wy_f32 = wy_all.astype(np.float32)
        yy_f32 = yy_all.astype(np.float32)

        best_f = np.empty(n_stars, dtype=np.float64)
        best_fd = np.empty(n_stars, dtype=np.float64)
        best_p = np.empty(n_stars, dtype=np.float64)
        dfd_step = float(fdots_c[1] - fdots_c[0]) if n_fd_c > 1 else 1e-6
        dfd_fine = dfd_step / 8.0

        for b0 in range(0, n_stars, bsz_max):
            b1 = min(n_stars, b0 + bsz_max)
            bsz = b1 - b0
            g1 = g1_buf[: bsz * n_fd_c]
            g1.fill(0.0)
            d_dt = cp.asarray(dt_all[b0:b1], dtype=cp.float64)
            d_wy = cp.asarray(wy_f32[b0:b1])
            d_yy = cp.asarray(yy_f32[b0:b1])
            tot_pts = bsz * n_fd_c * n_t
            self._k_chirp_spread(
                ((tot_pts + 255) // 256,),
                (256,),
                (
                    d_dt,
                    d_wy,
                    d_fdc,
                    np.int32(bsz),
                    np.int32(n_fd_c),
                    np.int32(n_t),
                    np.float64(f_center),
                    np.float64(df),
                    np.int32(1),
                    np.int32(m_grid),
                    np.float32(beta),
                    g1,
                ),
            )
            F1 = (
                cp_fft.fft(g1, axis=1, plan=plan_c)
                if bsz == bsz_max
                else cp.fft.fft(g1, axis=1)
            )
            self._k_chirp_score(
                (n_blk_c, bsz * n_fd_c),
                (256,),
                (
                    F1,
                    d_null,
                    d_inv_psi,
                    d_yy,
                    np.int32(bsz),
                    np.int32(n_fd_c),
                    np.int32(m_grid),
                    np.int32(n_f),
                    np.int32(0),
                    bm_buf,
                    bi_buf,
                ),
            )
            bm = bm_buf[:bsz].get().reshape(bsz, -1)
            bi = bi_buf[:bsz].get().reshape(bsz, -1)
            top_idx = np.argpartition(bm, -k_top, axis=1)[:, -k_top:]
            ar = np.arange(bsz)[:, None]
            d_cf = cp.asarray(freqs[bi[ar, top_idx]], dtype=cp.float64)
            d_cfd = cp.asarray(fdots_c[top_idx // n_blk_c], dtype=cp.float64)

            self._k_chirp_refine(
                (k_top, bsz),
                (256,),
                (
                    d_dt,
                    d_wy,
                    d_yy,
                    d_cf,
                    d_cfd,
                    np.int32(bsz),
                    np.int32(k_top),
                    np.int32(n_t),
                    np.float64(0.25 * df),
                    np.float64(dfd_fine),
                    np.int32(8),
                    np.int32(16),
                    out_rp,
                    out_rf,
                    out_rfd,
                ),
            )
            rp = out_rp[:bsz].get()
            rf = out_rf[:bsz].get()
            rfd = out_rfd[:bsz].get()
            j = np.argmax(rp, axis=1)
            ar1 = np.arange(bsz)
            best_p[b0:b1] = rp[ar1, j]
            best_f[b0:b1] = rf[ar1, j]
            best_fd[b0:b1] = rfd[ar1, j]

        return {"best_f": best_f, "best_fdot": best_fd, "best_p": best_p}

    def _chirp_2d_cpp_finufft(
        self, dt_all, wy_all, yy_all, freqs, f_center, df, fdots_c, k_top
    ):
        import finufft

        n_stars, n_t = dt_all.shape
        n_f = len(freqs)
        n_fd_c = len(fdots_c)
        k_use = min(k_top, n_fd_c)
        dt2_all = 0.5 * dt_all * dt_all

        cand_f = np.empty((n_stars, k_use), dtype=np.float64)
        cand_fd = np.empty((n_stars, k_use), dtype=np.float64)

        def stage1_star(i: int):
            dt = dt_all[i]
            dt2 = dt2_all[i]
            wy = wy_all[i]
            x = ((df * dt) % 1.0) * (2.0 * np.pi)
            x = np.where(x >= np.pi, x - 2.0 * np.pi, x)
            cyc = (f_center * dt[None, :] + fdots_c[:, None] * dt2[None, :]) % 1.0
            ang = -2.0 * np.pi * cyc
            c_batch = wy[None, :] * (np.cos(ang) + 1j * np.sin(ang))
            F = finufft.nufft1d1(
                x, c_batch, n_f, isign=-1, eps=1e-5, nthreads=1, upsampfac=1.25
            )
            P = F.real * F.real + F.imag * F.imag
            row_max = np.max(P, axis=1)
            row_arg = np.argmax(P, axis=1)
            top_r = np.argsort(row_max)[-k_use:][::-1]
            return freqs[row_arg[top_r]], fdots_c[top_r]

        with ThreadPoolExecutor(max_workers=self.num_threads) as ex:
            outs = list(ex.map(stage1_star, range(n_stars)))
        for i, (cf, cfd) in enumerate(outs):
            cand_f[i] = cf
            cand_fd[i] = cfd

        # Stage 2: Native C++17 OpenMP + SIMD complex-recurrence 2D zoom (ZERO cos/sin in inner loop!)
        best_f = np.empty(n_stars, dtype=np.float64)
        best_fd = np.empty(n_stars, dtype=np.float64)
        best_p = np.empty(n_stars, dtype=np.float64)
        dfd_step = float(fdots_c[1] - fdots_c[0]) if n_fd_c > 1 else 1e-6
        c_dp = ctypes.POINTER(ctypes.c_double)
        self._cpp_lib.chirp_2d_refine_cpu_openmp(
            dt_all.ctypes.data_as(c_dp),
            wy_all.ctypes.data_as(c_dp),
            yy_all.ctypes.data_as(c_dp),
            cand_f.ctypes.data_as(c_dp),
            cand_fd.ctypes.data_as(c_dp),
            n_stars,
            k_use,
            n_t,
            float(0.25 * df),
            float(dfd_step / 8.0),
            8,
            12,
            best_f.ctypes.data_as(c_dp),
            best_fd.ctypes.data_as(c_dp),
            best_p.ctypes.data_as(c_dp),
        )
        return {"best_f": best_f, "best_fdot": best_fd, "best_p": best_p}

    def _chirp_2d_torch(
        self, dt_all, wy_all, yy_all, freqs, f_center, df, fdots_c, k_top
    ):
        """Portable PyTorch (CUDA / Apple Silicon MPS / CPU) 2-Stage Chirp-Sheared ES-NUFFT + Vectorized Zoom!"""
        import torch

        dev = torch.device(self.device)
        n_stars, n_t = dt_all.shape
        n_f = len(freqs)
        half_nf = n_f // 2
        n_fd_c = len(fdots_c)
        k_use = min(k_top, n_fd_c)

        m_grid = _next_smooth_235(int(math.ceil(1.31 * n_f)))
        upsamp = m_grid / float(n_f)
        beta = float(2.30 * 10.0 * (1.0 - 0.5 / upsamp))
        inv_psi_np = self._get_inv_psi(m_grid, half_nf + 2, beta, as_cupy=False)

        k_offs = np.arange(n_f) - half_nf
        fft_idxs_np = np.where(k_offs >= 0, k_offs, k_offs + m_grid)
        d2_np = inv_psi_np[np.abs(k_offs)] ** 2
        fft_idxs = torch.tensor(fft_idxs_np, dtype=torch.int64, device=dev)
        d2_t = torch.tensor(d2_np, dtype=torch.float32, device=dev)
        offsets = torch.arange(-4, 6, dtype=torch.int64, device=dev)

        dt2_all = 0.5 * dt_all * dt_all
        best_f = np.empty(n_stars, dtype=np.float64)
        best_fd = np.empty(n_stars, dtype=np.float64)
        best_p = np.empty(n_stars, dtype=np.float64)
        dfd_step = float(fdots_c[1] - fdots_c[0]) if n_fd_c > 1 else 1e-6
        f_offs_np = np.arange(-8, 9, dtype=np.float64) * (0.25 * df)
        fd_offs_np = np.arange(-6, 7, dtype=np.float64) * (dfd_step / 6.0)
        n_fl = len(f_offs_np)
        n_fdl = len(fd_offs_np)
        n_loc = k_use * n_fl * n_fdl

        bsz_max = 32 if self.device != "cpu" else 8
        with torch.no_grad():
            for b0 in range(0, n_stars, bsz_max):
                b1 = min(n_stars, b0 + bsz_max)
                bsz = b1 - b0

                u_f64 = ((df * dt_all[b0:b1]) % 1.0) * float(m_grid)
                m0_np = np.floor(u_f64).astype(np.int64)
                frac_np = (u_f64 - m0_np).astype(np.float32)

                cyc = (
                    f_center * dt_all[b0:b1, None, :]
                    + fdots_c[None, :, None] * dt2_all[b0:b1, None, :]
                ) % 1.0
                ang = -2.0 * np.pi * cyc
                cr_np = (wy_all[b0:b1, None, :] * np.cos(ang)).astype(np.float32)
                ci_np = (wy_all[b0:b1, None, :] * np.sin(ang)).astype(np.float32)

                m0 = torch.tensor(m0_np, dtype=torch.int64, device=dev)
                frac = torch.tensor(frac_np, dtype=torch.float32, device=dev)
                z = (offsets.view(1, 1, 10).to(torch.float32) - frac.unsqueeze(2)) * 0.2
                a = (1.0 - z * z).clamp(min=0.0)
                kw = torch.where(
                    a > 0.0,
                    torch.exp(beta * (torch.sqrt(a) - 1.0)),
                    torch.zeros_like(a),
                )
                mg = (
                    ((m0.unsqueeze(2) + offsets.view(1, 1, 10)) % m_grid)
                    .unsqueeze(1)
                    .expand(bsz, n_fd_c, n_t, 10)
                    .reshape(bsz * n_fd_c, -1)
                )

                cr = torch.tensor(cr_np, device=dev)
                ci = torch.tensor(ci_np, device=dev)
                w_r = (cr.unsqueeze(3) * kw.unsqueeze(1)).reshape(bsz * n_fd_c, -1)
                w_i = (ci.unsqueeze(3) * kw.unsqueeze(1)).reshape(bsz * n_fd_c, -1)

                gr = torch.zeros(
                    (bsz * n_fd_c, m_grid), dtype=torch.float32, device=dev
                )
                gi = torch.zeros(
                    (bsz * n_fd_c, m_grid), dtype=torch.float32, device=dev
                )
                gr.scatter_add_(1, mg, w_r)
                gi.scatter_add_(1, mg, w_i)

                F1 = torch.fft.fft(torch.complex(gr, gi), dim=1)[:, fft_idxs]
                P1 = (F1.real * F1.real + F1.imag * F1.imag) * d2_t.unsqueeze(0)
                P1 = P1.view(bsz, n_fd_c, n_f)
                row_max, row_arg = P1.max(dim=2)
                rm_np = row_max.cpu().numpy()
                ra_np = row_arg.cpu().numpy()

                # Batched Stage 2 across ALL bsz stars at once via single torch.bmm (zero per-star loop!)
                top_r = np.argsort(rm_np, axis=1)[:, -k_use:]  # (B, k_use)
                ar_b = np.arange(bsz)[:, None]
                cf_b = freqs[ra_np[ar_b, top_r]]  # (B, k_use)
                cfd_b = fdots_c[top_r]  # (B, k_use)

                # Build (B, n_loc) candidate grids
                F_b = np.broadcast_to(
                    cf_b[:, :, None, None] + f_offs_np[None, None, None, :],
                    (bsz, k_use, n_fdl, n_fl),
                ).reshape(bsz, n_loc)
                FD_b = np.broadcast_to(
                    cfd_b[:, :, None, None] + fd_offs_np[None, None, :, None],
                    (bsz, k_use, n_fdl, n_fl),
                ).reshape(bsz, n_loc)

                # Use Dekker-48bit phase directly on GPU (zero large CPU phase matrix!)
                f_hi_b, f_lo_b = _split_dekker_f32(F_b)
                dt_hi_b, dt_lo_b = _split_dekker_f32(dt_all[b0:b1])
                fh_t = torch.tensor(f_hi_b, device=dev).unsqueeze(2)  # (B, n_loc, 1)
                fl_t = torch.tensor(f_lo_b, device=dev).unsqueeze(2)
                dth_t = torch.tensor(dt_hi_b, device=dev).unsqueeze(1)  # (B, 1, N_t)
                dtl_t = torch.tensor(dt_lo_b, device=dev).unsqueeze(1)
                fd_t = torch.tensor(FD_b.astype(np.float32), device=dev).unsqueeze(2)
                dt2_t = torch.tensor(
                    dt2_all[b0:b1].astype(np.float32), device=dev
                ).unsqueeze(1)
                wy_t = torch.tensor(
                    wy_all[b0:b1].astype(np.float32), device=dev
                ).unsqueeze(2)  # (B, N_t, 1)
                inv_yy_t = torch.tensor(
                    (1.0 / yy_all[b0:b1]).astype(np.float32), device=dev
                ).unsqueeze(1)

                p_hi = fh_t * dth_t
                cyc2 = (
                    (p_hi - torch.floor(p_hi))
                    + fh_t * dtl_t
                    + fl_t * dth_t
                    + fd_t * dt2_t
                )
                ang2 = (cyc2 - torch.floor(cyc2)) * (2.0 * math.pi)
                c1 = torch.cos(ang2)
                s1 = torch.sin(ang2)
                c2 = 2.0 * c1 * c1 - 1.0
                s2 = 2.0 * s1 * c1
                p1 = (
                    torch.bmm(c1, wy_t).squeeze(2) ** 2
                    + torch.bmm(s1, wy_t).squeeze(2) ** 2
                )
                p2 = (
                    torch.bmm(c2, wy_t).squeeze(2) ** 2
                    + torch.bmm(s2, wy_t).squeeze(2) ** 2
                )
                sc = (p1 + 0.85 * p2) * inv_yy_t
                vals, idxs = sc.max(dim=1)
                idx_np = idxs.cpu().numpy()
                ar1 = np.arange(bsz)
                best_p[b0:b1] = vals.cpu().numpy()
                best_f[b0:b1] = F_b[ar1, idx_np]
                best_fd[b0:b1] = FD_b[ar1, idx_np]

        return {"best_f": best_f, "best_fdot": best_fd, "best_p": best_p}
