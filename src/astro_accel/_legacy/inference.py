"""Compatibility routines for inference."""

from __future__ import annotations

import ctypes
import math
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .._cache import workspace

_PKG_DIR = Path(__file__).resolve().parent
_CPP_SRC = _PKG_DIR / "cpp" / "astro_kernels.cpp"
_CUDA_SRC = _PKG_DIR / "cuda" / "astro_kernels.cu"
_EXT = ".dylib" if platform.system() == "Darwin" else ".so"
_CPP_LIB_PATH = workspace() / f"libastro_kernels{_EXT}"
_CUDA_LIB_PATH = workspace() / f"libastro_kernels_cuda{_EXT}"

_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_INT_P = ctypes.POINTER(ctypes.c_int)

_CPP_LIB: ctypes.CDLL | None = None
_CUDA_LIB: ctypes.CDLL | None = None
_TORCH_MOD: Any = None
_TORCH_CHECKED = False

EDGES_WIDE_BINARY = np.array(
    [
        0.0,
        0.06,
        0.12,
        0.18,
        0.24,
        0.30,
        0.36,
        0.42,
        0.48,
        0.54,
        0.60,
        0.66,
        0.72,
        0.78,
        0.84,
        0.90,
        0.96,
        1.02,
        1.08,
        1.14,
        1.20,
        1.26,
        1.32,
        1.38,
        1.44,
        1.50,
        1.56,
        1.62,
        1.68,
        1.74,
        1.80,
        2.00,
        2.25,
        2.50,
    ],
    dtype=np.float64,
)


def _ptr_d(a: np.ndarray):
    return a.ctypes.data_as(_C_DBL_P)


def _ptr_i(a: np.ndarray):
    return a.ctypes.data_as(_C_INT_P)


def _as_f64(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def _as_i32(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.int32)


def _get_torch():
    global _TORCH_MOD, _TORCH_CHECKED
    if not _TORCH_CHECKED:
        _TORCH_CHECKED = True
        try:
            import torch

            _TORCH_MOD = torch
        except Exception:
            _TORCH_MOD = None
    return _TORCH_MOD


def _bind_cpp_signatures(lib: ctypes.CDLL) -> None:
    lib.drw_loglik_batch.argtypes = [
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
    ]
    lib.sho_loglik_batch.argtypes = [
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
    ]
    lib.drw_twoband_lag_merged_batch.argtypes = [
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        _C_DBL_P,
    ]
    lib.drw_twoband_lag_profile_rts_batch.argtypes = [
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
    ]
    lib.kepler_solve_fp64.argtypes = [
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
    ]
    lib.kepler_rv_varpro_refit_batch.argtypes = [
        ctypes.c_int,
        _C_INT_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_INT_P,
        _C_INT_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
    ]
    lib.wb_mc_2d_loglik_cpu.argtypes = [
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_uint64,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
    ]


def _bind_cuda_signatures(lib: ctypes.CDLL) -> None:
    lib.cuda_device_info.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        _C_INT_P,
        _C_INT_P,
        _C_INT_P,
    ]
    lib.cuda_device_info.restype = ctypes.c_int
    lib.drw_loglik_batch_cuda.argtypes = [
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
    ]
    lib.sho_loglik_batch_cuda.argtypes = [
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
    ]
    lib.drw_twoband_lag_merged_batch_cuda.argtypes = [
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
    ]
    lib.drw_twoband_lag_profile_rts_batch_cuda.argtypes = [
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
    ]
    lib.kepler_solve_fp64_cuda.argtypes = [
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
    ]
    lib.kepler_rv_varpro_refit_batch_cuda.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        _C_INT_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_INT_P,
        _C_INT_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
    ]
    lib.wb_mc_2d_loglik_cuda.argtypes = [
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        ctypes.c_int,
        _C_DBL_P,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_int,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
        _C_DBL_P,
    ]


def build_native_libraries(force: bool = False) -> dict[str, bool]:
    """Compile C++17 SIMD/OpenMP and CUDA shared libraries if compilers are present."""
    built = {"cpp": False, "cuda": False}
    is_mac = platform.system() == "Darwin"
    arch = platform.machine().lower()

    if _CPP_SRC.exists() and (force or not _CPP_LIB_PATH.exists()):
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx:
            arch_flag = (
                "-mcpu=native"
                if (is_mac and ("arm" in arch or "aarch64" in arch))
                else "-march=native"
            )
            cmds = []
            if is_mac:
                # Try clang++ with Homebrew libomp first, else portable single/std build
                cmds.append(
                    [
                        cxx,
                        "-O3",
                        arch_flag,
                        "-Xpreprocessor",
                        "-fopenmp",
                        "-lomp",
                        "-shared",
                        "-fPIC",
                        "-std=c++17",
                        str(_CPP_SRC),
                        "-o",
                        str(_CPP_LIB_PATH),
                    ]
                )
                cmds.append(
                    [
                        cxx,
                        "-O3",
                        arch_flag,
                        "-shared",
                        "-fPIC",
                        "-std=c++17",
                        str(_CPP_SRC),
                        "-o",
                        str(_CPP_LIB_PATH),
                    ]
                )
            else:
                cmds.append(
                    [
                        cxx,
                        "-O3",
                        arch_flag,
                        "-fopenmp",
                        "-shared",
                        "-fPIC",
                        "-std=c++17",
                        str(_CPP_SRC),
                        "-o",
                        str(_CPP_LIB_PATH),
                    ]
                )
            for cmd in cmds:
                if (
                    subprocess.run(
                        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    ).returncode
                    == 0
                ):
                    built["cpp"] = True
                    break
    elif _CPP_LIB_PATH.exists():
        built["cpp"] = True

    if _CUDA_SRC.exists() and (force or not _CUDA_LIB_PATH.exists()):
        nvcc = shutil.which("nvcc")
        if nvcc:
            cmd = [
                nvcc,
                "-O3",
                "-shared",
                "-Xcompiler",
                "-fPIC",
                "-std=c++17",
                str(_CUDA_SRC),
                "-o",
                str(_CUDA_LIB_PATH),
            ]
            if (
                subprocess.run(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                ).returncode
                == 0
            ):
                built["cuda"] = True
    elif _CUDA_LIB_PATH.exists():
        built["cuda"] = True

    return built


def _load_cpp_lib() -> ctypes.CDLL | None:
    global _CPP_LIB
    if _CPP_LIB is not None:
        return _CPP_LIB
    if not _CPP_LIB_PATH.exists():
        build_native_libraries(force=False)
    if _CPP_LIB_PATH.exists():
        try:
            lib = ctypes.CDLL(str(_CPP_LIB_PATH))
            _bind_cpp_signatures(lib)
            _CPP_LIB = lib
        except Exception:
            _CPP_LIB = None
    return _CPP_LIB


def _load_cuda_lib() -> ctypes.CDLL | None:
    global _CUDA_LIB
    if _CUDA_LIB is not None:
        return _CUDA_LIB
    if not _CUDA_LIB_PATH.exists():
        build_native_libraries(force=False)
    if _CUDA_LIB_PATH.exists():
        try:
            lib = ctypes.CDLL(str(_CUDA_LIB_PATH))
            _bind_cuda_signatures(lib)
            buf = ctypes.create_string_buffer(128)
            sm, maj, mn = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
            if (
                lib.cuda_device_info(
                    buf, 128, ctypes.byref(sm), ctypes.byref(maj), ctypes.byref(mn)
                )
                > 0
            ):
                _CUDA_LIB = lib
        except Exception:
            _CUDA_LIB = None
    return _CUDA_LIB


def available_backends() -> dict[str, Any]:
    """Return available backends in priority order plus active default backend."""
    has_cuda = _load_cuda_lib() is not None
    torch = _get_torch()
    has_mps = bool(
        torch is not None
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )
    has_torch_cuda = bool(torch is not None and torch.cuda.is_available())
    has_cpp = _load_cpp_lib() is not None

    order = []
    if has_cuda:
        order.append("cuda")
    if has_mps:
        order.append("mps")
    if has_torch_cuda and not has_cuda:
        order.append("torch_cuda")
    if has_cpp:
        order.append("cpp")
    order.append("numpy")
    return {
        "default": order[0],
        "available": order,
        "cuda": has_cuda,
        "mps": has_mps,
        "torch_cuda": has_torch_cuda,
        "cpp": has_cpp,
        "numpy": True,
        "arch": platform.machine(),
        "system": platform.system(),
    }


def _select_backend(requested: str, allow_mps: bool = True) -> str:
    if requested != "auto":
        return requested
    info = available_backends()
    for b in info["available"]:
        if b == "mps" and not allow_mps:
            continue
        return b
    return "numpy"


# =============================================================================
# 1. Exact O(N) DRW / SHO GP & Two-Band Reverberation-Lag Likelihood
# =============================================================================
def _drw_loglik_numpy(t, x, ex2, sig2, tau, jit2, shared_data: bool) -> np.ndarray:
    B = len(sig2)
    n = t.shape[-1]
    out = np.empty(B, dtype=np.float64)
    log2pi = math.log(2.0 * math.pi)
    for b in range(B):
        tb = t if shared_data else t[b]
        xb = x if shared_data else x[b]
        eb = ex2 if shared_data else ex2[b]
        s2, itau, j2 = float(sig2[b]), 1.0 / float(tau[b]), float(jit2[b])
        m, P, quad, ldet = 0.0, s2, 0.0, 0.0
        for k in range(n):
            if k > 0:
                dt = tb[k] - tb[k - 1]
                if dt > 0.0:
                    phi = math.exp(-dt * itau)
                    m *= phi
                    P = s2 + phi * phi * (P - s2)
            v = eb[k] + j2
            nu = xb[k] - m
            S = P + v
            quad += nu * nu / S
            ldet += math.log(S)
            m += (P / S) * nu
            P = (P * v) / S
        out[b] = -0.5 * (quad + ldet + n * log2pi)
    return out


def drw_loglik_batch(
    t: np.ndarray,
    x: np.ndarray,
    ex2: np.ndarray,
    sig2: np.ndarray,
    tau: np.ndarray,
    jit2: np.ndarray,
    shared_data: bool = False,
    backend: str = "auto",
) -> np.ndarray:
    """Exact O(N) 1D DRW GP marginal log-likelihood across B light curves or parameter tuples."""
    t_a, x_a, e_a = _as_f64(t), _as_f64(x), _as_f64(ex2)
    s_a, tau_a, j_a = _as_f64(sig2), _as_f64(tau), _as_f64(jit2)
    B = len(s_a)
    n = t_a.shape[-1]
    be = _select_backend(
        backend, allow_mps=False
    )  # Sequential FP64 Kalman prefers CUDA or C++ SIMD

    if be == "cuda":
        lib = _load_cuda_lib()
        if lib is None:
            raise RuntimeError("CUDA backend unavailable")
        out = np.empty(B, dtype=np.float64)
        kms = ctypes.c_double(0.0)
        lib.drw_loglik_batch_cuda(
            _ptr_d(t_a),
            _ptr_d(x_a),
            _ptr_d(e_a),
            B,
            n,
            int(shared_data),
            _ptr_d(s_a),
            _ptr_d(tau_a),
            _ptr_d(j_a),
            _ptr_d(out),
            ctypes.byref(kms),
        )
        return out
    if be == "cpp":
        lib = _load_cpp_lib()
        if lib is None:
            raise RuntimeError("C++ backend unavailable")
        out = np.empty(B, dtype=np.float64)
        lib.drw_loglik_batch(
            _ptr_d(t_a),
            _ptr_d(x_a),
            _ptr_d(e_a),
            B,
            n,
            int(shared_data),
            _ptr_d(s_a),
            _ptr_d(tau_a),
            _ptr_d(j_a),
            _ptr_d(out),
        )
        return out
    return _drw_loglik_numpy(t_a, x_a, e_a, s_a, tau_a, j_a, shared_data)


def sho_loglik_batch(
    t: np.ndarray,
    x: np.ndarray,
    ex2: np.ndarray,
    S0: np.ndarray,
    w0: np.ndarray,
    Q: np.ndarray,
    jit2: np.ndarray,
    shared_data: bool = False,
    backend: str = "auto",
) -> np.ndarray:
    """Exact O(N) 2-state SHO GP marginal log-likelihood across B light curves or parameter tuples."""
    t_a, x_a, e_a = _as_f64(t), _as_f64(x), _as_f64(ex2)
    S0_a, w0_a, Q_a, j_a = _as_f64(S0), _as_f64(w0), _as_f64(Q), _as_f64(jit2)
    B = len(S0_a)
    n = t_a.shape[-1]
    be = _select_backend(backend, allow_mps=False)

    if be == "cuda":
        lib = _load_cuda_lib()
        out = np.empty(B, dtype=np.float64)
        kms = ctypes.c_double(0.0)
        lib.sho_loglik_batch_cuda(
            _ptr_d(t_a),
            _ptr_d(x_a),
            _ptr_d(e_a),
            B,
            n,
            int(shared_data),
            _ptr_d(S0_a),
            _ptr_d(w0_a),
            _ptr_d(Q_a),
            _ptr_d(j_a),
            _ptr_d(out),
            ctypes.byref(kms),
        )
        return out
    if be == "cpp":
        lib = _load_cpp_lib()
        out = np.empty(B, dtype=np.float64)
        lib.sho_loglik_batch(
            _ptr_d(t_a),
            _ptr_d(x_a),
            _ptr_d(e_a),
            B,
            n,
            int(shared_data),
            _ptr_d(S0_a),
            _ptr_d(w0_a),
            _ptr_d(Q_a),
            _ptr_d(j_a),
            _ptr_d(out),
        )
        return out
    # Exact NumPy fallback
    out = np.empty(B, dtype=np.float64)
    log2pi = math.log(2.0 * math.pi)
    for b in range(B):
        tb = t_a if shared_data else t_a[b]
        xb = x_a if shared_data else x_a[b]
        eb = e_a if shared_data else e_a[b]
        s0v, w0v, qv, j2 = float(S0_a[b]), float(w0_a[b]), float(Q_a[b]), float(j_a[b])
        p00_inf = s0v * w0v * qv
        p11_inf = p00_inf * w0v * w0v
        gam = w0v / (2.0 * qv)
        under = qv > 0.5
        eta = (
            math.sqrt(abs(1.0 - 1.0 / (4.0 * qv * qv)))
            if under
            else math.sqrt(abs(1.0 / (4.0 * qv * qv) - 1.0))
        )
        wd = max(eta * w0v, 1e-12)
        m0 = m1 = 0.0
        P00, P01, P11 = p00_inf, 0.0, p11_inf
        quad = ldet = 0.0
        for k in range(n):
            if k > 0:
                dt = tb[k] - tb[k - 1]
                e = math.exp(-gam * dt)
                c, s = (
                    (math.cos(wd * dt), math.sin(wd * dt))
                    if under
                    else (math.cosh(wd * dt), math.sinh(wd * dt))
                )
                F00, F01 = e * (c + (gam / wd) * s), e * (s / wd)
                F10, F11 = -e * (w0v * w0v / wd) * s, e * (c - (gam / wd) * s)
                nm0, nm1 = F00 * m0 + F01 * m1, F10 * m0 + F11 * m1
                d00, d01, d11 = P00 - p00_inf, P01, P11 - p11_inf
                a00, a01 = F00 * d00 + F01 * d01, F00 * d01 + F01 * d11
                a10, a11 = F10 * d00 + F11 * d01, F10 * d01 + F11 * d11
                P00 = p00_inf + a00 * F00 + a01 * F01
                P01 = a00 * F10 + a01 * F11
                P11 = p11_inf + a10 * F10 + a11 * F11
                m0, m1 = nm0, nm1
            v = eb[k] + j2
            nu = xb[k] - m0
            S = P00 + v
            quad += nu * nu / S
            ldet += math.log(S)
            g0, g1 = P00 / S, P01 / S
            m0 += g0 * nu
            m1 += g1 * nu
            P11 -= g1 * P01
            P01 = (P01 * v) / S
            P00 = (P00 * v) / S
        out[b] = -0.5 * (quad + ldet + n * log2pi)
    return out


def drw_twoband_lag_merged_batch(
    tx: np.ndarray,
    x: np.ndarray,
    vx: np.ndarray,
    t_nw: np.ndarray,
    y: np.ndarray,
    vy: np.ndarray,
    sig2: np.ndarray,
    tau: np.ndarray,
    beta: np.ndarray,
    s_jit: np.ndarray,
    lag_grid: np.ndarray,
    backend: str = "auto",
) -> np.ndarray:
    """Exact O(N_opt + N_ir) merged-time two-band DRW lag conditional log-likelihood (analytical a-profiling)."""
    tx_a = _as_f64(np.atleast_2d(tx))
    x_a = _as_f64(np.atleast_2d(x))
    vx_a = _as_f64(np.atleast_2d(vx))
    tnw_a = _as_f64(np.atleast_2d(t_nw))
    y_a = _as_f64(np.atleast_2d(y))
    vy_a = _as_f64(np.atleast_2d(vy))
    B, nx = tx_a.shape
    ny = tnw_a.shape[1]
    sig2_a = _as_f64(np.broadcast_to(sig2, (B,)))
    tau_a = _as_f64(np.broadcast_to(tau, (B,)))
    beta_a = _as_f64(np.broadcast_to(beta, (B,)))
    s_a = _as_f64(np.broadcast_to(s_jit, (B,)))
    lags_a = _as_f64(lag_grid)
    n_lags = len(lags_a)

    be = _select_backend(backend, allow_mps=False)
    out = np.empty((B, n_lags), dtype=np.float64)
    if be == "cuda":
        lib = _load_cuda_lib()
        kms = ctypes.c_double(0.0)
        lib.drw_twoband_lag_merged_batch_cuda(
            _ptr_d(tx_a),
            _ptr_d(x_a),
            _ptr_d(vx_a),
            nx,
            _ptr_d(tnw_a),
            _ptr_d(y_a),
            _ptr_d(vy_a),
            ny,
            B,
            _ptr_d(sig2_a),
            _ptr_d(tau_a),
            _ptr_d(beta_a),
            _ptr_d(s_a),
            _ptr_d(lags_a),
            n_lags,
            _ptr_d(out),
            ctypes.byref(kms),
        )
        return out
    if be == "cpp":
        lib = _load_cpp_lib()
        lib.drw_twoband_lag_merged_batch(
            _ptr_d(tx_a),
            _ptr_d(x_a),
            _ptr_d(vx_a),
            nx,
            _ptr_d(tnw_a),
            _ptr_d(y_a),
            _ptr_d(vy_a),
            ny,
            B,
            _ptr_d(sig2_a),
            _ptr_d(tau_a),
            _ptr_d(beta_a),
            _ptr_d(s_a),
            _ptr_d(lags_a),
            n_lags,
            _ptr_d(out),
        )
        return out
    # Exact NumPy fallback
    ll_x = _drw_loglik_numpy(tx_a, x_a, vx_a, sig2_a, tau_a, np.zeros(B), False)
    log2pi = math.log(2.0 * math.pi)
    for b in range(B):
        s2, itau, bv, sj2 = (
            float(sig2_a[b]),
            1.0 / float(tau_a[b]),
            float(beta_a[b]),
            float(s_a[b] ** 2),
        )
        for il, lag in enumerate(lags_a):
            i = j = 0
            first = True
            t_prev = m_z = m_h = q_zz = q_hz = q_hh = ldet = 0.0
            P = s2
            while i < nx or j < ny:
                tj = tnw_a[b, j] - lag if j < ny else 0.0
                if j >= ny or (i < nx and tx_a[b, i] <= tj):
                    tc, zc, hc, cc, rc = tx_a[b, i], x_a[b, i], 0.0, 1.0, vx_a[b, i]
                    i += 1
                else:
                    tc, zc, hc, cc, rc = tj, y_a[b, j], 1.0, bv, vy_a[b, j] + sj2
                    j += 1
                if not first and tc > t_prev:
                    phi = math.exp(-(tc - t_prev) * itau)
                    m_z *= phi
                    m_h *= phi
                    P = s2 + phi * phi * (P - s2)
                first, t_prev = False, tc
                nz, nh = zc - cc * m_z, hc - cc * m_h
                S = cc * cc * P + rc
                q_zz += nz * nz / S
                q_hz += nh * nz / S
                q_hh += nh * nh / S
                ldet += math.log(S)
                G = P * cc / S
                m_z += G * nz
                m_h += G * nh
                P = P * rc / S
            out[b, il] = (
                -0.5 * (q_zz - q_hz * q_hz / q_hh + ldet + (nx + ny) * log2pi) - ll_x[b]
            )
    return out


def drw_twoband_lag_profile_batch(
    tx: np.ndarray,
    x: np.ndarray,
    vx: np.ndarray,
    t_nw: np.ndarray,
    y: np.ndarray,
    vy: np.ndarray,
    sig2: np.ndarray,
    tau: np.ndarray,
    lag_grid: np.ndarray,
    beta_nonneg: bool = True,
    backend: str = "auto",
) -> dict[str, np.ndarray]:
    """Full RTS-collapsed O(N_opt + n_lags * N_ir) two-band lag profile optimizer."""
    tx_a = _as_f64(np.atleast_2d(tx))
    x_a = _as_f64(np.atleast_2d(x))
    vx_a = _as_f64(np.atleast_2d(vx))
    tnw_a = _as_f64(np.atleast_2d(t_nw))
    y_a = _as_f64(np.atleast_2d(y))
    vy_a = _as_f64(np.atleast_2d(vy))
    B, nx = tx_a.shape
    ny = tnw_a.shape[1]
    sig2_a = _as_f64(np.broadcast_to(sig2, (B,)))
    tau_a = _as_f64(np.broadcast_to(tau, (B,)))
    lags_a = _as_f64(lag_grid)
    n_lags = len(lags_a)

    ll_out = np.empty((B, n_lags), dtype=np.float64)
    beta_out = np.empty((B, n_lags), dtype=np.float64)
    fcov_out = np.empty((B, n_lags), dtype=np.float64)
    ll_null_out = np.empty(B, dtype=np.float64)

    be = _select_backend(backend, allow_mps=False)
    if be == "cuda":
        lib = _load_cuda_lib()
        kms = ctypes.c_double(0.0)
        lib.drw_twoband_lag_profile_rts_batch_cuda(
            _ptr_d(tx_a),
            _ptr_d(x_a),
            _ptr_d(vx_a),
            nx,
            _ptr_d(tnw_a),
            _ptr_d(y_a),
            _ptr_d(vy_a),
            ny,
            B,
            _ptr_d(sig2_a),
            _ptr_d(tau_a),
            _ptr_d(lags_a),
            n_lags,
            int(beta_nonneg),
            _ptr_d(ll_out),
            _ptr_d(beta_out),
            _ptr_d(fcov_out),
            _ptr_d(ll_null_out),
            ctypes.byref(kms),
        )
        return {
            "ll": ll_out,
            "beta": beta_out,
            "fcov": fcov_out,
            "ll_null": ll_null_out,
        }
    if be == "cpp":
        lib = _load_cpp_lib()
        lib.drw_twoband_lag_profile_rts_batch(
            _ptr_d(tx_a),
            _ptr_d(x_a),
            _ptr_d(vx_a),
            nx,
            _ptr_d(tnw_a),
            _ptr_d(y_a),
            _ptr_d(vy_a),
            ny,
            B,
            _ptr_d(sig2_a),
            _ptr_d(tau_a),
            _ptr_d(lags_a),
            n_lags,
            int(beta_nonneg),
            _ptr_d(ll_out),
            _ptr_d(beta_out),
            _ptr_d(fcov_out),
            _ptr_d(ll_null_out),
        )
        return {
            "ll": ll_out,
            "beta": beta_out,
            "fcov": fcov_out,
            "ll_null": ll_null_out,
        }
    raise RuntimeError(
        "RTS batch profile requires 'cuda' or 'cpp' backend (build_native_libraries())"
    )


# =============================================================================
# 2. Branchless FP64 Markley+Danby Kepler Solver & VarPro Joint RV Refitter
# =============================================================================
def solve_kepler_fp64(
    M: np.ndarray,
    e: np.ndarray,
    n_iter: int = 2,
    backend: str = "auto",
) -> np.ndarray:
    """Solve M = E - e sin(E) to < 1e-13 rad using Markley (1995) + Danby quartic steps."""
    M_a = _as_f64(M)
    e_a = _as_f64(np.broadcast_to(e, M_a.shape))
    shape = M_a.shape
    M_f, e_f = M_a.ravel(), e_a.ravel()
    N = len(M_f)
    be = _select_backend(
        backend, allow_mps=False
    )  # Apple MPS is FP32-only; use C++ NEON for FP64!

    if be == "cuda":
        lib = _load_cuda_lib()
        out = np.empty(N, dtype=np.float64)
        kms = ctypes.c_double(0.0)
        lib.kepler_solve_fp64_cuda(
            _ptr_d(M_f), _ptr_d(e_f), N, int(n_iter), _ptr_d(out), ctypes.byref(kms)
        )
        return out.reshape(shape)
    if be == "cpp":
        lib = _load_cpp_lib()
        out = np.empty(N, dtype=np.float64)
        lib.kepler_solve_fp64(_ptr_d(M_f), _ptr_d(e_f), N, int(n_iter), _ptr_d(out))
        return out.reshape(shape)
    if be in ("torch_cuda", "mps"):
        torch = _get_torch()
        dev = "cuda" if be == "torch_cuda" else "mps"
        dtype = torch.float64 if dev == "cuda" else torch.float32
        Mt = torch.tensor(M_f, device=dev, dtype=dtype)
        et = torch.tensor(e_f, device=dev, dtype=dtype)
        two_pi = 2.0 * math.pi
        Mt = torch.remainder(Mt + math.pi, two_pi) - math.pi
        sgn = torch.where(Mt < 0.0, -1.0, 1.0)
        Ma = torch.abs(Mt)
        pi = math.pi
        alpha = (3.0 * pi * pi + 1.6 * pi * (pi - Ma) / (1.0 + et)) / (pi * pi - 6.0)
        d = 3.0 * (1.0 - et) + alpha * et
        q = 2.0 * alpha * d * (1.0 - et) - Ma * Ma
        r = 3.0 * alpha * d * (d - 1.0 + et) * Ma + Ma * Ma * Ma
        w = torch.pow(
            torch.abs(r) + torch.sqrt(torch.clamp(q * q * q + r * r, min=0.0)),
            2.0 / 3.0,
        )
        E = torch.where(
            Ma < 1e-12,
            torch.zeros_like(Ma),
            (2.0 * r * w / torch.clamp(w * w + w * q + q * q, min=1e-20) + Ma) / d,
        )
        for _ in range(n_iter):
            sE, cE = torch.sin(E), torch.cos(E)
            f = E - et * sE - Ma
            fp = 1.0 - et * cE
            fpp, fppp = et * sE, et * cE
            d1 = -f / fp
            d2 = -f / (fp + 0.5 * d1 * fpp)
            d3 = -f / (fp + 0.5 * d2 * fpp + (1.0 / 6.0) * d2 * d2 * fppp)
            E = E + d3
        return (sgn * E).cpu().numpy().astype(np.float64).reshape(shape)

    # Pure NumPy FP64 vectorized Markley + Danby
    two_pi = 2.0 * np.pi
    Mr = np.mod(M_f + np.pi, two_pi) - np.pi
    sgn = np.where(Mr < 0.0, -1.0, 1.0)
    Ma = np.abs(Mr)
    pi = np.pi
    alpha = (3.0 * pi * pi + 1.6 * pi * (pi - Ma) / (1.0 + e_f)) / (pi * pi - 6.0)
    d = 3.0 * (1.0 - e_f) + alpha * e_f
    q = 2.0 * alpha * d * (1.0 - e_f) - Ma * Ma
    r = 3.0 * alpha * d * (d - 1.0 + e_f) * Ma + Ma * Ma * Ma
    w = np.cbrt(np.abs(r) + np.sqrt(np.maximum(q * q * q + r * r, 0.0))) ** 2
    denom = w * w + w * q + q * q
    E = np.where(Ma < 1e-15, 0.0, (2.0 * r * w / np.maximum(denom, 1e-30) + Ma) / d)
    for _ in range(n_iter):
        sE, cE = np.sin(E), np.cos(E)
        f = E - e_f * sE - Ma
        fp = 1.0 - e_f * cE
        fpp, fppp = e_f * sE, e_f * cE
        d1 = -f / fp
        d2 = -f / (fp + 0.5 * d1 * fpp)
        d3 = -f / (fp + 0.5 * d2 * fpp + (1.0 / 6.0) * d2 * d2 * fppp)
        E = E + d3
    return (sgn * E).reshape(shape)


def kepler_rv_varpro_refit_batch(
    offsets: np.ndarray,
    mjds: np.ndarray,
    vrs: np.ndarray,
    errs: np.ndarray,
    surv_idx: np.ndarray,
    n_surv: np.ndarray,
    P0: np.ndarray,
    sP: np.ndarray,
    t0_mjd: np.ndarray,
    st0: np.ndarray,
    ecc: np.ndarray,
    om_rad: np.ndarray,
    backend: str = "auto",
) -> dict[str, np.ndarray]:
    """Batched constrained Gaussian-prior (z_P, z_T0, K1, gamma_s) Astrometry+RV refit via VarPro + 2D LM."""
    off_i, sidx_i, ns_i = _as_i32(offsets), _as_i32(surv_idx), _as_i32(n_surv)
    mjds_a, vrs_a, errs_a = _as_f64(mjds), _as_f64(vrs), _as_f64(errs)
    P0_a, sP_a, t0_a, st0_a = _as_f64(P0), _as_f64(sP), _as_f64(t0_mjd), _as_f64(st0)
    ecc_a, om_a = _as_f64(ecc), _as_f64(om_rad)
    n_stars = len(P0_a)
    n_ep = len(mjds_a)

    K1_o = np.empty(n_stars, dtype=np.float64)
    K1e_o = np.empty(n_stars, dtype=np.float64)
    ct_o = np.empty(n_stars, dtype=np.float64)
    crv_o = np.empty(n_stars, dtype=np.float64)
    dP_o = np.empty(n_stars, dtype=np.float64)
    dt0_o = np.empty(n_stars, dtype=np.float64)

    be = _select_backend(backend, allow_mps=False)
    if be == "cuda":
        lib = _load_cuda_lib()
        kms = ctypes.c_double(0.0)
        lib.kepler_rv_varpro_refit_batch_cuda(
            n_stars,
            n_ep,
            _ptr_i(off_i),
            _ptr_d(mjds_a),
            _ptr_d(vrs_a),
            _ptr_d(errs_a),
            _ptr_i(sidx_i),
            _ptr_i(ns_i),
            _ptr_d(P0_a),
            _ptr_d(sP_a),
            _ptr_d(t0_a),
            _ptr_d(st0_a),
            _ptr_d(ecc_a),
            _ptr_d(om_a),
            _ptr_d(K1_o),
            _ptr_d(K1e_o),
            _ptr_d(ct_o),
            _ptr_d(crv_o),
            _ptr_d(dP_o),
            _ptr_d(dt0_o),
            ctypes.byref(kms),
        )
    elif be == "cpp":
        lib = _load_cpp_lib()
        lib.kepler_rv_varpro_refit_batch(
            n_stars,
            _ptr_i(off_i),
            _ptr_d(mjds_a),
            _ptr_d(vrs_a),
            _ptr_d(errs_a),
            _ptr_i(sidx_i),
            _ptr_i(ns_i),
            _ptr_d(P0_a),
            _ptr_d(sP_a),
            _ptr_d(t0_a),
            _ptr_d(st0_a),
            _ptr_d(ecc_a),
            _ptr_d(om_a),
            _ptr_d(K1_o),
            _ptr_d(K1e_o),
            _ptr_d(ct_o),
            _ptr_d(crv_o),
            _ptr_d(dP_o),
            _ptr_d(dt0_o),
        )
    else:
        raise RuntimeError("VarPro RV batch refitter requires 'cuda' or 'cpp' backend")

    return {
        "K1_signed": K1_o,
        "K1_err": K1e_o,
        "chi2_tot": ct_o,
        "chi2_rv": crv_o,
        "dP_sigma": dP_o,
        "dt0_sigma": dt0_o,
    }


# =============================================================================
# 3. Rao-Blackwellized 2D (gamma_g, f_triple) Wide-Binary MC Projection
# =============================================================================
def _wb_mc_2d_torch(
    c_obs,
    s_kau,
    m_tot,
    sra,
    sdec,
    rho,
    splx,
    ag_arr,
    ft_arr,
    alpha_e,
    alpha_e_slope,
    beta_a,
    triple_kick_scale,
    triple_mass_boost,
    mass_scatter_frac,
    g_ext_over_a0,
    n_rep,
    seed,
    device,
) -> np.ndarray:
    """Portable PyTorch GPU Rao-Blackwellized 2D wide-binary MC (Apple Silicon MPS & CUDA)."""
    torch = _get_torch()
    dev = torch.device(device)
    n_p = len(s_kau)
    n_tot = n_p * n_rep

    s_t = torch.tensor(s_kau, device=dev, dtype=torch.float32).repeat_interleave(n_rep)
    m_t = torch.tensor(m_tot, device=dev, dtype=torch.float32).repeat_interleave(n_rep)
    sra_t = torch.tensor(sra, device=dev, dtype=torch.float32).repeat_interleave(n_rep)
    sdec_t = torch.tensor(sdec, device=dev, dtype=torch.float32).repeat_interleave(
        n_rep
    )
    rho_t = torch.clamp(
        torch.tensor(rho, device=dev, dtype=torch.float32).repeat_interleave(n_rep),
        -0.98,
        0.98,
    )
    splx_t = torch.tensor(splx, device=dev, dtype=torch.float32).repeat_interleave(
        n_rep
    )

    ae_t = (
        torch.full((n_tot,), float(alpha_e), device=dev, dtype=torch.float32)
        if abs(alpha_e_slope) < 1e-9
        else torch.clamp(
            alpha_e + alpha_e_slope * torch.log10(torch.clamp(s_t, min=0.1)), 0.1, 2.5
        )
    )

    gen_dev = "cpu" if device == "mps" else device
    g = torch.Generator(device=gen_dev).manual_seed(int(seed))

    def _rand():
        t = torch.rand(n_tot, device=gen_dev, generator=g, dtype=torch.float32)
        return t.to(dev) if gen_dev != device else t

    def _randn():
        t = torch.randn(n_tot, device=gen_dev, generator=g, dtype=torch.float32)
        return t.to(dev) if gen_dev != device else t

    ecc = 0.995 * torch.pow(_rand().clamp_(1e-7, 1.0 - 1e-7), 1.0 / (ae_t + 1.0))
    M = (2.0 * math.pi) * _rand() - math.pi
    sgn = torch.where(M < 0.0, -1.0, 1.0)
    Ma = torch.abs(M)
    pi = math.pi
    alpha = (3.0 * pi * pi + 1.6 * pi * (pi - Ma) / (1.0 + ecc)) / (pi * pi - 6.0)
    d = 3.0 * (1.0 - ecc) + alpha * ecc
    q = 2.0 * alpha * d * (1.0 - ecc) - Ma * Ma
    r = 3.0 * alpha * d * (d - 1.0 + ecc) * Ma + Ma * Ma * Ma
    w = torch.pow(
        torch.abs(r) + torch.sqrt(torch.clamp(q * q * q + r * r, min=0.0)), 2.0 / 3.0
    )
    E = (2.0 * r * w / torch.clamp(w * w + w * q + q * q, min=1e-20) + Ma) / d
    sE, cE = torch.sin(E), torch.cos(E)
    f = E - ecc * sE - Ma
    fp = 1.0 - ecc * cE
    d1 = -f / fp
    d2 = -f / (fp + 0.5 * d1 * ecc * sE)
    E = sgn * (E - f / (fp + 0.5 * d2 * ecc * sE + (1.0 / 6.0) * d2 * d2 * ecc * cE))
    sE, cE = torch.sin(E), torch.cos(E)
    ra = 1.0 - ecc * cE
    sq = torch.sqrt(torch.clamp(1.0 - ecc * ecc, min=1e-12))
    xo, yo = cE - ecc, sq * sE
    vxo, vyo = -sE / ra, sq * cE / ra

    wa, ci, om = (
        (2.0 * math.pi) * _rand(),
        2.0 * _rand() - 1.0,
        (2.0 * math.pi) * _rand(),
    )
    cw, sw, co, so = torch.cos(wa), torch.sin(wa), torch.cos(om), torch.sin(om)
    x1, y1 = cw * xo - sw * yo, sw * xo + cw * yo
    vx1, vy1 = cw * vxo - sw * vyo, sw * vxo + cw * vyo
    sa = torch.clamp(torch.hypot(x1, y1 * ci), min=1e-6)
    vxs, vys = co * vx1 - so * (vy1 * ci), so * vx1 + co * (vy1 * ci)
    r3s = torch.clamp(ra / sa, min=1.0)
    sc = torch.sqrt(sa)
    vxt, vyt = vxs * sc, vys * sc
    wt = (
        torch.pow(sa, float(beta_a - 1.0))
        if abs(beta_a - 1.0) >= 1e-6
        else torch.ones_like(sa)
    )

    m_bin = (
        m_t * torch.exp(float(mass_scatter_frac) * _randn())
        if mass_scatter_frac > 0.0
        else m_t
    )
    df = torch.clamp(1.0 + splx_t * _randn(), min=0.5)
    inv_vc_df = (df * torch.sqrt(df)) / (0.941874655 * torch.sqrt(m_t / s_t))
    z1, z2 = _randn(), _randn()
    ex = sra_t * z1
    ey = sdec_t * (rho_t * z1 + torch.sqrt(1.0 - rho_t * rho_t) * z2)

    gl_x = [
        0.09501251,
        0.28160355,
        0.45801678,
        0.61787624,
        0.75540441,
        0.86563120,
        0.94457502,
        0.98940093,
    ]
    gl_w = [
        0.18945061,
        0.18260342,
        0.16915652,
        0.14959599,
        0.12462897,
        0.09515851,
        0.06225352,
        0.02715246,
    ]
    y_ext = (g_ext_over_a0**2) / (1.0 + g_ext_over_a0)
    nu_ext = 0.5 + math.sqrt(0.25 + 1.0 / y_ext)

    def _qumond(mv):
        yn = torch.clamp(49.41735833 * mv / torch.square(s_t * r3s), min=1e-9)
        yn2 = yn * yn + y_ext * y_ext
        inv_yn = y_ext / yn
        acc = torch.zeros_like(yn)
        for muk, wk in zip(gl_x, gl_w):
            dd = 2.0 * yn * y_ext * muk
            ytp = torch.clamp(torch.sqrt(yn2 + dd), min=1e-12)
            nup = 0.5 + torch.sqrt(0.25 + 1.0 / ytp)
            ytm = torch.clamp(torch.sqrt(torch.clamp(yn2 - dd, min=0.0)), min=1e-12)
            num = 0.5 + torch.sqrt(0.25 + 1.0 / ytm)
            acc += wk * (
                nup
                + (nup - nu_ext) * inv_yn * muk
                + num
                - (num - nu_ext) * inv_yn * muk
            )
        return 0.5 * acc - 1.0

    gm1_b = _qumond(m_bin)
    vc_b = 0.941874655 * torch.sqrt(m_bin / s_t)
    vxb, vyb = vxt * vc_b, vyt * vc_b

    m_tr = m_bin * (1.0 + 0.05 + (2.0 * triple_mass_boost - 0.05) * _rand())
    gm1_t = _qumond(m_tr)
    vc_t = 0.941874655 * torch.sqrt(m_tr / s_t)
    vxtr, vytr = vxt * vc_t, vyt * vc_t
    vk = torch.clamp(triple_kick_scale * torch.exp(0.85 * _randn()), 0.03, 5.0)
    ak = (2.0 * math.pi) * _rand()
    ex_t, ey_t = ex + vk * torch.cos(ak), ey + vk * torch.sin(ak)

    H_bin = np.zeros((len(ag_arr), 33), dtype=np.float64)
    H_tr = np.zeros((len(ag_arr), 33), dtype=np.float64)
    for ka, agv in enumerate(ag_arr):
        sgb = torch.sqrt(torch.clamp(1.0 + float(agv) * gm1_b, min=0.2))
        vtb = torch.hypot(vxb * sgb + ex, vyb * sgb + ey) * inv_vc_df
        mi = (vtb >= 0.0) & (vtb < 2.50)
        vti = vtb[mi]
        bi = torch.where(
            vti < 1.80,
            torch.clamp((vti * (1.0 / 0.06)).to(torch.int64), max=29),
            torch.where(vti < 2.00, 30, torch.where(vti < 2.25, 31, 32)),
        )
        hb = torch.zeros(33, device=dev, dtype=torch.float32)
        hb.scatter_add_(0, bi, wt[mi])
        H_bin[ka] = hb.cpu().numpy()

        sgt = torch.sqrt(torch.clamp(1.0 + float(agv) * gm1_t, min=0.2))
        vtt = torch.hypot(vxtr * sgt + ex_t, vytr * sgt + ey_t) * inv_vc_df
        mi = (vtt >= 0.0) & (vtt < 2.50)
        vti = vtt[mi]
        bi = torch.where(
            vti < 1.80,
            torch.clamp((vti * (1.0 / 0.06)).to(torch.int64), max=29),
            torch.where(vti < 2.00, 30, torch.where(vti < 2.25, 31, 32)),
        )
        ht = torch.zeros(33, device=dev, dtype=torch.float32)
        ht.scatter_add_(0, bi, wt[mi])
        H_tr[ka] = ht.cpu().numpy()

    ll_2d = np.empty((len(ag_arr), len(ft_arr)), dtype=np.float64)
    n_eff_tot = float(n_p * n_rep)
    for ka in range(len(ag_arr)):
        sum_b, sum_t = float(H_bin[ka].sum()), float(H_tr[ka].sum())
        sc_cnt = n_eff_tot / max(sum_b, 1e-12)
        for kf, ft in enumerate(ft_arr):
            om_ft = 1.0 - float(ft)
            p = ((om_ft * H_bin[ka] + float(ft) * H_tr[ka]) * sc_cnt + 0.5) / (
                (om_ft * sum_b + float(ft) * sum_t) * sc_cnt + 0.5 * 33
            )
            ll_2d[ka, kf] = float(np.sum(c_obs * np.log(p)))
    return ll_2d


def wb_mc_2d_loglik(
    c_obs: np.ndarray,
    s_kau: np.ndarray,
    m_tot: np.ndarray,
    sra: np.ndarray,
    sdec: np.ndarray,
    rho: np.ndarray,
    splx: np.ndarray,
    ag_arr: np.ndarray,
    ft_arr: np.ndarray,
    alpha_e: float = 1.58,
    alpha_e_slope: float = 0.0,
    beta_a: float = 1.48,
    triple_kick_scale: float = 0.75,
    triple_mass_boost: float = 0.18,
    mass_scatter_frac: float = 0.06,
    g_ext_over_a0: float = 1.80,
    n_rep: int = 1000,
    seed: int = 12345,
    mixed_precision: bool = False,
    backend: str = "auto",
) -> np.ndarray:
    """Rao-Blackwellized 2D (alpha_grav, f_triple) wide-binary MC projection log-likelihood."""
    c_a = _as_f64(c_obs)
    s_a, m_a, sra_a, sdec_a, rho_a, splx_a = map(
        _as_f64, (s_kau, m_tot, sra, sdec, rho, splx)
    )
    ag_a, ft_a = _as_f64(ag_arr), _as_f64(ft_arr)
    n_pairs = len(s_a)
    ll_out = np.empty((len(ag_a), len(ft_a)), dtype=np.float64)

    be = _select_backend(backend, allow_mps=True)
    if be == "cuda":
        lib = _load_cuda_lib()
        kms = ctypes.c_double(0.0)
        lib.wb_mc_2d_loglik_cuda(
            n_pairs,
            _ptr_d(c_a),
            _ptr_d(s_a),
            _ptr_d(m_a),
            _ptr_d(sra_a),
            _ptr_d(sdec_a),
            _ptr_d(rho_a),
            _ptr_d(splx_a),
            _ptr_d(ag_a),
            len(ag_a),
            _ptr_d(ft_a),
            len(ft_a),
            alpha_e,
            alpha_e_slope,
            beta_a,
            triple_kick_scale,
            triple_mass_boost,
            mass_scatter_frac,
            g_ext_over_a0,
            int(n_rep),
            int(seed),
            int(mixed_precision),
            _ptr_d(ll_out),
            None,
            None,
            ctypes.byref(kms),
        )
        return ll_out
    if be in ("mps", "torch_cuda"):
        dev = "mps" if be == "mps" else "cuda"
        return _wb_mc_2d_torch(
            c_a,
            s_a,
            m_a,
            sra_a,
            sdec_a,
            rho_a,
            splx_a,
            ag_a,
            ft_a,
            alpha_e,
            alpha_e_slope,
            beta_a,
            triple_kick_scale,
            triple_mass_boost,
            mass_scatter_frac,
            g_ext_over_a0,
            int(n_rep),
            int(seed),
            dev,
        )
    if be == "cpp":
        lib = _load_cpp_lib()
        lib.wb_mc_2d_loglik_cpu(
            n_pairs,
            _ptr_d(c_a),
            _ptr_d(s_a),
            _ptr_d(m_a),
            _ptr_d(sra_a),
            _ptr_d(sdec_a),
            _ptr_d(rho_a),
            _ptr_d(splx_a),
            _ptr_d(ag_a),
            len(ag_a),
            _ptr_d(ft_a),
            len(ft_a),
            alpha_e,
            alpha_e_slope,
            beta_a,
            triple_kick_scale,
            triple_mass_boost,
            mass_scatter_frac,
            g_ext_over_a0,
            int(n_rep),
            int(seed),
            _ptr_d(ll_out),
            None,
            None,
        )
        return ll_out

    # Pure NumPy Rao-Blackwellized fallback
    rng = np.random.default_rng(int(seed))
    n_tot = n_pairs * int(n_rep)
    s_r = np.repeat(s_a, n_rep)
    m_r = np.repeat(m_a, n_rep)
    sra_r = np.repeat(sra_a, n_rep)
    sdec_r = np.repeat(sdec_a, n_rep)
    rho_r = np.clip(np.repeat(rho_a, n_rep), -0.98, 0.98)
    splx_r = np.repeat(splx_a, n_rep)
    ae_r = (
        alpha_e
        if abs(alpha_e_slope) < 1e-9
        else np.clip(alpha_e + alpha_e_slope * np.log10(np.maximum(s_r, 0.1)), 0.1, 2.5)
    )
    ecc = 0.995 * np.power(rng.random(n_tot), 1.0 / (ae_r + 1.0))
    M = rng.uniform(-np.pi, np.pi, n_tot)
    E = solve_kepler_fp64(M, ecc, n_iter=1, backend="numpy")
    cE, sE = np.cos(E), np.sin(E)
    ra = 1.0 - ecc * cE
    sq = np.sqrt(1.0 - ecc * ecc)
    xo, yo, vxo, vyo = cE - ecc, sq * sE, -sE / ra, sq * cE / ra
    wa, ci, om = (
        rng.uniform(0, 2 * np.pi, n_tot),
        rng.uniform(-1, 1, n_tot),
        rng.uniform(0, 2 * np.pi, n_tot),
    )
    cw, sw, co, so = np.cos(wa), np.sin(wa), np.cos(om), np.sin(om)
    x1, y1 = cw * xo - sw * yo, sw * xo + cw * yo
    vx1, vy1 = cw * vxo - sw * vyo, sw * vxo + cw * vyo
    sa = np.maximum(np.hypot(x1, y1 * ci), 1e-6)
    vxs, vys = co * vx1 - so * (vy1 * ci), so * vx1 + co * (vy1 * ci)
    r3s = np.maximum(ra / sa, 1.0)
    sc = np.sqrt(sa)
    vxt, vyt = vxs * sc, vys * sc
    wt = np.power(sa, beta_a - 1.0) if abs(beta_a - 1.0) >= 1e-6 else np.ones(n_tot)

    m_bin = (
        m_r * np.exp(rng.normal(0.0, mass_scatter_frac, n_tot))
        if mass_scatter_frac > 0
        else m_r
    )
    df15 = np.maximum(0.5, 1.0 + rng.normal(0.0, splx_r, n_tot)) ** 1.5
    inv_vc_df = df15 / (0.9418746552204810 * np.sqrt(m_r / s_r))
    z1, z2 = rng.standard_normal(n_tot), rng.standard_normal(n_tot)
    ex, ey = sra_r * z1, sdec_r * (rho_r * z1 + np.sqrt(1.0 - rho_r**2) * z2)

    gl_mu, gl_w = np.polynomial.legendre.leggauss(32)
    y_ext = (g_ext_over_a0**2) / (1.0 + g_ext_over_a0)
    nu_ext = 0.5 + math.sqrt(0.25 + 1.0 / y_ext)

    def _qum_np(mv):
        yn = np.maximum((5.930083e-9 / 1.2e-10) * mv / np.square(s_r * r3s), 1e-9)[
            :, None
        ]
        yt = np.maximum(
            np.sqrt(
                np.maximum(
                    yn * yn + y_ext * y_ext + 2.0 * yn * y_ext * gl_mu[None, :], 0.0
                )
            ),
            1e-12,
        )
        nut = 0.5 + np.sqrt(0.25 + 1.0 / yt)
        return (
            0.5
            * np.sum(
                gl_w[None, :] * (nut + (nut - nu_ext) * (y_ext / yn) * gl_mu[None, :]),
                axis=1,
            )
            - 1.0
        )

    gm1_b = _qum_np(m_bin)
    vcb = 0.9418746552204810 * np.sqrt(m_bin / s_r)
    vxb, vyb = vxt * vcb, vyt * vcb

    m_tr = m_bin * (1.0 + rng.uniform(0.05, 2.0 * triple_mass_boost, n_tot))
    gm1_t = _qum_np(m_tr)
    vct = 0.9418746552204810 * np.sqrt(m_tr / s_r)
    vxtr, vytr = vxt * vct, vyt * vct
    vk = np.clip(triple_kick_scale * np.exp(rng.normal(0.0, 0.85, n_tot)), 0.03, 5.0)
    ak = rng.uniform(0, 2 * np.pi, n_tot)
    ext, eyt = ex + vk * np.cos(ak), ey + vk * np.sin(ak)

    for ka, agv in enumerate(ag_a):
        sgb = np.sqrt(np.maximum(0.2, 1.0 + agv * gm1_b))
        vtb = np.hypot(vxb * sgb + ex, vyb * sgb + ey) * inv_vc_df
        hb, _ = np.histogram(vtb, bins=EDGES_WIDE_BINARY, weights=wt)
        sgt = np.sqrt(np.maximum(0.2, 1.0 + agv * gm1_t))
        vtt = np.hypot(vxtr * sgt + ext, vytr * sgt + eyt) * inv_vc_df
        ht, _ = np.histogram(vtt, bins=EDGES_WIDE_BINARY, weights=wt)
        sum_b, sum_t = float(hb.sum()), float(ht.sum())
        sc_cnt = n_tot / max(sum_b, 1e-12)
        for kf, ft in enumerate(ft_a):
            om_ft = 1.0 - ft
            p = ((om_ft * hb + ft * ht) * sc_cnt + 0.5) / (
                (om_ft * sum_b + ft * sum_t) * sc_cnt + 0.5 * 33
            )
            ll_out[ka, kf] = float(np.sum(c_a * np.log(p)))
    return ll_out
