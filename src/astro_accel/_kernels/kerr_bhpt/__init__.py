"""Kerr geodesics, s=-2 spin-weighted spheroidal harmonics, and Sasaki-Nakamura fluxes."""

from __future__ import annotations

import ctypes as ct
import shutil
import subprocess
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..._cache import workspace
from ..._dispatch import avx2_flag, cuda_available

ROOT = Path(__file__).resolve().parent


class KerrGeodesicsResult(NamedTuple):
    """Fundamental Kerr equatorial geodesic frequencies and constants of motion."""

    Omega_r: np.ndarray | float
    Omega_phi: np.ndarray | float
    E: np.ndarray | float
    Lz: np.ndarray | float
    Upsilon_r: np.ndarray | float
    Upsilon_phi: np.ndarray | float
    Gamma: np.ndarray | float
    p_sep: np.ndarray | float


class SpheroidalHarmonicResult(NamedTuple):
    """Spin-weighted spheroidal harmonic eigenvalue and equatorial value/derivative."""

    lam: np.ndarray | float
    S_eq: np.ndarray | float
    dS_eq: np.ndarray | float


class SpheroidalHarmonicFullResult(NamedTuple):
    """Spin-weighted spheroidal harmonic eigenvalue and equatorial value/derivatives."""

    lam: np.ndarray | float
    S_eq: np.ndarray | float
    dS_eq: np.ndarray | float
    d2S_eq: np.ndarray | float


class FluxResult(NamedTuple):
    """Sasaki-Nakamura gravitational-wave energy and angular-momentum fluxes."""

    F_inf: np.ndarray | float
    J_inf: np.ndarray | float
    F_H: np.ndarray | float
    J_H: np.ndarray | float


class FluxDiagnosticsResult(NamedTuple):
    """Sasaki-Nakamura fluxes together with solver convergence diagnostics."""

    F_inf: np.ndarray | float
    J_inf: np.ndarray | float
    F_H: np.ndarray | float
    J_H: np.ndarray | float
    diagnostics: dict[str, object]


def _cuda_arch_flag() -> str:
    try:
        import cupy as cp

        cc = str(cp.cuda.Device().compute_capability)
        if cc.isdigit() and len(cc) >= 2:
            return f"-arch=sm_{cc}"
    except Exception:
        pass
    return "-arch=native"


@cache
def _load_cpu() -> ct.CDLL:
    avx2_flag()
    dest = workspace() / "libkerr_bhpt_cpu.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            avx2_flag(),
            "-mfma",
            "-ffp-contract=off",
            "-fopenmp",
            "-shared",
            "-fPIC",
            f"-I{ROOT}",
            str(ROOT / "teukolsky_grid_cpu.cpp"),
            "-o",
            str(dest),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    lib = ct.CDLL(str(dest))
    f64_p = ct.POINTER(ct.c_double)
    i32_p = ct.POINTER(ct.c_int)

    lib.cpu_kerr_geodesics_batch.argtypes = [
        f64_p,
        f64_p,
        f64_p,
        ct.c_int,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        ct.c_int,
        f64_p,
    ]
    lib.cpu_kerr_geodesics_batch.restype = ct.c_int

    lib.cpu_swsh_batch.argtypes = [
        i32_p,
        i32_p,
        f64_p,
        ct.c_int,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        ct.c_int,
        f64_p,
    ]
    lib.cpu_swsh_batch.restype = ct.c_int

    lib.cpu_teukolsky_flux_grid.argtypes = [
        f64_p,
        f64_p,
        f64_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        i32_p,
        i32_p,
        ct.c_int,
        f64_p,
    ]
    lib.cpu_teukolsky_flux_grid.restype = ct.c_int
    return lib


@cache
def _load_cuda() -> ct.CDLL:
    if not cuda_available():
        raise RuntimeError("CUDA device is not available")
    if not shutil.which("nvcc"):
        raise RuntimeError("nvcc compiler is not available")
    dest = workspace() / "libkerr_bhpt_gpu.so"
    subprocess.run(
        [
            "nvcc",
            "-O3",
            "-std=c++17",
            _cuda_arch_flag(),
            "--fmad=false",
            "--shared",
            "-Xcompiler=-fPIC",
            f"-I{ROOT}",
            str(ROOT / "teukolsky_grid_gpu.cu"),
            "-o",
            str(dest),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    lib = ct.CDLL(str(dest))
    f64_p = ct.POINTER(ct.c_double)
    i32_p = ct.POINTER(ct.c_int)

    lib.gpu_kerr_geodesics_batch.argtypes = [
        f64_p,
        f64_p,
        f64_p,
        ct.c_int,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
    ]
    lib.gpu_kerr_geodesics_batch.restype = ct.c_int

    lib.gpu_swsh_batch.argtypes = [
        i32_p,
        i32_p,
        f64_p,
        ct.c_int,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
    ]
    lib.gpu_swsh_batch.restype = ct.c_int

    lib.gpu_teukolsky_flux_grid.argtypes = [
        f64_p,
        f64_p,
        f64_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        f64_p,
        i32_p,
        i32_p,
        f64_p,
        f64_p,
    ]
    lib.gpu_teukolsky_flux_grid.restype = ct.c_int
    return lib


def _resolve_backend(backend: str, *, prefer_gpu: bool) -> str:
    if backend not in ("auto", "cpu", "cuda"):
        raise ValueError("backend must be 'auto', 'cpu', or 'cuda'")
    if backend != "auto":
        return backend
    if prefer_gpu and cuda_available() and shutil.which("nvcc"):
        return "cuda"
    return "cpu"


def _prepare_orbits(a, p, e):
    is_scalar = np.ndim(a) == 0 and np.ndim(p) == 0 and np.ndim(e) == 0
    a_arr, p_arr, e_arr = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(p, dtype=np.float64),
        np.asarray(e, dtype=np.float64),
    )
    shape = a_arr.shape
    a_c = np.ascontiguousarray(a_arr.reshape(-1), dtype=np.float64)
    p_c = np.ascontiguousarray(p_arr.reshape(-1), dtype=np.float64)
    e_c = np.ascontiguousarray(e_arr.reshape(-1), dtype=np.float64)
    if a_c.size > 0:
        if not (
            np.isfinite(a_c).all() and np.isfinite(p_c).all() and np.isfinite(e_c).all()
        ):
            raise ValueError("Orbit parameters a, p, e must be finite")
        if (np.abs(a_c) >= 1.0).any():
            raise ValueError("Kerr spin parameter a must satisfy |a| < 1")
        if (e_c < 0.0).any() or (e_c >= 1.0).any():
            raise ValueError("Orbital eccentricity e must satisfy 0 <= e < 1")
        if (p_c <= 0.0).any():
            raise ValueError("Semi-latus rectum p must be positive")
    return a_c, p_c, e_c, shape, is_scalar


def _reshape_out(arr: np.ndarray, shape: tuple[int, ...], is_scalar: bool):
    if is_scalar:
        return float(arr[0])
    return arr.reshape(shape)


def kerr_geodesics(
    a, p, e, *, backend: str = "auto", threads: int | None = None
) -> KerrGeodesicsResult:
    """Compute Kerr equatorial geodesic frequencies and constants of motion in FP64.

    Returns ``KerrGeodesicsResult(Omega_r, Omega_phi, E, Lz, Upsilon_r, Upsilon_phi, Gamma, p_sep)``.
    """
    a_c, p_c, e_c, shape, is_scalar = _prepare_orbits(a, p, e)
    n = int(a_c.size)
    if n == 0:
        empty = np.empty(shape, dtype=np.float64)
        return KerrGeodesicsResult(*(empty.copy() for _ in range(8)))

    chosen = _resolve_backend(backend, prefer_gpu=(n >= 1024))
    E = np.empty(n, dtype=np.float64)
    Lz = np.empty(n, dtype=np.float64)
    Ur = np.empty(n, dtype=np.float64)
    Uphi = np.empty(n, dtype=np.float64)
    Gamma = np.empty(n, dtype=np.float64)
    Or = np.empty(n, dtype=np.float64)
    Ophi = np.empty(n, dtype=np.float64)
    psep = np.empty(n, dtype=np.float64)
    f64_p = ct.POINTER(ct.c_double)

    if chosen == "cuda":
        lib = _load_cuda()
        kms, ems = ct.c_double(), ct.c_double()
        rc = lib.gpu_kerr_geodesics_batch(
            a_c.ctypes.data_as(f64_p),
            p_c.ctypes.data_as(f64_p),
            e_c.ctypes.data_as(f64_p),
            n,
            E.ctypes.data_as(f64_p),
            Lz.ctypes.data_as(f64_p),
            Ur.ctypes.data_as(f64_p),
            Uphi.ctypes.data_as(f64_p),
            Gamma.ctypes.data_as(f64_p),
            Or.ctypes.data_as(f64_p),
            Ophi.ctypes.data_as(f64_p),
            psep.ctypes.data_as(f64_p),
            ct.byref(kms),
            ct.byref(ems),
        )
        if rc != 0:
            raise RuntimeError(f"CUDA kerr_geodesics kernel failed with status {rc}")
    else:
        lib = _load_cpu()
        n_threads = 0 if threads is None else int(threads)
        ms = ct.c_double()
        rc = lib.cpu_kerr_geodesics_batch(
            a_c.ctypes.data_as(f64_p),
            p_c.ctypes.data_as(f64_p),
            e_c.ctypes.data_as(f64_p),
            n,
            E.ctypes.data_as(f64_p),
            Lz.ctypes.data_as(f64_p),
            Ur.ctypes.data_as(f64_p),
            Uphi.ctypes.data_as(f64_p),
            Gamma.ctypes.data_as(f64_p),
            Or.ctypes.data_as(f64_p),
            Ophi.ctypes.data_as(f64_p),
            psep.ctypes.data_as(f64_p),
            n_threads,
            ct.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"CPU kerr_geodesics kernel failed with status {rc}")

    return KerrGeodesicsResult(
        _reshape_out(Or, shape, is_scalar),
        _reshape_out(Ophi, shape, is_scalar),
        _reshape_out(E, shape, is_scalar),
        _reshape_out(Lz, shape, is_scalar),
        _reshape_out(Ur, shape, is_scalar),
        _reshape_out(Uphi, shape, is_scalar),
        _reshape_out(Gamma, shape, is_scalar),
        _reshape_out(psep, shape, is_scalar),
    )


def spheroidal_harmonics(
    l,
    m,
    c,
    *,
    s: int = -2,
    backend: str = "auto",
    threads: int | None = None,
    return_d2: bool = False,
) -> SpheroidalHarmonicResult | SpheroidalHarmonicFullResult:
    """Compute spin-weighted spheroidal harmonic eigenvalues and equatorial values (s=-2).

    Returns ``(lam, S_eq, dS_eq)``, or ``(lam, S_eq, dS_eq, d2S_eq)`` when ``return_d2=True``.
    """
    if s != -2:
        raise ValueError("Only spin weight s=-2 is supported")
    is_scalar = np.ndim(l) == 0 and np.ndim(m) == 0 and np.ndim(c) == 0
    l_raw = np.asarray(l)
    m_raw = np.asarray(m)
    if l_raw.dtype.kind not in "iu" or m_raw.dtype.kind not in "iu":
        raise ValueError("Harmonic indices l and m must be integers")
    l_b, m_b, c_b = np.broadcast_arrays(
        l_raw.astype(np.int32),
        m_raw.astype(np.int32),
        np.asarray(c, dtype=np.float64),
    )
    shape = c_b.shape
    l_c = np.ascontiguousarray(l_b.reshape(-1), dtype=np.int32)
    m_c = np.ascontiguousarray(m_b.reshape(-1), dtype=np.int32)
    c_c = np.ascontiguousarray(c_b.reshape(-1), dtype=np.float64)
    n = int(c_c.size)

    if n > 0:
        if (l_c < 2).any():
            raise ValueError("Harmonic degree l must satisfy l >= 2 for s=-2")
        if (np.abs(m_c) > l_c).any():
            raise ValueError("Azimuthal order m must satisfy |m| <= l")
        if not np.isfinite(c_c).all():
            raise ValueError("Spheroidicity parameter c must be finite")

    if n == 0:
        empty = np.empty(shape, dtype=np.float64)
        if return_d2:
            return SpheroidalHarmonicFullResult(*(empty.copy() for _ in range(4)))
        return SpheroidalHarmonicResult(*(empty.copy() for _ in range(3)))

    chosen = _resolve_backend(backend, prefer_gpu=(n >= 512))
    lam = np.empty(n, dtype=np.float64)
    S = np.empty(n, dtype=np.float64)
    dS = np.empty(n, dtype=np.float64)
    d2S = np.empty(n, dtype=np.float64)
    i32_p = ct.POINTER(ct.c_int)
    f64_p = ct.POINTER(ct.c_double)

    if chosen == "cuda":
        lib = _load_cuda()
        kms, ems = ct.c_double(), ct.c_double()
        rc = lib.gpu_swsh_batch(
            l_c.ctypes.data_as(i32_p),
            m_c.ctypes.data_as(i32_p),
            c_c.ctypes.data_as(f64_p),
            n,
            lam.ctypes.data_as(f64_p),
            S.ctypes.data_as(f64_p),
            dS.ctypes.data_as(f64_p),
            d2S.ctypes.data_as(f64_p),
            ct.byref(kms),
            ct.byref(ems),
        )
        if rc != 0:
            raise RuntimeError(
                f"CUDA spheroidal_harmonics kernel failed with status {rc}"
            )
    else:
        lib = _load_cpu()
        n_threads = 0 if threads is None else int(threads)
        ms = ct.c_double()
        rc = lib.cpu_swsh_batch(
            l_c.ctypes.data_as(i32_p),
            m_c.ctypes.data_as(i32_p),
            c_c.ctypes.data_as(f64_p),
            n,
            lam.ctypes.data_as(f64_p),
            S.ctypes.data_as(f64_p),
            dS.ctypes.data_as(f64_p),
            d2S.ctypes.data_as(f64_p),
            n_threads,
            ct.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(
                f"CPU spheroidal_harmonics kernel failed with status {rc}"
            )

    if return_d2:
        return SpheroidalHarmonicFullResult(
            _reshape_out(lam, shape, is_scalar),
            _reshape_out(S, shape, is_scalar),
            _reshape_out(dS, shape, is_scalar),
            _reshape_out(d2S, shape, is_scalar),
        )
    return SpheroidalHarmonicResult(
        _reshape_out(lam, shape, is_scalar),
        _reshape_out(S, shape, is_scalar),
        _reshape_out(dS, shape, is_scalar),
    )


def sasaki_nakamura_flux(
    a,
    p,
    e,
    *,
    l_max: int = 4,
    n_max_ecc: int = 4,
    wronskian_thresh: float = 1e-11,
    backend: str = "auto",
    threads: int | None = None,
    return_diagnostics: bool = False,
) -> FluxResult | FluxDiagnosticsResult:
    """Compute Kerr gravitational-wave infinity and horizon fluxes via Sasaki-Nakamura ODE.

    Automatically replays any mode whose Wronskian conservation error exceeds
    ``wronskian_thresh`` in double-double (~31-digit) precision.
    """
    if not isinstance(l_max, (int, np.integer)) or int(l_max) < 2:
        raise ValueError("l_max must be an integer >= 2")
    if not isinstance(n_max_ecc, (int, np.integer)) or int(n_max_ecc) < 0:
        raise ValueError("n_max_ecc must be an integer >= 0")
    if not np.isfinite(wronskian_thresh) or wronskian_thresh <= 0.0:
        raise ValueError("wronskian_thresh must be a positive finite float")

    a_c, p_c, e_c, shape, is_scalar = _prepare_orbits(a, p, e)
    n = int(a_c.size)
    l_max_i = int(l_max)
    n_max_i = int(n_max_ecc)

    if n == 0:
        empty = np.empty(shape, dtype=np.float64)
        if return_diagnostics:
            return FluxDiagnosticsResult(
                empty.copy(),
                empty.copy(),
                empty.copy(),
                empty.copy(),
                {
                    "max_wronskian_err": empty.copy(),
                    "total_modes": 0,
                    "dd_replays": 0,
                    "backend": _resolve_backend(backend, prefer_gpu=False),
                    "elapsed_ms": 0.0,
                },
            )
        return FluxResult(*(empty.copy() for _ in range(4)))

    # Estimate total modes to decide CPU vs CUDA in auto mode
    n_lm_pos = (l_max_i * (l_max_i + 1)) // 2 - 1
    n_ecc = int(np.count_nonzero(e_c >= 1e-12))
    n_circ = n - n_ecc
    est_modes = n_circ * n_lm_pos + n_ecc * (
        n_lm_pos * (2 * n_max_i + 1) + (l_max_i - 1) * n_max_i
    )
    chosen = _resolve_backend(backend, prefer_gpu=(est_modes >= 128))

    F_inf = np.zeros(n, dtype=np.float64)
    J_inf = np.zeros(n, dtype=np.float64)
    F_H = np.zeros(n, dtype=np.float64)
    J_H = np.zeros(n, dtype=np.float64)
    max_werr = np.zeros(n, dtype=np.float64)
    total_modes = ct.c_int(0)
    n_dd_replays = ct.c_int(0)
    f64_p = ct.POINTER(ct.c_double)

    if chosen == "cuda":
        lib = _load_cuda()
        kms, ems = ct.c_double(), ct.c_double()
        rc = lib.gpu_teukolsky_flux_grid(
            a_c.ctypes.data_as(f64_p),
            p_c.ctypes.data_as(f64_p),
            e_c.ctypes.data_as(f64_p),
            n,
            l_max_i,
            n_max_i,
            float(wronskian_thresh),
            F_inf.ctypes.data_as(f64_p),
            J_inf.ctypes.data_as(f64_p),
            F_H.ctypes.data_as(f64_p),
            J_H.ctypes.data_as(f64_p),
            max_werr.ctypes.data_as(f64_p),
            ct.byref(total_modes),
            ct.byref(n_dd_replays),
            ct.byref(kms),
            ct.byref(ems),
        )
        if rc != 0:
            raise RuntimeError(
                f"CUDA sasaki_nakamura_flux kernel failed with status {rc}"
            )
        elapsed_ms = float(ems.value)
    else:
        lib = _load_cpu()
        n_threads = 0 if threads is None else int(threads)
        ms = ct.c_double()
        rc = lib.cpu_teukolsky_flux_grid(
            a_c.ctypes.data_as(f64_p),
            p_c.ctypes.data_as(f64_p),
            e_c.ctypes.data_as(f64_p),
            n,
            l_max_i,
            n_max_i,
            float(wronskian_thresh),
            F_inf.ctypes.data_as(f64_p),
            J_inf.ctypes.data_as(f64_p),
            F_H.ctypes.data_as(f64_p),
            J_H.ctypes.data_as(f64_p),
            max_werr.ctypes.data_as(f64_p),
            ct.byref(total_modes),
            ct.byref(n_dd_replays),
            n_threads,
            ct.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(
                f"CPU sasaki_nakamura_flux kernel failed with status {rc}"
            )
        elapsed_ms = float(ms.value)

    out_finf = _reshape_out(F_inf, shape, is_scalar)
    out_jinf = _reshape_out(J_inf, shape, is_scalar)
    out_fh = _reshape_out(F_H, shape, is_scalar)
    out_jh = _reshape_out(J_H, shape, is_scalar)

    if return_diagnostics:
        diag = {
            "max_wronskian_err": _reshape_out(max_werr, shape, is_scalar),
            "total_modes": int(total_modes.value),
            "dd_replays": int(n_dd_replays.value),
            "backend": chosen,
            "elapsed_ms": elapsed_ms,
        }
        return FluxDiagnosticsResult(out_finf, out_jinf, out_fh, out_jh, diag)
    return FluxResult(out_finf, out_jinf, out_fh, out_jh)


__all__ = [
    "FluxDiagnosticsResult",
    "FluxResult",
    "KerrGeodesicsResult",
    "SpheroidalHarmonicFullResult",
    "SpheroidalHarmonicResult",
    "kerr_geodesics",
    "sasaki_nakamura_flux",
    "spheroidal_harmonics",
]
