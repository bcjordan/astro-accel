"""Untruncated Voigt sums and ExoMol pressure-temperature grids."""

from __future__ import annotations

import ctypes as ct
from functools import cache
from threading import Lock

import numpy as np
from scipy.special import wofz as _scipy_wofz

from ..build import native_library

_gpu_workspace = Lock()


def _vectors(*arrays):
    if not all(
        a.ndim == 1
        and a.size == arrays[0].size
        and 0 < a.size < 2**31
        and np.isfinite(a).all()
        for a in arrays
    ):
        raise ValueError("Expected finite nonempty vectors of equal length")


def _grid(nu, threads):
    _vectors(nu)
    if np.any(np.diff(nu) <= 0) or not 0 <= threads <= 1024:
        raise ValueError("Expected increasing wavenumbers and 0 to 1024 threads")


def _lines(nu0, E_low, gA, gamma_broad, n_broad, delta_shift, gamma_nat, mass):
    _vectors(nu0, E_low, gA, gamma_broad, n_broad, delta_shift, gamma_nat)
    if not (
        np.isfinite(mass)
        and mass > 0
        and np.all(nu0 > 0)
        and np.all(gA >= 0)
        and np.all(gamma_broad >= 0)
        and np.all(gamma_nat >= 0)
    ):
        raise ValueError("Invalid mass, centers, line strengths or widths")


PI = np.pi
INV_SQRT_PI = 1.0 / np.sqrt(np.pi)
C_LIGHT_CGS = 2.99792458e10  # cm / s
C2_CM_K = 1.4387768775039338  # hc / k_B (cm * K)
K_B_CGS = 1.380649e-16  # erg / K
AMU_CGS = 1.66053906660e-24  # g
T_REF_K = 296.0
P_REF_BAR = 1.0


@cache
def _cpu():
    lib = native_library(__file__, "opacity_xsec.cpp")
    lib.compute_line_params_exomol_cpu.argtypes = [
        ct.c_int64,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
    ]
    lib.compute_line_params_exomol_cpu.restype = None

    lib.opacity_xsec_cpu.argtypes = [
        ct.c_int64,
        ct.c_void_p,
        ct.c_int64,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
    ]
    lib.opacity_xsec_cpu.restype = ct.c_int

    lib.opacity_xsec_direct_cpu.argtypes = lib.opacity_xsec_cpu.argtypes
    lib.opacity_xsec_direct_cpu.restype = ct.c_int

    lib.opacity_xsec_pt_grid_cpu.argtypes = [
        ct.c_int64,
        ct.c_void_p,
        ct.c_int64,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_double,
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
    ]
    lib.opacity_xsec_pt_grid_cpu.restype = ct.c_int

    return lib


@cache
def _cuda():
    lib = native_library(__file__, "opacity_xsec.cu", gpu=True)

    lib.opacity_xsec_cuda.argtypes = [
        ct.c_int64,
        ct.c_void_p,
        ct.c_int64,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
    ]
    lib.opacity_xsec_cuda.restype = ct.c_int

    lib.opacity_xsec_pt_grid_cuda.argtypes = [
        ct.c_int64,
        ct.c_void_p,
        ct.c_int64,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_double,
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_double),
    ]
    lib.opacity_xsec_pt_grid_cuda.restype = ct.c_int

    return lib


def compute_line_params_exomol(
    nu0: np.ndarray,
    E_low: np.ndarray,
    gA: np.ndarray,
    gamma_broad: np.ndarray,
    n_broad: np.ndarray,
    delta_shift: np.ndarray,
    gamma_nat: np.ndarray,
    mass_amu: float,
    Q_T: float,
    T: float,
    P: float,
    *,
    backend: str = "cpu",
    n_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact FP64 (nu_s, S_T, dnu_D, gamma_L) for ExoMol transitions at (P, T)."""
    nu0 = np.ascontiguousarray(nu0, dtype=np.float64)
    E_low = np.ascontiguousarray(E_low, dtype=np.float64)
    gA = np.ascontiguousarray(gA, dtype=np.float64)
    gamma_broad = np.ascontiguousarray(gamma_broad, dtype=np.float64)
    n_broad = np.ascontiguousarray(n_broad, dtype=np.float64)
    delta_shift = np.ascontiguousarray(delta_shift, dtype=np.float64)
    gamma_nat = np.ascontiguousarray(gamma_nat, dtype=np.float64)
    _lines(nu0, E_low, gA, gamma_broad, n_broad, delta_shift, gamma_nat, mass_amu)
    if backend not in ("cpu", "numpy") or not (
        0 <= n_threads <= 1024
        and np.isfinite([Q_T, T, P]).all()
        and Q_T > 0
        and T > 0
        and P >= 0
        and np.all(nu0 + delta_shift * P > 0)
    ):
        raise ValueError("Invalid backend, thread count or thermodynamic state")
    n = nu0.size

    if backend == "numpy":
        nu_s = nu0 + delta_shift * P
        c2_T = C2_CM_K / T
        inv_8picQ = 1.0 / (8.0 * PI * C_LIGHT_CGS * Q_T)
        S_T = np.maximum(
            0.0,
            gA
            * inv_8picQ
            / (nu_s * nu_s)
            * np.exp(-c2_T * E_low)
            * (-np.expm1(-c2_T * nu_s)),
        )
        dnu_D = nu_s * (np.sqrt(2.0 * K_B_CGS * T / (mass_amu * AMU_CGS)) / C_LIGHT_CGS)
        gamma_L = (
            gamma_broad * np.power(T_REF_K / T, n_broad) * (P / P_REF_BAR) + gamma_nat
        )
        return nu_s, S_T, dnu_D, gamma_L

    lib = _cpu()
    nu_s = np.empty(n, dtype=np.float64)
    S_T = np.empty(n, dtype=np.float64)
    dnu_D = np.empty(n, dtype=np.float64)
    gamma_L = np.empty(n, dtype=np.float64)
    lib.compute_line_params_exomol_cpu(
        n,
        nu0.ctypes.data,
        E_low.ctypes.data,
        gA.ctypes.data,
        gamma_broad.ctypes.data,
        n_broad.ctypes.data,
        delta_shift.ctypes.data,
        gamma_nat.ctypes.data,
        float(mass_amu),
        float(Q_T),
        float(T),
        float(P),
        nu_s.ctypes.data,
        S_T.ctypes.data,
        dnu_D.ctypes.data,
        gamma_L.ctypes.data,
        int(n_threads),
    )
    return nu_s, S_T, dnu_D, gamma_L


def opacity_xsec(
    nu: np.ndarray,
    nu_s: np.ndarray,
    S_T: np.ndarray,
    dnu_D: np.ndarray,
    gamma_L: np.ndarray,
    *,
    backend: str = "cpu",
    n_threads: int = 0,
    return_timings: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
    """Synthesize exact FP64 molecular absorption cross-section k(nu) [cm^2 / molecule]."""
    nu = np.ascontiguousarray(nu, dtype=np.float64)
    nu_s = np.ascontiguousarray(nu_s, dtype=np.float64)
    S_T = np.ascontiguousarray(S_T, dtype=np.float64)
    dnu_D = np.ascontiguousarray(dnu_D, dtype=np.float64)
    gamma_L = np.ascontiguousarray(gamma_L, dtype=np.float64)
    _grid(nu, n_threads)
    _vectors(nu_s, S_T, dnu_D, gamma_L)
    if np.any(S_T < 0) or np.any(dnu_D <= 0) or np.any(gamma_L < 0):
        raise ValueError("Invalid strengths or line widths")
    n_lines = nu_s.size
    out = np.empty(nu.size, dtype=np.float64)
    if backend == "cpu":
        lib = _cpu()
        rc = lib.opacity_xsec_cpu(
            nu.size,
            nu.ctypes.data,
            n_lines,
            nu_s.ctypes.data,
            S_T.ctypes.data,
            dnu_D.ctypes.data,
            gamma_L.ctypes.data,
            out.ctypes.data,
            int(n_threads),
        )
        if rc != 0:
            raise RuntimeError(f"opacity_xsec_cpu failed with code {rc}")
        return (out, {}) if return_timings else out

    if backend == "cpu_direct":
        lib = _cpu()
        rc = lib.opacity_xsec_direct_cpu(
            nu.size,
            nu.ctypes.data,
            n_lines,
            nu_s.ctypes.data,
            S_T.ctypes.data,
            dnu_D.ctypes.data,
            gamma_L.ctypes.data,
            out.ctypes.data,
            int(n_threads),
        )
        if rc != 0:
            raise RuntimeError(f"opacity_xsec_direct_cpu failed with code {rc}")
        return (out, {}) if return_timings else out

    if backend == "cuda":
        lib = _cuda()
        h2d_ms = ct.c_double(0.0)
        kern_ms = ct.c_double(0.0)
        d2h_ms = ct.c_double(0.0)
        with _gpu_workspace:
            rc = lib.opacity_xsec_cuda(
                nu.size,
                nu.ctypes.data,
                n_lines,
                nu_s.ctypes.data,
                S_T.ctypes.data,
                dnu_D.ctypes.data,
                gamma_L.ctypes.data,
                out.ctypes.data,
                ct.byref(h2d_ms),
                ct.byref(kern_ms),
                ct.byref(d2h_ms),
            )
        if rc != 0:
            raise RuntimeError(f"opacity_xsec_cuda failed with code {rc}")
        timings = {
            "h2d_ms": h2d_ms.value,
            "kernel_ms": kern_ms.value,
            "d2h_ms": d2h_ms.value,
        }
        return (out, timings) if return_timings else out

    if backend == "scipy":
        # Direct chunked vectorized SciPy reference (zero wing cutoff!)
        out.fill(0.0)
        chunk = max(1, min(256, 2_000_000 // max(1, nu.size)))
        invD = 1.0 / dnu_D
        amp = S_T * INV_SQRT_PI * invD
        y_all = gamma_L * invD
        for i0 in range(0, n_lines, chunk):
            i1 = min(i0 + chunk, n_lines)
            z = (nu[None, :] - nu_s[i0:i1, None]) * invD[i0:i1, None] + 1j * y_all[
                i0:i1, None
            ]
            out += np.dot(amp[i0:i1], _scipy_wofz(z).real)
        return (out, {}) if return_timings else out

    raise ValueError(f"Unknown backend: {backend}")


def opacity_xsec_pt_grid(
    nu: np.ndarray,
    nu0: np.ndarray,
    E_low: np.ndarray,
    gA: np.ndarray,
    gamma_broad: np.ndarray,
    n_broad: np.ndarray,
    delta_shift: np.ndarray,
    gamma_nat: np.ndarray,
    mass_amu: float,
    P_arr: np.ndarray,
    T_arr: np.ndarray,
    Q_arr: np.ndarray,
    *,
    backend: str = "cpu",
    n_threads: int = 0,
    return_timings: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
    """Synthesize full (N_PT, N_nu) FP64 opacity table directly from raw ExoMol line list."""
    nu = np.ascontiguousarray(nu, dtype=np.float64)
    nu0 = np.ascontiguousarray(nu0, dtype=np.float64)
    E_low = np.ascontiguousarray(E_low, dtype=np.float64)
    gA = np.ascontiguousarray(gA, dtype=np.float64)
    gamma_broad = np.ascontiguousarray(gamma_broad, dtype=np.float64)
    n_broad = np.ascontiguousarray(n_broad, dtype=np.float64)
    delta_shift = np.ascontiguousarray(delta_shift, dtype=np.float64)
    gamma_nat = np.ascontiguousarray(gamma_nat, dtype=np.float64)
    P_arr = np.ascontiguousarray(P_arr, dtype=np.float64)
    T_arr = np.ascontiguousarray(T_arr, dtype=np.float64)
    Q_arr = np.ascontiguousarray(Q_arr, dtype=np.float64)
    _grid(nu, n_threads)
    _lines(nu0, E_low, gA, gamma_broad, n_broad, delta_shift, gamma_nat, mass_amu)
    _vectors(P_arr, T_arr, Q_arr)
    if (
        np.any(P_arr < 0)
        or np.any(T_arr <= 0)
        or np.any(Q_arr <= 0)
        or np.any(nu0 + delta_shift * P_arr.max() <= 0)
    ):
        raise ValueError(
            "Invalid pressure, temperature, partition function or shifted centers"
        )
    n_pt = P_arr.size
    out = np.empty((n_pt, nu.size), dtype=np.float64)

    if backend == "cpu":
        lib = _cpu()
        rc = lib.opacity_xsec_pt_grid_cpu(
            nu.size,
            nu.ctypes.data,
            nu0.size,
            nu0.ctypes.data,
            E_low.ctypes.data,
            gA.ctypes.data,
            gamma_broad.ctypes.data,
            n_broad.ctypes.data,
            delta_shift.ctypes.data,
            gamma_nat.ctypes.data,
            float(mass_amu),
            int(n_pt),
            P_arr.ctypes.data,
            T_arr.ctypes.data,
            Q_arr.ctypes.data,
            out.ctypes.data,
            int(n_threads),
        )
        if rc != 0:
            raise RuntimeError(f"opacity_xsec_pt_grid_cpu failed with code {rc}")
        return (out, {}) if return_timings else out

    if backend == "cuda":
        lib = _cuda()
        h2d_ms = ct.c_double(0.0)
        kern_ms = ct.c_double(0.0)
        d2h_ms = ct.c_double(0.0)
        with _gpu_workspace:
            rc = lib.opacity_xsec_pt_grid_cuda(
                nu.size,
                nu.ctypes.data,
                nu0.size,
                nu0.ctypes.data,
                E_low.ctypes.data,
                gA.ctypes.data,
                gamma_broad.ctypes.data,
                n_broad.ctypes.data,
                delta_shift.ctypes.data,
                gamma_nat.ctypes.data,
                float(mass_amu),
                int(n_pt),
                P_arr.ctypes.data,
                T_arr.ctypes.data,
                Q_arr.ctypes.data,
                out.ctypes.data,
                ct.byref(h2d_ms),
                ct.byref(kern_ms),
                ct.byref(d2h_ms),
            )
        if rc != 0:
            raise RuntimeError(f"opacity_xsec_pt_grid_cuda failed with code {rc}")
        timings = {
            "h2d_ms": h2d_ms.value,
            "kernel_ms": kern_ms.value,
            "d2h_ms": d2h_ms.value,
        }
        return (out, timings) if return_timings else out

    raise ValueError(f"Unknown backend: {backend}")
