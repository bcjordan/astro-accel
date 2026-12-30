"""30-bit NTT-friendly multi-prime modular bivariate power-series and MST engine."""

from __future__ import annotations

import ctypes as ct
import math
import shutil
import subprocess
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np

from ..._cache import workspace
from ..._dispatch import avx2_flag, cuda_available

ROOT = Path(__file__).resolve().parent

MODULAR_PRIMES: tuple[int, int, int, int] = (
    998244353,
    469762049,
    167772161,
    1004535809,
)
_PRIME_TO_IDX: dict[int, int] = {p: i for i, p in enumerate(MODULAR_PRIMES)}


class MSTResult(NamedTuple):
    """Modular Mano-Suzuki-Takasugi renormalized angular-momentum shift and ratio."""

    dnu: np.ndarray
    r1: np.ndarray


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
    dest = workspace() / "libmodular_series_cpu.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            avx2_flag(),
            "-mfma",
            "-fopenmp",
            "-shared",
            "-fPIC",
            str(ROOT / "ff_bhpt_cpu.cpp"),
            "-o",
            str(dest),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    lib = ct.CDLL(str(dest))
    u32_p = ct.POINTER(ct.c_uint32)
    i32_p = ct.POINTER(ct.c_int)
    f64_p = ct.POINTER(ct.c_double)

    lib.cpu_bivar_mul_batch.argtypes = [
        u32_p,
        u32_p,
        u32_p,
        i32_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        f64_p,
    ]
    lib.cpu_bivar_mul_batch.restype = ct.c_int

    lib.cpu_bivar_inv_batch.argtypes = [
        u32_p,
        u32_p,
        i32_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        f64_p,
    ]
    lib.cpu_bivar_inv_batch.restype = ct.c_int

    lib.cpu_mst_solve_batch.argtypes = [
        u32_p,
        u32_p,
        u32_p,
        i32_p,
        i32_p,
        i32_p,
        u32_p,
        u32_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        f64_p,
    ]
    lib.cpu_mst_solve_batch.restype = ct.c_int
    return lib


@cache
def _load_cuda() -> ct.CDLL:
    if not cuda_available():
        raise RuntimeError("CUDA device is not available")
    if not shutil.which("nvcc"):
        raise RuntimeError("nvcc compiler is not available")
    dest = workspace() / "libmodular_series_gpu.so"
    subprocess.run(
        [
            "nvcc",
            "-O3",
            "-std=c++17",
            _cuda_arch_flag(),
            "--shared",
            "-Xcompiler=-fPIC",
            str(ROOT / "ff_bhpt_gpu.cu"),
            "-o",
            str(dest),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    lib = ct.CDLL(str(dest))
    u32_p = ct.POINTER(ct.c_uint32)
    i32_p = ct.POINTER(ct.c_int)
    f64_p = ct.POINTER(ct.c_double)

    lib.gpu_bivar_mul_batch.argtypes = [
        u32_p,
        u32_p,
        u32_p,
        i32_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        f64_p,
        f64_p,
    ]
    lib.gpu_bivar_mul_batch.restype = ct.c_int

    lib.gpu_bivar_inv_batch.argtypes = [
        u32_p,
        u32_p,
        i32_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        f64_p,
        f64_p,
    ]
    lib.gpu_bivar_inv_batch.restype = ct.c_int

    lib.gpu_mst_solve_batch.argtypes = [
        u32_p,
        u32_p,
        u32_p,
        i32_p,
        i32_p,
        i32_p,
        u32_p,
        u32_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        f64_p,
        f64_p,
    ]
    lib.gpu_mst_solve_batch.restype = ct.c_int
    return lib


def _resolve_backend(backend: str, *, prefer_gpu: bool) -> str:
    if backend not in ("auto", "cpu", "cuda"):
        raise ValueError("backend must be 'auto', 'cpu', or 'cuda'")
    if backend != "auto":
        return backend
    if prefer_gpu and cuda_available() and shutil.which("nvcc"):
        return "cuda"
    return "cpu"


def _resolve_primes(prime, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    if np.ndim(prime) == 0:
        p = int(prime)
        if p not in _PRIME_TO_IDX:
            raise ValueError(
                f"Unsupported prime {p}; expected one of {MODULAR_PRIMES}"
            )
        pidx = np.full(batch_size, _PRIME_TO_IDX[p], dtype=np.int32)
        pvals = np.full(batch_size, p, dtype=np.uint64)
        return pidx, pvals
    p_arr = np.asarray(prime)
    if p_arr.ndim != 1 or p_arr.shape[0] != batch_size:
        raise ValueError(
            f"prime array must have length {batch_size}, got shape {p_arr.shape}"
        )
    if p_arr.dtype.kind not in "iu":
        raise ValueError("prime must contain integer values")
    pidx = np.empty(batch_size, dtype=np.int32)
    pvals = np.empty(batch_size, dtype=np.uint64)
    for i, val in enumerate(p_arr.tolist()):
        iv = int(val)
        if iv not in _PRIME_TO_IDX:
            raise ValueError(
                f"Unsupported prime {iv}; expected one of {MODULAR_PRIMES}"
            )
        pidx[i] = _PRIME_TO_IDX[iv]
        pvals[i] = iv
    return pidx, pvals


def _normalize_series(arr, pvals: np.ndarray, *, name: str) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind not in "iu":
        raise ValueError(f"{name} must have integer dtype, got {a.dtype}")
    if a.ndim == 2:
        a = a[None, :, :]
    elif a.ndim != 3:
        raise ValueError(f"{name} must be 2D (Nv, Ne) or 3D (B, Nv, Ne)")
    if a.shape[0] != pvals.shape[0]:
        raise ValueError(f"{name} batch size {a.shape[0]} does not match {pvals.shape[0]}")
    nv, ne = a.shape[1], a.shape[2]
    if not (1 <= nv <= 64 and 1 <= ne <= 64):
        raise ValueError(
            f"{name} truncation orders (Nv={nv}, Ne={ne}) must satisfy 1 <= Nv, Ne <= 64"
        )
    if (
        a.dtype == np.uint32
        and a.flags.c_contiguous
        and (a.size == 0 or bool(np.all(a < pvals[:, None, None])))
    ):
        return a
    p_b = pvals[:, None, None].astype(np.int64)
    reduced = np.mod(a.astype(np.int64, copy=False), p_b)
    return np.ascontiguousarray(reduced, dtype=np.uint32)


def modular_bivariate_mul(
    A,
    B,
    prime,
    *,
    method: str = "auto",
    backend: str = "auto",
    threads: int | None = None,
) -> np.ndarray:
    """Multiply truncated bivariate power series over F_p[[v, e]] / (v^Nv, e^Ne).

    Supports single 2D ``(Nv, Ne)`` or batched 3D ``(batch, Nv, Ne)`` inputs with
    ``1 <= Nv, Ne <= 64`` and any of the four 30-bit NTT-friendly primes in
    ``MODULAR_PRIMES``.
    """
    mode_map = {"auto": 0, "direct": 1, "ntt": 2, "ntt2d": 2}
    if method not in mode_map:
        raise ValueError("method must be 'auto', 'direct', or 'ntt'")
    mode = mode_map[method]

    a_raw = np.asarray(A)
    b_raw = np.asarray(B)
    if a_raw.shape != b_raw.shape:
        raise ValueError(f"A and B must have identical shapes, got {a_raw.shape} vs {b_raw.shape}")
    if a_raw.ndim not in (2, 3):
        raise ValueError("A and B must be 2D (Nv, Ne) or 3D (B, Nv, Ne)")
    is_2d = a_raw.ndim == 2
    batch = 1 if is_2d else int(a_raw.shape[0])
    nv, ne = int(a_raw.shape[-2]), int(a_raw.shape[-1])
    if batch == 0:
        if not (1 <= nv <= 64 and 1 <= ne <= 64):
            raise ValueError("Truncation orders Nv, Ne must satisfy 1 <= Nv, Ne <= 64")
        return np.empty((0, nv, ne), dtype=np.uint32)

    pidx, pvals = _resolve_primes(prime, batch)
    a_u32 = _normalize_series(a_raw, pvals, name="A")
    b_u32 = _normalize_series(b_raw, pvals, name="B")
    out = np.empty_like(a_u32)

    chosen = _resolve_backend(backend, prefer_gpu=(batch * nv * ne >= 16384))
    u32_p = ct.POINTER(ct.c_uint32)
    i32_p = ct.POINTER(ct.c_int)

    if chosen == "cuda":
        lib = _load_cuda()
        kms, ems = ct.c_double(), ct.c_double()
        rc = lib.gpu_bivar_mul_batch(
            a_u32.ctypes.data_as(u32_p),
            b_u32.ctypes.data_as(u32_p),
            out.ctypes.data_as(u32_p),
            pidx.ctypes.data_as(i32_p),
            batch,
            nv,
            ne,
            mode,
            ct.byref(kms),
            ct.byref(ems),
        )
        if rc != 0:
            raise RuntimeError(
                f"CUDA modular_bivariate_mul kernel failed with status {rc}"
            )
    else:
        lib = _load_cpu()
        n_threads = 0 if threads is None else int(threads)
        ms = ct.c_double()
        rc = lib.cpu_bivar_mul_batch(
            a_u32.ctypes.data_as(u32_p),
            b_u32.ctypes.data_as(u32_p),
            out.ctypes.data_as(u32_p),
            pidx.ctypes.data_as(i32_p),
            batch,
            nv,
            ne,
            mode,
            n_threads,
            ct.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(
                f"CPU modular_bivariate_mul kernel failed with status {rc}"
            )

    return out[0] if is_2d else out


def modular_bivariate_inv(
    A,
    prime,
    *,
    backend: str = "auto",
    threads: int | None = None,
) -> np.ndarray:
    """Invert truncated bivariate power series over F_p[[v, e]] / (v^Nv, e^Ne)."""
    a_raw = np.asarray(A)
    if a_raw.ndim not in (2, 3):
        raise ValueError("A must be 2D (Nv, Ne) or 3D (B, Nv, Ne)")
    is_2d = a_raw.ndim == 2
    batch = 1 if is_2d else int(a_raw.shape[0])
    nv, ne = int(a_raw.shape[-2]), int(a_raw.shape[-1])
    if batch == 0:
        if not (1 <= nv <= 64 and 1 <= ne <= 64):
            raise ValueError("Truncation orders Nv, Ne must satisfy 1 <= Nv, Ne <= 64")
        return np.empty((0, nv, ne), dtype=np.uint32)

    pidx, pvals = _resolve_primes(prime, batch)
    a_u32 = _normalize_series(a_raw, pvals, name="A")
    if (a_u32[:, 0, 0] == 0).any():
        raise ValueError("Constant term A[..., 0, 0] must be nonzero mod prime")
    out = np.empty_like(a_u32)

    chosen = _resolve_backend(backend, prefer_gpu=(batch * nv * ne >= 8192))
    u32_p = ct.POINTER(ct.c_uint32)
    i32_p = ct.POINTER(ct.c_int)

    if chosen == "cuda":
        lib = _load_cuda()
        kms, ems = ct.c_double(), ct.c_double()
        rc = lib.gpu_bivar_inv_batch(
            a_u32.ctypes.data_as(u32_p),
            out.ctypes.data_as(u32_p),
            pidx.ctypes.data_as(i32_p),
            batch,
            nv,
            ne,
            ct.byref(kms),
            ct.byref(ems),
        )
        if rc != 0:
            raise RuntimeError(
                f"CUDA modular_bivariate_inv kernel failed with status {rc}"
            )
    else:
        lib = _load_cpu()
        n_threads = 0 if threads is None else int(threads)
        ms = ct.c_double()
        rc = lib.cpu_bivar_inv_batch(
            a_u32.ctypes.data_as(u32_p),
            out.ctypes.data_as(u32_p),
            pidx.ctypes.data_as(i32_p),
            batch,
            nv,
            ne,
            n_threads,
            ct.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(
                f"CPU modular_bivariate_inv kernel failed with status {rc}"
            )

    return out[0] if is_2d else out


def modular_mst_batch(
    eps,
    lam,
    q,
    l,
    m,
    prime,
    *,
    cf_depth: int = 4,
    n_iters: int = 4,
    backend: str = "auto",
    threads: int | None = None,
) -> MSTResult:
    """Solve batched Mano-Suzuki-Takasugi three-term continued fractions over F_p[[v, e]].

    Returns ``MSTResult(dnu, r1)`` with ``uint32`` arrays matching the shape of ``eps``.
    """
    if not isinstance(cf_depth, (int, np.integer)) or int(cf_depth) < 1:
        raise ValueError("cf_depth must be an integer >= 1")
    if not isinstance(n_iters, (int, np.integer)) or int(n_iters) < 1:
        raise ValueError("n_iters must be an integer >= 1")

    eps_raw = np.asarray(eps)
    lam_raw = np.asarray(lam)
    if eps_raw.shape != lam_raw.shape:
        raise ValueError(
            f"eps and lam must have identical shapes, got {eps_raw.shape} vs {lam_raw.shape}"
        )
    if eps_raw.ndim not in (2, 3):
        raise ValueError("eps and lam must be 2D (Nv, Ne) or 3D (B, Nv, Ne)")
    is_2d = eps_raw.ndim == 2
    batch = 1 if is_2d else int(eps_raw.shape[0])
    nv, ne = int(eps_raw.shape[-2]), int(eps_raw.shape[-1])
    if batch == 0:
        empty = np.empty((0, nv, ne), dtype=np.uint32)
        return MSTResult(empty, empty.copy())

    pidx, pvals = _resolve_primes(prime, batch)
    eps_u32 = _normalize_series(eps_raw, pvals, name="eps")
    lam_u32 = _normalize_series(lam_raw, pvals, name="lam")

    q_arr = np.broadcast_to(np.asarray(q), (batch,))
    l_arr = np.broadcast_to(np.asarray(l), (batch,))
    m_arr = np.broadcast_to(np.asarray(m), (batch,))
    if q_arr.dtype.kind not in "iu" or l_arr.dtype.kind not in "iu" or m_arr.dtype.kind not in "iu":
        raise ValueError("q, l, and m must have integer dtypes")

    q_u32 = np.ascontiguousarray(
        np.mod(q_arr.astype(np.int64), pvals.astype(np.int64)), dtype=np.uint32
    )
    l_i32 = np.ascontiguousarray(l_arr, dtype=np.int32)
    m_i32 = np.ascontiguousarray(m_arr, dtype=np.int32)
    if (l_i32 < 2).any():
        raise ValueError("Harmonic degree l must satisfy l >= 2")
    if (np.abs(m_i32) > l_i32).any():
        raise ValueError("Azimuthal order m must satisfy |m| <= l")

    dnu = np.empty_like(eps_u32)
    r1 = np.empty_like(eps_u32)
    chosen = _resolve_backend(backend, prefer_gpu=(batch >= 8))
    u32_p = ct.POINTER(ct.c_uint32)
    i32_p = ct.POINTER(ct.c_int)

    if chosen == "cuda":
        lib = _load_cuda()
        kms, ems = ct.c_double(), ct.c_double()
        rc = lib.gpu_mst_solve_batch(
            eps_u32.ctypes.data_as(u32_p),
            lam_u32.ctypes.data_as(u32_p),
            q_u32.ctypes.data_as(u32_p),
            l_i32.ctypes.data_as(i32_p),
            m_i32.ctypes.data_as(i32_p),
            pidx.ctypes.data_as(i32_p),
            dnu.ctypes.data_as(u32_p),
            r1.ctypes.data_as(u32_p),
            batch,
            nv,
            ne,
            int(cf_depth),
            int(n_iters),
            ct.byref(kms),
            ct.byref(ems),
        )
        if rc != 0:
            raise RuntimeError(f"CUDA modular_mst_batch kernel failed with status {rc}")
    else:
        lib = _load_cpu()
        n_threads = 0 if threads is None else int(threads)
        ms = ct.c_double()
        rc = lib.cpu_mst_solve_batch(
            eps_u32.ctypes.data_as(u32_p),
            lam_u32.ctypes.data_as(u32_p),
            q_u32.ctypes.data_as(u32_p),
            l_i32.ctypes.data_as(i32_p),
            m_i32.ctypes.data_as(i32_p),
            pidx.ctypes.data_as(i32_p),
            dnu.ctypes.data_as(u32_p),
            r1.ctypes.data_as(u32_p),
            batch,
            nv,
            ne,
            int(cf_depth),
            int(n_iters),
            n_threads,
            ct.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"CPU modular_mst_batch kernel failed with status {rc}")

    if is_2d:
        return MSTResult(dnu[0], r1[0])
    return MSTResult(dnu, r1)


def crt_rational_reconstruct(
    residues: Sequence[int], primes: Sequence[int] = MODULAR_PRIMES
) -> Fraction | None:
    """Combine modular residues via CRT and recover an exact Fraction via Wang's algorithm."""
    if len(residues) != len(primes) or len(primes) == 0:
        raise ValueError("residues and primes must be non-empty sequences of equal length")
    modulus = 1
    for p in primes:
        modulus *= int(p)
    total = 0
    for r, p in zip(residues, primes):
        pi = int(p)
        mi = modulus // pi
        yi = pow(mi, pi - 2, pi)
        total = (total + (int(r) % pi) * mi * yi) % modulus
    if total == 0:
        return Fraction(0, 1)
    bound = math.isqrt(modulus // 2)
    r0, r1 = modulus, total
    t0, t1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 < 0:
        r1 = -r1
        t1 = -t1
    if t1 > bound or math.gcd(abs(r1), t1) != 1:
        return None
    return Fraction(r1, t1)


__all__ = [
    "MODULAR_PRIMES",
    "MSTResult",
    "crt_rational_reconstruct",
    "modular_bivariate_inv",
    "modular_bivariate_mul",
    "modular_mst_batch",
]
