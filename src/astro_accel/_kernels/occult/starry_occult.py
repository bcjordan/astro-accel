"""Analytic occultation on a unit disk. Real harmonics Y00=1 with the
Condon-Shortley phase, l(l+1)+m ordering, sine for m<0. Flux is divided
by pi. Angles in radians. Requires AVX2/FMA or a CUDA toolkit and CuPy."""

import ctypes as ct
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag


@cache
def _lib(device):
    root = Path(__file__).resolve().parent
    args = (
        [
            "g++",
            "-fopenmp",
            avx2_flag(),
            "-mfma",
            "-ffp-contract=off",
            "-fPIC",
            "kernel.cpp",
        ]
        if not device
        else [
            "nvcc",
            "-arch=native",
            "-Xcompiler=-fPIC",
            "--fmad=false",
            "--expt-relaxed-constexpr",
            "kernel.cu",
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "occult.so"
        subprocess.run(
            args + ["-std=c++17", "-shared", "-O3", "-o", str(so)],
            cwd=root,
            check=True,
            timeout=110,
        )
        lib = ct.CDLL(str(so))
    I, P = ct.c_int, ct.c_void_p
    lib.design.argtypes = [I, I, P if device else I, P, P]
    lib.design.restype = I if device else None
    if not device:
        lib.batch.argtypes = [I] * 4 + [P] * 3
        lib.batch.restype = None
        lib.restore.argtypes = [I] * 4 + [P] * 3
        lib.restore.restype = None
        lib.moments.argtypes = [ct.c_double, P]
        lib.moments.restype = None
    return lib


def _geometry(x, y, r, L):
    if not isinstance(L, (int, np.integer)) or not 0 <= L <= 15:
        raise ValueError("degree must be 0..15")
    x, y, r = np.broadcast_arrays(*[np.asarray(a, float) for a in (x, y, r)])
    g = np.column_stack((np.hypot(x, y).ravel(), r.ravel(), np.arctan2(y, x).ravel()))
    if (
        not len(g)
        or len(g) * (L + 1) ** 2 >= 2**31
        or not np.isfinite(g).all()
        or (r < 0).any()
    ):
        raise ValueError("invalid occultor arrays")
    return g


def _design(g, L, backend, threads):
    shape = len(g), (L + 1) ** 2
    if backend == "cuda":
        import cupy as cp

        d = cp.asarray(g)
        out = cp.empty(shape, cp.float64)
        code = _lib(True).design(
            L, len(g), cp.cuda.get_current_stream().ptr, d.data.ptr, out.data.ptr
        )
        if code:
            raise RuntimeError(f"CUDA launch error {code}")
        return out
    if backend != "cpu" or not 1 <= threads <= 256:
        raise ValueError("invalid backend or threads")
    out = np.empty(shape)
    _lib(False).design(L, len(g), threads, g.ctypes.data, out.ctypes.data)
    return out


def design(x, y, r, L=10, *, backend="cpu", threads=8):
    """Return a host [cadence,(L+1)^2] matrix for broadcast sky coordinates."""
    D = _design(_geometry(x, y, r, L), L, backend, threads)
    return D.get() if backend == "cuda" else D


def _matrix(a):
    a = np.ascontiguousarray(np.atleast_2d(a), float)
    if a.ndim != 2 or not a.size or a.size >= 2**31 or not np.isfinite(a).all():
        raise ValueError("invalid matrix")
    return a


def contract(maps, D, *, backend="cpu", threads=8):
    """Apply a shared design to one map or a batch of coefficient rows."""
    a, D = map(_matrix, (maps, D))
    m, k = a.shape
    n = len(D)
    if D.shape[1] != k or n * m >= 2**31 or not 1 <= threads <= 256:
        raise ValueError("incompatible dimensions")
    if backend == "cuda":
        import cupy as cp

        return (cp.asarray(a) @ cp.asarray(D).T).get()
    if backend != "cpu":
        raise ValueError("invalid backend")
    out = np.empty((m, n))
    B = D.T.copy()
    _lib(False).batch(m, n, k, threads, a.ctypes.data, B.ctypes.data, out.ctypes.data)
    return out


def starry_occult(x, y, r, maps, *, backend="cpu", threads=8):
    """Return [map,cadence] flux. CUDA keeps the design resident until contraction."""
    maps = _matrix(maps)
    L = int(np.sqrt(maps.shape[1])) - 1
    if (L + 1) ** 2 != maps.shape[1]:
        raise ValueError("expected a square number of coefficients")
    g = _geometry(x, y, r, L)
    n = len(g)
    from ..._dispatch import auto_backend

    backend = auto_backend(backend, small=n * len(maps) <= 1_000_000)
    if n * len(maps) >= 2**31 or not 1 <= threads <= 256:
        raise ValueError("invalid batch size or threads")
    # Identical full-disk and extinguished rows need one dot product each.
    b, rad = g[:, :2].T
    full = (b >= 1 + rad) | (rad == 0)
    dark = b <= rad - 1
    index = None
    if n >= 32 and (full | dark).sum() > n // 4 and len(maps) >= 64:
        live = ~(full | dark)
        index = np.empty(n, np.int32)
        index[live] = np.arange(live.sum())
        index[full] = live.sum()
        index[dark] = live.sum() + 1
        g = np.vstack((g[live], [[2.0, 0.5, 0.0], [0.0, 2.0, 0.0]]))
        if len(g) % 8:
            g = np.vstack((g, np.zeros((8 - len(g) % 8, 3))))
    D = _design(g, L, backend, threads)
    if backend == "cuda":
        import cupy as cp

        raw = (cp.asarray(maps) @ D.T).get()
    else:
        raw = contract(maps, D, threads=threads)
    if index is None:
        return raw
    out = np.empty((len(maps), n))
    _lib(False).restore(
        len(maps),
        n,
        len(g),
        threads,
        raw.ctypes.data,
        index.ctypes.data,
        out.ctypes.data,
    )
    return out


def fit(D, flux, ridge=0.0, *, backend="cpu", threads=8):
    """SVD inverse, minimizing ||D c - flux||² + ridge ||c||² per row."""
    D, flux = map(_matrix, (D, flux))
    if ridge < 0 or not np.isfinite(ridge) or flux.shape[1] != len(D):
        raise ValueError("invalid fit")
    u, s, vh = np.linalg.svd(D, full_matrices=False)
    if ridge:
        w = s / (s * s + ridge)
    else:
        w = np.divide(
            1.0,
            s,
            out=np.zeros_like(s),
            where=s > np.finfo(float).eps * max(D.shape) * s[0],
        )
    return contract(flux, (vh.T * w) @ u.T, backend=backend, threads=threads)


def wigner(L, alpha, beta, gamma):
    """Real Wigner D for active body-to-sky Rz(alpha) Ry(beta) Rz(gamma).
    Apply to row maps as maps @ D.T or right-multiply the design by D."""
    from scipy.linalg import block_diag

    if not isinstance(L, (int, np.integer)) or not 0 <= L <= 15:
        raise ValueError("invalid degree")
    blocks = []
    for l in range(L + 1):
        m = np.arange(-l, l + 1)
        j = np.diag(np.sqrt((l - m[:-1]) * (l + m[:-1] + 1.0)), -1)
        T = np.eye(2 * l + 1, dtype=complex)
        for k in range(1, l + 1):
            T[l + k, l + k] = 1 / np.sqrt(2)
            T[l - k, l + k] = (-1) ** k / np.sqrt(2)
            T[l + k, l - k] = -1j / np.sqrt(2)
            T[l - k, l - k] = 1j * (-1) ** k / np.sqrt(2)
        values, V = np.linalg.eigh(0.5j * (j.T - j))
        small = (V * np.exp(-1j * beta * values)) @ V.conj().T
        C = np.exp(-1j * alpha * m[:, None]) * small * np.exp(-1j * gamma * m)
        blocks.append((T.conj().T @ C @ T).real)
    return block_diag(*blocks)


def rossiter(D, intensity, weighted, **kwargs):
    """Visible velocity centroid given maps of I and I*v in the same basis.
    Returns NaN at complete extinction. Subtract the unocculted centroid for RM."""
    num = contract(weighted, D, **kwargs)
    den = contract(intensity, D, **kwargs)
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den != 0)
