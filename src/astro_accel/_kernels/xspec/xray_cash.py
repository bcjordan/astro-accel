"""FP64 sparse EPIC folding. Parameters are NH / 1e22 cm^-2 and index or keV."""

import ctypes
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import xlogy

from ..._dispatch import avx2_flag


@dataclass
class Response:
    matrix: sparse.csr_matrix  # channels by true energies
    energy: np.ndarray
    weight: np.ndarray  # ARF * exposure * dE
    sigma: np.ndarray
    on: np.ndarray
    off: np.ndarray
    alpha: np.ndarray


def join(cameras):
    return Response(
        sparse.block_diag([c.matrix for c in cameras], format="csr"),
        *(
            np.concatenate([getattr(c, key) for c in cameras])
            for key in ("energy", "weight", "sigma", "on", "off", "alpha")
        ),
    )


def unpack(matrix, channels):
    """Expand OGIP groups without thresholding, shifting by EBOUNDS channel origin."""
    if not len(channels) or np.any(np.diff(channels) != 1):
        raise ValueError("nonconsecutive channel IDs")
    origin = int(channels[0])
    idx = []
    values = []
    ptr = [0]
    for row in matrix:
        g = int(row["N_GRP"])
        first = np.atleast_1d(row["F_CHAN"]).astype(np.int64)[:g] - origin
        size = np.atleast_1d(row["N_CHAN"]).astype(np.int64)[:g]
        if (
            g < 0
            or len(first) != g
            or len(size) != g
            or np.any(size <= 0)
            or np.any(first < 0)
            or np.any(first + size > len(channels))
            or np.any(first[1:] < first[:-1] + size[:-1])
        ):
            raise ValueError("invalid RMF groups")
        n = int(size.sum())
        coeff = np.atleast_1d(row["MATRIX"])[:n]
        if len(coeff) != n or np.any(coeff < 0) or not np.isfinite(coeff).all():
            raise ValueError("invalid RMF coefficients")
        values.append(coeff.astype(float))
        idx.extend(np.arange(a, a + b, dtype=np.int32) for a, b in zip(first, size))
        ptr.append(ptr[-1] + n)
    mat = sparse.csr_matrix(
        (
            np.concatenate(values),
            np.concatenate(idx) if idx else np.empty(0, np.int32),
            ptr,
        ),
        shape=(len(matrix), len(channels)),
    )
    mat.eliminate_zeros()
    return mat.T.tocsr()


def spectrum(r, nh, p, kind):
    e = r.energy
    if kind == "pl":
        base = e ** (-p)
    elif kind == "bb":
        base = 1.0344e-3 * e**2 / np.expm1(e / p)
    else:
        raise ValueError("kind must be pl or bb")
    return r.weight * np.exp(-nh * r.sigma) * base


def background(m, n, b, a):
    """Expected background in OFF region, using stable positive quadratic root."""
    q = (1 + a) * m - a * (n + b)
    h = a * (1 + a)
    d = np.sqrt(q * q + 4 * h * b * m)
    return np.where(
        q >= 0,
        np.divide(2 * b * m, d + q, out=np.zeros_like(d), where=(d + q) > 0),
        (d - q) / (2 * h),
    )


def dev(n, m):
    return 2 * np.sum(m - n + xlogy(n, n) - xlogy(n, m), axis=-1)


def jacobian(r, x, kind, w):
    """Log NH, log shape, log amplitude. Profile derivative via envelope theorem."""
    nh, p, norm = np.exp(x)
    f = spectrum(r, nh, p, kind) * norm
    t = r.energy / p
    slope = -p * np.log(r.energy) if kind == "pl" else t / (-np.expm1(-t))
    m, d1, d2 = (r.matrix @ np.column_stack([f, -nh * r.sigma * f, slope * f])).T
    J = np.column_stack([d1, d2, m])
    v = m.copy()
    loss = 0.0
    if w:
        u = background(m, r.on, r.off, r.alpha)
        v += r.alpha * u
        loss = dev(r.off, u)
    if np.any((v == 0) & (r.on > 0)):
        raise ValueError("positive count with no support")
    inv = np.divide(1.0, v, out=np.zeros_like(v), where=v > 0)
    score = 2 * J.T @ (1 - r.on * inv)
    fisher = 2 * J.T @ (inv[:, None] * J)
    return loss + dev(r.on, v), score, fisher


def refine(r, start, kind, w=False, steps=100):
    """Damped Fisher scoring with exact C or profiled W score, positive parameters."""
    x = np.log(start)
    lam = 1e-3
    for i in range(steps):
        loss, g, H = jacobian(r, x, kind, w)
        scale = np.maximum(H.diagonal(), 1e-12)
        if np.max(abs(g) / np.sqrt(scale)) < 1e-6:
            break
        delta = np.linalg.solve(H + lam * np.diag(scale), g)
        trial = x - np.clip(delta, -1, 1)
        if jacobian(r, trial, kind, w)[0] < loss:
            x = trial
            lam = max(1e-10, lam / 3)
        else:
            lam *= 5
    loss, g, H = jacobian(r, x, kind, w)
    residual = np.max(abs(g) / np.sqrt(np.maximum(H.diagonal(), 1e-12)))
    return dict(
        params=np.exp(x).tolist(),
        stat=loss,
        iterations=i + 1,
        scaled_gradient=residual,
        converged=bool(residual < 1e-6),
    )


ROOT = Path(__file__).resolve().parent


@lru_cache(None)
def _module(backend):
    if backend == "cpu":
        with tempfile.TemporaryDirectory() as d:
            lib = d + "/fold.so"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    avx2_flag(),
                    "-mfma",
                    "-fopenmp",
                    "-fno-math-errno",
                    "-fPIC",
                    "-shared",
                    str(ROOT / "fold.cpp"),
                    "-o",
                    lib,
                ],
                check=True,
                timeout=60,
            )
            obj = ctypes.CDLL(lib)
            for fn in (obj.fold, obj.score):
                fn.restype = None
                fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 6
            return obj
    if backend == "cuda":
        import cupy as cp

        return cp.RawModule(
            code=(ROOT / "score.h").read_text() + "\n" + (ROOT / "fold.cu").read_text(),
            options=("--std=c++17",),
        )
    raise ValueError("backend must be cpu or cuda")


def _array(x, shape, positive=False):
    a = np.ascontiguousarray(x, dtype=np.float64)
    if (
        a.shape != shape
        or not np.isfinite(a).all()
        or a.min() < 0
        or (positive and a.min() == 0)
    ):
        raise ValueError("invalid array shape or values")
    return a


def _launch(backend, fn, grid, block, ints, *arrays):
    module = _module(backend)
    if backend == "cpu":
        getattr(module, fn)(*ints, *(a.ctypes.data for a in arrays))
    else:
        module.get_function(fn)(grid, block, tuple(map(np.int32, ints)) + arrays)


def _xp(backend):
    if backend == "cuda":
        import cupy as cp

        return cp
    if backend != "cpu":
        raise ValueError("unsupported backend")
    return np


def _score(src, on, backend, mode, off=None, alpha=None):
    xp = _xp(backend)
    nc, nm = src.shape
    n = np.atleast_2d(on)
    ns = len(n)
    if min(ns, nm, nc) < 1 or max(ns * nc, nc * nm, 3 * ns * nm) >= 2**31:
        raise ValueError("empty or oversized batch")
    n = _array(n, (ns, nc))
    b = _array(off, (nc,)) if mode == 2 else np.zeros(1)
    a = _array(alpha, (nc,), True) if mode == 2 else np.ones(1)
    if mode == 2 and ns != 1:
        raise ValueError("W requires one ON/OFF spectrum")
    out = xp.empty((3, ns, nm), dtype=xp.float64)
    _launch(
        backend,
        "score",
        ((nm + 31) // 32, ns),
        (32, 8),
        (nc, nm, ns, mode),
        src,
        xp.asarray(n),
        xp.asarray(b),
        xp.asarray(a),
        xp.asarray(n.sum(1)),
        out,
    )
    return out if backend == "cpu" else out.get()


def fixed_cash(means, on, backend="cpu"):
    """Model-by-channel means at fixed amplitude, returning spectrum-by-model Cash."""
    arr = np.atleast_2d(means)
    if arr.ndim != 2:
        raise ValueError("expected 2D means")
    return _score(_xp(backend).asarray(_array(arr.T, arr.T.shape)), on, backend, 0)[0]


def grid(r, columns, shapes, kind, backend="cpu", counts=None):
    """Host-in/host-out. Return C, W(at C amplitude), amplitude, each NH-major.
    With counts=(spectrum,channel), return profiled C only, shape (spectrum,model).
    """
    xp = _xp(backend)
    M = r.matrix
    if not sparse.isspmatrix_csr(M) or M.nnz >= 2**31:
        raise ValueError("requires CSR with int32 offsets")
    M.check_format(full_check=True)
    nc, ne = M.shape
    na, nq = len(columns), len(shapes)
    nm = na * nq
    if min(nc, ne, na, nq) < 1 or max(ne * (nm + 64), nc * nm, ne * 32) >= 2**31:
        raise ValueError("split oversized grid")
    nh = _array(columns, (na,))
    p = _array(shapes, (nq,), True)
    e = _array(r.energy, (ne,), True)[:, None]
    weight = _array(r.weight, (ne,))
    sigma = _array(r.sigma, (ne,))
    atten = weight[:, None] * np.exp(-sigma[:, None] * nh)
    if kind == "pl":
        base = e ** (-p)
    elif kind == "bb":
        with np.errstate(over="ignore"):
            base = 0.0010344 * e**2 / np.expm1(e / p)
    else:
        raise ValueError("invalid family")
    if not np.isfinite(base).all():
        raise OverflowError("nonfinite spectrum")
    ptr = xp.asarray(np.ascontiguousarray(M.indptr, np.int32))
    idx = xp.asarray(np.ascontiguousarray(M.indices, np.int32))
    val = xp.asarray(_array(M.data, (M.nnz,)))
    src = xp.empty((nc, nm), dtype=xp.float64)
    if backend == "cpu":
        _launch(
            backend,
            "fold",
            None,
            None,
            (ne, nc, nq, nm),
            ptr,
            idx,
            val,
            atten,
            base,
            src,
        )
    else:
        stride = ((nm + 31) // 32) * 32 + 16
        panel = xp.empty((ne, stride), dtype=xp.float64)
        _launch(
            backend,
            "expand",
            ((nm + 127) // 128, ne),
            (128,),
            (ne, nq, nm, stride),
            xp.asarray(atten),
            xp.asarray(base),
            panel,
        )
        _launch(
            backend,
            "fold",
            (nc, (nm + 31) // 32),
            (32, 4),
            (nm, stride),
            ptr,
            idx,
            val,
            panel,
            src,
        )
    if counts is not None:
        return _score(src, counts, backend, 1)[0]
    return _score(src, r.on, backend, 2, r.off, r.alpha)[:, 0]
