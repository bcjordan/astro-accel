"""Host FP64 arrays in/out. Requires NumPy, SciPy, g++/AVX2 or CuPy/CUDA.
K is symmetric PSD by contract. The shift mu is a variance, not a standard deviation.
"""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.linalg as la

from ..._dispatch import avx2_flag

ROOT = Path(__file__).resolve().parent


@lru_cache(None)
def _native():
    with tempfile.TemporaryDirectory() as tmp:
        so = tmp + "/nla.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                avx2_flag(),
                "-mfma",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(ROOT / "kernels.cpp"),
                "-o",
                so,
            ],
            check=True,
        )
        lib = ct.CDLL(so)
    ptr = ct.c_void_p
    lib.shifted.argtypes = [ct.c_int, ptr, ptr, ct.c_double, ptr]
    lib.energies.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ptr]
    lib.shifted.restype = lib.energies.restype = None
    return lib


@lru_cache(None)
def _kernel(name):
    import cupy as cp

    return cp.RawKernel(
        (ROOT / "kernels.cu").read_text(), name, options=("-std=c++17",)
    )


def _backend(backend):
    if backend == "cpu":
        return np
    if backend != "cuda":
        raise ValueError("backend must be cpu or cuda")
    import cupy

    return cupy


def _host(a):
    return a if isinstance(a, np.ndarray) else a.get()


def _matvec(K, x, mu, xp):
    n = len(x)
    y = xp.empty(n)
    if xp is np:
        _native().shifted(n, K.ctypes.data, x.ctypes.data, mu, y.ctypes.data)
    else:
        _kernel("shifted")((n,), (256,), (np.int32(n), K, x, np.float64(mu), y))
    return y


def _setup(K, mu, r, seed, xp):
    """Stabilized Nyström with an orthonormal Gaussian test matrix."""
    n = len(K)
    Q = xp.linalg.qr(xp.asarray(np.random.default_rng(seed).normal(size=(n, r))))[0]
    Y = K @ Q
    nu = np.finfo(float).eps * n * float(xp.linalg.norm(Y))
    if nu == 0:
        return Q, xp.zeros(r)
    Y += nu * Q
    G = Q.T @ Y
    L = xp.linalg.cholesky((G + G.T) * 0.5)
    if xp is np:
        solve = la.solve_triangular
    else:
        from cupyx.scipy.linalg import solve_triangular as solve
    B = solve(L, Y.T, lower=True).T
    U, s, _ = xp.linalg.svd(B, full_matrices=False)
    lam = xp.maximum(s * s - nu, 0.0)
    if not bool(xp.isfinite(lam).all()):
        raise ArithmeticError("sketch factorization failed")
    return U, lam


def _bounds(K, mu, U, xp):
    # Rayleigh-Ritz interlacing below, Hadamard-Fischer and AM-GM above.
    n, r = U.shape
    H = _host(U.T @ (K @ U))
    trace = float(xp.trace(K))
    lower = (
        n * np.log(mu)
        + np.log1p(np.maximum(np.linalg.eigvalsh((H + H.T) / 2), 0.0) / mu).sum()
    )
    tail = max(0.0, trace - np.trace(H))
    upper = lower + ((n - r) * np.log1p(tail / ((n - r) * mu)) if n > r else 0.0)
    # Engineering allowance, not directed-rounding interval arithmetic.
    pad = 32 * np.finfo(float).eps * (abs(lower) + n + abs(trace) / mu)
    return [float(lower - pad), float(upper + pad)]


def cholesky(K, mu, b, backend="cpu"):
    xp = _backend(backend)
    M = xp.array(K, dtype=xp.float64, order="F", copy=True)
    M[xp.diag_indices(len(b))] += mu
    if xp is np:
        L = la.cho_factor(M, lower=True, overwrite_a=True, check_finite=False)
        x = la.cho_solve(L, b, check_finite=False)
        ld = 2 * np.log(np.diag(L[0])).sum()
    else:
        import cupyx
        from cupyx.scipy.linalg import solve_triangular

        with cupyx.errstate(linalg="raise"):
            L = xp.linalg.cholesky(M)
            v = solve_triangular(L, xp.asarray(b), lower=True)
            x = solve_triangular(L, v, lower=True, trans="T")
            ld = 2 * xp.log(xp.diag(L)).sum()
    return _host(x), float(ld)


def pcg(
    K,
    mu,
    b,
    rank=64,
    *,
    backend="cpu",
    seed=6301,
    tol=1e-12,
    maxiter=256,
    diagnose=False,
    refine_logdet=False,
    audit=False,
):
    """Return (x, info), raising on failed certification unless audit=True.
    rank=0 runs CG.
    """
    xp = _backend(backend)
    M = xp.asarray(K, dtype=xp.float64, order="C")
    y = xp.asarray(b, dtype=xp.float64, order="C")
    n = len(y)
    if not (
        M.shape == (n, n)
        and y.shape == (n,)
        and 0 <= rank <= n
        and mu > 0
        and tol > 0
        and maxiter > 0
    ):
        raise ValueError("invalid system")
    norm = float(xp.linalg.norm(y))
    if not (0 < norm < np.inf):
        raise ValueError("nonzero finite RHS required")
    bounds = None
    if rank:
        U, lam = _setup(M, mu, rank, seed, xp)
        basis = xp.linalg.qr(M @ U)[0] if refine_logdet else U
        bounds = _bounds(M, mu, basis, xp)
        scale = (lam[-1] + mu) / (lam + mu) - 1

    def pre(r):
        return r + U @ (scale * (U.T @ r)) if rank else r.copy()

    T = M
    r = y.astype(T.dtype)
    x = xp.zeros_like(r)
    p = pre(r)
    rho = r @ p
    last = None
    loss = 0.0
    replacements = 0
    reason = "limit"
    history = []
    for i in range(1, maxiter + 1):
        Ap = _matvec(T, p, mu, xp)
        curvature = p @ Ap
        alpha = rho / curvature
        if diagnose:
            if last is not None:
                prev, den = last
                if float(curvature) > 0:
                    loss = max(
                        loss, abs(float(prev @ Ap)) / np.sqrt(den * float(curvature))
                    )
            last = (p, float(curvature))
        if not 0 < float(alpha) < np.inf or float(curvature) <= 0:
            reason = "breakdown"
            break
        x += alpha * p
        r -= alpha * Ap
        rec = float(xp.linalg.norm(r)) / norm
        if diagnose and (i <= 8 or i & (i - 1) == 0):
            history.append([i, rec])
        if rec <= tol:
            real = y - M @ x.astype("d") - mu * x.astype("d")
            if float(xp.linalg.norm(real)) / norm <= tol:
                reason = "converged"
                break
            replacements += 1
            if replacements >= 4:
                reason = "stagnation"
                break
            r = real.astype(T.dtype)
            p = pre(r)
            rho = r @ p
            continue
        z = pre(r)
        new = r @ z
        p = z + (new / rho) * p
        rho = new
    x = _host(x).astype(float, copy=False)
    # Independent FP64 host BLAS verification against original unrounded inputs.
    res = float(np.linalg.norm(b - K @ x - mu * x) / norm)
    ok = bool(res <= tol and np.isfinite(res))
    info = dict(
        iterations=i,
        res=res,
        ok=ok,
        stop=reason,
        replacements=replacements,
        bounds=bounds,
        conjugacy_loss=float(loss) if diagnose else None,
        history=history,
    )
    if not ok and not audit:
        raise ArithmeticError(info)
    return x, info


def guarded_solve(
    K, mu, b, rank=128, *, backend="cpu", audit=False, refine_logdet=True, **kwargs
):
    """Require solution, sign and logdet precision together for a PSD kernel.

    Numeric screens in FP64, conditional on the PSD contract. If audit=True,
    return even rejected estimates to permit independent comparisons.
    """
    if rank < 1:
        raise ValueError("positive rank required for logdet")
    x, d = pcg(
        K,
        mu,
        b,
        rank,
        backend=backend,
        audit=True,
        refine_logdet=refine_logdet,
        **kwargs,
    )
    delta = d["res"] * np.linalg.norm(b) / mu
    lower = np.linalg.norm(x) - delta
    lo, hi = d["bounds"]
    scale = max(1.0, min(abs(lo), abs(hi))) if lo * hi > 0 else 1.0
    d.update(
        forward_bound=float(delta / lower) if lower > 0 else None,
        signs_safe=bool(delta < np.min(np.abs(x))),
        relative_width=(hi - lo) / scale,
    )
    d["accepted"] = bool(
        d["ok"]
        and d["res"] <= 1e-12
        and lower > 0
        and delta <= 1e-11 * lower
        and d["signs_safe"]
        and 0 <= d["relative_width"] <= 1e-12
    )
    if not d["accepted"] and not audit:
        raise ArithmeticError(d)
    return x, d
