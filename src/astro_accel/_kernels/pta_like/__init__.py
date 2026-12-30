"""PTA Gaussian likelihood in white, timing-projected coordinates."""

import ctypes as c
from typing import Any

import numpy as np

from ..build import native_library

YEAR = 365.25 * 86400.0
T = (59071.0047 - 53216.1267) * 86400.0


def hellings_downs(pos):
    pos = np.asarray(pos, float)
    if (
        pos.ndim != 2
        or pos.shape[1] != 3
        or not np.allclose(np.linalg.norm(pos, axis=1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Expected one unit sky vector per pulsar")
    x = np.clip((1 - pos @ pos.T) * 0.5, 0, 1)
    hd = 0.5 - 0.25 * x + 1.5 * x * np.log(np.where(x > 0, x, 1))
    np.fill_diagonal(hd, 1)
    return hd


def _routine(module, name):
    # SciPy exposes LP64 functions through its Cython API, including on wheels
    # whose BLAS has a private symbol prefix. Keep BLAS thread settings intact.
    capsule = getattr(module, "__pyx_capi__")[name]
    get_name = c.pythonapi.PyCapsule_GetName
    get_name.argtypes, get_name.restype = [c.py_object], c.c_char_p
    get_pointer = c.pythonapi.PyCapsule_GetPointer
    get_pointer.argtypes, get_pointer.restype = [c.py_object, c.c_char_p], c.c_void_p
    return get_pointer(capsule, get_name(capsule))


class PTA:
    """R[p, observation, Fourier mode], y[p, observation]. Use seconds for T.
    Supply a square, losslessly compressed design (one row per mode) and
    unit white variance. Log likelihood omits theta-independent constants.
    """

    def __init__(self, R, y, hd, span=T):
        self.R, self.y, self.hd = map(
            lambda a: np.array(a, dtype=np.float64, order="C", copy=True), (R, y, hd)
        )
        p, m = self.y.shape
        if not (
            m
            and p
            and m % 2 == 0
            and (p * m) ** 2 < 2**31
            and self.R.shape == (p, m, m)
            and self.hd.shape == (p, p)
            and np.allclose(self.hd, self.hd.T, rtol=0, atol=1e-14)
            and span > 0
            and np.isfinite(span)
            and all(np.isfinite(x).all() for x in (self.R, self.y, self.hd))
        ):
            raise ValueError("Invalid projected design, overlap matrix, or span")
        self.p, self.m = p, m
        self.ld = 2 * np.log(np.diag(np.linalg.cholesky(self.hd))).sum()
        self.ki = np.ascontiguousarray(np.linalg.inv(self.hd))
        self.gram = np.ascontiguousarray(self.R.transpose(0, 2, 1) @ self.R)
        self.rhs = np.ascontiguousarray(np.einsum("pij,pi->pj", self.R, self.y))
        self.logf = np.repeat(np.log(np.arange(1, m // 2 + 1) * YEAR / span), 2)
        self.norm = YEAR**3 / (12 * np.pi**2 * span)
        self._cuda: Any = None
        self._cpu: Any = None

    def check(self, draws):
        z = np.ascontiguousarray(draws, dtype=np.float64)
        if (
            z.ndim != 3
            or z.shape[1:] != (self.p + 1, 2)
            or not len(z)
            or z.size >= 2**31
            or not np.isfinite(z).all()
        ):
            raise ValueError("Expected finite draws [batch, 1+pulsars, 2]")
        return z

    def __call__(self, draws, model="HD", backend="cpu", threads=16):
        z = self.check(draws)
        if model not in ("CURN", "HD"):
            raise ValueError("Unknown model")
        hd = model == "HD"
        if hd:
            # When all common powers are exactly zero in FP64, the data
            # covariance is block diagonal. The independent factorization
            # avoids unnecessary HD elimination on ill-conditioned blocks.
            log_power = (
                2 * np.log(10.0) * z[:, 0, 0, None]
                - z[:, 0, 1, None] * self.logf[[0, -1]]
            )
            with np.errstate(under="ignore"):
                independent = np.exp(log_power.max(axis=1).clip(max=0)) == 0
            if independent.any():
                if independent.all():
                    return self._evaluate(z, False, backend, threads)
                scores = np.empty(len(z))
                scores[independent] = self._evaluate(
                    z[independent], False, backend, threads
                )
                scores[~independent] = self._evaluate(
                    z[~independent], True, backend, threads
                )
                return scores
        return self._evaluate(z, hd, backend, threads)

    def _evaluate(self, z, hd, backend, threads):
        if backend == "cpu":
            if self._cpu is None:
                from scipy.linalg import cython_blas, cython_lapack

                self._lapack = (
                    _routine(cython_lapack, "dpotrf"),
                    _routine(cython_blas, "dtrsv"),
                )
                fn = native_library(__file__, "pta.cpp", flags=("-mfma",)).evaluate
                ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
                fn.argtypes = (
                    [c.c_int] * 5
                    + [ptr, ptr, c.c_double]
                    + [ptr] * 5
                    + [c.c_double, ptr, c.c_void_p, c.c_void_p]
                )
                fn.restype = None
                self._cpu = fn
            out = np.empty(len(z))
            self._cpu(
                len(z),
                self.p,
                self.m,
                hd,
                max(1, min(int(threads), len(z), 1024)),
                z,
                self.logf,
                self.norm,
                self.R,
                self.y,
                self.gram,
                self.rhs,
                self.ki,
                self.ld,
                out,
                *self._lapack,
            )
        elif backend == "cuda":
            if self._cuda is None:
                from .cuda_engine import CUDA

                self._cuda = CUDA(self)
            out = self._cuda(z, hd)
        else:
            raise ValueError("Unknown backend")
        if not np.isfinite(out).all():
            raise FloatingPointError("Nonfinite likelihood or failed factorization")
        return out


def pta_like(R, y, positions, span=T):
    """Prepare once, then call the returned object with [B,P+1,2] log10 A, gamma."""
    return PTA(R, y, hellings_downs(positions), span)
