"""Small template banks on uniformly spaced log wavelengths."""

import ctypes as ct
import functools
import pathlib
import subprocess
import tempfile

import numpy as np
from scipy.optimize import least_squares, nnls

from ..._dispatch import avx2_flag

here = pathlib.Path(__file__).resolve().parent
grid = np.array(
    [
        (v, s)
        for v in range(-120, 121, 60)
        for s in (30, 90, 150, 210, 250, 270, 330, 390, 450)
    ],
    float,
)


@functools.lru_cache(None)
def native(k):
    with tempfile.TemporaryDirectory() as tmp:
        so = tmp + "/lib.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                avx2_flag(),
                "-mfma",
                "-std=c++17",
                "-fopenmp",
                "-shared",
                "-fPIC",
                f"-DK={k}",
                str(here / "losvd_ppxf_kernel.cpp"),
                "-o",
                so,
            ],
            timeout=90,
            check=True,
        )
        fn = ct.CDLL(so).sweep
        fn.restype = None
        fn.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 4
        return fn


@functools.lru_cache(None)
def cuda(k, single):
    import cupy as cp

    src = "\n".join(
        (here / ("losvd_ppxf_kernel." + e)).read_text() for e in ["cpp", "cu"]
    )
    return cp.RawKernel(
        src,
        "profile",
        options=(f"-DK={k}", "-DPRECISION=" + ("float" if single else "double")),
    )


def reference(a, y, w):
    sw = np.sqrt(w)
    p = a[-3:].T * sw[:, None]
    t = a[:-3].T * sw[:, None]
    b = y * sw
    q, r = np.linalg.qr(p)
    u = nnls(t - q @ (q.T @ t), b - q @ (q.T @ b))[0]
    c = np.linalg.solve(r, q.T @ (b - t @ u))
    x = np.r_[u, c]
    res = (y - x @ a) * sw
    return np.r_[x, res @ res], res


def numpy_profile(A, Y, W):
    # All subset solutions in batched normal equations. Use direct residual
    # for the selected feasible face to avoid subtractive cancellation.
    _m, d, _n = A.shape
    k = d - 3
    out = []
    for a in A:
        g = (W[:, None, :] * a) @ a.T
        b = (Y * W) @ a.T
        best = np.full(len(Y), np.inf)
        x = np.zeros_like(b)
        for mask in range(1 << k):
            ids = [i for i in range(d) if i >= k or mask >> i & 1]
            z = np.linalg.solve(g[:, ids][:, :, ids], b[:, ids, None])[..., 0]
            score = -(z * b[:, ids]).sum(1)
            take = (z[:, :-3] >= 0).all(1) & (score < best)
            best[take] = score[take]
            x[take] = 0
            x[np.ix_(take, ids)] = z[take]
        out.append(np.c_[x, ((Y - x @ a) ** 2 * W).sum(1)])
    return np.stack(out, axis=1)


class Bank:
    def __init__(self, T, step=55.0, h3=0.03, h4=0.02):
        T = np.asarray(T, float)
        self.k, self.n = T.shape
        if not 1 <= self.k <= 8 or not np.isfinite(T).all() or step <= 0:
            raise ValueError("invalid templates or velocity scale")
        self.h3 = h3
        self.h4 = h4
        self.step = step
        self.f = np.fft.rfft(np.pad(T, ((0, 0), (128, 128)), mode="edge"))
        self.P = np.polynomial.legendre.legvander(np.linspace(-1, 1, self.n), 2).T

    def design(self, pairs=grid, xp=np, single=False):
        dt = xp.float32 if single else xp.float64
        cty = xp.complex64 if single else xp.complex128
        v, s = xp.asarray(pairs, dtype=dt).T[:, :, None]
        u = -1j * xp.asarray(
            2 * np.pi * np.fft.rfftfreq(self.n + 256, self.step), dtype=dt
        )
        z = u * s
        H = xp.exp(u * v + z * z / 2) * (
            1 + float(self.h3 / np.sqrt(6)) * z**3 + float(self.h4 / np.sqrt(24)) * z**4
        )
        t = xp.fft.irfft(xp.asarray(self.f, dtype=cty) * H[:, None, :], n=self.n + 256)[
            ..., 128:-128
        ]
        return xp.ascontiguousarray(
            xp.concatenate(
                [
                    t,
                    xp.broadcast_to(
                        xp.asarray(self.P, dtype=dt), (len(pairs), 3, self.n)
                    ),
                ],
                axis=1,
            )
        )

    def fit(self, Y, W, backend="cpp", pairs=grid, threads=4, block=128):
        Y, W = [np.ascontiguousarray(a, float) for a in (Y, W)]
        if (
            Y.ndim != 2
            or Y.shape != W.shape
            or Y.shape[1] != self.n
            or not np.isfinite(Y).all()
            or not np.isfinite(W).all()
            or (W < 0).any()
            or ((W > 0).sum(1) < self.k + 3).any()
        ):
            raise ValueError("invalid spectra")
        if threads < 1 or not len(Y) or not len(pairs):
            raise ValueError("empty sweep")
        if (
            max(
                len(Y) * len(pairs) * (self.k + 4),
                len(pairs) * self.n * (self.k + 3),
                Y.size,
            )
            >= 2**31
        ):
            raise ValueError("split input batch")
        shape = len(Y), len(pairs), self.k + 4
        if backend in ("cuda", "cuda32"):
            import cupy as cp

            single = backend == "cuda32"
            A = self.design(pairs, cp, single)
            if block not in (32, 64, 128, 256, 512):
                raise ValueError("expected full warps")
            if single:
                offset = A[:, : self.k].mean(axis=2)
                A[:, : self.k] -= offset[:, :, None]
            out = cp.empty(shape, A.dtype)
            cuda(self.k, single)(
                (shape[0] * shape[1],),
                (block,),
                (
                    np.int32(shape[1]),
                    np.int32(self.n),
                    A,
                    cp.asarray(Y, dtype=A.dtype),
                    cp.asarray(W, dtype=A.dtype),
                    out,
                ),
            )
            if single:
                out[:, :, self.k] -= (out[:, :, : self.k] * offset).sum(axis=2)
            return out.get()
        A = self.design(pairs)
        if backend == "scipy":
            return np.array([[reference(a, y, w)[0] for a in A] for y, w in zip(Y, W)])
        if backend == "numpy":
            return numpy_profile(A, Y, W)
        if backend != "cpp":
            raise ValueError(backend)
        out = np.empty(shape)
        native(self.k)(
            threads, *shape[:2], self.n, *[a.ctypes.data for a in (A, Y, W, out)]
        )
        return out

    def refine(self, y, w, start):
        # Positive sigma via log parameter. LM itself is unconstrained.
        def fun(p):
            return reference(self.design([[p[0], np.exp(p[1])]])[0], y, w)[1]

        sol = least_squares(
            fun, [start[0], np.log(start[1])], method="lm", max_nfev=100
        )
        return [
            float(sol.x[0]),
            float(np.exp(sol.x[1])),
            float(2 * sol.cost),
            int(sol.status),
        ]

    def refine_bounded(self, y, w, start, limits=((-120.0, 30.0), (120.0, 450.0))):
        """Exploratory sine-coordinate LM. Retain grid solution if worse."""
        lo, hi = np.array(limits, float)
        start = np.asarray(start, float)
        if not ((hi > lo) & (start >= lo) & (start <= hi)).all():
            raise ValueError("start outside limits")

        def decode(u):
            return lo + (hi - lo) * (1 + np.sin(u)) / 2

        def residual(p):
            return reference(self.design([p])[0], y, w)[1]

        seed = np.arcsin(np.clip(2 * (start - lo) / (hi - lo) - 1, -0.99, 0.99))
        sol = least_squares(
            lambda u: residual(decode(u)), seed, method="lm", max_nfev=100
        )
        r = residual(start)
        keep = 2 * sol.cost > r @ r or not sol.success
        p = start if keep else decode(sol.x)
        return [
            float(p[0]),
            float(p[1]),
            float(r @ r if keep else 2 * sol.cost),
            int(sol.status),
            bool(keep),
        ]
