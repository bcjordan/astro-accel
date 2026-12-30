"""Fixed DESI DR1 layout. All chains return proposal scores, decisions, post-sweep states."""

import ctypes as ct
import math
import time

import numpy as np
from scipy.integrate import quad
from scipy.linalg import cholesky, solve_triangular
from scipy.special import roots_legendre

from ..build import build

lo = [0.1, -0.09, -2, -3, -20]
hi = [0.6, 0.2, -0.3, 2, -18]
center = [0.3, 0, -1, 0, -19.3]
scale = 299792.458 / 68 / 147


def pack(rows, C):
    z = np.unique([float(a) for a, b, c in rows])
    if len(z) != 7 or len(rows) != 12:
        raise ValueError("expected seven redshifts and twelve measurements")
    idx = [
        [
            np.searchsorted(z, float(a)),
            ["DM_over_rs", "DH_over_rs", "DV_over_rs"].index(c),
        ]
        for a, b, c in rows
    ]
    t, w = roots_legendre(24)
    r = np.column_stack((z[:, None] * ((1 + t) / 2), z))
    x = 1 + r
    nodes = np.stack(
        [
            x * x * x,
            x * x,
            3 * np.log1p(r),
            3 * r / x,
            np.column_stack((z[:, None] * (w / 2), np.ones(7))),
        ],
        axis=-1,
    )
    return np.r_[
        nodes.ravel(),
        z,
        np.ravel(idx),
        [float(b) for a, b, c in rows],
        cholesky(C, lower=True).ravel(),
        lo,
        hi,
        scale,
    ]


def draws(steps=5000):
    g = np.random.default_rng(1701)
    x = center + g.normal(size=(128, 5)) * [0.01, 0.01, 0.05, 0.1, 0.05]
    shape = (2 * steps, 64)
    partner = g.integers(64, size=shape, dtype=np.int32)
    s = (1 + g.random(shape)) ** 2 / 2
    return x, partner, s, 4 * np.log(s), np.log(g.random(shape))


def distance(z, p):
    """Independent adaptive DM, DH, DL in Mpc."""
    m, k, b, w, _ = map(float, p)

    def inv(r):
        x = 1 + r
        return 1 / math.sqrt(
            m * x**3
            + k * x * x
            + (1 - m - k) * math.exp(3 * (1 + b + w) * math.log1p(r) - 3 * w * r / x)
        )

    v = quad(inv, 0, z, epsabs=1e-12, epsrel=1e-12)[0]
    h = math.sqrt(abs(k))
    dm = (
        299792.458
        / 68
        * (v if not k else (math.sinh if k > 0 else math.sin)(h * v) / h)
    )
    return dm, 299792.458 / 68 * inv(z), dm * (1 + z)


def libm(fn, x):
    return np.fromiter(map(fn, x.flat), float, x.size).reshape(x.shape)


def predict(p, d, mode):
    z = d[875:882]
    j, t = d[882:906].reshape(12, 2).astype(int).T
    if mode == "quad":
        pair = np.array([[distance(float(r), a)[:2] for r in z] for a in p]) / 147
        dm, dh = pair.transpose(2, 0, 1)
    else:
        m, k, b, w = [a[:, None, None] for a in p.T[:4]]
        x3, x2, l, g, weight = d[:875].reshape(7, 25, 5).transpose(2, 0, 1)
        exact = mode == "ordered"
        arg = (1 + b + w) * l - w * g
        e = (
            m * x3
            + k * x2
            + (1 - m - k) * (libm(math.exp, arg) if exact else np.exp(arg))
        )
        f = weight / np.sqrt(e)
        dh = d[-1] * f[:, :, 24]
        v = (
            np.cumsum(f[:, :, :24], axis=2)[:, :, -1]
            if exact
            else f[:, :, :24].sum(axis=2)
        )
        k = k[:, :, 0]
        h = np.sqrt(abs(k))
        a = h * v
        q = np.where(
            k > 0,
            libm(math.sinh, a) if exact else np.sinh(a),
            libm(math.sin, a) if exact else np.sin(a),
        )
        dm = d[-1] * np.where(k == 0, v, q / np.where(k == 0, 1, h))
    out = np.where(t == 0, dm[:, j], dh[:, j])
    a = j[t == 2]
    cube = z[a] * dm[:, a] * dm[:, a] * dh[:, a]
    out[:, t == 2] = libm(math.cbrt, cube) if mode == "ordered" else np.cbrt(cube)
    return out


def score(p, d, mode="ordered", prior=True):
    ok = (
        ((p >= d[1062:1067]) & (p <= d[1067:1072])).all(axis=1)
        if prior
        else np.ones(len(p), bool)
    )
    out = np.full(len(p), -np.inf, dtype=d.dtype)
    if not ok.any():
        return out
    with np.errstate(invalid="ignore", divide="ignore"):
        a = predict(p[ok], d, mode) - d[906:918]
        L = d[918:1062].reshape(12, 12)
        if mode == "ordered":
            for i in range(12):
                for j in range(i):
                    a[:, i] -= L[i, j] * a[:, j]
                a[:, i] /= L[i, i]
            s = np.cumsum(a * a, axis=1)[:, -1]
        else:
            a = solve_triangular(L, a.T, lower=True, check_finite=False)
            s = (a * a).sum(axis=0)
        out[ok] = np.where(np.isfinite(s), -0.5 * s, -np.inf)
    return out


def buffers(n, dtype=float):
    return (
        np.empty((n, 64), dtype),
        np.empty((n, 64), bool),
        np.empty((n, 64, 5), dtype),
    )


def python_chain(d, inputs, mode):
    x, idx, s, jac, u = inputs
    x = x.copy()
    if mode == "fp32":
        d, x, s, jac, u = [a.astype("f") for a in (d, x, s, jac, u)]
    ll, ok, tr = buffers(len(s), d.dtype)
    old = score(x, d, mode)
    for h in range(len(s)):
        i = slice(64 * (h % 2), 64 * (1 + h % 2))
        c = x[idx[h] + 64 * (1 - h % 2)]
        q = c + s[h, :, None] * (x[i] - c)
        ll[h] = score(q, d, mode)
        keep = ok[h] = jac[h] + (ll[h] - old[i]) > u[h]
        old[i][keep] = ll[h, keep]
        x[i][keep] = q[keep]
        tr[h] = x[i]
    return ll, ok, tr


class CPU:
    def __init__(self):
        self.lib = build(__file__)
        self.lib.run.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 9
        self.lib.scores.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 3
        self.lib.run.restype = self.lib.scores.restype = None

    def scores(self, p, d, prior=True):
        p = np.ascontiguousarray(p, float)
        assert (
            p.shape == (len(p), 5)
            and d.shape == (1073,)
            and d.dtype == float
            and d.flags.c_contiguous
        )
        out = np.empty(len(p))
        self.lib.scores(len(p), prior, d.ctypes.data, p.ctypes.data, out.ctypes.data)
        return out

    def chain(self, d, inputs, threads=4, simd=True):
        x, idx, s, jac, u = inputs
        n = len(s)
        check(d, inputs)
        out = buffers(n)
        args = (d, x.copy(), idx, s, jac, u, *out)
        self.lib.run(n, threads, simd, *(a.ctypes.data for a in args))
        return out


def check(d, inputs):
    x, idx, s, jac, u = inputs
    if not (
        d.shape == (1073,)
        and x.shape == (128, 5)
        and all(a.shape == (len(s), 64) for a in (idx, s, jac, u))
        and 0 < len(s) < 2**22
        and len(s) % 2 == 0
        and idx.dtype == np.int32
        and idx.min() >= 0
        and idx.max() < 64
        and all(a.dtype == float for a in (d, x, s, jac, u))
        and all(a.flags.c_contiguous for a in (d, *inputs))
        and np.array_equal(d[882:906:2], np.array([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 6]))
    ):
        raise ValueError("Invalid DESI layout or draw arrays")


class GPU:
    def __init__(self):
        import cupy as cp

        self.cp = cp
        self.lib = build(__file__, True)
        self.lib.cosmo_launch.argtypes = [ct.c_int] + [ct.c_void_p] * 10
        self.lib.score_batch.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 3

    def scores(self, p, d, prior=True):
        cp = self.cp
        p = np.ascontiguousarray(p, float)
        if p.shape != (len(p), 5) or d.shape != (1073,) or d.dtype != float:
            raise ValueError("invalid scores input")
        args = (cp.asarray(d), cp.asarray(p), cp.empty(len(p)))
        if self.lib.score_batch(len(p), prior, *(a.data.ptr for a in args)):
            raise RuntimeError("GPU scores")
        return args[-1].get()

    def chain(self, d, inputs):
        cp = self.cp
        check(d, inputs)
        start = time.perf_counter()
        args = tuple(cp.asarray(a) for a in (d, *inputs))
        n = len(inputs[2])
        out = tuple(cp.empty(a.shape, a.dtype) for a in buffers(n))
        args += (*out, cp.empty(128))
        cp.cuda.Stream.null.synchronize()
        t = time.perf_counter()
        if self.lib.cosmo_launch(n, *(a.data.ptr for a in args)):
            raise RuntimeError("CUDA launch")
        cp.cuda.Stream.null.synchronize()
        elapsed = time.perf_counter() - t
        result = tuple(a.get() for a in out)
        return result, elapsed, time.perf_counter() - start
