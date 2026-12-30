import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from ..build import build


def posterior(s, nz):
    e = np.exp(-0.5 * (s - s.min(1, keepdims=True)))
    return e.reshape(len(s), nz, -1).sum(2) / e.sum(1, keepdims=True)


def reference(t, f, w, u, nz):
    # A nonnegative slack in each censored row absorbs any shortfall.
    out = np.empty((5, len(f), len(t)))
    for i, (v, r, h) in enumerate(zip(f, np.sqrt(w), u)):
        y = v * r
        a = t * r[None, :, None]
        if h.any():
            slack = np.broadcast_to(np.eye(len(v))[:, h], (*a.shape[:2], h.sum()))
            a = np.concatenate([a, slack], axis=2)
        for j, M in enumerate(a):
            x, res = nnls(M, y)
            out[2:, i, j] = res**2, *x[:2]
        for k in range(2):
            A = a[:, :, k]
            best = np.full(len(t), np.inf)
            for mask in range(1 << int(h.sum())):
                g = ~h.copy()
                g[h] = (mask >> np.arange(h.sum())) & 1
                norm = (A[:, g] ** 2).sum(1)
                amp = np.maximum(A[:, g] @ y[g], 0) / np.where(norm > 0, norm, 1)
                e = A * amp[:, None] - y
                e[:, h] = np.maximum(e[:, h], 0)
                best = np.minimum(best, (e * e).sum(1))
            out[k, i] = best
    return out, posterior(out[2], nz)


def numpy_fit(t, f, w, u, nz):
    if u.sum(1).max() > 1:
        return reference(t, f, w, u, nz)
    A, B = t.transpose(2, 1, 0)

    def solve(v):
        aa, ab, bb = v @ (A * A), v @ (A * B), v @ (B * B)
        af, bf = (v * f) @ A, (v * f) @ B
        det = aa * bb - ab * ab
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(aa > 0, np.maximum(af / aa, 0), 0)
            b = np.where(bb > 0, np.maximum(bf / bb, 0), 0)
            x, y = (af * bb - bf * ab) / det, (bf * aa - af * ab) / det
        ok = (det > 0) & (x > 0) & (y > 0)
        left = a * af >= b * bf
        x = np.where(ok, x, a * left)
        y = np.where(ok, y, b * ~left)

        def score(x, y):
            s = 0
            for k in range(f.shape[1]):
                e = x * A[k] + y * B[k] - f[:, k, None]
                if u[:, k].any():
                    e = np.where(u[:, k, None], np.maximum(e, 0), e)
                s = s + w[:, k, None] * e**2
            return s

        return np.stack([score(a, 0), score(0, b), score(x, y), x, y])

    o = solve(w)
    if u.any():
        d = solve(w * ~u)
        o[2:] = np.where(d[2] < o[2], d[2:], o[2:])
        o[:2] = np.minimum(o[:2], d[:2])
    return o, posterior(o[2], nz)


@lru_cache(None)
def kernel(gpu, dtype, packed):
    if not gpu:
        return getattr(build(__file__), "packed" if packed else "run")
    import cupy as cp

    src = "\n".join(
        Path(__file__).with_name("sed_nnls_kernel." + ext).read_text()
        for ext in ("cpp", "cu")
    )
    return cp.RawKernel(
        src,
        "check64" if packed else "run64" if dtype == np.float64 else "run32",
        options=("--std=c++17", "--fmad=false"),
    )


def native(
    t,
    f,
    w,
    u,
    nz,
    gpu=False,
    dtype=np.float64,
    threads=4,
    packed=False,
    device_flags=None,
):
    if device_flags is not None and (not gpu or dtype != np.float64):
        raise ValueError("flags require GPU double")
    if u.sum(1).max() > 1:
        if device_flags is not None:
            device_flags.append(np.zeros(len(f), bool))
        return reference(t, f, w, u, nz)
    if not gpu and dtype != np.float64:
        raise ValueError("CPU requires double")
    xp = np
    if gpu:
        import cupy as xp
    n, b = f.shape
    m = len(t)
    t = t.astype(dtype, copy=False)
    a, d = t.transpose(2, 0, 1)
    cache = np.stack([a, d, a * a, a * d, d * d], -1)
    lim = np.where(u.any(1), u.argmax(1), -1).astype(np.int32)
    args = [
        xp.asarray(np.ascontiguousarray(v))
        for v in (
            f.T.astype(dtype, copy=False),
            w.T.astype(dtype, copy=False),
            lim,
            cache,
        )
    ]
    o = xp.empty((5, m, n), dtype)
    p = xp.empty((nz, n), dtype)
    args.extend([o, p])
    fun = kernel(gpu, dtype, packed and not gpu)
    if gpu:
        fun(
            ((n + 127) // 128,),
            (128,),
            tuple(map(np.int32, [n, b, nz, m // nz])) + tuple(args),
        )
        if device_flags is not None:
            mask = xp.empty(n, xp.uint8)
            kernel(True, dtype, True)(
                ((n + 127) // 128,),
                (128,),
                tuple(map(np.int32, [n, b, m])) + (args[0], args[1], o, mask),
            )
            device_flags.append(mask.get().astype(bool))
        o, p = o.get(), p.get()
    else:
        fun(n, b, nz, m // nz, *(ct.c_void_p(x.ctypes.data) for x in args), threads)
    return o.swapaxes(1, 2), p.T


def fit(t, f, w, u, nz, method=native, **kw):
    """Grid (z-major cell,band,2), flux or limit, inverse variance, upper mask, z count.
    Returns (5,N,cells) with two scale scores, NNLS score and two coefficients, plus P(z).
    """
    t, f, w = map(lambda x: np.asarray(x, float), (t, f, w))
    u = np.asarray(u, bool)
    if (
        f.ndim != 2
        or w.shape != f.shape
        or u.shape != f.shape
        or t.shape != (len(t), f.shape[1], 2)
        or nz <= 0
        or not len(t)
        or len(t) % nz
        or not f.size
    ):
        raise ValueError("shape")
    f = np.where(w == 0, 0, f)
    if (w < 0).any() or not all(np.isfinite(a).all() for a in (t, f, w)):
        raise ValueError("invalid data")
    u = u & (w > 0)
    return method(t, f, w, u, nz, **kw)


def ambiguous(o, f, w):
    n = len(f)
    eps = 1e-11 * (1 + (w * f * f).sum(1))

    def close(a):
        if a.shape[1] == 1:
            return np.zeros(len(a), bool)
        v = np.partition(a, 1, axis=1)[:, :2]
        return v[:, 1] - v[:, 0] <= eps

    x, y = o[3:, np.arange(n), o[2].argmin(1)]
    return (
        close(o[2])
        | close(o[:2].transpose(1, 0, 2).reshape(n, -1))
        | (abs(x - y) <= 1e-10 * (abs(x) + abs(y)))
    )


def guarded(t, f, w, u, nz, method=native, **kw):
    f, w, u = map(np.asarray, (f, w, u))
    flags = []
    if method is native and kw.get("gpu") and kw.get("dtype", np.float64) == np.float64:
        kw["device_flags"] = flags
    o, p = fit(t, f, w, u, nz, method, **kw)
    bad = flags[0] if flags else ambiguous(o, np.where(w == 0, 0, f), w)
    if bad.any():
        a, b = fit(t, f[bad], w[bad], u[bad], nz, reference)
        o[:, bad], p[bad] = a, b
    return o, p
