"""Weighted CCFs and nonnegative TODCOR for linearly interpolated velocity banks."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..build import build

ROOT = Path(__file__).resolve().parent


def dense(bank, stride):
    i = np.arange((len(bank) - 1) * stride + 1)
    p = np.minimum(i // stride, len(bank) - 2)
    return bank[p] + (i / stride - p)[:, None] * (bank[p + 1] - bank[p])


def pack(a, b, row):
    idx = np.arange(len(a))
    i = row[:, :, 0].argmax(axis=1)
    score, j, alpha = row[idx, i].T
    return dict(
        a=a,
        b=b,
        i=i,
        j=j.astype(int),
        alpha=alpha,
        score=score,
        gain=score - np.maximum(a.max(1), b.max(1)),
    )


def reference(data, A, B, same=False, loop=False):
    """Inputs A and B are dense template banks. Last output column stores physical alpha."""

    def unit(x):
        z = (x - (x @ w)[..., None] / w.sum()) * np.sqrt(w)
        norm = np.linalg.norm(z, axis=-1)
        return z / norm[..., None], norm

    aa = []
    bb = []
    out = []
    for y, w in data:
        Y, _ = unit(y)
        P, U = unit(A)
        Q, V = unit(B)
        a = P @ Y
        b = Q @ Y
        aa.append(a)
        bb.append(b)
        n = len(a)
        if loop:
            res = []
            for i, x in enumerate(a):
                best = (-2, None, None)
                for j in range(i if same else 0, n):
                    z = b[j]
                    c = P[i] @ Q[j]
                    s, t = (x, 0) if x >= z else (z, np.inf)
                    d = x - c * z
                    e = z - c * x
                    if abs(c) < 1 and d > 0 and e > 0:
                        u = e / d
                        v = (x + u * z) / np.sqrt(1 + 2 * c * u + u * u)
                        if v > s:
                            s, t = v, u * U[i] / V[j]
                    if s > best[0]:
                        best = (s, j, t)
                res.append(best)
            out.append(res)
            continue
        c = np.clip(P @ Q.T, -1, 1)
        x = a[:, None]
        d = x - c * b
        e = b - c * x
        valid = (d > 0) & (e > 0) & (abs(c) < 1)
        u = np.divide(e, d, out=np.zeros_like(c), where=valid)
        val = (x + u * b) / np.sqrt(1 + 2 * c * u + u * u)
        edge = np.maximum(x, b)
        s = np.maximum(val, edge)
        if same:
            s[np.tril_indices(n, -1)] = -2
        i = np.arange(n)
        j = s.argmax(1)
        ratio = np.where(
            val[i, j] > edge[i, j], u[i, j] * U / V[j], np.where(a >= b[j], 0, np.inf)
        )
        out.append(np.stack([s[i, j], j, ratio], 1))
    return pack(np.array(aa), np.array(bb), np.array(out))


@lru_cache(None)
def kernel(device, dtype):
    if device == "cpu":
        fn = build(__file__).rows
        fn.argtypes = [ct.c_int] * 5 + [
            np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        ] * 6
        fn.restype = None
        return fn
    import cupy as cp

    src = (
        (ROOT / "score.h").read_text()
        + "\nusing Real = "
        + ("double" if dtype == "float64" else "float")
        + ";\n"
        + (ROOT / "todcor_kernel.cu").read_text()
    )
    return cp.RawKernel(src, "rows")


def solve(data, A, B, stride=5, device="cpu", threads=4, dtype="float64"):
    """data[B,2,P] (signal, inverse variance), banks[K,P]. Return host arrays.
    Requires finite inputs and nonzero weighted variance at all trial velocities.
    Identical banks canonicalize peaks to i<=j. Pure secondary has alpha=inf.
    """
    if (
        device not in ("cpu", "cuda")
        or dtype not in ("float64", "float32")
        or (device == "cpu" and dtype != "float64")
    ):
        raise ValueError("backend or precision")
    if (
        data.ndim != 3
        or data.shape[1] != 2
        or A.ndim != 2
        or A.shape != B.shape
        or len(A) < 2
        or data.shape[2] != A.shape[1]
        or stride < 1
        or threads < 1
    ):
        raise ValueError("shape or configuration")
    if (
        not all(np.isfinite(t).all() for t in (data, A, B))
        or (data[:, 1] < 0).any()
        or (data[:, 1].sum(1) <= 0).any()
    ):
        raise ValueError("invalid pixel data")
    same = int(np.array_equal(A, B))
    xp = np
    if device == "cuda":
        import cupy as xp
    D, A, B = [xp.asarray(t, dtype=dtype, order="C") for t in (data, A, B)]
    batch = len(data)
    n = (len(A) - 1) * stride + 1
    if n > 2**24:
        raise ValueError("index precision")
    y, w = D[:, 0], D[:, 1]
    total = w.sum(1, keepdims=True)
    y = y - (w * y).sum(1, keepdims=True) / total
    wy = w * y / xp.sqrt((w * y * y).sum(1, keepdims=True))
    i = xp.arange(n, dtype=xp.int32)
    p = xp.minimum(i // stride, len(A) - 2)
    f = (i - p * stride).astype(dtype) / stride

    def moments(T):
        dots = wy @ T.T
        raw = (w @ T.T) / total
        diag = w @ (T * T).T
        cross = w @ (T[:-1] * T[1:]).T
        mean = raw[:, p] * (1 - f) + raw[:, p + 1] * f
        var = (
            diag[:, p] * (1 - f) ** 2
            + 2 * f * (1 - f) * cross[:, p]
            + diag[:, p + 1] * f**2
            - total * mean**2
        )
        inv = 1 / xp.sqrt(var)
        corr = (
            (1 - f) * dots[:, p] + f * dots[:, p + 1] - mean * wy.sum(1, keepdims=True)
        ) * inv
        return raw, corr, inv

    X, a, u = moments(A)
    Z, b, v = moments(B)
    gram = (w[:, None, :] * A) @ B.T - (X * total)[:, :, None] * Z[:, None, :]
    out = xp.empty((batch, n, 3), dtype=dtype)
    args = tuple(map(xp.ascontiguousarray, (gram, a, b, u, v, out)))
    fn = kernel(device, dtype)
    if device == "cpu":
        fn(batch, n, stride, same, threads, *args)
    else:
        if n > 256:
            raise ValueError("CUDA supports up to 256 trial velocities")
        fn((batch * n,), (256,), (*map(np.int32, (n, stride, same)), *args))
        a, b, out = map(xp.asnumpy, (a, b, out))
    if not all(np.isfinite(t).all() for t in (a, b, out[:, :, 0])):
        raise ValueError("degenerate variance")
    return pack(a, b, out)
