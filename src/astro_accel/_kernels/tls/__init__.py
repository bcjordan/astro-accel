"""512-bin weighted TLS. Inputs are times, normalized flux, weights, periods, centered odd-width template rows."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..build import build

root = Path(__file__).parent


def prepare(data, dtype=float):
    t, y, w, p, m = [np.ascontiguousarray(x, dtype=dtype) for x in data]
    if not (
        t.ndim == y.ndim == w.ndim == p.ndim == 1
        and len(t) == len(y) == len(w) > 0
        and m.ndim == 2
        and m.shape[1] % 2
        and m.shape[1] < 512
        and len(m) * len(p) > 0
        and np.all(p > 0)
        and np.all(w >= 0)
    ):
        raise ValueError("invalid grid or series")
    return t, y, w, p, m


def reference(data, loop=False, single=False):
    t, y, w, p, m = prepare(data, np.float32 if single else float)
    h = m.shape[1] // 2
    a = np.empty((len(p), len(m), 512), dtype=t.dtype)
    b = np.empty_like(a)
    r = w * (1 - y)
    for j, period in enumerate(p):
        k = np.floor((t - t[0]) / period * 512 + 0.5).astype(int) % 512

        def hist(v):
            if single:
                u = np.zeros(512, dtype=t.dtype)
                np.add.at(u, k, v)
            else:
                u = np.bincount(k, v, minlength=512)
            return np.pad(u, h, mode="wrap")

        x, z = hist(r), hist(w)
        for d, q in enumerate(m):
            q2 = q * q
            if loop:
                for e in range(512):
                    a[j, d, e] = x[e : e + len(q)] @ q
                    b[j, d, e] = z[e : e + len(q)] @ q2
            else:
                a[j, d] = np.correlate(x, q, "valid")
                b[j, d] = np.correlate(z, q2, "valid")
    np.maximum(a, 0, out=a)
    depth = np.divide(a, b, out=np.zeros_like(a), where=b > 0)
    return depth, a * depth


@lru_cache
def library():
    f = build(__file__).search
    f.argtypes = [ct.c_int] * 5 + [
        np.ctypeslib.ndpointer(dtype=float, flags="C_CONTIGUOUS")
    ] * 7
    f.restype = None
    return f


def cpu(data, threads=4):
    t, y, w, p, m = prepare(data)
    u = np.empty((len(p), len(m), 512))
    v = np.empty_like(u)
    library()(len(t), len(p), len(m), m.shape[1] // 2, threads, t, y, w, p, m, u, v)
    return u, v


@lru_cache
def module():
    import cupy as cp

    return cp.RawModule(
        code=(root / "tls_kernel.cu").read_text(), options=("--fmad=false",)
    )


def gpu(data, fused=True):
    import cupy as cp

    t, y, w, p, m = map(cp.asarray, prepare(data))
    a = cp.zeros((len(p), 512))
    b = cp.zeros_like(a)
    u = cp.empty((len(p), len(m), 512))
    v = cp.empty_like(u)
    module().get_function("fold")(
        ((len(t) + 255) // 256, len(p)), (256,), (np.int32(len(t)), t, y, w, p, a, b)
    )
    module().get_function("dotgrid")(
        (4, len(p), 1 if fused else len(m)),
        (128,),
        (np.int32(len(m)), np.int32(m.shape[1] // 2), a, b, m, u, v),
    )
    return u.get(), v.get()
