"""Fixed 256-square UV lattice, central 128-square CLEAN field."""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import i0

from ..._dispatch import avx2_flag

root = Path(__file__).parent


@lru_cache(None)
def cpu():
    with tempfile.TemporaryDirectory() as d:
        so = d + "/kernel.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fopenmp",
                avx2_flag(),
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(root / "radio_clean_kernel.cpp"),
                "-o",
                so,
            ],
            timeout=90,
            check=True,
        )
        return ct.CDLL(so)


@lru_cache(None)
def cuda(name):
    import cupy as cp

    return cp.RawKernel(
        (root / "radio_clean_kernel.cu").read_text(), name, options=("--fmad=false",)
    )


def ptr(*arrays):
    return [ct.c_void_p(a.ctypes.data) for a in arrays]


def stencil(x, y, dtype=np.float64):
    def axis(a):
        a = np.asarray(a, dtype=dtype)[:, None]
        j = np.floor(a + 0.5).astype(np.int32) + np.arange(-3, 4, dtype=np.int32)
        w = i0(
            8.6 * np.sqrt(np.maximum(0, 1 - ((a - j.astype(dtype)) / 3.5) ** 2))
        ) / dtype(i0(8.6))
        return j.clip(0, 255), np.where((j >= 0) & (j < 256), w, 0)

    u, a = axis(x)
    v, b = axis(y)
    return (v[:, :, None] * 256 + u[:, None, :]).reshape(-1, 49), (
        b[:, :, None] * a[:, None, :]
    ).reshape(-1, 49)


def uv(plan, src, method="direct", adj=False):
    idx, w = plan
    m = len(idx)
    n = m if adj else 65536
    src = np.ascontiguousarray(src).ravel()
    if src.size != (65536 if adj else m) or not idx.shape == w.shape == (m, 49):
        raise ValueError("invalid visibility or grid shape")
    dst = np.zeros(n, src.dtype)
    if method == "python":
        for i, (ix, a) in enumerate(zip(idx, w)):
            if adj:
                dst[i] = np.cumsum(src[ix] * a)[-1]
            else:
                np.add.at(dst, ix, src[i] * a)
    elif method == "numpy":
        if adj:
            dst = np.cumsum(src[idx] * w, axis=1)[:, -1].copy()
        else:
            np.add.at(dst, idx, src[:, None] * w)
    else:
        if not (
            idx.dtype == np.int32
            and w.dtype == np.float64
            and src.dtype == np.complex128
            and idx.flags.c_contiguous
            and w.flags.c_contiguous
            and 0 <= idx.min() <= idx.max() < 65536
            and m < 2**31 // 49
        ):
            raise ValueError("invalid plan or visibility dtype")
        if method == "cuda":
            import cupy as cp

            order = offset = cp.empty(1, cp.int32)
            if not adj:
                slots = np.empty(idx.size, np.int32)
                starts = np.zeros(n + 1, np.int32)
                cpu().buckets(idx.size, *ptr(idx, slots, starts))
                order, offset = cp.asarray(slots), cp.asarray(starts)
            out = cp.empty(n, cp.complex128)
            cuda("gather")(
                ((n + 255) // 256,),
                (256,),
                (
                    np.int32(n),
                    np.int32(adj),
                    cp.asarray(idx),
                    order,
                    offset,
                    cp.asarray(w),
                    cp.asarray(src),
                    out,
                ),
            )
            dst = out.get()
        else:
            cpu().uv(
                m,
                2 if adj else {"direct": 0, "bucket": 1}[method],
                *ptr(idx, w, src, dst),
            )
    return dst


def clean(image, psf, method="avx", threshold=0.0, limit=2000):
    dtype = np.float32 if method == "fp32" else np.float64
    r = np.array(image, dtype=dtype, order="C", copy=True)
    p = np.ascontiguousarray(psf, dtype=dtype)
    if (
        r.shape != (128, 128)
        or p.shape != (256, 256)
        or not np.isfinite(r).all()
        or not np.isfinite(p).all()
        or abs(p).max() > 1
        or not 0 <= limit < 2**31
        or not threshold >= 0
    ):
        raise ValueError("invalid CLEAN inputs")
    ids = np.empty(limit, np.int32)
    flux = np.empty(limit, dtype)
    if method in ("python", "numpy", "fp32"):
        tmp = np.empty_like(r)
        count = 0
        for i in range(limit):
            k = np.abs(r, out=tmp if method == "numpy" else None).argmax()
            if abs(r.flat[k]) <= threshold:
                break
            ids[i] = k
            flux[i] = dtype(0.1) * r.flat[k]
            y, x = divmod(k, 128)
            patch = p[128 - y : 256 - y, 128 - x : 256 - x]
            r -= np.multiply(patch, flux[i], out=tmp if method == "numpy" else None)
            count += 1
    elif method == "cuda":
        import cupy as cp

        a, b, c = map(cp.asarray, (r, ids, flux))
        length = cp.zeros(1, cp.int32)
        cuda("minor")(
            (1,),
            (256,),
            (np.int32(limit), np.float64(threshold), a, cp.asarray(p), b, c, length),
        )
        r, ids, flux, count = a.get(), b.get(), c.get(), int(length.get()[0])
    else:
        count = cpu().clean(
            {"avx": 0, "active": 1}[method],
            limit,
            ct.c_double(threshold),
            *ptr(r, p, ids, flux),
        )
    return ids[:count], flux[:count], r
