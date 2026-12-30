"""Weighted bilinear coaddition on an integer grid of starts."""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag

ROOT = Path(__file__).resolve().parent


def prepare(image, error, clip=12):
    """Build contiguous [time,psi/phi,y,x] planes. Supply background-subtracted images."""
    a, e = np.broadcast_arrays(np.asarray(image, float), np.asarray(error, float))
    ok = np.isfinite(a) & np.isfinite(e) & (e > 0) & (abs(a) <= clip * e)
    w = np.divide(1, e * e, out=np.zeros_like(e), where=ok)
    return np.ascontiguousarray(np.stack([np.where(ok, a, 0) * w, w], axis=1))


def decisions(r):
    return (r[0] >= 5) & (r[1] >= 5) & (r[2] >= 18)


@lru_cache(None)
def cpu():
    with tempfile.TemporaryDirectory() as tmp:
        lib = tmp + "/stack.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fopenmp",
                avx2_flag(),
                "-ffp-contract=off",
                "-fno-math-errno",
                "-shared",
                "-fPIC",
                str(ROOT / "shiftstack_kernel.cpp"),
                "-o",
                lib,
            ],
            timeout=90,
            check=True,
        )
        fn = ct.CDLL(lib).stack
        fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 6
        fn.restype = None
        return fn


@lru_cache(None)
def gpu(single):
    import cupy as cp

    return cp.RawKernel(
        ("#define T float\n" if single else "#define T double\n")
        + (ROOT / "shiftstack_kernel.cu").read_text(),
        "coadd",
        options=("--fmad=false",),
    )


def stack(planes, offsets, backend="cpu", threads=4, block=(32, 4), single=False):
    """Offsets [velocity,time,(dx,dy)] in pixels. Return [raw,veto,count] x V x H x W."""
    if single and backend != "cuda":
        raise ValueError("single only supported on CUDA")
    dtype = np.float32 if single else np.float64
    p, d = [np.ascontiguousarray(a, dtype=dtype) for a in (planes, offsets)]
    t, c, h, w = p.shape
    v = len(d)
    if (
        c != 2
        or min(h, w) < 2
        or not 0 < v <= 65535
        or not 0 < t
        or d.shape != (v, t, 2)
        or threads < 1
        or not np.isfinite(d).all()
        or np.max(abs(d)) > 1e9
        or max(h * w, v * t) > 1e9
    ):
        raise ValueError("invalid dimensions or offsets")
    shape = (3, v, h, w)
    if backend in ("cpu", "scalar"):
        r = np.empty(shape)
        cpu()(
            p.ctypes.data,
            d.ctypes.data,
            r.ctypes.data,
            v,
            t,
            h,
            w,
            threads,
            backend == "cpu",
        )
        return r
    if backend == "cuda":
        import cupy as cp

        out = cp.empty(shape, dtype=dtype)
        bx, by = block
        gpu(single)(
            ((w + bx - 1) // bx, (h + by - 1) // by, v),
            block,
            (cp.asarray(p), cp.asarray(d), out, np.int32(t), np.int32(h), np.int32(w)),
        )
        return out.get()
    if backend not in ("numpy", "scipy"):
        raise ValueError(backend)
    return reference(p, d, backend)


def reference(p, d, backend):
    from scipy.ndimage import map_coordinates

    _t, _, h, w = p.shape
    y, x = np.indices((h, w), dtype=float)
    r = np.zeros((3, len(d), h, w))
    for k, path in enumerate(d):
        s, f, n = r[:, k]
        best = np.zeros_like(s)
        drop = np.zeros_like(s)
        for frame, (dx, dy) in zip(p, path):
            if backend == "scipy":
                coords = np.array([y + dy, x + dx])
                u, z = [
                    map_coordinates(
                        a, coords, order=1, mode="constant", cval=0, prefilter=False
                    )
                    for a in frame
                ]
            else:
                xx = x[:1] + dx
                yy = y[:, :1] + dy
                # Integer translation as four overlapping views, with closed edges.
                i, j = int(np.floor(dx)), int(np.floor(dy))
                u, z = np.zeros_like(frame)
                l, rgt = max(0, -i), min(w, w - i)
                top, bot = max(0, -j), min(h, h - j)
                if l < rgt and top < bot:
                    patch = np.pad(
                        frame[:, top + j : bot + j + 1, l + i : rgt + i + 1],
                        ((0, 0), (0, int(bot + j == h)), (0, int(rgt + i == w))),
                        mode="edge",
                    )
                    X, Y = xx[:, l:rgt], yy[top:bot]
                    a, b = X - (x[:1, l:rgt] + i), Y - (y[top:bot, :1] + j)
                    valid = (X >= 0) & (X <= w - 1) & (Y >= 0) & (Y <= h - 1)
                    val = (
                        patch[:, :-1, :-1] * (1 - b) * (1 - a)
                        + patch[:, :-1, 1:] * (1 - b) * a
                        + patch[:, 1:, :-1] * b * (1 - a)
                        + patch[:, 1:, 1:] * b * a
                    )
                    u[top:bot, l:rgt], z[top:bot, l:rgt] = np.where(valid, val, 0)
            s += u
            f += z
            n += z > 0
            np.copyto(drop, z, where=u > best)
            np.maximum(best, u, out=best)

        def score(a, b):
            return np.divide(
                a, np.sqrt(b.clip(min=0)), out=np.zeros_like(a), where=b > 0
            )

        r[:2, k] = score(s, f), score(s - best, f - drop)
    return r
