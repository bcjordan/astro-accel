"""FP64 watershed and exact masked elliptical photometry."""

import numpy as np

from ..._dispatch import avx2_flag


def apertures(c):
    """Kron rows followed by Petrosian rows, columns x,y,a,b,theta,label."""

    def scaled(r):
        return np.column_stack(
            (c[:, :2], c[:, 2:4] * r[:, None], c[:, 4], np.arange(1, len(c) + 1))
        )

    return np.vstack([scaled(3 * np.maximum(1, c[:, 5])), scaled(2 * c[:, 6])])


import ctypes as ct
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory


@lru_cache(None)
def _lib(backend):
    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be cpu or cuda")
    src = Path(__file__).resolve().with_name("engine.cpp")
    flags = [avx2_flag(), "-fopenmp", "-fPIC", "-ffp-contract=off"]
    cmd = (
        ["g++", *flags]
        if backend == "cpu"
        else [
            "nvcc",
            "-x",
            "cu",
            "-arch=sm_89",
            "--fmad=false",
            "--default-stream=per-thread",
            "-Xcompiler",
            ",".join(flags),
        ]
    )
    with TemporaryDirectory() as td:
        dst = td + "/kron.so"
        subprocess.run(
            [*cmd, "-O3", "-std=c++17", "-shared", str(src), "-o", dst], check=True
        )
        lib = ct.CDLL(dst)
    ptr, I = ct.c_void_p, ct.c_int
    lib.detect.argtypes = [ptr, I, I, ptr, ptr, ptr, ptr]
    lib.photo.argtypes = [ptr, ptr, ptr, I, I, ptr, I, ptr]
    lib.weights.argtypes = [ptr, I, ptr, I, ptr]
    if backend == "cuda":
        lib.pipeline.argtypes = [ptr, ptr, ptr, I, I, ptr, ptr, ptr, ptr, ptr, ptr]
    return lib


def _ptr(x):
    return x.ctypes.data


def _map(x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 2 or not x.size or x.size >= 2**30:
        raise ValueError("expected nonempty 2-D map smaller than 2**30 pixels")
    return x


def detect(filtered, backend="cpu"):
    """Finite FP64 detection image in filtered sigma units. Return two int32
    maps, [x,y,a,b,theta,RK,RP,xx,yy,xy] per label, and workload counts."""
    d = _map(filtered)
    p = np.empty(d.shape, np.int32)
    s = np.empty_like(p)
    c = np.empty((d.size // 12 + 1, 10))
    stats = np.zeros(4, np.int32)
    count = _lib(backend).detect(
        _ptr(d), *d.shape, _ptr(p), _ptr(s), _ptr(c), _ptr(stats)
    )
    if count < 0:
        raise RuntimeError("detection failed")
    return p, s, c[:count].copy(), stats.tolist()


def _aps(ap):
    a = np.ascontiguousarray(ap, dtype=float)
    if (
        a.ndim != 2
        or a.shape[1] != 6
        or not np.isfinite(a).all()
        or (a[:, 2:4] <= 0).any()
        or np.any(abs(a) > 2**29)
    ):
        raise ValueError("expected finite x,y,a,b,theta,label with positive axes")
    return a


def photometry(data, variance, ap, labels=None, backend="cpu"):
    """Per aperture [flux,variance,area]. Label 0 disables neighbor masking.
    Inputs are finite, variance is per unit pixel area, angles in radians."""
    a = _aps(ap)
    d = _map(data)
    v = _map(variance)
    s = (
        np.zeros(d.shape, np.int32)
        if labels is None
        else np.ascontiguousarray(labels, dtype=np.int32)
    )
    if d.shape != v.shape or s.shape != v.shape:
        raise ValueError("input shapes differ")
    out = np.empty((len(a), 3))
    if len(a) and _lib(backend).photo(
        _ptr(d), _ptr(v), _ptr(s), *d.shape, _ptr(a), len(a), _ptr(out)
    ):
        raise RuntimeError("photometry failed")
    return out


def weights(ap, pixels, backend="cpu"):
    """Evaluate areas for rows [pixel x,pixel y,zero-based aperture index]."""
    a = _aps(ap)
    p = np.ascontiguousarray(pixels, dtype=float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or (p[:, 2] < 0).any()
        or (p[:, 2] >= len(a)).any()
        or (p[:, 2] % 1 != 0).any()
    ):
        raise ValueError("invalid pixel table")
    out = np.empty(len(p))
    if len(p) and _lib(backend).weights(_ptr(a), len(a), _ptr(p), len(p), _ptr(out)):
        raise RuntimeError("weights failed")
    return out


def kron_deblend(data, filtered, variance, backend="cpu"):
    """Return parent and child maps, moments, aperture geometry, photometry and stats.
    Pixel centers use zero-based (x,y). See PROTOCOL.md for the fixed profile."""
    from ..._dispatch import auto_backend

    backend = auto_backend(backend, small=np.size(data) <= 1024**2)
    if backend == "cuda":
        data, d, v = map(_map, [data, filtered, variance])
        if data.shape != d.shape or data.shape != v.shape:
            raise ValueError("input shapes differ")
        p = np.empty(d.shape, np.int32)
        s = np.empty_like(p)
        capacity = d.size // 12 + 1
        c = np.empty((capacity, 10))
        stats = np.zeros(4, np.int32)
        a = np.empty((capacity * 2, 6))
        z = np.empty((capacity * 2, 3))
        n = _lib(backend).pipeline(
            _ptr(data),
            _ptr(d),
            _ptr(v),
            *d.shape,
            _ptr(p),
            _ptr(s),
            _ptr(c),
            _ptr(stats),
            _ptr(a),
            _ptr(z),
        )
        if n < 0:
            raise RuntimeError("CUDA pipeline failed")
        return p, s, c[:n].copy(), a[: 2 * n].copy(), z[: 2 * n].copy(), stats.tolist()
    p, s, c, stats = detect(filtered, backend)
    a = apertures(c)
    return p, s, c, a, photometry(data, variance, a, s, backend), stats
