"""PSF-convolved Sérsic models with fixed subpixel integration around each start."""

import ctypes as ct
from functools import cache

import numpy as np

from ..._dispatch import use_gpu
from ..build import native_library


@cache
def _functions(backend):
    gpu = use_gpu(backend)
    lib = native_library(
        __file__,
        "sersic_gpu.cu" if gpu else "sersic_cpu.cpp",
        gpu=gpu,
        timeout=240 if gpu else 90,
    )
    model = lib.sersic_eval_planes_gpu if gpu else lib.sersic_eval_planes_cpu
    fit = lib.sersic_fit_batch_gpu if gpu else lib.sersic_fit_batch_cpu
    ptr, integer = ct.c_void_p, ct.c_int
    model.argtypes = [ptr] + [integer] * 4 + [ptr, integer, integer, ptr, ptr]
    fit.argtypes = (
        [integer] * 3 + [ptr] * 4 + [integer] * 3 + [ct.c_double] * 3 + [ptr] * 4
    )
    model.restype = fit.restype = integer if gpu else None
    return model, fit


def _inputs(start, shape, psf):
    n, h, w = shape
    p = np.ascontiguousarray(start, dtype=np.float64)
    k = np.ascontiguousarray(psf, dtype=np.float64)
    if (
        n < 1
        or min(h, w) < 3
        or n * h * w >= 2**31
        or p.shape != (n, 7)
        or not np.isfinite(p).all()
    ):
        raise ValueError(
            "Expected a nonempty batch of stamps and seven finite parameters per stamp"
        )
    if (
        np.any(p[:, :2] < 0)
        or np.any(p[:, :2] >= [w, h])
        or np.any(p[:, 2:6] <= 0)
        or np.any(p[:, 5] > 1)
        or np.any((p[:, 4] < 0.3) | (p[:, 4] > 10))
    ):
        raise ValueError(
            "Check centers, positive scales, index [0.3,10] and axis ratio (0,1]"
        )
    if (
        k.ndim != 2
        or any(d > 21 or not d % 2 for d in k.shape)
        or not np.isfinite(k).all()
        or k.sum() <= 0
    ):
        raise ValueError("Expected a finite odd PSF up to 21 by 21 with positive sum")
    return p, k


def sersic_planes(parameters, shape, psf, *, backend="cpu"):
    """Return convolved intensity and seven derivatives in (x,y,Ie,Re,n,q,PA) order."""
    h, w = shape
    p, k = _inputs([parameters], (1, h, w), psf)
    cx, cy = np.floor(p[0, :2] + 0.5).astype(int)
    raw = np.empty((8, h, w))
    out = np.empty_like(raw)
    model, _ = _functions(backend)
    rc = model(
        p.ctypes.data,
        h,
        w,
        min(cx, w - 1),
        min(cy, h - 1),
        k.ctypes.data,
        *k.shape,
        raw.ctypes.data,
        out.ctypes.data,
    )
    if rc:
        raise RuntimeError(f"Sérsic model failed with CUDA status {rc}")
    return out


def sersic_fit_batch(
    images,
    inv_vars,
    p_inits,
    psf,
    *,
    max_iter=80,
    ftol=1e-13,
    xtol=1e-12,
    gtol=1e-12,
    backend="cpu",
):
    """Fit [batch,y,x] stamps with inverse variances (zero masks a pixel).

    Starts and results use (x, y, Ie, Re, n, q, PA in radians). Return fitted
    parameters, chi-square, status (>0 converged, 0 limit, <0 stalled), iterations.
    """
    x = np.ascontiguousarray(images, dtype=np.float64)
    weights = np.ascontiguousarray(inv_vars, dtype=np.float64)
    p, k = _inputs(p_inits, x.shape, psf)
    if (
        weights.shape != x.shape
        or not np.isfinite(x).all()
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or np.any(~weights.any(axis=(1, 2)))
    ):
        raise ValueError(
            "Expected finite images and matching nonnegative inverse variances with usable pixels"
        )
    if (
        not 0 < max_iter < 2**31
        or not np.isfinite([ftol, xtol, gtol]).all()
        or min(ftol, xtol, gtol) < 0
    ):
        raise ValueError("Invalid iteration limit or tolerance")
    out = np.empty_like(p)
    chi = np.empty(len(x))
    status = np.empty(len(x), np.int32)
    iters = np.empty_like(status)
    _, fit = _functions(backend)
    rc = fit(
        *x.shape,
        x.ctypes.data,
        weights.ctypes.data,
        p.ctypes.data,
        k.ctypes.data,
        *k.shape,
        max_iter,
        ftol,
        xtol,
        gtol,
        out.ctypes.data,
        chi.ctypes.data,
        status.ctypes.data,
        iters.ctypes.data,
    )
    if rc:
        raise RuntimeError(f"Sérsic fit failed with CUDA status {rc}")
    return out, chi, status, iters
