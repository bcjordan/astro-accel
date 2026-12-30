"""Terrain morphology from a four-level elevation pyramid."""

import ctypes as ct

import numpy as np

from ..._dispatch import auto_backend, use_gpu
from .._arrays import host_args
from ..build import native_library

CHANNELS = (
    "svf",
    "pos_open",
    "neg_open",
    "lrm",
    "slope",
    "pit_score",
    "pit_depth",
    "pit_radius_m",
    "pit_dd_ratio",
    "pit_wall_frac",
    "pit_rim_lip",
)


def _cuda(z, pixel, sigma):
    import cupy as cp

    fn = native_library(__file__, "terrain.cu", gpu=True).terrain_cuda
    h, w = z.shape
    if h > 65535 * 16:
        raise ValueError("split the elevation grid along rows")
    levels = [((h + (1 << i) - 1) >> i, (w + (1 << i) - 1) >> i) for i in range(4)]
    radius = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    dem, kernel = cp.asarray(z), cp.asarray(k / k.sum())
    out = cp.empty((len(CHANNELS), h, w), dtype=cp.float64)
    buffers = [cp.empty(shape, dt) for dt in (cp.float64, cp.uint8) for shape in levels]
    buffers.extend([cp.empty_like(dem), cp.empty_like(dem), out])
    ptrs = (ct.c_void_p * len(buffers))(*(x.data.ptr for x in buffers))
    rc = fn(
        ct.c_void_p(dem.data.ptr),
        h,
        w,
        ct.c_double(pixel),
        ct.c_void_p(kernel.data.ptr),
        radius,
        ptrs,
        ct.c_void_p(cp.cuda.get_current_stream().ptr),
    )
    if rc:
        raise RuntimeError(f"terrain CUDA launch failed ({rc})")
    return out.get()


def terrain_pit_svf_lrm(dem, pixel_size=2.0, lrm_sigma=25.0, *, backend="auto"):
    """Sky view factor, openness, local relief, slope and eight-scale pit scores.

    Elevations and pixel size are in meters, Gaussian sigma in pixels and
    angles in radians. Nonfinite elevations and values outside (-50000,50000)
    are missing. The eleven returned maps match the input shape.
    """
    z = np.asarray(dem)
    if z.ndim != 2 or not z.size or z.dtype.kind not in "fiu" or z.size >= 2**31:
        raise ValueError("expected a nonempty numeric 2D elevation grid")
    z = np.ascontiguousarray(z, dtype=np.float64)
    pixel_size, lrm_sigma = float(pixel_size), float(lrm_sigma)
    if not (0 < pixel_size < np.inf and 0 < lrm_sigma < 2**28):
        raise ValueError("expected positive finite pixel size and sigma")
    if use_gpu(auto_backend(backend, small=False)):
        out = _cuda(z, pixel_size, lrm_sigma)
    else:
        out = np.empty((len(CHANNELS), *z.shape))
        fn = native_library(__file__, "terrain.cpp").terrain_cpu
        if fn(*host_args((z, *z.shape, pixel_size, lrm_sigma, *out))):
            raise MemoryError("terrain computation failed")
    return dict(zip(CHANNELS, out, strict=True))
