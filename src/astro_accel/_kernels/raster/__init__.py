"""Exact 2D background, rank and categorical raster operations."""

import operator

import numpy as np

from .._arrays import accelerator, launch


def array2(image, kinds):
    a = np.asarray(image)
    if a.ndim != 2 or not a.size or a.dtype not in map(np.dtype, kinds):
        raise ValueError(f"expected a nonempty 2D array of type {kinds}")
    if a.size > 2**31 - 1:
        raise OverflowError("32-bit indexing capacity exceeded")
    return np.ascontiguousarray(a)


def execute(unit, symbol, out, args, threads, backend, config):
    backend = accelerator(backend)
    if not isinstance(threads, (int, np.integer)) or not 1 <= threads <= 1024:
        raise ValueError("invalid thread count")
    grid, block, shared = config
    if backend == "cuda" and len(grid) > 1 and grid[1] > 65535:
        raise ValueError("split the image along rows")
    launch(
        __file__,
        unit,
        symbol,
        args,
        (out,),
        (),
        grid,
        block,
        backend,
        shared=shared,
        cpu_extra=(threads,),
    )
    return out


def rolling_ball_background(
    image, radius=100, *, nansafe=False, num_threads=1, backend="cpu"
):
    """Return the background, as in restoration.rolling_ball. Subtract it for the residual."""
    a = array2(image, ("float32", "float64"))
    r = operator.index(radius)
    h, w = a.shape
    if r < 0 or (h + 2 * r) * (w + 2 * r) >= 2**31:
        raise ValueError("invalid radius or oversized padded image")
    # The upstream surface is cast *before* subtracting the center height.
    axis = np.arange(-r, r + 1, dtype=np.float64) ** 2
    d2 = axis[:, None] + axis
    surface = np.sqrt(np.maximum(r * r - d2, 0)).astype(a.dtype)
    cost = surface[r, r] - surface
    valid = d2 <= r * r
    low, high = a.min(), a.max()
    safe_width = 0
    if np.isfinite(low) and np.isfinite(high):
        valid &= low + cost <= high
    else:
        # NaN-safe scans include infinite-cost corners and finish a row before breaking.
        cost[~valid] = np.inf
        valid[:] = True
        if nansafe:
            safe_width = 2 * r + 1
    y, x = np.nonzero(valid)
    pad = int(max(r - y.min(), r - x.min()))
    padded = np.pad(a, pad, constant_values=np.inf) if pad else a
    pitch = padded.shape[1]
    offset = ((y - r + pad) * pitch + (x - r + pad)).astype(np.int32)
    args = (padded, offset, cost[valid], offset.size, h, w, pitch, safe_width)
    symbol = "rolling_f32" if a.itemsize == 4 else "rolling_f64"
    return execute(
        "rolling",
        symbol,
        np.empty_like(a),
        args,
        num_threads,
        backend,
        (((a.size + 255) // 256,), (256,), 0),
    )


def _extend(a, size, mode, cval):
    modes = {
        "reflect": "symmetric",
        "mirror": "reflect",
        "nearest": "edge",
        "constant": "constant",
        "wrap": "wrap",
    }
    if mode not in modes:
        raise ValueError("unknown boundary mode")
    if not 1 <= size <= 255 or not size % 2:
        raise ValueError("size must be an odd integer between 1 and 255")
    if (a.shape[0] + size - 1) * (a.shape[1] + size - 1) >= 2**31:
        raise OverflowError("oversized padded image")
    kw = {}
    if mode == "constant":
        if not 0 <= operator.index(cval) <= 255:
            raise ValueError("cval must be an integer in [0,255]")
        kw["constant_values"] = int(cval)
    return np.pad(a, size // 2, mode=modes[mode], **kw)


def median_filter_uint8(
    image, size, mode="reflect", cval=0, *, num_threads=1, backend="cpu"
):
    """Dense, odd square, origin zero, uint8 output. No mutation of the input."""
    a = array2(image, ("uint8",))
    size = operator.index(size)
    h, w = a.shape
    padded = _extend(a, size, mode, cval)
    return execute(
        "median",
        "median_u8",
        np.empty_like(a),
        (padded, h, w, size),
        num_threads,
        backend,
        (((w + 63) // 64, (h + 3) // 4), (128,), 0),
    )


def _axis(left, right, size, count):
    if not (0 <= left < right <= size) or count <= 0:
        raise ValueError("extent must be increasing and in bounds")
    edges = left + np.arange(count + 1, dtype=np.float64) * ((right - left) / count)
    lo = np.floor(edges[:-1] + 1e-10).clip(0, size)
    hi = np.ceil(edges[1:] - 1e-10).clip(0, size)
    hi += (lo == hi) & (lo < size)
    if np.any(hi <= lo):
        raise ValueError("unresolvable footprint")
    first = np.where(hi == lo + 1, 1.0, 1.0 - (edges[:-1] - lo))
    return np.column_stack((lo, hi, first, 1.0 - (hi - edges[1:]))), int(
        (hi - lo).max()
    )


def mode_resample_16bit(
    image,
    out_shape,
    *,
    extent=None,
    nodata=None,
    valid=None,
    tie="FIRST",
    num_threads=1,
    backend="cpu",
    return_mask=False,
):
    """Resample an unrotated (row, column) array using GDAL's running weighted mode.

    extent is (left, top, right, bottom), increasing down from the upper-left
    corner of the source. valid is a same-shape Boolean validity mask. An empty
    footprint produces nodata (or zero). return_mask also returns validity.
    """
    a = array2(image, ("int16", "uint16"))
    h, w = a.shape
    oh, ow = map(operator.index, out_shape)
    if min(oh, ow) < 1 or oh * ow >= 2**31:
        raise ValueError("invalid output shape")
    left, top, right, bottom = (
        (0, 0, w, h) if extent is None else tuple(map(float, extent))
    )
    xs, nx = _axis(left, right, w, ow)
    ys, ny = _axis(top, bottom, h, oh)
    signed = a.dtype.kind == "i"
    info = np.iinfo(a.dtype)
    if nodata is not None and not info.min <= operator.index(nodata) <= info.max:
        raise ValueError("nodata is not representable")
    sentinel = 65536 if nodata is None else int(nodata)
    mask = (
        np.zeros(1, np.uint8)
        if valid is None
        else np.ascontiguousarray(valid, dtype=np.bool_)
    )
    if valid is not None and mask.shape != a.shape:
        raise ValueError("wrong mask dimensions")
    policy = ("FIRST", "MIN", "MAX").index(tie)
    # Load factors <= 0.75. Larger windows use ordered label partitions on device.
    footprint = nx * ny
    bins = next((b for b in (8, 32, 128) if footprint * 4 <= 3 * b), 0)
    block = {8: 256, 32: 128, 128: 32, 0: 32}[bins]
    grid = (ow * oh + block - 1) // block if bins else ow * oh
    shared = 8 * block * bins if bins else 32768
    args = (a, mask, int(valid is not None), xs, ys, w, oh, ow, sentinel, policy, bins)
    packed = execute(
        "mode",
        "mode_i16" if signed else "mode_u16",
        np.empty((oh, ow), np.int32),
        args,
        num_threads,
        backend,
        ((grid,), (block,), shared),
    )
    ok = packed != 65536
    packed[~ok] = 0 if nodata is None else nodata
    out = packed.astype(a.dtype)
    return (out, ok) if return_mask else out
