"""Trailing-window polar arc scores on preprocessed numerator and weight planes."""

import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np

from ..._common import asarray, real
from ..._dispatch import cuda_available, dispatch
from ..build import native_library


def _numpy(psi, phi, dt, cosine, sine, bank, out):
    """Vectorize over templates and sectors, preserving ordered sums."""
    dtype = bank.dtype.type
    sectors = np.arange(90)
    radius, speed, acc, dx, dy = bank.T[:, :, None]
    direction = np.where(speed < 0, dtype(-1), dtype(1))
    center = radius + (dx * cosine + dy * sine)
    scale = dtype(1 / ((17.6 - 4) / 127))
    total, weight, largest, largest_weight, first, last = np.zeros(
        (6, *center.shape), dtype=dtype
    )
    visible, valid, positive = np.zeros((3, *center.shape), dtype=np.int32)
    recent, emerging = np.zeros((2, *center.shape), dtype=bool)

    def interpolate(plane, x):
        j = np.minimum(x.astype(np.int32), 126)
        a = x - j.astype(dtype)
        return plane[sectors, j] * (dtype(1) - a) + plane[sectors, j + 1] * a

    for i, t in enumerate(dt):
        moving = direction * (speed + acc * t) >= dtype(0.25) * np.abs(speed)
        r = center + speed * t + dtype(0.5) * acc * t * t
        x = (r - dtype(4)) * scale
        emerging |= moving & (((x < 0) & (speed > 0)) | ((x > 127) & (speed < 0)))
        inside = moving & (x >= 0) & (x <= 127)
        visible += inside
        x = np.clip(x, 0, 127)
        ahead = np.clip((r + direction * dtype(2.8) - dtype(4)) * scale, 0, 127)
        z = interpolate(phi[i], x)
        w = interpolate(phi[i], ahead)
        use = inside & (z > dtype(1e-24))
        subtract = (np.abs(ahead - x) >= 3) & (w > dtype(1e-24))
        sz = np.sqrt(np.where(use, z, dtype(1)))
        signal = interpolate(psi[i], x) / sz
        lead = interpolate(psi[i], ahead) / np.sqrt(np.where(subtract, w, dtype(1)))
        signal -= np.where(subtract & (lead > 0), dtype(0.7) * lead, dtype(0))
        u = np.clip(signal, dtype(-4.5), dtype(4.5)) * sz
        replace = use & ((valid == 0) | (u > largest))
        largest[replace], largest_weight[replace] = u[replace], z[replace]
        total[use] += u[use]
        weight[use] += z[use]
        first[use & (valid == 0)] = t
        last[use] = t
        valid += use
        hit = use & (signal >= dtype(0.65))
        positive += hit
        if i >= len(dt) - 2:
            recent |= hit

    need = np.where((visible == 2) & emerging, 2, 3)
    good = (valid >= need) & (last - first >= dtype(0.15))
    drop = (valid >= 4) & (weight - largest_weight > dtype(1e-24))
    total[drop] -= largest[drop]
    weight[drop] -= largest_weight[drop]
    snr = total / np.sqrt(np.where(good, weight, dtype(1)))
    hit = good & (positive >= need) & recent & (snr >= dtype(1.15))
    soft = np.copysign(dtype(3.5), snr) * (np.abs(snr) / (np.abs(snr) + dtype(3.5)))
    values = np.where(good, dtype(1.5) * soft, dtype(0))

    def windows(field):
        return field[:, (sectors[:, None] + sectors) % 90]

    # Preserve the same addition order even for arcs that cross sector zero.
    sums = windows(values).cumsum(axis=-1)
    counts, hits = windows(good), windows(hit)
    scores = np.zeros((*center.shape, 4), dtype=dtype)
    fractions = np.zeros_like(scores)
    widths = np.array([30, 45, 60, 90], dtype=np.int32)
    for j, width in enumerate(widths):
        shape = (*center.shape, 3, width // 3)
        n = counts[..., :width].reshape(shape).sum(-1).astype(dtype)
        p = hits[..., :width].reshape(shape).sum(-1).astype(dtype)
        continuous = ((n < 4) | (p >= dtype(0.35) * n)).all(-1)
        count = n.sum(-1)
        denom = np.maximum(count, dtype(1))
        fraction = p.sum(-1) / denom
        accept = (
            continuous
            & (count >= dtype(0.70) * width.astype(dtype))
            & (fraction >= dtype(0.55))
        )
        score = sums[..., width - 1] / np.sqrt(denom)
        scores[..., j] = np.where(accept, score, dtype(0))
        fractions[..., j] = fraction
    index = scores.reshape(len(bank), -1).argmax(1)
    start, j = divmod(index, 4)
    key = np.arange(len(bank)), start, j
    ok = scores[key] > 0
    out[0][:] = np.where(ok, scores[key], 0)
    out[1][:] = np.where(ok, fractions[key], 0)
    out[2][:] = np.where(ok, widths[j], 0)
    out[3][:] = np.where(ok, start, -1)


@cache
def _cpu(symbol):
    fn = getattr(native_library(__file__, "expanding_arc.cpp"), symbol)
    fn.argtypes = [ct.c_void_p] * 10 + [ct.c_int32] * 2
    fn.restype = None
    return fn


@cache
def _cuda():
    import cupy as cp

    source = Path(__file__).with_name("expanding_arc.cu")
    code = source.read_text().replace(
        '#include "expanding_arc.h"', source.with_suffix(".h").read_text()
    )
    return cp.RawModule(code=code, options=("--std=c++17", "--fmad=false"))


def _score(psi, phi, dt, cosine, sine, bank, out, backend):
    if backend == "numpy":
        _numpy(psi, phi, dt, cosine, sine, bank, out)
        return
    inputs = (psi, phi, dt, cosine, sine, bank)
    symbol = "expanding_arc_f64" if psi.dtype == np.float64 else "expanding_arc_f32"
    if backend == "cpu":
        _cpu(symbol)(*(a.ctypes.data for a in (*inputs, *out)), len(bank), len(dt))
    else:
        import cupy as cp

        kernel = _cuda().get_function(symbol)
        src = tuple(cp.asarray(a) for a in inputs)
        dst = tuple(cp.empty(a.shape, a.dtype) for a in out)
        kernel(
            (len(bank), 1, 1),
            (96, 1, 1),
            (*src, *dst, np.int32(len(bank)), np.int32(len(dt))),
        )
        for a, b in zip(dst, out, strict=True):
            a.get(out=b)


@dispatch
def ccor1_expanding_arc(
    psi,
    phi,
    dt_hr,
    hypotheses,
    *,
    score_indices=None,
    precision="float64",
    backend="auto",
):
    """Return snr, fpos, width and start per template on a 90 by 128 polar grid.

    Times in hours must increase strictly. By default they end at zero and
    the result has shape (K,). Pass a nonempty vector of integer frame indices
    to score each endpoint separately, returning (indices, K) in request order.
    Use the latest 14 frames within 3.75 hours, including the endpoint.
    Each template is (radius, velocity, acceleration, x offset, y offset)
    in solar radii and hours. Width and start count sectors. No arc gives
    (0, 0, 0, -1). Empty inputs are rejected. For precision="float32", pass
    float32 arrays explicitly. The default uses double precision throughout.
    """
    if not isinstance(precision, str) or precision not in ("float32", "float64"):
        raise ValueError("precision must be float32 or float64")
    dtype = np.dtype(precision).type

    def field(a, ndim):
        return np.require(real(a, ndim, dtype), requirements=["C", "A"])

    psi, phi = field(psi, 3), field(phi, 3)
    times, bank = field(dt_hr, 1), field(hypotheses, 2)
    if psi.shape != phi.shape or psi.shape != (len(times), 90, 128):
        raise ValueError("expected one pair of 90 by 128 polar images per time")
    if np.any(phi < 0):
        raise ValueError("weights must be nonnegative")
    if bank.shape[1] != 5:
        raise ValueError("expected (K, 5) hypotheses")
    if np.any(times[1:] <= times[:-1]):
        raise ValueError("times must increase strictly")
    # Leave headroom for trajectory evaluation, interpolation and weighted sums.
    limit = np.finfo(dtype).max
    if (
        np.abs(bank).max() > limit / 256
        or phi.max() > limit / 32
        or np.abs(psi).max() > limit / 1e14
    ):
        raise ValueError("values exceed the safe arithmetic range")
    if score_indices is None:
        if times[-1] != 0:
            raise ValueError("relative times must end at zero")
        indices = [len(times) - 1]
    else:
        indices = asarray(score_indices)
        if (
            indices.ndim != 1
            or not indices.size
            or indices.dtype.kind not in "iu"
            or indices.min() < 0
            or indices.max() >= len(times)
        ):
            raise ValueError(
                "expected a nonempty vector of in-range integer score indices"
            )
    if len(indices) * len(bank) > 2**24:
        raise ValueError("split the score indices or hypotheses into smaller batches")
    if backend == "cuda" and not cuda_available():
        raise RuntimeError("CUDA backend unavailable")

    theta = np.deg2rad((np.arange(90) + 0.5) * 4)
    cosine, sine = np.cos(theta).astype(dtype), np.sin(theta).astype(dtype)
    out = tuple(
        np.empty((len(indices), len(bank)), t)
        for t in (dtype, dtype, np.int32, np.int32)
    )
    batch = 64 if backend == "numpy" else 65535
    for row, index in enumerate(indices):
        end = int(index) + 1
        begin = max(0, end - 14)
        with np.errstate(over="ignore"):
            offsets = times[begin:end] - times[end - 1]
        first = int(np.searchsorted(offsets, dtype(-3.75)))
        begin += first
        dt = offsets[first:]
        if np.any(dt[1:] <= dt[:-1]):
            raise ValueError("times must increase strictly after subtraction")
        for k in range(0, len(bank), batch):
            dest = tuple(a[row, k : k + batch] for a in out)
            _score(
                psi[begin:end],
                phi[begin:end],
                dt,
                cosine,
                sine,
                bank[k : k + batch],
                dest,
                backend,
            )
    names = ("snr", "fpos", "width", "start")
    return {
        name: a[0] if score_indices is None else a
        for name, a in zip(names, out, strict=True)
    }


def ccor1_expanding_arc_cuda(
    psi, phi, dt_hr, hypotheses, *, score_indices=None, precision="float64"
):
    """Run ccor1_expanding_arc on CUDA, failing if CUDA is unavailable."""
    return ccor1_expanding_arc(
        psi,
        phi,
        dt_hr,
        hypotheses,
        score_indices=score_indices,
        precision=precision,
        backend="cuda",
    )
