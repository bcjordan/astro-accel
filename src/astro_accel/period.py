import itertools
import math
import shutil
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._common import (
    Backend,
    Values,
    array_module,
    asarray,
    kernel,
    measure,
    real,
    unwrap,
)


def _csr(
    t: ArrayLike,
    y: ArrayLike,
    offsets: ArrayLike,
    errors: ArrayLike | None,
    grid: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    samples = [unwrap(v) for v in (t, y) if v is not None]
    if errors is not None:
        samples.append(unwrap(errors))
    o = asarray(offsets)
    if any(np.ma.is_masked(v) for v in samples):
        masks = [np.ma.getmaskarray(v) for v in samples]
        keep = ~np.logical_or.reduce(masks)
        if (
            keep.ndim != 1
            or o.ndim != 1
            or len(o) < 2
            or o.dtype.kind not in "iu"
            or o[0] != 0
            or o[-1] != len(keep)
            or (o[1:] <= o[:-1]).any()
        ):
            raise ValueError("invalid masked CSR")
        o = np.r_[0, keep.cumsum()][o]
        samples = [np.ma.getdata(v)[keep] for v in samples]
    t, y = (real(v, 1) for v in samples[:2])
    grid = real(grid, 1)
    e = np.ones_like(y) if errors is None else real(samples[2], 1)
    if (
        o.ndim != 1
        or len(o) < 2
        or o.dtype.kind not in "iu"
        or o[0] != 0
        or o[-1] != len(t)
        or np.any(o[1:] <= o[:-1])
        or np.any(np.diff(o) < 3)
        or len(t) != len(y)
        or len(e) != len(t)
    ):
        raise ValueError("invalid CSR, require >=3 observations per curve")
    if np.any(e <= 0) or np.any(grid <= 0):
        raise ValueError("errors and grid must be positive")
    return t, y, np.ascontiguousarray(o, dtype="i8"), e, grid


def _host_angles(t: np.ndarray, omega: np.ndarray, tau: np.ndarray) -> np.ndarray:
    # Scalar libm matches the Cython reference, including its second phase rotation.
    phase = omega[:, None] * (t - tau[:, None])
    return np.array(
        [
            np.fromiter(map(func, phase.flat), float, phase.size)
            for func in (math.sin, math.cos)
        ]
    )


def _numpy_power(t, y, e, freq):
    """Weighted projection for installations without Astropy. Bound workspace."""
    w = e**-2
    w /= w.sum()
    z = y - w @ y
    out = np.empty_like(freq)
    step = max(1, 500000 // len(t))
    for j in range(0, len(freq), step):
        angle = (2 * np.pi * freq[j : j + step, None]) * t
        c, s = np.cos(angle), np.sin(angle)
        c -= (c @ w)[:, None]
        s -= (s @ w)[:, None]
        cc, ss, cs = (c * c) @ w, (s * s) @ w, (c * s) @ w
        yc, ys = c @ (w * z), s @ (w * z)
        out[j : j + step] = (ss * yc**2 + cc * ys**2 - 2 * cs * yc * ys) / (
            (cc * ss - cs**2) * (w @ (z * z))
        )
    return out


@measure
def batched_lomb_scargle(
    t: ArrayLike,
    y: ArrayLike,
    offsets: ArrayLike,
    frequencies: ArrayLike,
    errors: ArrayLike | None = None,
    *,
    backend: Backend = "cpu",
    compute_hash: bool = False,
    return_device: bool = False,
    mode: Literal["auto", "native", "exact", "nufft", "csr"] = "auto",
    harmonics: bool = False,
) -> Values:
    """Floating-mean power on per-curve relative times. Frequencies use inverse time units.

    Constant curves return zero and valid=False. Set harmonics for independent
    powers at twice the frequencies. CUDA native uses device trigonometry,
    exact uses host libm for comparison with the optional Astropy CPU path.
    Auto selects the FP64 NUFFT on uniform grids with at least 256 bins.
    Set mode="native" to force the original direct calculation.
    """
    t, y, o, e, f = _csr(t, y, offsets, errors, frequencies)
    from ._dispatch import avx2
    from ._kernels.nufft import periodogram, uniform

    if mode == "auto":
        fast = (
            len(f) >= 256
            and not harmonics
            and uniform(f)
            and (backend == "cuda" or (avx2() and shutil.which("g++") is not None))
        )
        mode = "nufft" if fast else "native"
    if mode not in ("exact", "native", "nufft", "csr"):
        raise ValueError("unknown trigonometry mode")
    starts = o[:-1]
    if np.any(np.minimum.reduceat(t, starts) == np.maximum.reduceat(t, starts)):
        raise ValueError("each curve requires distinct timestamps")
    freq = np.concatenate([f, 2 * f]) if harmonics else f
    cp = array_module(backend)
    starts, lengths = o[:-1], np.diff(o)
    valid = np.maximum.reduceat(y, starts) != np.minimum.reduceat(y, starts)
    if mode in ("nufft", "csr"):
        if harmonics or not uniform(f):
            raise ValueError(
                "NUFFT needs one increasing uniform grid of at least 16 bins"
            )
        powers = periodogram(cp, t, y, o, e, f, return_device, fuse=mode != "csr")
        if not valid.all():
            powers[~valid] = 0
        return {"power_1f": powers, "valid": cp.asarray(valid)}
    t = t - np.repeat(t[starts], lengths)
    out = cp.zeros((len(starts), len(freq)), dtype="d")
    if cp is np:
        try:
            from astropy.timeseries import LombScargle
        except ImportError:
            LombScargle = None
        for i, (a, b) in enumerate(itertools.pairwise(o)):
            if not valid[i]:
                continue
            if LombScargle is None:
                out[i] = _numpy_power(t[a:b], y[a:b], e[a:b], freq)
            else:
                out[i] = LombScargle(t[a:b], y[a:b], e[a:b]).power(
                    freq, method="cython"
                )
    else:
        omega = 2 * np.pi * freq
        weights = (1 / e) ** 2
        if mode == "native":
            if out.size > 2**31 - 1:
                raise ValueError("split the frequency grid")
            means = np.add.reduceat(weights * y, starts) / np.add.reduceat(
                weights, starts
            )
            centered = y - np.repeat(means, lengths)
            kernel("period")(
                ((out.size + 127) // 128,),
                (128,),
                (
                    *map(cp.asarray, (t, centered, weights, o, omega)),
                    np.int32(len(freq)),
                    np.int32(out.size),
                    out,
                ),
            )
            if not valid.all():
                out[cp.asarray(~valid)] = 0
        else:
            for i, (a, b) in enumerate(itertools.pairwise(o)):
                if not valid[i]:
                    continue
                w = e[a:b] ** -2
                centered = y[a:b] - np.dot(w, y[a:b]) / np.sum(w)
                n = int(b - a)
                step = max(1, 500000 // n)
                yy, ww = map(cp.asarray, (centered, weights[a:b]))
                for start in range(0, len(freq), step):
                    om = omega[start : start + step]
                    args = (yy, ww, np.int64(n), np.int32(len(om)))
                    grid = ((len(om) + 127) // 128,)
                    stats = cp.empty((2, len(om)), "d")
                    angles = cp.asarray(_host_angles(t[a:b], om, np.zeros_like(om)))
                    kernel("phase")(grid, (128,), (*args, angles, stats))
                    tau = np.fromiter(
                        (
                            0.5 * math.atan2(s, c) / v
                            for (s, c), v in zip(stats.get().T, om)
                        ),
                        float,
                    )
                    angles = cp.asarray(_host_angles(t[a:b], om, tau))
                    p = cp.empty(len(om), "d")
                    kernel("power")(grid, (128,), (*args, angles, p))
                    out[i, start : start + len(om)] = p
    result = {"power_1f": out[:, : len(f)], "valid": cp.asarray(valid)}
    if harmonics:
        result["power_2f"] = out[:, len(f) :]
    return result


@measure
def batched_bls(
    t: ArrayLike,
    y: ArrayLike,
    offsets: ArrayLike,
    periods: ArrayLike,
    errors: ArrayLike | None = None,
    *,
    bins: int = 128,
    widths: ArrayLike = (2, 4, 8, 16),
    backend: Backend = "cpu",
    compute_hash: bool = False,
    return_device: bool = False,
) -> Values:
    """Circular binned box fits to flux. Widths in bins. Positive depth indicates a transit."""
    t, y, o, e, p = _csr(t, y, offsets, errors, periods)
    widths = asarray(widths)
    if (
        not isinstance(bins, int)
        or not 2 <= bins <= 256
        or widths.ndim != 1
        or not widths.size
        or widths.dtype.kind not in "iu"
        or widths.min() < 1
        or widths.max() >= bins
    ):
        raise ValueError("invalid phase bins or widths")
    widths = np.ascontiguousarray(widths, dtype="i4")
    w = 1 / (e * e)
    if (
        not np.isfinite(w).all()
        or np.any(w <= 0)
        or not np.isfinite(np.ptp(t) / p.min())
    ):
        raise FloatingPointError("weights or phases outside binary64 range")
    z = y.copy()
    for a, b in itertools.pairwise(o):
        z[a:b] -= np.average(y[a:b], weights=w[a:b])
    z *= w
    if not np.isfinite(z).all() or not np.isfinite(w.sum()):
        raise FloatingPointError("nonfinite weighted flux or weight sum")
    xp = array_module(backend)
    res = xp.zeros((len(o) - 1, len(p), 4), "d")
    if xp is not np:
        n = res.size // 4
        if n > 2**29 - 1:
            raise ValueError("split period grid")
        kernel("boxes")(
            ((n + 127) // 128,),
            (128,),
            (
                *map(xp.asarray, (t, z, w, o, p, widths)),
                *map(np.int32, (len(widths), bins, len(p), n)),
                res,
            ),
        )
    else:
        # Histogram a block of curves at once. Accumulate in phase order to
        # reproduce the device tie policy even across the phase boundary.
        for lo in range(0, len(o) - 1, 512):
            hi = min(lo + 512, len(o) - 1)
            sl = slice(o[lo], o[hi])
            labels = np.repeat(np.arange(hi - lo), np.diff(o[lo : hi + 1]))
            delta = t[sl] - t[o[lo + labels]]
            rows = np.arange(hi - lo)
            for j, period in enumerate(p):
                phase = delta / period
                idx = labels * bins + np.minimum(
                    ((phase - np.floor(phase)) * bins).astype(int), bins - 1
                )
                W, Z = [
                    np.bincount(idx, v[sl], minlength=len(rows) * bins).reshape(
                        -1, bins
                    )
                    for v in (w, z)
                ]
                total = W.cumsum(axis=1)[:, -1:]
                block = res[lo:hi, j]
                for width in widths:
                    u, v = np.zeros_like(W), np.zeros_like(Z)
                    for k in range(width):
                        u += np.roll(W, -k, axis=1)
                        v += np.roll(Z, -k, axis=1)
                    valid = (u > 0) & (total - u > total * 1e-14) & (v < 0)
                    ivar = np.where(valid, u * ((total - u) / total), 1.0)
                    score = np.where(valid, -v / np.sqrt(ivar), 0.0)
                    start = score.argmax(axis=1)
                    peak = score[rows, start]
                    take = peak > block[:, 0]
                    depth = -v[rows, start] / ivar[rows, start]
                    block[take] = np.column_stack(
                        (peak, depth, start, np.full(len(rows), width))
                    )[take]
    return {
        "snr": res[:, :, 0],
        "depth": res[:, :, 1],
        "start_bin": res[:, :, 2].astype("i4"),
        "width_bin": res[:, :, 3].astype("i4"),
    }
