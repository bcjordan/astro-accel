from typing import Any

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

# Inverse standard deviations from the joint density of the two extrema.
_SCALES = {
    4: 1.831245026923,
    5: 2.098621290568,
    6: 2.331049382733,
    7: 2.540513981149,
    8: 2.733076824278,
    9: 2.912418168261,
    10: 3.081008231207,
    11: 3.240614058139,
}


def _tiles(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(v)
    side = round(n**0.5)
    if side**2 == n and side % 4 == 0:
        ids = (
            np.arange(n)
            .reshape(side // 2, 2, side // 4, 4)
            .transpose(0, 2, 1, 3)
            .reshape(-1, 8)
        )
    else:
        order = np.lexsort((v[:, 0], np.floor((v[:, 1] - v[:, 1].min()) / 2.5)))
        ids = np.pad(order, (0, (-n) % 8), constant_values=-1).reshape(-1, 8)
    tiled = v[ids]
    if ids[-1, -1] < 0:
        tiled[-1, n % 8 :] = tiled[-1, n % 8 - 1]
    return (
        np.ascontiguousarray(tiled[:, :, 0]),
        np.ascontiguousarray(tiled[:, :, 1]),
        np.ascontiguousarray(ids, dtype="i4"),
    )


def _fma(x: Any, y: Any, z: Any) -> np.ndarray:
    return (np.float64(x) * np.float64(y) + np.float64(z)).astype("f4")


def _cpu_stack(
    frames: np.ndarray,
    dt: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    ids: np.ndarray,
    scale: np.float32,
) -> Values:
    n, h, w = frames.shape
    y, x = np.indices((h, w), dtype="f4")
    ox = x // 16 * 16
    oy = y // 16 * 16
    best = np.full((h, w), -np.inf, "f4")
    winner = np.zeros((h, w), "i4")
    for xs, ys, indices in zip(vx, vy, ids):
        for u, v, idx in zip(xs, ys, indices):
            if idx < 0:
                continue
            total = np.zeros((h, w), "f4")
            mx = np.full((h, w), -np.inf, "f4")
            mn = -mx
            for im, t in zip(frames, dt):
                xmin, ymin = np.floor(xs.min() * t), np.floor(ys.min() * t)
                xmax, ymax = np.floor(xs.max() * t) + 16, np.floor(ys.max() * t) + 16
                fast = (
                    (ox + xmin >= 0)
                    & (oy + ymin >= 0)
                    & (ox + xmax < w)
                    & (oy + ymax < h)
                    & (xmax - xmin < 25)
                    & (ymax - ymin < 24)
                )
                sx = _fma(u, t, x)
                sy = _fma(v, t, y)
                inside = (sx >= 0) & (sy >= 0) & (sx <= w - 1) & (sy <= h - 1)
                ix = np.clip(np.floor(sx).astype(int), 0, w - 1)
                iy = np.clip(np.floor(sy).astype(int), 0, h - 1)
                fx = sx - ix.astype("f4")
                fy = sy - iy.astype("f4")
                nx = np.minimum(ix + 1, w - 1)
                ny = np.minimum(iy + 1, h - 1)
                a = _fma(im[iy, ix], 1 - fx, im[iy, nx] * fx)
                b = _fma(im[ny, ix], 1 - fx, im[ny, nx] * fx)
                val = np.where(inside, _fma(a, 1 - fy, b * fy), np.float32(0))
                if fast.any():
                    dx = u * t
                    dy = v * t
                    ix = (x[fast] + np.floor(dx)).astype(int)
                    iy = (y[fast] + np.floor(dy)).astype(int)
                    fx = dx - np.floor(dx)
                    fy = dy - np.floor(dy)
                    a = _fma(
                        im[iy, ix],
                        (1 - fx) * (1 - fy),
                        im[iy, ix + 1] * (fx * (1 - fy)),
                    )
                    a = _fma(im[iy + 1, ix], (1 - fx) * fy, a)
                    val[fast] = _fma(im[iy + 1, ix + 1], fx * fy, a)
                total += val
                mx = np.maximum(mx, val)
                mn = np.minimum(mn, val)
            snr = (total - mx - mn) * np.float32(
                scale * (np.float32(1) / np.float32(n - 2))
            )
            winner[snr > best] = idx
            best = np.maximum(snr, best)
    return {"best_snr": best, "best_vid": winner}


@measure
def shift_and_stack_fp32(
    frames: ArrayLike,
    times: ArrayLike,
    velocities: ArrayLike,
    *,
    scale: float | None = None,
    backend: Backend = "cpu",
    compute_hash: bool = False,
    return_device: bool = False,
) -> Values:
    """Bilinear shifts from the earliest time, trim one high and one low, packed first ties.

    For n independent standard normals, let S be the sum and A,B the minimum
    and maximum. Gaussian integration by parts gives Cov(S,A+B)=2, since
    shifting every sample by h increases A+B by 2h. By symmetry the trimmed
    mean (S-A-B)/(n-2) has variance (n-4+E[(A+B)^2])/(n-2)^2. Integrate
    (a+b)^2 against n(n-1) phi(a) phi(b) [Phi(b)-Phi(a)]^(n-2) on a<b,
    with phi and Phi the standard normal density and CDF. _SCALES holds
    reciprocal standard deviations for 4..11 frames. Supply a calibrated
    positive scale for 3 or 12..64 frames or for correlated noise.
    """
    f = real(frames, 3, np.float32)
    dt = real(times, 1, np.float32)
    v = real(velocities, 2, np.float32)
    n, h, w = f.shape
    if not 3 <= n <= 64 or n != len(dt) or v.shape[1] != 2:
        raise ValueError("invalid frames, times or velocity bank")
    dt = dt - dt.min()
    if not np.isfinite(dt).all() or np.max(np.abs(v)) * dt.max() > 2**29:
        raise ValueError("excessive displacement")
    if scale is None:
        scale = _SCALES.get(n)
    if scale is None or not np.isfinite(scale) or scale <= 0:
        raise ValueError(
            "positive calibrated scale required (defaults only for 4..11 frames)"
        )
    vx, vy, ids = _tiles(v)
    factor = np.float32(scale)
    if not np.isfinite(factor) or factor <= 0:
        raise FloatingPointError("scale outside binary32 range")
    if backend == "cpu":
        return _cpu_stack(f, dt, vx, vy, ids, factor)
    cp = array_module(backend)
    # Match the historical interpolator's FP32 contraction and reciprocal semantics.
    raw = kernel("shift_stack_uniform8_k1_fp32", "stack.cu")
    score = cp.empty((h, w), "f4")
    index = cp.empty((h, w), "i4")
    raw(
        ((w + 15) // 16, (h + 15) // 16),
        (16, 16),
        (
            *map(cp.asarray, (f, dt, vx, vy, ids)),
            score,
            index,
            *map(np.int32, (n, h, w, len(ids))),
            factor,
        ),
    )
    return {"best_snr": score, "best_vid": index}


@measure
def forced_psf_photometry(
    data: ArrayLike,
    psf: ArrayLike,
    noise: ArrayLike | None = None,
    background: ArrayLike | None = None,
    *,
    mask: ArrayLike | None = None,
    ivar: ArrayLike | None = None,
    backend: Backend = "cpu",
    compute_hash: bool = False,
    return_device: bool = False,
) -> Values:
    """Fit batch-by-pixel data with a unit-sum PSF and shared background columns.

    Provide either standard deviations (noise) or inverse variances (ivar).
    True mask entries, masked data or weights, +inf noise and zero ivar
    exclude pixels from the fit and degrees of freedom. Normalize the PSF
    over the full stamp, including excluded pixels.
    """
    if (noise is None) == (ivar is None):
        raise ValueError("provide exactly one of noise and ivar")
    data = unwrap(data)
    weight = unwrap(noise if ivar is None else ivar)
    bad = np.ma.getmaskarray(data) if np.ma.isMaskedArray(data) else False
    if np.ma.isMaskedArray(weight):
        bad = bad | np.ma.getmaskarray(weight)
        weight = np.ma.getdata(weight)
    if mask is not None:
        flags = asarray(mask)
        if flags.dtype.kind != "b":
            raise ValueError("mask must be boolean")
        bad = bad | flags
    raw = np.asarray(np.ma.getdata(data))
    if raw.ndim != 2:
        raise ValueError("expected batch by pixels")
    m, n = raw.shape
    bad = np.broadcast_to(bad, raw.shape)
    errors = np.broadcast_to(asarray(weight), raw.shape)
    bad = bad | (np.isposinf(errors) if ivar is None else errors == 0)
    d = real(np.where(bad, 0, raw), 2)
    s = real(np.where(bad, 1, errors), 2)
    p = real(psf, np.ndim(unwrap(psf)))
    if p.ndim > 2 or np.any(s <= 0) or np.any(p < 0):
        raise ValueError("invalid weight or PSF")
    if ivar is not None:
        s = 1 / np.sqrt(s)
    s[bad] = np.inf
    p = np.broadcast_to(p, d.shape)
    norm = p.sum(axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("empty PSF")
    bg = np.ones((n, 1)) if background is None else real(background, 2)
    k = bg.shape[1] + 1
    dof = n - bad.sum(axis=1) - k
    if bg.shape[0] != n or (dof <= 0).any():
        raise ValueError("nonpositive degrees of freedom or bad design")
    # Whitened design, PSF last. Orthogonalize the observations along with the model.
    design = np.empty((m, k + 1, n))
    design[:, : k - 1] = bg.T
    design[:, k - 1] = p / norm
    design[:, k] = d
    design /= s[:, None, :]
    # Scale-relative rank test also handles very small or large flux units.
    tolerance = 1e-12 * np.linalg.norm(design[:, :k], axis=2)
    if not np.isfinite(tolerance).all():
        raise FloatingPointError("whitened design overflow")
    if backend == "cuda":
        cp = array_module(backend)
        res = cp.empty((4, m), "d")
        kernel("photometry")(
            ((m + 127) // 128,),
            (128,),
            (
                cp.asarray(design),
                cp.asarray(tolerance),
                cp.asarray(dof, dtype="i8"),
                *map(np.int32, (m, k, n)),
                res,
            ),
        )
    else:

        def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.cumsum(a * b, axis=1)[:, -1]

        for j in range(k):
            col = design[:, j]
            length = np.sqrt(dot(col, col))
            if (length <= tolerance[:, j]).any():
                raise FloatingPointError("rank deficient design")
            col /= length[:, None]
            for l in range(j + 1, k + 1):
                coeff = dot(col, design[:, l])
                design[:, l] -= col * coeff[:, None]
        sigma = 1 / length
        res = np.array(
            [coeff * sigma, sigma, dot(design[:, k], design[:, k]) / dof, 5 * sigma]
        )
    return dict(zip(("flux", "sigma", "chi2_red", "depth_5sigma"), res))
