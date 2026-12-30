"""Complex128 CSR NUFFTs with centered modes and a floating-mean periodogram."""

import operator
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..._common import array_module, real
from .._arrays import accelerator, host_args, module, scalar
from ..build import native_library


@lru_cache(maxsize=16)
def _pswf(n, w=16):
    """Legendre eigensolve, piecewise Chebyshev fits and Fourier deconvolution."""
    from numpy.polynomial import chebyshev as cheb
    from numpy.polynomial import legendre as leg

    d, sigma = 16, 2.0
    c = np.pi * w * (1 - 1 / (2 * sigma)) - 0.05
    idx = np.arange(96)
    a = (idx + 1) / np.sqrt((2 * idx + 1) * (2 * idx + 3))
    X = np.diag(a[:-1], 1) + np.diag(a[:-1], -1)
    H = np.diag(idx * (idx + 1)) + c * c * (X @ X)
    coeff = np.zeros(96)
    coeff[::2] = np.linalg.eigh(H[::2, ::2])[1][:, 0] * np.sqrt(2 * idx[::2] + 1)
    coeff /= leg.legval(0.0, coeff)

    def phi(x):
        return leg.legval(x, coeff)

    P = np.array(
        [
            cheb.cheb2poly(
                cheb.chebinterpolate(lambda u, i=i: phi((u + 2 * i + 1 - w) / w), d)
            )
            for i in range(w // 2)
        ]
    )
    t, v = leg.leggauss(100)
    inv = 1 / (
        np.cos(np.outer(np.arange(n // 2 + 1) * (np.pi * w / (2 * n)), t))
        @ (v * phi(t) * w / 2)
    )

    return np.ascontiguousarray(P), inv


def _call(xp, name, b, n, *args):
    if xp is np:
        lib = native_library(__file__, "ragged.cu", flags=("-x", "c++"))
        op = getattr(lib, name)
        op.restype = None
        op(*host_args((b, n, *args)))
    else:
        op = module(Path(__file__).with_name("ragged.cu"), contract=True).get_function(
            name
        )
        grid = ((n + 255) // 256, b) if name in ("modes", "power") else (b,)
        op(
            grid,
            (256,),
            tuple(scalar(x) if np.isscalar(x) else x for x in (b, n, *args)),
        )


def _fft(xp, grid, spread):
    if xp is np:
        import os

        from scipy import fft

        workers = min(
            grid.shape[0], int(os.environ.get("OMP_NUM_THREADS", "1").split(",")[0])
        )
        kw = dict(workers=workers)
    else:
        from cupyx.scipy import fft

        kw = {}
    if spread:
        return fft.ifft(grid, norm="forward", overwrite_x=True, **kw)
    return fft.fft(grid, overwrite_x=True, **kw)


def _offsets(offsets):
    o = np.asarray(offsets)
    if (
        o.ndim != 1
        or len(o) < 2
        or o.dtype.kind not in "iu"
        or o[0] != 0
        or o[-1] >= 2**31 - 256
        or np.any(o[1:] <= o[:-1])
    ):
        raise ValueError(
            "offsets must be increasing signed-32-bit-compatible CSR boundaries starting at zero"
        )
    return np.ascontiguousarray(o, np.int32)


def _transform(x, data, offsets, n, shared, backend):
    o = _offsets(offsets)
    x = real(x, 1)
    if np.max(np.abs(x)) > np.pi or (
        np.any(np.diff(o) != len(x)) if shared else o[-1] != len(x)
    ):
        raise ValueError("expected radians in [-pi,pi] matching the CSR rows")
    data = np.asarray(data)
    spread = n is not None
    b = len(o) - 1
    if data.dtype.kind not in "fiuc" or not np.all(np.isfinite(data)):
        raise ValueError("coefficients must be finite numbers")
    if spread:
        n = operator.index(n)
        if data.shape != (o[-1],):
            raise ValueError("expected flat coefficients matching all rows")
    elif data.ndim == 2 and data.shape[0] == b:
        n = data.shape[1]
    else:
        raise ValueError("expected a (rows, modes) matrix")
    _check_size(n)
    xp = array_module(accelerator(backend))
    poly, inv = map(xp.asarray, _pswf(n))
    out = np.empty((b, n) if spread else (o[-1],), np.complex128)
    step = max(1, min(65535, 2**22 // n))
    for start in range(0, b, step):
        end = min(start + step, b)
        rows = end - start
        lo, hi = o[start], o[end]
        row = xp.asarray(o[start : end + 1] - lo)
        xx = xp.asarray(x if shared else x[lo:hi])
        grid = xp.zeros((rows, 2 * n), dtype=xp.complex128)
        src = xp.asarray(
            data[lo:hi] if spread else data[start:end], dtype=xp.complex128, order="C"
        )
        if spread:
            dst = xp.empty((rows, n), dtype=xp.complex128)
            _call(xp, "points", rows, n, 1, int(bool(shared)), row, xx, src, grid, poly)
            grid = _fft(xp, grid, True)
            _call(xp, "modes", rows, n, 1, dst, grid, inv)
            target = out[start:end]
        else:
            dst = xp.empty(int(hi - lo), dtype=xp.complex128)
            _call(xp, "modes", rows, n, 0, src, grid, inv)
            grid = _fft(xp, grid, False)
            _call(xp, "points", rows, n, 0, int(bool(shared)), row, xx, dst, grid, poly)
            target = out[lo:hi]
        if xp is np:
            target[:] = dst
        else:
            dst.get(out=target)
    return out


def _check_size(n):
    if not 16 <= n <= 2**23:
        raise ValueError("expected 16 to 8388608 modes")


def nufft1d1_ragged_csr(x, c, offsets, n_modes, *, shared=False, backend="auto"):
    """Sum c[j] exp(+i k x[j]) by CSR row, k = arange(n_modes) - n_modes//2.

    Supply radians in [-pi,pi]. With shared=True, supply one coordinate vector
    common to every row and keep c packed. Returns a complex128 matrix.
    """
    return _transform(x, c, offsets, operator.index(n_modes), shared, backend)


def nufft1d2_ragged_csr(x, modes, offsets, *, shared=False, backend="auto"):
    """Unnormalized adjoint of type 1. Return packed complex128 point values."""
    return _transform(x, modes, offsets, None, shared, backend)


def uniform(f):
    if len(f) < 16 or len(f) > 2**23 or f[-1] <= f[0] or np.any(np.diff(f) <= 0):
        return False
    return np.allclose(
        f, np.linspace(f[0], f[-1], len(f)), rtol=0, atol=4 * np.spacing(f[-1])
    )


_SHARED_BYTES = 65536 + 14 * 256 * 8


def _can_fuse(cp, o, n):
    return (
        n == 2000
        and np.max(np.diff(o)) <= 256
        and cp.cuda.Device().attributes.get("MaxSharedMemoryPerBlockOptin", 0)
        >= _SHARED_BYTES
    )


def _fused(cp, t, y, o, e, f0, df, device):
    op = module(Path(__file__).with_name("fused.cu"), contract=True).get_function(
        "fused_period"
    )
    op.max_dynamic_shared_size_bytes = _SHARED_BYTES
    b = len(o) - 1
    row = cp.asarray(o)
    poly, inv = map(cp.asarray, _pswf(2048, 14))
    tw = cp.asarray(np.exp(2j * np.pi * np.arange(4096) / 4096))
    out = cp.empty((b, 2000), cp.float64)
    repair = cp.zeros(1, cp.int32)
    src = (t, y, e)
    dev = tuple(cp.empty(a.shape, cp.float64) for a in src)
    if not device:
        host = np.ndarray(
            out.shape, dtype=np.float64, buffer=cp.cuda.alloc_pinned_memory(out.nbytes)
        )
    streams = [
        cp.cuda.Stream(non_blocking=True) for _ in range(min((b + 499) // 500, 3))
    ]
    ready = cp.cuda.get_current_stream().record()
    try:
        for stream in streams:
            stream.wait_event(ready)
        for start in range(0, b, 500):
            stop = min(b, start + 500)
            stream = streams[(start // 500) % len(streams)]
            sl = slice(o[start], o[stop])
            for dest, source in zip(dev, src, strict=True):
                dest[sl].set(source[sl], stream=stream)
            op(
                (stop - start,),
                (512,),
                (
                    row,
                    *dev,
                    np.float64(f0),
                    np.float64(df),
                    poly,
                    inv,
                    tw,
                    out,
                    np.int32(start),
                    repair,
                ),
                shared_mem=_SHARED_BYTES,
                stream=stream,
            )
            if not device:
                out[start:stop].get(stream=stream, out=host[start:stop], blocking=False)
    finally:
        for stream in streams:
            stream.synchronize()
    return (out if device else host), bool(repair.item())


def _repair(xp, z, t, y, o, e, f):
    # A nearly singular two-column normal matrix loses digits in subtraction.
    # Refit flagged bins by weighted least squares, with a rank-revealing SVD.
    if float(z.min()) >= 0:
        return
    rows, cols = xp.nonzero(z < 0)
    if xp is not np:
        rows, cols = rows.get(), cols.get()
    for i, j in zip(rows, cols, strict=True):
        sl = slice(o[i], o[i + 1])
        w = 1 / e[sl]
        phase = 2 * np.pi * f[j] * (t[sl] - t[o[i]])
        design = np.column_stack((np.cos(phase), np.sin(phase)))
        design -= np.average(design, axis=0, weights=w * w)
        design *= w[:, None]
        v = w * (y[sl] - np.average(y[sl], weights=w * w))
        model = design @ np.linalg.lstsq(design, v, rcond=None)[0]
        z[i, j] = model @ model / (v @ v) if v @ v else 0.0


def periodogram(xp, t, y, o, e, f, device, *, fuse=True):
    n = len(f)
    df = (f[-1] - f[0]) / (n - 1)
    if not np.isfinite(4 * np.pi * f[-1] * np.ptp(t)) or 2 * df * np.ptp(t) > 2**45:
        raise ValueError("phase overflow")
    o = _offsets(o)
    if fuse and xp is not np and _can_fuse(xp, o, n):
        z, needs_repair = _fused(xp, t, y, o, e, f[0], df, device)
        if needs_repair:
            _repair(xp if device else np, z, t, y, o, e, f)
        return z
    poly, inv = map(xp.asarray, _pswf(n))
    b = len(o) - 1
    out = xp.empty((b, n), np.float64)
    step = max(1, min(65535, 2**23 // n))
    for start in range(0, b, step):
        stop = min(start + step, b)
        sl = slice(o[start], o[stop])
        size = int(sl.stop - sl.start)
        if 3 * size >= 2**31 - 256:
            raise ValueError("split the input along rows")
        count = stop - start
        var = xp.empty(count, np.float64)
        row = xp.empty(3 * count + 1, np.int32)
        x = xp.empty(3 * size, np.float64)
        c = xp.empty(3 * size, np.complex128)
        _call(
            xp,
            "prepare",
            count,
            n,
            df,
            f[0],
            xp.asarray(o[start : stop + 1] - sl.start),
            xp.asarray(t[sl]),
            xp.asarray(y[sl]),
            xp.asarray(e[sl]),
            row,
            x,
            c,
            var,
        )
        grid = xp.zeros((3 * count, 2 * n), np.complex128)
        _call(xp, "points", 3 * count, n, 1, 0, row, x, c, grid, poly)
        grid = _fft(xp, grid, True)
        _call(xp, "power", count, n, grid, inv, var, out[start:stop])
    _repair(xp, out, t, y, o, e, f)
    return out


def lomb_scargle_ragged_nufft(
    t,
    y,
    offsets,
    frequencies,
    errors=None,
    *,
    shared=False,
    backend="auto",
    return_device=False,
):
    """Floating-mean FP64 search over an increasing uniform grid (16+ bins).

    Returns the same Result as batched_lomb_scargle. With shared=True, supply
    one time vector and flat CSR values and uncertainties.
    """
    from ...period import batched_lomb_scargle

    if shared:
        o = _offsets(offsets)
        if not np.all(np.diff(o) == len(t)):
            raise ValueError("shared time vector must match every row")
        t = np.tile(real(t, 1), len(o) - 1)
    return batched_lomb_scargle(
        t,
        y,
        offsets,
        frequencies,
        errors,
        mode="nufft",
        backend=accelerator(backend),
        return_device=return_device,
    )
