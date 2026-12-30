"""Matched filtering on a contiguous positive frequency slice, with 16 common masks."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import fft

from ..build import build

ROOT = Path(__file__).parent


@lru_cache
def native():
    lib = build(__file__)
    lib.reduce16.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 3
    lib.reduce16.restype = None
    return lib


@lru_cache
def cuda(single):
    import cupy as cp

    src = (ROOT / "gw_mf_kernel.cu").read_text()
    real = "float" if single else "double"
    return cp.RawKernel(
        src.replace("COMPLEX", real + "2").replace("REAL", real), "reduce16"
    )


def scores(xp, z):
    a = z.sum(axis=-2)
    q = (16 / 30) * (xp.abs(z - a[..., None, :] / 16) ** 2).sum(axis=-2)
    r = xp.abs(a) * ((1 + xp.maximum(q, 1) ** 3) / 2) ** (-1 / 6)
    return xp.stack([a.real, a.imag, q, r], axis=-2)


def matched(s, w, masks, start, n, method="loop"):
    """s[k], w[bank,k]=4df*conj(unit template)/PSD, masks[16,k].
    Return host [bank,4,n] channels Re, Im, reduced chi-square, reweighted SNR.
    """
    b, k = w.shape
    if s.shape != (k,) or masks.shape != (16, k) or not 0 < start < start + k <= n // 2:
        raise ValueError("bad positive-frequency interval or operand shapes")
    sl = slice(start, start + k)
    if method == "loop":
        result = []
        for row in w:
            z = np.zeros((16, n), complex)
            prod = row * s
            for j, mask in enumerate(masks):
                z[j, sl] = prod * mask
                z[j] = fft.ifft(z[j], norm="forward")
            result.append(scores(np, z))
        return np.stack(result)
    if method in ("vector", "cpu"):
        z = np.zeros((b, 16, n), complex)
        z[:, :, sl] = (w * s)[:, None, :] * masks
        z = fft.ifft(
            z, overwrite_x=True, norm="forward", workers=4 if method == "cpu" else 1
        )
        if method == "vector":
            return scores(np, z)
        if n % 256 or b * 32 * n >= 2**31:
            raise ValueError("AVX tile or index size")
        z = np.ascontiguousarray(z)
        out = np.empty((b, 4, n))
        native().reduce16(z.ctypes.data, out.ctypes.data, b, n, 4)
        return out
    if method not in ("gpu", "gpu32", "unfused"):
        raise ValueError(method)
    import cupy as cp

    single = method == "gpu32"
    real, cplx = (cp.float32, cp.complex64) if single else (cp.float64, cp.complex128)
    z = cp.zeros((b, 16, n), cplx)
    z[:, :, sl] = (cp.asarray(w, cplx) * cp.asarray(s, cplx))[:, None, :] * cp.asarray(
        masks, real
    )
    z = cp.fft.ifft(z, norm="forward")
    if method == "unfused":
        return scores(cp, z).get()
    out = cp.empty((b, 4, n), real)
    cuda(single)(((n + 255) // 256, b), (256,), (z, out, np.int32(n)))
    return out.get()
