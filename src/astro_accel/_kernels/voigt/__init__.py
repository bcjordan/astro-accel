import ctypes as ct

import numpy as np
from scipy.special import voigt_profile

from ..build import build


def fit(y, w, dx, index, native):
    y, w, dx = [np.ascontiguousarray(z, float) for z in (y, w, dx)]
    i = np.asarray(index)
    if (
        y.shape != (len(y), 32)
        or w.shape != y.shape
        or dx.shape != (len(dx), 32)
        or i.shape != (len(y),)
        or i.dtype.kind not in "iu"
        or np.any((i < 0) | (i >= len(dx)))
        or max(y.size, dx.size) >= 2**31
        or not all(np.isfinite(v).all() for v in (y, w, dx))
        or np.any(w <= 0)
        or np.any(w.sum(1) <= 0)
    ):
        raise ValueError("expected weighted 32-pixel rows and valid profile indices")
    i = np.ascontiguousarray(i, np.int32)
    p = voigt_profile(dx + 3, 1.1, 0.25) + 0.6 * voigt_profile(dx - 3, 1.1, 0.25)
    if native:
        out = np.empty((len(y), 3))
        fn = build(__file__).fit
        fn.argtypes = [ct.c_int] + [ct.c_void_p] * 5
        fn.restype = None
        fn(len(y), *[a.ctypes.data for a in (y, w, p, i, out)])
        return out
    p = p[i]
    sw = w.sum(1)
    q = p - ((w * p).sum(1) / sw)[:, None]
    t = y - ((w * y).sum(1) / sw)[:, None]
    norm = (w * q * q).sum(1)
    dot = (-w * q * t).sum(1)
    z = dot / np.sqrt(norm)
    return np.column_stack((z, np.maximum(0, dot / norm), z >= 5))
