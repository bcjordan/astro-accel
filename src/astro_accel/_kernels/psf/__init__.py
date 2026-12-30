import ctypes as ct

import numpy as np
from scipy.ndimage import correlate

from ..build import build

g = np.exp(-0.5 * (np.arange(-10, 11) / 1.2) ** 2)
g /= g.sum()
q = np.outer(g, g) - 1 / 441
norm = np.linalg.norm(q)


def fit(image, native):
    a = np.ascontiguousarray(image, float)
    h, w = a.shape
    if min(h, w) < 21 or a.size >= 2**31 or not np.isfinite(a).all():
        raise ValueError("expected finite image at least 21 by 21")
    if not native:
        return correlate(a, q / norm, mode="constant")[10:-10, 10:-10]
    out = np.empty((h - 20, w - 20))
    fn = build(__file__).fit64
    fn.restype = None
    fn.argtypes = [
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_double,
        ct.c_void_p,
    ]
    fn(h, w, a.ctypes.data, g[10:].ctypes.data, 1 / norm, out.ctypes.data)
    return out
