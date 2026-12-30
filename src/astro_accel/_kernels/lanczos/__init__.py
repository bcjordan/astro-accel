import ctypes as ct

import numpy as np

from ..build import build


def stack(images, phases, native):
    a = np.ascontiguousarray(images, float)
    k, h, w = a.shape
    phases = np.asarray(phases, float)
    if (
        not k
        or h != w
        or h < 6
        or phases.shape != (k, 2)
        or a.size >= 2**31
        or not np.all((phases >= 0) & (phases <= 1))
    ):
        raise ValueError(
            "expected square frames and one fractional x,y shift per frame"
        )
    t = np.arange(-2, 4) - phases[:, :, None]
    q = np.sinc(t) * np.sinc(t / 3)
    q[(t != 0) & (t == np.round(t))] = 0
    x, y = (q / q.sum(axis=2, keepdims=True)).transpose(1, 0, 2)
    weights = np.ascontiguousarray(y[:, :, None] * x[:, None, :])
    out = np.zeros((h - 5, w - 5))
    if not native:
        for p, b in zip(a, weights):
            # Preserve the original scalar correlation order across SciPy builds.
            plane = np.zeros_like(out)
            for i, j in np.ndindex(6, 6):
                plane += p[i : i + h - 5, j : j + w - 5] * b[i, j]
            out += plane
        return out / k
    fn = build(__file__).stack
    fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3
    fn.restype = None
    fn(a.ctypes.data, weights.ctypes.data, out.ctypes.data, h, k, 4)
    return out
