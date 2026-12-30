import ctypes as ct
from pathlib import Path

import numpy as np

from ..build import native_library
from .reference import K

root = Path(__file__).parent


class Backend:
    def __init__(self, gpu=False):
        self.gpu = gpu
        if gpu:
            import cupy as cp

            self.cp = cp
            self.mod = cp.RawModule(
                code=(root / "kernels.cu").read_text(), options=("--fmad=false",)
            )
        else:
            self.lib = native_library(__file__, "kernels.cpp")

    def call(self, name, shape, *arrays):
        h, w = shape
        assert all(a.dtype == np.float64 and a.flags.c_contiguous for a in arrays)
        if self.gpu:
            self.mod.get_function(name)(
                ((w + 31) // 32, (h + 7) // 8),
                (32, 8),
                (np.int32(h), np.int32(w), *arrays),
            )
        else:
            fn = getattr(self.lib, name)
            fn.restype = None
            fn(h, w, *(ct.c_void_p(a.ctypes.data) for a in arrays))

    def bank(self, r):
        xp = self.cp if self.gpu else np
        b = xp.zeros((9, *r.shape))
        self.call("basis", r.shape, xp.asarray(r), b)
        return b.get() if self.gpu else b

    def gram(self, m, t):
        n = len(t)
        if self.gpu:
            cp = self.cp
            a = cp.asarray(np.ascontiguousarray(np.column_stack((m, t)).T))
            out = cp.empty((31, 31))
            self.mod.get_function("gram_kernel")(
                (30, 31), (256,), (np.int32(n), a, out)
            )
            g = out[:30].get()
        else:
            m = np.ascontiguousarray(m)
            t = np.ascontiguousarray(t)
            out = np.zeros(((n + 511) // 512, 30, 31))
            self.lib.gram_kernel.restype = None
            self.lib.gram_kernel(n, *(ct.c_void_p(a.ctypes.data) for a in (m, t, out)))
            g = out.sum(0)
            g[:, :30] += np.triu(g[:, :30], 1).T
        return g[:, :30], g[:, 30]

    def apply(self, b, p, s, vr, vs, c):
        xp = self.cp if self.gpu else np
        d = xp.zeros_like(s)
        v = xp.zeros_like(s)
        params = np.vstack((c, K.T @ c[:9]))
        self.call(
            "apply_kernel",
            s.shape,
            *(xp.asarray(a) for a in (b, s, vr, vs, params)),
            d,
            v,
        )
        if self.gpu:
            return d.get(), xp.sqrt(v).get()
        return d, np.sqrt(v)


def run(data, backend, stress=False):
    from .reference import subtract

    r, s, vr, vs, bad = data
    if (
        r.ndim != 2
        or min(r.shape) < 3
        or r.size > 2**31 // 31
        or bad.dtype != bool
        or any(a.shape != r.shape for a in data)
    ):
        raise ValueError("Expected aligned image planes and boolean mask")
    if any(a.dtype != np.float64 or not a.flags.c_contiguous for a in data[:4]):
        raise ValueError("Use contiguous double planes")
    if hasattr(backend, "subtract"):
        return backend.subtract(data, stress)
    return subtract(data, stress=stress, backend=backend)
