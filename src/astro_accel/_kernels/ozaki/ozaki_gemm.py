"""FP64 matrix products on SM89. Requires CuPy, CUDA toolkit and cuBLAS.

The nine-slice guard
bounds truncation and screens cancellation, not application decision margins.
Use DevicePlan for repeated C-contiguous CuPy products on one stream.
"""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import cupy as cp
import numpy as np

MODES = {"auto": 9}
FLAGS = {1: "exponent", 2: "spread", 4: "residual", 8: "cancellation", 16: "radix"}


@lru_cache(None)
def _kernel():
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "ozaki.so"
        subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "-O3",
                "-arch=sm_89",
                "--shared",
                "-Xcompiler=-fPIC",
                str(Path(__file__).with_suffix(".cu")),
                "-lcublas",
                "-o",
                str(so),
            ],
            check=True,
        )
        fn = ct.CDLL(str(so)).multiply
        fn.restype = ct.c_int
        fn.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 9 + [ct.c_void_p] * 10
        return fn


def _aligned(n):
    return (n + 31) // 32 * 32


class DevicePlan:
    """Allocation-owning plan. Output overwritten by next call. Single stream."""

    def __init__(self, m, k, n, mode="auto", *, batch=False):
        if mode not in MODES or min(m, k, n) < 1 or max(m, k, n) > 2**27:
            raise ValueError("invalid mode or dimensions")
        self.fn = _kernel()
        self.mode = mode
        self.dtype = np.dtype("f8")
        self.c = cp.empty((m, n), self.dtype)
        self.shape = m, k, n
        mp, kp, npad = map(_aligned, self.shape)
        s = MODES[mode]
        # Even packed diagonal S-1 must fit for every possible accumulation order.
        b = next(
            (i for i in range(7, 0, -1) if s * k * ((1 << i) - 1) ** 2 <= 2147483647), 0
        )
        self.flags = 16 if mode == "auto" and b < 7 else 0
        if self.flags:
            s = 0
        if not b and s > 1:
            raise OverflowError("inner dimension too large")
        self.fixed = self.flags
        self.s = s
        self.dims = (m, k, n, mp, kp, npad, b)
        self.batch = batch
        self.work = []
        if s > 1:
            planes = s * (s + 1) // 2 if batch else s
            self.work = [
                cp.empty(shape, dtype)
                for shape, dtype in (
                    ((n, k), "f8"),
                    ((mp, s, kp), "i1"),
                    ((npad, s, kp), "i1"),
                    (mp, "i4"),
                    (npad, "i4"),
                    ((planes, mp, npad), "i4"),
                    (1, "i4"),
                )
            ]
        self.ptrs = [x.data.ptr for x in self.work] or [None] * 7

    def __call__(self, a, b):
        m, k, n = self.shape
        if (
            a.shape != (m, k)
            or b.shape != (k, n)
            or any(
                x.dtype != self.dtype
                or not x.flags.c_contiguous
                or x.device != self.c.device
                for x in (a, b)
            )
            or self.c.device != cp.cuda.Device()
        ):
            raise ValueError("need matching shapes, dtype and current-device C arrays")
        if self.s > 1:
            cp.copyto(self.work[0], b.T)
        args = (
            cp.cuda.device.get_cublas_handle(),
            cp.cuda.get_current_stream().ptr,
            *self.dims,
        )
        ptrs = (a.data.ptr, b.data.ptr, self.c.data.ptr, *self.ptrs)

        def invoke(s):
            code = self.fn(*args, s, self.batch, *ptrs)
            if code:
                raise RuntimeError(
                    f"CUDA status {code}"
                    if code < 10000
                    else f"cuBLAS status {code - 10000}"
                )

        invoke(self.s)
        if self.mode == "auto" and not self.fixed:
            self.flags = int(self.work[-1].get()[0])
            if self.flags:
                invoke(0)
        return self.c

    def stats(self):
        return dict(
            request=self.mode,
            bits=self.dims[-1] if self.s > 1 else None,
            slices=self.s if self.s > 1 else 0,
            batched=self.batch,
            output="fp64"
            if self.flags
            else ("oz9" if self.mode == "auto" else self.mode),
            fallback=[v for k, v in FLAGS.items() if self.flags & k],
        )


def ozaki_dgemm(A, B, mode="auto", return_stats=False):
    """Return NumPy FP64 for host inputs, CuPy FP64 for device inputs.

    With return_stats=True the second result describes any native replay.
    """
    if mode not in MODES:
        raise ValueError(f"choose from {tuple(MODES)}")
    host = not isinstance(A, cp.ndarray) and not isinstance(B, cp.ndarray)
    dtype = cp.float64
    if any(np.iscomplexobj(a) for a in (A, B)):
        raise TypeError("real matrices required")
    a, b = (cp.asarray(x, dtype=dtype, order="C") for x in (A, B))
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("incompatible shapes")
    plan = DevicePlan(*a.shape, b.shape[1], mode)
    result = plan(a, b)
    if host:
        result = result.get()
    return (result, plan.stats()) if return_stats else result
