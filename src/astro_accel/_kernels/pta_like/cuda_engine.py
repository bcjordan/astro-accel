"""Fused per-pulsar CUDA + streamed cuSOLVER and cuBLAS on a batch of draws."""

from pathlib import Path

import cupy as cp
import numpy as np
from cupy.cuda import cublas, cusolver, device


class CUDA:
    def __init__(self, a):
        self.a = a
        if a.m > 60:
            raise ValueError("CUDA supports up to 30 frequencies")
        self.fixed = tuple(cp.asarray(x) for x in (a.R, a.y, a.gram, a.rhs))
        self.logf = cp.asarray(a.logf)
        self.h0 = cp.kron(cp.asarray(a.ki), cp.eye(a.m))
        self.kernels = {}
        for hd in (False, True):
            kernel = cp.RawKernel(
                Path(__file__).with_name("pta.cu").read_text(),
                "local_blocks",
                options=(f"-DM={a.m}", f"-DHD={int(hd)}"),
            )
            kernel.compile()
            if hd and a.m > 50:
                kernel.max_dynamic_shared_size_bytes = a.m * (a.m + 1) * 8
            self.kernels[hd] = kernel

    def __call__(self, draws, hd):
        a = self.a
        p, m = a.p, a.m
        n = p * m
        z = cp.asarray(draws)
        chunks = []
        step = max(1, min(32, 1500000000 // (8 * n * n))) if hd else 4096
        for start in range(0, len(z), step):
            part = z[start : start + step]
            b = len(part)
            scores = cp.empty((b, p))
            dense = cp.broadcast_to(self.h0, (b, n, n)).copy() if hd else scores
            vec = cp.empty((b, n)) if hd else scores
            threads = 128 if hd else 32 * ((m + 31) // 32)
            self.kernels[hd](
                (p * b,),
                (threads,),
                (
                    part,
                    self.logf,
                    np.float64(a.norm),
                    *self.fixed,
                    scores,
                    dense,
                    vec,
                    np.int32(p),
                ),
                shared_mem=m * (m + 1) * 8 if hd else 0,
            )
            value = scores.sum(axis=1)
            if hd:
                solver = device.get_cusolver_handle()
                blas = device.get_cublas_handle()
                upper = cublas.CUBLAS_FILL_MODE_UPPER
                info = cp.empty(b, dtype=cp.int32)
                alpha = np.array(1.0, dtype=np.float64)
                pointers = cp.arange(b, dtype=cp.uint64) * np.uint64(
                    n * n * 8
                ) + np.uint64(dense.data.ptr)
                cusolver.dpotrfBatched(
                    solver, upper, n, pointers.data.ptr, n, info.data.ptr, b
                )
                for i in range(b):
                    h = dense[i].data.ptr
                    cublas.dtrsm(
                        blas,
                        cublas.CUBLAS_SIDE_LEFT,
                        upper,
                        cublas.CUBLAS_OP_T,
                        cublas.CUBLAS_DIAG_NON_UNIT,
                        n,
                        1,
                        alpha.ctypes.data,
                        h,
                        n,
                        vec[i].data.ptr,
                        n,
                    )
                value += (
                    m * a.ld
                    + 2 * cp.log(cp.diagonal(dense, axis1=1, axis2=2)).sum(1)
                    - (vec * vec).sum(1)
                )
                value = cp.where(info == 0, value, cp.nan)
            chunks.append(value)
        return (-0.5 * cp.concatenate(chunks)).get()
