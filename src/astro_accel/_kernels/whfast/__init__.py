"""Factory for batched Jacobi KDK maps. N excludes the primary."""

import ctypes as ct
import functools
import pathlib
import subprocess
import tempfile

import numpy as np

from ..._dispatch import avx2_flag

ROOT = pathlib.Path(__file__).parent


@functools.lru_cache(None)
def kernel(N, mode="avx", threads=4, block=64):
    if N not in range(1, 10) or mode not in (
        "scalar",
        "avx",
        "gpu",
        "gpu32",
        "gpu_shared",
        "gpu_stream",
    ):
        raise ValueError("Unsupported planet count or backend")
    gpu = mode.startswith("gpu")
    dtype = np.float32 if mode == "gpu32" else np.float64
    if gpu:
        import cupy as cp

        src = (
            (ROOT / "whfast_kernel.cu")
            .read_text()
            .replace(
                '#include "whfast_kernel.cpp"', (ROOT / "whfast_kernel.cpp").read_text()
            )
        )
        if mode in ("gpu_shared", "gpu_stream"):
            if block > 64:
                raise ValueError("shared scratch requires <=64 threads")
            src = f"#define TILE {block}\n" + src
            if mode == "gpu_stream":
                src = "#define STREAM_HILL\n" + src
            if mode == "gpu_stream" and N >= 8:
                src = "#define CACHE_MU\n" + src
        fn = cp.RawKernel(
            src,
            "advance",
            options=(
                "--std=c++17",
                "--fmad=false",
                f"-DNB={N}",
                "-DREAL=" + ("float" if mode == "gpu32" else "double"),
            ),
        )
    else:
        with tempfile.TemporaryDirectory() as d:
            so = d + "/map.so"
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-std=c++17",
                    "-fopenmp",
                    avx2_flag(),
                    "-ffp-contract=off",
                    "-fno-math-errno",
                    "-fPIC",
                    "-shared",
                    f"-DNB={N}",
                    str(ROOT / "whfast_kernel.cpp"),
                    "-o",
                    so,
                ],
                timeout=90,
                check=True,
            )
            fn = ct.CDLL(so).cpu
            fn.argtypes = [ct.c_void_p] * 4 + [
                ct.c_int,
                ct.c_int,
                ct.c_double,
                ct.c_int,
                ct.c_int,
            ]
            fn.restype = None

    def advance(x, m, H, h, n):
        B = len(x)
        if (
            B < 1
            or x.shape != (B, N, 6)
            or m.shape != (B, N + 1)
            or H.shape != (B, N, N)
            or n < 1
            or threads < 1
            or block < 1
        ):
            raise ValueError("invalid state, steps or launch dimensions")

        def pack(a):
            y = np.moveaxis(a, 0, -1)
            if mode == "avx" and B % 4:
                y = np.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, -B % 4)], mode="edge")
            buf = np.empty(y.size + 4, dtype)
            offset = (-buf.ctypes.data % 32) // buf.itemsize
            out = buf[offset : offset + y.size].reshape(y.shape)
            out[:] = y
            return out

        a, b, c = map(pack, (x, m, H))
        f = np.empty((3, a.shape[-1]), dtype)
        if gpu:
            A, M, C = map(cp.asarray, (a, b, c))
            F = cp.empty_like(cp.asarray(f))
            fn(
                ((B + block - 1) // block,),
                (block,),
                (A, M, C, F, np.int32(B), np.int32(n), dtype(h)),
            )
            a, f = A.get(), F.get()
        else:
            if mode == "avx" and f.ctypes.data % 32:
                f = pack(np.zeros((B, 3)))
            fn(
                *(z.ctypes.data for z in (a, b, c, f)),
                a.shape[-1],
                n,
                h,
                threads,
                int(mode == "avx"),
            )
        flags = np.array([1, 2, 4], dtype="i") @ (f[:, :B] != 0)
        return np.moveaxis(a[..., :B], -1, 0), flags

    return advance
