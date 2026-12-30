"""Batched star + two planets, G=1."""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag
from .radau import table

root = Path(__file__).resolve().parent
W = table()


@lru_cache(None)
def compile_kernel(mode):
    if mode == "gpu":
        import cupy as cp

        code = (
            (root / "ias.cu")
            .read_text()
            .replace('#include "core.h"', (root / "core.h").read_text())
        )
        fn = cp.RawKernel(code, "run", options=("--std=c++17", "--fmad=false"))

        def call(x, t, r, h):
            d = cp.asarray(x)
            w = cp.asarray(W)
            y = cp.zeros((len(x), 56))
            fn(
                ((len(x) + 7) // 8,),
                (128,),
                (
                    np.int32(len(x)),
                    d,
                    w,
                    np.float64(t),
                    np.float64(r),
                    np.float64(h),
                    y,
                ),
            )
            call.attrs = fn.attributes
            return y.get()

        return call
    if mode not in ["cpu", "float", "serial"]:
        raise ValueError(mode)
    with tempfile.TemporaryDirectory() as tmp:
        path = tmp + "/ias.so"
        flags = ["-DSINGLE"] if mode == "float" else []
        if mode != "serial":
            flags += [avx2_flag(), "-fopenmp"]
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                *flags,
                str(root / "ias.cpp"),
                "-o",
                path,
            ],
            check=True,
        )
        fn = ct.CDLL(path).run
        fn.restype = None
        fn.argtypes = [
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            *[ct.c_double] * 3,
            ct.c_void_p,
        ]

    def call(x, t, r, h):
        y = np.zeros((len(x), 56))
        fn(len(x), x.ctypes.data, W.ctypes.data, t, r, h, y.ctypes.data)
        return y

    return call


def build(mode, meta=None):
    fn = compile_kernel(mode)

    def call(x, t, r, h):
        x = np.ascontiguousarray(x, dtype=np.float64)
        if (
            x.ndim != 2
            or x.shape[1] != 21
            or not len(x)
            or not np.isfinite(x).all()
            or np.any(x[:, :3] < 0)
            or not np.all(np.isfinite([t, r, h]))
            or min(t, r, h) <= 0
        ):
            raise ValueError("invalid inputs")
        y = fn(x, t, r, h)
        if mode != "float" and (not np.isfinite(y).all() or (y[:, 5] < 0).any()):
            raise ArithmeticError(y[:, 5].min())
        return y

    return call


def transits(row, planet=1):
    """Return transit days and O-C seconds for a fitted linear ephemeris."""
    if planet not in (1, 2) or len(row) != 56 or row[5] < 0:
        raise ValueError("expected a completed system and planet 1 or 2")
    start = 6 + 16 * (planet - 1)
    times = np.array(row[start : start + int(row[planet - 1])])
    if len(times) < 2:
        return times, np.full(times.shape, np.nan)
    k = np.arange(len(times))
    return times, 86400 * (times - np.polyval(np.polyfit(k, times, 1), k))
