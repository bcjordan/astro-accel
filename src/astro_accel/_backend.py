"""Probe the actual toolchain once. Explicit backend requests fail loudly."""

import ctypes
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from ._dispatch import avx2_flag

ROOT = Path(__file__).parent


@lru_cache(None)
def library(name):
    avx2_flag()
    flags = ["-march=native"]
    if name == "ou.cpp":
        flags += ["-lmvec"]
    if name == "xray_events/gaussian.cpp":
        flags += ["-ffp-contract=off", "-fno-fast-math"]
    if name == "xray_events/kernels.cpp":
        flags += ["-ffp-contract=off", "-lmvec"]
    with tempfile.TemporaryDirectory() as d:
        so = d + "/kernel.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fopenmp",
                "-fno-math-errno",
                "-shared",
                "-fPIC",
                str(ROOT / name),
                *flags,
                "-o",
                so,
            ],
            check=True,
            capture_output=True,
            timeout=45,
        )
        return ctypes.CDLL(so)


@lru_cache(None)
def gpu(name):
    if name in ("ou.cpp", "sky.cpp", "gls.cpp", "rv.cpp"):
        raise RuntimeError("CPU-only kernel")
    if name == "xray_events/gaussian.cpp":
        raise RuntimeError("CPU-only kernel")
    import cupy as cp

    if not cp.cuda.runtime.getDeviceCount():
        raise RuntimeError("no CUDA device")
    if name == "cube.cpp":
        cp.linalg.eigh(cp.eye(2, dtype=cp.float64))
        return cp
    options = ("--std=c++17",)
    if name.startswith("xray"):
        options += ("--fmad=false",)
    if name == "harmonic.cpp":
        name = "harmonic.cu"
    mod = cp.RawModule(code=(ROOT / name).read_text(), options=options)
    mod.compile()
    return mod


@lru_cache(None)
def resolve(name, backend="auto"):
    if backend not in ("auto", "cuda", "cpu", "numpy"):
        raise ValueError("expected auto, cuda, cpu or numpy")
    for candidate, probe in (("cuda", gpu), ("cpu", library)):
        if backend in ("auto", candidate):
            try:
                probe(name)
            except Exception:
                if backend != "auto":
                    raise
            else:
                return candidate
    return "numpy"
