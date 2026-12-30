import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag
from .network import generate


def build(gpu=False):
    """Compile once. Returned callable accepts a finite 2D image in electrons."""
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as d:
        Path(d, "net.h").write_text(generate())
        cmd = (
            [
                "nvcc",
                "-arch=sm_89",
                "--fmad=false",
                "-Xcompiler=-fPIC",
                "lacosmic_kernel.cu",
            ]
            if gpu
            else [
                "g++",
                "-fPIC",
                avx2_flag(),
                "-fopenmp",
                "-ffp-contract=off",
                "lacosmic_kernel.cpp",
            ]
        )
        subprocess.run(
            cmd + ["-std=c++17", "-O3", "-shared", "-I", d, "-o", d + "/lib.so"],
            cwd=root,
            timeout=90,
            check=True,
        )
        run = ct.CDLL(d + "/lib.so").run
    run.argtypes = [ct.c_void_p] * (2 if gpu else 9) + [ct.c_int] * (3 if gpu else 2)

    def detect(image, tiled=True):
        a = np.array(image, dtype="d", order="C", copy=True)
        h, w = a.shape
        if not a.size or a.size > 2**31 - 256 or not np.isfinite(a).all():
            raise ValueError("expected finite nonempty image in indexing range")
        mask = np.zeros_like(a, dtype=bool)
        if gpu:
            status = run(a.ctypes.data, mask.ctypes.data, w, h, int(tiled))
        else:
            buffers = (
                [a]
                + [np.empty_like(a) for _ in range(5)]
                + [np.empty_like(mask) for _ in range(2)]
                + [mask]
            )
            status = run(*(v.ctypes.data for v in buffers), w, h)
        if status:
            raise RuntimeError(f"kernel failed with status {status}")
        return mask, a

    return detect
