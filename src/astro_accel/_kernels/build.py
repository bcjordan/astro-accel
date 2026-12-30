"""Private, process-local shared libraries. Never load a binary from the working directory."""

import ctypes
import subprocess
import tempfile
from functools import cache
from pathlib import Path

from .._dispatch import avx2_flag


@cache
def has_fftw():
    """Check the actual compiler search path, including non-system includes."""
    probe = subprocess.run(
        ["g++", "-E", "-x", "c++", "-"],
        input=b"#include <fftw3.h>\n",
        capture_output=True,
        timeout=10,
    )
    return probe.returncode == 0


@cache
def build(module, gpu=False, ordered=False):
    root = Path(module).resolve().parent
    name = root.name
    if gpu:
        sources = list(root.glob("*.cu"))
        args = ["nvcc", "-arch=sm_89", "--fmad=false", "-Xcompiler=-fPIC"]
        if name == "dedisp":
            args.append("-DTYPE=double")
        if name == "lss_pk":
            args.append("-lcufft")
    else:
        sources = (
            [root / "ordered.cpp"]
            if ordered
            else sorted(p for p in root.glob("*.cpp") if p.name != "ordered.cpp")
        )
        args = ["g++", "-fPIC", "-fopenmp", avx2_flag(), "-ffp-contract=off"]
        if name == "gravity":
            args.append("-mfma")
    links = []
    if not gpu and not ordered and name in ("sht", "lss_pk") and has_fftw():
        links = ["-lfftw3_threads", "-lfftw3"]
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "kernel.so"
        subprocess.run(
            [*args, "-std=c++17", "-O3", "-shared", *sources, *links, "-o", so],
            check=True,
            timeout=90,
        )
        return ctypes.CDLL(str(so))


@cache
def native_library(module, source, gpu=False, flags=(), *, timeout=90):
    """Compile one translation unit without writing beside the installed sources."""
    if gpu:
        args = ["nvcc", "-arch=sm_89", "--fmad=false", "-Xcompiler=-fPIC"]
    else:
        args = ["g++", "-fPIC", "-fopenmp", avx2_flag(), "-ffp-contract=off"]
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "native.so"
        subprocess.run(
            [
                *args,
                "-std=c++17",
                "-O3",
                "-shared",
                *flags,
                Path(module).resolve().with_name(source),
                "-o",
                so,
            ],
            check=True,
            timeout=timeout,
        )
        return ctypes.CDLL(str(so))
