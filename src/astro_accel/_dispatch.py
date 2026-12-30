"""Dispatch only across supported FP64 paths. Explicit choices never downgrade."""

import platform
import shutil
import subprocess
import warnings
from functools import cache, wraps


@cache
def cuda_available():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except (ImportError, OSError, RuntimeError):
        return False


@cache
def avx2():
    if platform.system() != "Linux" or platform.machine().lower() not in {
        "x86_64",
        "amd64",
    }:
        return False
    try:
        with open("/proc/cpuinfo") as f:
            return {"avx2", "fma"}.issubset(f.read().split())
    except OSError:
        return False


def dispatch(fn=None, *, cuda=True, prefer_cpu=None):
    if fn is None:
        return lambda f: dispatch(f, cuda=cuda, prefer_cpu=prefer_cpu)

    @wraps(fn)
    def call(*args, backend="auto", **kwargs):
        def run(b):
            return fn(*args, backend=b, **kwargs)

        if backend != "auto":
            if backend not in ("numpy", "cpu", "cuda") or (
                backend == "cuda" and not cuda
            ):
                raise ValueError("unsupported backend")
            if backend == "cpu" and not avx2():
                raise RuntimeError("native kernels require AVX2 and FMA on Linux")
            return run(backend)
        order = ("cuda", "cpu")
        if prefer_cpu is not None and prefer_cpu(*args, **kwargs):
            order = ("cpu", "cuda")
        for candidate in order:
            if candidate == "cuda" and not (cuda and cuda_available()):
                continue
            if candidate == "cpu" and not avx2():
                continue
            try:
                return run(candidate)
            except (ImportError, OSError, subprocess.SubprocessError) as exc:
                warnings.warn(
                    f"{fn.__name__} {candidate} unavailable: {exc}", RuntimeWarning
                )
            except Exception as exc:
                if type(exc).__name__ not in ("CompileException", "NVRTCError"):
                    raise
                warnings.warn(str(exc), RuntimeWarning)
        return run("numpy")

    return call


def use_gpu(backend):
    """Translate the public accelerator choice to a native boolean flag."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("expected cpu or cuda")
    return backend == "cuda"


def avx2_flag():
    """Validate the target before invoking any native AVX compiler."""
    if not avx2():
        raise RuntimeError("Native AVX2 kernels require Linux x86-64 with AVX2 and FMA")
    return "-mavx2"


def auto_backend(backend, *, small):
    """Prefer native CPU for short host batches. Explicit requests pass through."""
    if backend != "auto":
        return backend
    if small and avx2():
        return "cpu"
    # All three hybrid paths compile native CUDA code with nvcc.
    return "cuda" if cuda_available() and shutil.which("nvcc") else "cpu"
