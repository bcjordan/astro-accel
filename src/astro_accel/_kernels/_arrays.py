"""Host-array adapters for single-source OpenMP and CUDA kernels."""

import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np

from .._dispatch import use_gpu
from .build import native_library


def accelerator(backend, *, small=False):
    if backend == "auto":
        # The array kernels use NVRTC, so nvcc is not required.
        from .._dispatch import cuda_available

        return "cuda" if not small and cuda_available() else "cpu"
    use_gpu(backend)
    return backend


def host_args(args):
    for x in args:
        if isinstance(x, np.ndarray):
            yield ct.c_void_p(x.ctypes.data)
        elif isinstance(x, (float, np.floating)):
            yield ct.c_double(x)
        else:
            yield ct.c_int(x)


@cache
def module(path, contract=False):
    import cupy as cp

    return cp.RawModule(
        code=Path(path).read_text(),
        options=(
            "--std=c++17",
            "--fmad=true" if contract else "--fmad=false",
        ),
    )


def launch(
    source,
    unit,
    symbol,
    inputs,
    outputs,
    scalars,
    grid,
    block,
    backend,
    *,
    shared=0,
    cpu_extra=(),
):
    """Synchronous call. All scalar kernel arguments follow output pointers."""
    if backend == "cpu":
        fn = getattr(native_library(source, unit + ".cpp"), symbol)
        fn.restype = None
        fn(*host_args((*inputs, *outputs, *scalars, *cpu_extra)))
        return
    import cupy as cp

    op = module(Path(source).with_name(unit + ".cu")).get_function(symbol)
    dev_in = tuple(
        cp.asarray(x) if isinstance(x, np.ndarray) else scalar(x) for x in inputs
    )
    dev_out = tuple(cp.empty(x.shape, x.dtype) for x in outputs)
    op(grid, block, (*dev_in, *dev_out, *map(scalar, scalars)), shared_mem=shared)
    for src, dst in zip(dev_out, outputs, strict=True):
        src.get(out=dst)


def scalar(x):
    return np.float64(x) if isinstance(x, (float, np.floating)) else np.int32(x)
