import hashlib
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache, wraps
from importlib.resources import files
from typing import Any, Literal, ParamSpec

import numpy as np
from numpy.typing import ArrayLike

Backend = Literal["cpu", "cuda"]
Values = dict[str, Any]
P = ParamSpec("P")


def array_module(backend: Backend) -> Any:
    if backend == "cuda":
        import cupy

        return cupy
    if backend != "cpu":
        raise ValueError("backend must be cpu or cuda")
    return np


@dataclass(frozen=True)
class RunInfo:
    """Per-call execution details and output fingerprint."""

    backend_used: Backend
    shape: dict[str, tuple[int, ...]]
    timing_ms: float
    peak_vram_mb: float
    output_sha256: str | None


@dataclass(frozen=True)
class Result:
    """Host or device arrays and their execution details."""

    values: Values
    run_info: RunInfo


def unwrap(a: Any) -> Any:
    """Use MJD for Time and current units for Quantity without importing Astropy."""
    if hasattr(a, "mjd"):
        return a.mjd
    return getattr(a, "value", a)


def asarray(a: Any, xp: Any = np) -> Any:
    a = unwrap(a)
    if np.ma.is_masked(a):
        raise ValueError("remove masked entries or use a mask-aware input")
    return xp.asarray(a)


def real(a: ArrayLike, ndim: int, dtype: type = np.float64, *, xp: Any = np) -> Any:
    x = asarray(a, xp)
    if (
        x.ndim != ndim
        or not x.size
        or x.dtype.kind not in "fiu"
        or not xp.isfinite(x).all()
    ):
        raise ValueError(f"expected a finite nonempty {ndim}-dimensional numeric array")
    if x.dtype.kind == "f" and x.itemsize > np.dtype(dtype).itemsize:
        raise TypeError(f"explicitly cast input to {dtype} to approve narrowing")
    if x.dtype.kind in "iu" and (
        x.min() < -(2 ** (np.finfo(dtype).nmant + 1))
        or x.max() > 2 ** (np.finfo(dtype).nmant + 1)
    ):
        raise TypeError("integer outside exact floating-point range")
    return xp.ascontiguousarray(x, dtype=dtype)


def measure(fn: Callable[P, Values]) -> Callable[P, Result]:
    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> Result:
        backend: Any = kwargs.get("backend", "cpu")
        xp = array_module(backend)
        device = kwargs.get("return_device", False)
        if device and backend != "cuda":
            raise ValueError("return_device requires backend='cuda'")
        hook: Any = nullcontext()
        if backend == "cuda":
            from cupy.cuda import MemoryHook

            class Peak(MemoryHook):
                # Live bytes requested through the CuPy pool during this call.
                def __init__(self) -> None:
                    self.live: dict[int, int] = {}
                    self.peak = 0

                def malloc_postprocess(self, **kw: int) -> None:
                    self.live[kw["mem_ptr"]] = kw["mem_size"]
                    self.peak = max(self.peak, sum(self.live.values()))

                def free_postprocess(self, **kw: int) -> None:
                    self.live.pop(kw["mem_ptr"], None)

            hook = Peak()
            xp.cuda.get_current_stream().synchronize()
        start = time.perf_counter()
        with hook:
            values = fn(*args, **kwargs)
            if xp is not np:
                if not device:
                    values = {k: xp.asnumpy(v) for k, v in values.items()}
                xp.cuda.get_current_stream().synchronize()
        ms = (time.perf_counter() - start) * 1e3
        digest = hashlib.sha256() if kwargs.get("compute_hash", False) else None
        module = xp if device else np
        for key, x in values.items():
            if not module.isfinite(x).all():
                raise FloatingPointError("nonfinite " + key)
            if digest is None:
                continue
            if device:
                x = xp.asnumpy(x)
            digest.update(repr((key, x.shape, x.dtype.str)).encode())
            digest.update(x.tobytes())
        return Result(
            values,
            RunInfo(
                backend,
                {k: v.shape for k, v in values.items()},
                ms,
                getattr(hook, "peak", 0) / 1e6,
                digest.hexdigest() if digest else None,
            ),
        )

    wrapper.__annotations__ = {**fn.__annotations__, "return": Result}
    # Expose the decorated return type to signature-based API tools.
    from inspect import signature

    wrapper.__dict__["__signature__"] = signature(fn).replace(return_annotation=Result)
    return wrapper


@lru_cache(None)
def kernel(name: str, source: str = "kernels.cu") -> Any:
    import cupy as cp

    return cp.RawKernel(
        files(__package__).joinpath(source).read_text(),
        name,
        options=("--std=c++17", "--fmad=false")
        if source == "kernels.cu"
        else ("--std=c++17",),
    )
