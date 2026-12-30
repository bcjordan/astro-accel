import numpy as np

from ._dispatch import dispatch
from ._kernels import dedisp, radio


@dispatch
def dedisperse(x, delays, widths, *, backend="auto"):
    """Boxcar SNR by dispersion trial, width and start sample."""
    if (
        backend == "cpu"
        and np.asarray(x).dtype == np.uint8
        and all(np.asarray(a).dtype.kind in "iu" for a in (delays, widths))
    ):
        from .simd import _cpu_kernel

        packed = _cpu_kernel("dedisperse")
        if packed:
            return packed(x, delays, widths)
    plan = dedisp.prepare(x, delays, widths)
    if backend == "cpu":
        return dedisp.cpu(plan, blocked=True)
    return (dedisp.gpu if backend == "cuda" else dedisp.numpy_search)(plan)


@dispatch
def uv_grid(x, y, src, adjoint=False, *, backend="auto"):
    """Kaiser-Bessel grid or degrid complex visibilities on a 256-square grid."""
    plan = radio.stencil(x, y)
    return radio.uv(
        plan,
        np.asarray(src, complex),
        "direct" if backend == "cpu" else backend,
        adjoint,
    )


@dispatch
def clean(image, psf, threshold=0.0, limit=2000, *, backend="auto"):
    """Return component indices, amplitudes and residuals for a 128-square dirty map."""
    return radio.clean(
        image, psf, "avx" if backend == "cpu" else backend, threshold, limit
    )


from ._kernels.rm.faraday import plan as rm_plan
from ._kernels.rm.faraday import solve as rm_synthesis

__all__ = ["clean", "dedisperse", "rm_plan", "rm_synthesis", "uv_grid"]
