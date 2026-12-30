import numpy as np

from ._dispatch import dispatch
from ._kernels.lens import evaluate
from ._kernels.lens.reference import PSF, reference


@dispatch
def sie_shear(params, data, weights, psf=PSF, offset=0.0, *, backend="auto"):
    """SIE plus shear ray tracing and profiled chi-square and amplitude."""
    args = [np.asarray(a, float) for a in (params, data, weights, psf)]
    if backend == "numpy":
        return reference(*args[:3], offset, psf=args[3])
    return evaluate(*args, offset, block=128 if backend == "cuda" else None)


from ._dispatch import use_gpu
from ._imaging import alard_lupton as alard_lupton
from ._kernels.epl.lens import evaluate as _epl
from ._kernels.hsm.hsm_device import pipeline as _pipeline
from ._kernels.shear.shear import catalog as shear_catalog
from ._kernels.shear.shear import correlate as _correlate


def hsm_shear(data, psf, *, backend="cpu"):
    """Adaptive moments and re-Gaussianization of square stamps."""
    name = "numpy" if backend == "numpy" else ("gpu64" if use_gpu(backend) else "cpu")
    return _pipeline(data, psf, name)


def epl_multiplane(p, data=None, *, xy=None, source=None, backend="cpu", threads=4):
    """Two-plane reduced deflections, angles in arcseconds."""
    use_gpu(backend)
    return _epl(p, data, xy=xy, source=source, backend=backend, threads=threads)


def shear_2pt(v, edges, mode=0, *, backend="cpu", threads=4):
    """Spherical spin-2 pairs on shear_catalog output."""
    return _correlate(v, edges, mode, "gpu" if use_gpu(backend) else "cpu", threads)


__all__ = [
    "alard_lupton",
    "epl_multiplane",
    "hsm_shear",
    "shear_2pt",
    "shear_catalog",
    "sie_shear",
]
