from functools import cache

import numpy as np

from ._dispatch import auto_backend, dispatch
from ._kernels import lacosmic, lanczos, psf, sersic, shiftstack, zogy
from ._kernels.lacosmic.reference import reference
from ._kernels.sersic_fit import sersic_fit_batch


@dispatch(cuda=False)
def gaussian_psf(image, *, backend="auto"):
    """Gaussian PSF score after projecting out an affine sky, valid pixels only."""
    return psf.fit(image, backend == "cpu")


@dispatch(cuda=False)
def lanczos3_stack(images, phases, *, backend="auto"):
    """Mean valid 6 by 6 Lanczos correlation, one fractional x,y pair per frame."""
    return lanczos.stack(images, phases, backend == "cpu")


@dispatch
def zogy_subtract(images, psfs, sigma, jitter=0.03, *, backend="auto"):
    """Return D, P_D, S and S_corr on axis 1 for registered periodic images."""
    mode = {"cpu": "native", "numpy": "scipy", "cuda": "cuda"}[backend]
    return zogy.Plan(np.asarray(psfs, float), sigma, jitter, mode)(np.asarray(images))


@dispatch
def shift_stack(planes, offsets, *, backend="auto"):
    """Bilinear moving-object search on [time,2,y,x] psi/phi planes."""
    return shiftstack.stack(planes, offsets, backend, block=(16, 16))


def sersic_fit(
    data, start, mask=None, psf=None, max_nfev=100, *, backend="auto", inv_vars=None
):
    """Fit one legacy 25×25 stamp or a weighted batch of [N,H,W] stamps.

    Single stamps use (Ie, Re, n, x, y, q, PA) and return the original
    SciPy tuple. Batches use (x, y, Ie, Re, n, q, PA) and return parameters,
    chi-square, status and iterations. True mask entries are excluded.
    """
    if np.ndim(data) == 3:
        if psf is None:
            raise ValueError("A PSF is required for batched fits")
        weights = (
            np.ones_like(data, dtype=float)
            if inv_vars is None
            else np.asarray(inv_vars, float)
        )
        if mask is not None:
            if np.shape(mask) != np.shape(data):
                raise ValueError("Mask must match the image batch")
            weights = np.where(mask, 0.0, weights)
        return sersic_fit_batch(
            data,
            weights,
            start,
            psf,
            max_iter=max_nfev,
            backend=auto_backend(backend, small=len(data) < 32),
        )
    if inv_vars is not None:
        raise ValueError("Inverse variances require batched inputs")
    return _single_sersic(data, start, mask, psf, max_nfev, backend=backend)


@dispatch(cuda=False)
def _single_sersic(data, start, mask, psf, max_nfev, *, backend="auto"):
    """Fit Ie, re, n, x, y, q, PA on a 25 by 25 stamp with a 5 by 5 PSF."""
    return sersic.fit(
        data,
        start,
        mask,
        "avx" if backend == "cpu" else "reference",
        sersic.PSF if psf is None else psf,
        max_nfev,
    )


_detector = cache(lacosmic.build)


@dispatch
def lacosmic_reject(image, *, backend="auto"):
    """Return the cosmic-ray mask and cleaned electron image."""
    a = np.asarray(image, float)
    if backend == "cpu":
        from .simd import _cpu_kernel

        reject = _cpu_kernel("lacosmic_reject")
        if reject:
            return reject(a)
    return (
        reference(a)
        if backend == "numpy"
        else _detector(backend == "cuda")(a, tiled=False)
    )


__all__ = [
    "gaussian_psf",
    "lanczos3_stack",
    "zogy_subtract",
    "shift_stack",
    "sersic_fit",
    "lacosmic_reject",
]


from ._dispatch import use_gpu
from ._kernels.alard.native import run as _subtract
from ._kernels.alard.packed import Packed
from ._kernels.epsf.epsf import epsf_build, epsf_fit
from ._kernels.kron.kron_deblend import kron_deblend
from ._kernels.radon.radon_streak import radon_streak as _streak


def alard_lupton(reference, science, var_ref, var_science, mask, *, backend="cpu"):
    """Fit spatial kernel and background. Return difference, noise, masks, fit history and retained indices."""
    data = tuple(
        np.ascontiguousarray(a, float)
        for a in (reference, science, var_ref, var_science)
    ) + (np.asarray(mask, bool),)
    return _subtract(data, Packed(use_gpu(backend)))


def radon_streak(
    image, variance=1.0, mask=False, *, backend="cpu", min_length=None, sigma=0.8
):
    """Weighted four-quadrant dyadic transform."""
    if backend not in ("numpy", "cpu", "cuda"):
        raise ValueError("invalid backend")
    return _streak(
        image, variance, mask, backend=backend, min_length=min_length, sigma=sigma
    )


__all__ += ["alard_lupton", "epsf_build", "epsf_fit", "kron_deblend", "radon_streak"]
