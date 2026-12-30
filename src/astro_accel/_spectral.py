import numpy as np

from ._dispatch import dispatch
from ._kernels import horne86, losvd, sed, voigt
from ._kernels import todcor as binary


@dispatch(cuda=False)
def voigt_doublet(flux, weights, dx, index, *, backend="auto"):
    """Return absorption significance, nonnegative amplitude and five-sigma flag."""
    return voigt.fit(flux, weights, dx, index, backend == "cpu")


@dispatch
def photoz_nnls(templates, flux, weights, upper, nz, *, backend="auto"):
    """Profile two nonnegative amplitudes per cell and marginalize by redshift."""
    args = [np.asarray(x) for x in (templates, flux, weights, upper)]
    if backend == "numpy":
        return sed.fit(*args, nz, method=sed.reference)
    return sed.guarded(*args, nz, gpu=backend == "cuda", packed=True)


@dispatch
def ppxf_losvd(templates, flux, weights, pairs, step=55.0, *, backend="auto"):
    """Profile templates and continuum at velocity and dispersion pairs."""
    return losvd.Bank(np.asarray(templates, float), step).fit(
        flux,
        weights,
        {"cpu": "cpp", "cuda": "cuda", "numpy": "scipy"}[backend],
        pairs,
        block=64,
    )


@dispatch
def todcor(data, A, B, stride=5, *, backend="auto"):
    """Return weighted CCFs and best nonnegative binary velocity pair."""
    data, A, B = [np.asarray(a, float) for a in (data, A, B)]
    if backend == "numpy":
        return binary.reference(
            data, binary.dense(A, stride), binary.dense(B, stride), np.array_equal(A, B)
        )
    return binary.solve(data, A, B, stride, backend)


@dispatch(prefer_cpu=lambda data, *a, **kw: np.size(data) <= 2**21)
def horne_extract(data, variance, valid, q=100.0, *, backend="auto"):
    """Optimal flux, variance, retained mask and fitted spatial profile."""
    return horne86.extract(
        data,
        variance,
        valid,
        q,
        threads=8,
        gpu=backend == "cuda",
        reference=backend == "numpy",
    )


__all__ = ["voigt_doublet", "photoz_nnls", "ppxf_losvd", "todcor", "horne_extract"]


from ._kernels.kelson.kelson_sky import kelson_sky_bspline
from ._kernels.xspec.xray_cash import Response, fixed_cash
from ._kernels.xspec.xray_cash import grid as xspec_rmf_cash

__all__ += ["Response", "xspec_rmf_cash", "fixed_cash", "kelson_sky_bspline"]
