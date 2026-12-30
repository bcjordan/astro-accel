"""Weighted decomposition and exact Gaussian kernel density."""

from ._dispatch import use_gpu
from ._kernels.empca import weighted
from ._kernels.kde.kde_dualtree import logpdf as _logpdf


def empca_weighted(x, w, *, backend="cpu", iterations=20, basis=None):
    """Rank-ten weighted PCA. Zero weights mask missing fluxes."""
    mode = "gpu" if use_gpu(backend) else "cached"
    if iterations < 0:
        raise ValueError("negative iteration count")
    return weighted.fit(x, w, mode, iterations, basis)


def kde_dualtree(
    x, query=None, *, adaptive=False, bandwidth=None, backend="cpu", return_stats=False
):
    """Gaussian log density. Use exact evaluation with no pruning error budget."""
    return _logpdf(
        x,
        query,
        adaptive=adaptive,
        bandwidth=bandwidth,
        backend=backend,
        return_stats=return_stats,
    )
