"""Gravitational-wave matched filtering, Kerr BHPT solvers, and modular series."""

from __future__ import annotations

import numpy as np

from ._dispatch import dispatch
from ._kernels.gw_mf import matched
from ._kernels.kerr_bhpt import (
    FluxDiagnosticsResult,
    FluxResult,
    KerrGeodesicsResult,
    SpheroidalHarmonicFullResult,
    SpheroidalHarmonicResult,
    kerr_geodesics,
    sasaki_nakamura_flux,
    spheroidal_harmonics,
)
from ._kernels.modular_series import (
    MODULAR_PRIMES,
    MSTResult,
    crt_rational_reconstruct,
    modular_bivariate_inv,
    modular_bivariate_mul,
    modular_mst_batch,
)
from ._kernels.relative_binning import Source as TaylorF2Source
from ._kernels.relative_binning import edges as relative_edges
from ._kernels.relative_binning import relative_binning
from ._kernels.relative_binning import summarize as relative_summary


@dispatch
def matched_filter(s, w, masks, start, n, *, backend="auto"):
    """Return real and imaginary SNR, reduced Allen chi-square and reweighted SNR."""
    return matched(
        np.asarray(s),
        np.asarray(w),
        np.asarray(masks),
        start,
        n,
        {"cpu": "cpu", "numpy": "loop", "cuda": "gpu"}[backend],
    )


__all__ = [
    "TaylorF2Source",
    "relative_edges",
    "relative_summary",
    "relative_binning",
    "FluxDiagnosticsResult",
    "FluxResult",
    "KerrGeodesicsResult",
    "MODULAR_PRIMES",
    "MSTResult",
    "SpheroidalHarmonicFullResult",
    "SpheroidalHarmonicResult",
    "crt_rational_reconstruct",
    "kerr_geodesics",
    "matched_filter",
    "modular_bivariate_inv",
    "modular_bivariate_mul",
    "modular_mst_batch",
    "sasaki_nakamura_flux",
    "spheroidal_harmonics",
]
