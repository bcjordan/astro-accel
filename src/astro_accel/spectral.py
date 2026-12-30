"""Public spectral routines."""

from ._core_spectral import (
    batched_template_chi2 as batched_template_chi2,
)
from ._kernels.kelson.kelson_sky import fit_packed as _fit_packed
from ._kernels.opacity_xsec import (
    compute_line_params_exomol as compute_line_params_exomol,
)
from ._kernels.opacity_xsec import opacity_xsec as opacity_xsec
from ._kernels.opacity_xsec import opacity_xsec_pt_grid as opacity_xsec_pt_grid
from ._legacy.spectral import batched_lm_spectral_fit as batched_lm_spectral_fit
from ._legacy.spectral import detect_best_backend as detect_best_backend
from ._legacy.spectral import gemm_template_chi2 as gemm_template_chi2
from ._legacy.spectral import matched_filter_1d_scan as matched_filter_1d_scan
from ._legacy.spectral import s3_partial_fits_read as s3_partial_fits_read
from ._legacy.spectral import vgw92_differential_rescale as vgw92_differential_rescale
from ._spectral import Response as Response
from ._spectral import fixed_cash as fixed_cash
from ._spectral import horne_extract as horne_extract
from ._spectral import kelson_sky_bspline as kelson_sky_bspline
from ._spectral import photoz_nnls as photoz_nnls
from ._spectral import ppxf_losvd as ppxf_losvd
from ._spectral import todcor as todcor
from ._spectral import voigt_doublet as voigt_doublet
from ._spectral import xspec_rmf_cash as xspec_rmf_cash

kelson_sky = kelson_sky_bspline
kelson_sky_packed = _fit_packed
from ._kernels.scintillation import ScintillationPlan as ScintillationPlan
from ._kernels.scintillation import (
    pulsar_scintillation_resample as pulsar_scintillation_resample,
)
