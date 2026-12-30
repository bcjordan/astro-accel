"""Public timeseries routines."""

from ._exact import (
    lomb_scargle_exact as lomb_scargle_exact,
)
from ._inference import carma_kalman as carma_kalman
from ._kernels.carma.carma_kalman import CarmaBank as CarmaBank
from ._kernels.nufft import lomb_scargle_ragged_nufft as lomb_scargle_ragged_nufft
from ._kernels.nufft import nufft1d1_ragged_csr as nufft1d1_ragged_csr
from ._kernels.nufft import nufft1d2_ragged_csr as nufft1d2_ragged_csr
from ._legacy.timeseries import TimeSeriesAccel as TimeSeriesAccel
from ._legacy.timeseries import compile_or_load_cpp_lib as compile_or_load_cpp_lib
from ._timeseries import iccf_reverberation as iccf_reverberation
from ._timeseries import mandel_agol as mandel_agol
from ._timeseries import multiband_ls as multiband_ls
from ._timeseries import pdm_aov as pdm_aov
from ._timeseries import starry_occult as starry_occult
from ._timeseries import tls_search as tls_search
