"""Batched astronomy routines and lazy numerical modules."""

from importlib import import_module
from types import ModuleType

from ._common import Result, RunInfo
from ._core_imaging import forced_psf_photometry, shift_and_stack_fp32
from ._core_spectral import batched_template_chi2
from .events import batched_occultation_filter
from .period import batched_bls, batched_lomb_scargle

__all__ = [
    "Result",
    "RunInfo",
    "batched_bls",
    "batched_lomb_scargle",
    "batched_occultation_filter",
    "batched_template_chi2",
    "forced_psf_photometry",
    "shift_and_stack_fp32",
]

__version__ = "4.2.0"
MODULES = (
    "timeseries",
    "spatial",
    "imaging",
    "coronagraph",
    "spectral",
    "inference",
    "firewall",
    "primitives",
    "galactic_dynamics",
    "galactic_dust",
    "statistics",
    "clustering",
    "solarsys",
    "radiative_transfer",
    "simd",
    "io",
    "cosmology",
    "nbody",
    "gw",
    "radio",
    "lensing",
    "astrometry",
    "xray_events",
    "pulsar_timing",
    "pulsar",
    "neutrino",
    "blendsolve",
    "spectral_cube",
)


def load(name: str) -> ModuleType:
    """Return a public accelerator module by short name."""
    if name not in MODULES:
        raise KeyError(f"Unknown accelerator {name!r}. Choose from {MODULES}")
    return import_module(f".{name}", __name__)


def __getattr__(name: str) -> ModuleType:
    if name in MODULES:
        return load(name)
    raise AttributeError(name)


__all__ += ["load", *MODULES]
