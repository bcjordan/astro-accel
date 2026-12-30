"""Runtime-selected scalar, AVX2 and AVX-512 entry points."""

from functools import cache

from ._kernels.simd.ffmpeg_simd_kernels import (
    available,
    dedisperse,
    lacosmic_reject,
    lomb_scargle_exact,
    rolling_sky_threshold,
    select,
    xray_blocks,
)
from .checkasm import checkasm

__all__ = [
    "available",
    "select",
    "rolling_sky_threshold",
    "dedisperse",
    "lacosmic_reject",
    "xray_blocks",
    "lomb_scargle_exact",
    "checkasm",
]


@cache
def _cpu_kernel(name):
    """A compiler without multi-ISA support can still build the original CPU implementation."""
    import subprocess

    try:
        available()
    except (OSError, subprocess.SubprocessError, RuntimeError):
        return None
    return globals()[name]
