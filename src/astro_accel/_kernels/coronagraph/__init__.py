"""Matched-filter stacks for polar and Cartesian coronagraph images."""

import operator

import numpy as np

from ..._common import real
from .._arrays import accelerator, launch
from .arc import ccor1_expanding_arc as ccor1_expanding_arc
from .arc import ccor1_expanding_arc_cuda as ccor1_expanding_arc_cuda


def _planes(psi, phi):
    psi, phi = real(psi, 3), real(phi, 3)
    if psi.shape != phi.shape or min(psi.shape[1:]) < 2 or max(psi.shape) >= 2**30:
        raise ValueError(
            "expected matching (time, height, width) arrays with at least 2 by 2 pixels"
        )
    if phi.min() < 0:
        raise ValueError("weights must be nonnegative")
    return psi, phi


def coronagraph_kepler_stack(psi, phi, offsets, *, min_valid=8, backend="auto"):
    """Stack weighted frames on projected tracks with bilinear interpolation.

    offsets[k,t] is (dx, dy) in pixels added to each output position. Return
    raw SNR, SNR after dropping the two largest numerators, valid count, and
    the smaller half-stack SNR, each shaped (tracks, height, width).
    """
    psi, phi = _planes(psi, phi)
    offsets = real(offsets, 3)
    t, h, w = psi.shape
    k = len(offsets)
    min_valid = operator.index(min_valid)
    if offsets.shape != (k, t, 2) or k > 65535 or h > 65535 * 8:
        raise ValueError("expected (K, time, 2) offsets within launch limits")
    if not 1 <= min_valid <= t:
        raise ValueError("min_valid must lie between 1 and the number of frames")
    out = tuple(
        np.empty((k, h, w), dt) for dt in (np.float64, np.float64, np.int32, np.float64)
    )
    launch(
        __file__,
        "kepler_stack",
        "coronagraph_kepler_stack_full_fp64",
        (psi, phi, offsets),
        out,
        (k, t, h, w, min_valid),
        ((w + 31) // 32, (h + 7) // 8, k),
        (32, 8, 1),
        accelerator(backend),
    )
    return dict(zip(("raw", "trim2", "nvalid", "halfmin"), out, strict=True))
