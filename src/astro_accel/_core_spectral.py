"""Weighted spectral template selection with one nonnegative amplitude."""

import numpy as np
from numpy.typing import ArrayLike

from ._common import Backend, Values, array_module, kernel, measure, real


@measure
def batched_template_chi2(
    flux: ArrayLike,
    ivar: ArrayLike,
    templates: ArrayLike,
    *,
    backend: Backend = "cpu",
    compute_hash: bool = False,
    return_device: bool = False,
) -> Values:
    """Fit each spectrum to every template. Zero inverse variance masks a band.

    Return the first minimizing template index, its amplitude and weighted
    residual sum of squares. A template with zero weighted norm has scale zero.
    """
    xp = array_module(backend)
    f, w, t = (real(v, 2, xp=xp) for v in (flux, ivar, templates))
    n, bands = f.shape
    if (
        w.shape != f.shape
        or t.shape[1] != bands
        or (w < 0).any()
        or not w.any(axis=1).all()
    ):
        raise ValueError(
            "expected matching bands and some positive weight per spectrum"
        )
    if max(n, bands, len(t)) >= 2**31:
        raise ValueError("split the template fit")
    index = xp.zeros(n, "i4")
    scale = xp.zeros(n, "d")
    chi2 = xp.full(n, np.inf, "d")
    if xp is not np:
        kernel("fit_templates")(
            ((n + 127) // 128,),
            (128,),
            (
                *map(xp.asarray, (f, w, t)),
                *map(np.int32, (n, bands, len(t))),
                index,
                scale,
                chi2,
            ),
        )
    else:
        # Stream templates. Keep only one candidate per object in memory.
        def ordered_sum(a: np.ndarray) -> np.ndarray:
            return a.cumsum(axis=1)[:, -1]

        for i, row in enumerate(t):
            num = ordered_sum((w * f) * row)
            den = ordered_sum((w * row) * row)
            amp = np.divide(np.maximum(0.0, num), den, out=np.zeros(n), where=den > 0)
            delta = f - amp[:, None] * row
            cost = ordered_sum((w * delta) * delta)
            take = cost < chi2
            index[take], scale[take], chi2[take] = i, amp[take], cost[take]
    return {"template": index, "scale": scale, "chi2": chi2}
