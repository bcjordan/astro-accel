import ctypes as ct

import numpy as np

from ..build import build


def evaluate(
    t,
    y,
    err,
    geometry,
    ld,
    width,
    threads=1,
    share=True,
    emit=False,
    single=False,
    reference=None,
):
    """Return chi2[G,L], optional flux[G,L,N]. Relative t and exposure width
    in same units. Geometry rows (p,b,epoch,speed), LD rows (u1,u2)."""
    dtype = np.float32 if single else np.float64
    t, y, err, geo, ld = arrays = [
        np.ascontiguousarray(a, dtype) for a in (t, y, err, geometry, ld)
    ]
    n, g, l = len(t), len(geo), len(ld)
    if (
        not all(a.shape == (n,) for a in arrays[:3])
        or geo.shape != (g, 4)
        or ld.shape != (l, 2)
        or min(n, g, l, threads) < 1
        or max(n, g * l, 4 * g, 3 * l, threads) >= 2**31
        or not all(np.isfinite(a).all() for a in arrays)
        or np.any(err <= 0)
        or np.any(geo[:, 0] < 0)
        or np.any(1 - ld[:, 0] / 3 - ld[:, 1] / 6 <= 0)
        or not np.isfinite(width)
        or width < 0
    ):
        raise ValueError("Invalid transit inputs")
    if reference is not None:
        return reference(t, y, err, geo, ld, width)
    lib = build(__file__)
    for fn, scalar in [(lib.run64, ct.c_double), (lib.run32, ct.c_float)]:
        fn.argtypes = [ct.c_int] * 6 + [scalar] + [ct.c_void_p] * 7
        fn.restype = None

    chi = np.empty((g, l), dtype)
    flux = np.empty((g, l, n) if emit else 0, dtype)
    args = [t, y, err, geo.T.copy(), ld.T.copy(), chi, flux]
    (lib.run32 if single else lib.run64)(
        n,
        g,
        l,
        threads,
        int(bool(share)),
        int(bool(emit)),
        width,
        *(a.ctypes.data for a in args),
    )
    return chi, flux
