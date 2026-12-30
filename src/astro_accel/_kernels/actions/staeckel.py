"""Arrays use (R,vR,vT,z,vz) in units of 8 kpc and 220 km/s."""

import ctypes as ct

import numpy as np
from scipy.special import roots_legendre

from ..build import native_library


def prepare(q):
    from galpy import potential as p

    q = np.ascontiguousarray(q, dtype=float)
    if (
        q.ndim != 2
        or q.shape[1] != 5
        or not np.isfinite(q).all()
        or np.any(q[:, 0] <= 0)
    ):
        raise ValueError("expected finite (N,5), R>0")
    R = q[:, 0]
    z = np.where(q[:, 3] == 0, 1e-4, q[:, 3])

    def ev(f):
        return f(p.MWPotential2014, R, z, use_physical=False)

    D = (
        z * z
        - R * R
        + (
            3 * R * ev(p.evaluatezforces)
            - 3 * z * ev(p.evaluateRforces)
            + R * z * (ev(getattr(p, "evaluateR" + "2derivs")) - ev(p.evaluatez2derivs))
        )
        / ev(p.evaluateRzderivs)
    )
    if not (np.isfinite(D) & (D > 0)).all():
        raise ValueError("no real prolate focus")
    return np.column_stack((q, D))


def weights(n):
    t, w = roots_legendre(n)
    return np.column_stack(
        ((1 + np.sin(np.pi * t / 2)) / 2, w * np.pi / 4 * np.cos(np.pi * t / 2))
    )


def actions(prepared, gpu=False, workers=None, order=64, logradial=False):
    """Call on prepared rows of bound orbits with nonzero angular momentum."""
    q = np.ascontiguousarray(prepared, dtype=float)
    if (
        q.ndim != 2
        or q.shape[1] != 6
        or not len(q)
        or not np.isfinite(q).all()
        or np.any(q[:, 5] <= 0)
        or np.any(q[:, 0] <= 0)
        or np.any(q[:, 2] == 0)
    ):
        raise ValueError("invalid prepared input")
    w = weights(order)
    out = np.empty((len(q), 3))
    lib = native_library(
        __file__,
        "actions.cu" if gpu else "actions.cpp",
        gpu,
        ("-DLOGRADIAL",) if logradial else (),
    )
    f = lib.batch
    f.argtypes = [ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int] * 2
    workers = workers or (128 if gpu else 4)
    if not 1 <= workers <= 1024:
        raise ValueError("invalid thread count")
    err = f(len(q), q.ctypes.data, out.ctypes.data, w.ctypes.data, order, workers)
    if err:
        raise RuntimeError(err)
    return out
