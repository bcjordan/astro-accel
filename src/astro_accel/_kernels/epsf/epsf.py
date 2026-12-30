"""Spatial ePSF reconstruction and fixed-model stellar photometry."""

import ctypes as ct
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag
from .reference import INNER, TRAIN, L, W, initialize, reference

ROOT = Path(__file__).resolve().parent


@cache
def _native():
    with tempfile.TemporaryDirectory() as d:
        so = Path(d) / "epsf.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                avx2_flag(),
                "-ffp-contract=off",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(ROOT / "kernels.cpp"),
                "-o",
                str(so),
            ],
            check=True,
            timeout=60,
        )
        lib = ct.CDLL(str(so))
    for fun, n in [(lib.fit, 6), (lib.rebuild, 7)]:
        fun.restype = None
        fun.argtypes = [ct.c_int] + [ct.c_void_p] * n + [ct.c_int]
    lib.threads.restype = ct.c_int
    return lib


@cache
def _cuda():
    import cupy as cp

    module = cp.RawModule(
        code=(ROOT / "kernels.cu").read_text(), options=("--std=c++17", "--fmad=false")
    )
    return tuple(module.get_function(k) for k in ["fit", "scatter", "update", "smooth"])


def epsf_build(stamps, xy, *, backend="cpu", model=None):
    """Fit sky-subtracted 9x9 stamps with normalized focal (x,y) in [-1,1].

    With model=None, reconstruct a 4x sampled six-plane grid in basis
    (1,x,y,x²,xy,y²), origin (22,22). Pass a prior result's grid as model
    for fixed-model fitting. State columns are dx,dy (relative to center),
    flux, rejection flag, and normalized residual L2 norm. Trace rows are
    per-step convergence flags followed by cumulative rejection per round.
    Rejected stars retain their last fit. Backends are cpu, cuda and numpy.
    """
    data = np.ascontiguousarray(stamps, float)
    xy = np.ascontiguousarray(xy, float)
    if (
        data.ndim != 3
        or data.shape[1:] != (9, 9)
        or not 0 < len(data) < 2**24
        or xy.shape != (len(data), 2)
    ):
        raise ValueError("require N x 9 x 9 and N x 2 arrays")
    if not np.isfinite(data).all() or not np.isfinite(xy).all() or (abs(xy) > 1).any():
        raise ValueError("nonfinite data or coordinates outside [-1,1]")
    if model is not None:
        model = np.ascontiguousarray(model, float)
        if model.shape != (6, W, W) or not np.isfinite(model).all():
            raise ValueError("invalid grid")
    if backend == "numpy":
        return reference(data, xy, model)
    if backend not in ("cpu", "cuda"):
        raise ValueError("unknown backend")
    gpu = backend == "cuda"
    n = len(data)
    rounds, steps = (TRAIN, INNER) if model is None else (1, 8)
    a, p, s, g, b = initialize(data, xy, np.float64)
    if model is not None:
        g = model
    if gpu:
        import cupy as xp

        fit, scatter, update, smooth = _cuda()
        a, p, s, g, b = map(xp.asarray, (a, p, s, g, b))
        nt = 1
    else:
        xp = np
        lib = _native()
        nt = lib.threads()
    trace = xp.empty((rounds * (steps + 1), n), bool)
    r = xp.empty_like(a)
    if model is None:
        acc = xp.empty((nt, L, 27), float)
        new = xp.empty_like(g)
        tmp = xp.empty_like(g)

    def advance(mode, t):
        arrays = a, p, s, g, r, trace[t]
        if gpu:
            fit((n,), (128,), (*arrays, np.int32(mode)))
        else:
            lib.fit(n, *(v.ctypes.data for v in arrays), mode)

    t = 0
    if model is None:
        advance(2, 0)
    for _ in range(rounds):
        if model is None:
            if gpu:
                acc.fill(0)
                scatter((n,), (96,), (p, s, r, acc))
                update(((L + 127) // 128,), (128,), (acc, g, new))
                blocks = ((6 * L + 127) // 128,)
                smooth(blocks, (128,), (new, tmp, new, np.int32(0)))
                smooth(blocks, (128,), (tmp, g, new, np.int32(1)))
            else:
                lib.rebuild(
                    n, *(v.ctypes.data for v in (p, s, r, g, acc, new, tmp)), nt
                )
            excess = g.sum(axis=(1, 2)) / 16
            excess[0] -= 1
            g -= excess[:, None, None] * b
        for _ in range(steps):
            advance(0, t)
            t += 1
        advance(1, t)
        t += 1
    if gpu:
        g, s, trace, r = map(xp.asnumpy, (g, s, trace, r))
    return dict(grid=g, state=s, trace=trace, residual=r)


def epsf_fit(stamps, xy, grid, *, backend="cpu"):
    """Fit stars without updating the supplied ePSF."""
    if grid is None:
        raise ValueError("supply fitted grid")
    return epsf_build(stamps, xy, backend=backend, model=grid)
