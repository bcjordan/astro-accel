"""Detector-space weighted cubic sky fitter. See kelson_sky_bspline for API."""

import ctypes as ct
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag

ROOT = Path(__file__).resolve().parent


@lru_cache(None)
def _native():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "sky.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fopenmp",
                avx2_flag(),
                "-shared",
                "-fPIC",
                str(ROOT / "native.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        run = ct.CDLL(str(lib)).fit
    run.argtypes = [ct.c_int] * 6 + [ct.c_double] * 2 + [ct.c_void_p] * 3
    run.restype = ct.c_int
    return run


@lru_cache(None)
def _cuda(device):
    import cupy as cp

    module = cp.RawModule(
        code=(ROOT / "gpu.cu").read_text(), options=("--std=c++17", "--fmad=false")
    )
    return [
        module.get_function(name)
        for name in (
            "prepare",
            "assemble",
            "eliminate",
            "reduce_nodes",
            "reverse_nodes",
            "evaluate",
        )
    ]


def _device(data, spans, passes, sigma, ridge, fixed):
    import cupy as cp

    prep, assemble, elim, reduce, reverse, ev = _cuda(cp.cuda.Device().id)
    batch, _, p = data.shape
    m = (spans + 6) // 4
    nodes = batch * m
    count = batch * p
    d = cp.asarray(data)
    sky = cp.empty((batch, p), dtype="d")
    mask = cp.zeros((batch, p), dtype="B")
    b = cp.empty((count, 8), dtype="d")
    keys = cp.empty(count, dtype="i")
    sys = cp.zeros((nodes, 136), dtype="d")
    save = cp.empty((nodes, 200), dtype="d")
    sol = cp.empty((nodes, 8), dtype="d")
    grid = ((count + 127) // 128,)
    I = np.int32
    bad = cp.zeros(1, dtype="i")
    prep(grid, (128,), (I(count), I(p), I(spans), d, keys, b, bad))
    if bad.item():
        raise ValueError("invalid samples")
    order = cp.argsort(keys)
    offsets = cp.searchsorted(
        keys[order], cp.arange(batch * spans + 1, dtype="i")
    ).astype("i")
    # Slits converge independently. Freeze a slit after its first unchanged mask.
    active = cp.ones(batch, dtype="i")
    changed = cp.empty_like(active)
    steps = [2**j for j in range(m.bit_length())]
    for it in range(1, passes + 2):
        changed.fill(0)
        sys.fill(0)
        assemble(
            (nodes,),
            (96,),
            (
                I(nodes),
                I(m),
                I(p),
                I(spans),
                float(ridge),
                d,
                b,
                order,
                offsets,
                mask,
                sys,
                active,
            ),
        )
        for step in steps:
            width = (m + step) // (2 * step)
            elim(
                ((width * batch + 3) // 4,),
                (128,),
                (I(nodes), I(m), I(step), sys, save, active),
            )
            n = m // (2 * step)
            if n:
                reduce(
                    (n * batch,), (160,), (I(nodes), I(m), I(step), sys, save, active)
                )
        for step in reversed(steps):
            width = (m + step) // (2 * step)
            reverse(
                ((width * batch + 3) // 4,),
                (128,),
                (I(nodes), I(m), I(step), save, sol, active),
            )
        ev(
            grid,
            (128,),
            (
                I(count),
                I(p),
                I(m),
                I(it if it <= passes else 0),
                float(sigma),
                d,
                b,
                sol,
                sky,
                mask,
                changed,
                active,
            ),
        )
        if not fixed and it <= passes:
            if not changed.any():
                break
            active, changed = changed, active
    return sky.get(), mask.get()


def _reference(
    data, spans, passes, sigma, ridge, dtype=np.float64, condition=None, fixed=False
):
    from scipy.interpolate import BSpline
    from scipy.linalg import cho_solve_banded, cholesky_banded, eig_banded
    from scipy.sparse import csr_matrix

    n = 2 * (spans + 3)
    knots = np.arange(-3, spans + 4)
    sky = np.empty_like(data[:, 0], dtype=dtype)
    mask = np.zeros_like(sky, dtype=np.uint8)
    for s, (x, y, f, w, err) in enumerate(data):
        sp = BSpline.design_matrix(x, knots, 3)
        val = np.stack(
            [sp.data.reshape(-1, 4), sp.data.reshape(-1, 4) * y[:, None]], axis=-1
        )
        idx = (2 * sp.indices[:, None] + np.arange(2)).ravel()
        a = csr_matrix(
            (val.astype(dtype).ravel(), idx, 2 * sp.indptr), shape=(x.size, n)
        )
        for it in range(1, passes + 2):
            wt = np.where(mask[s], 0, w).astype(dtype)
            at = a.multiply(wt[:, None]).T.tocsr()
            gram = at @ a
            rhs = at @ f.astype(dtype, copy=False)
            band = np.zeros((8, n), dtype=dtype, order="F")
            for k in range(8):
                band[k, : n - k] = gram.diagonal(-k)
            band[0] += ridge
            if condition is not None and it == 1:
                ev = eig_banded(band, lower=True, eigvals_only=True)
                condition.append(float(ev[-1] / ev[0]))
            chol = cholesky_banded(band, lower=True)
            sky[s] = a @ cho_solve_banded((chol, True), rhs)
            if it > passes:
                break
            cut = (wt > 0) & (np.abs(f - sky[s]) > sigma * err)
            if not fixed and not np.any(cut):
                break
            mask[s, cut] = it
    return sky, mask


def fit_packed(
    data,
    spans,
    backend="cpu",
    passes=5,
    sigma=5.0,
    ridge=0.01,
    threads=None,
    fixed=False,
):
    """Contiguous B x 5 x N FP64 input [span coordinate, row, flux, weight, error].
    Returns model and uint8 first-rejection iteration (0 means never rejected).
    fixed=True executes every pass even after convergence.
    Masked/padded cells have weight zero and still need finite coordinates.
    """
    data = np.ascontiguousarray(data, dtype=np.float64)
    if data.ndim != 3 or data.shape[1] != 5 or min(data.shape) < 1:
        raise ValueError("expected B x 5 x N")
    batch, _, p = data.shape
    if (
        not isinstance(spans, (int, np.integer))
        or spans < 1
        or max(batch * p * 8, batch * ((int(spans) + 6) // 4) * 400) >= 2**31
    ):
        raise ValueError("invalid size")
    if not (
        isinstance(passes, (int, np.integer))
        and 0 <= passes <= 254
        and ridge > 0
        and sigma > 0
        and np.isfinite(ridge + sigma)
    ):
        raise ValueError("invalid fit controls")
    if backend == "scipy" and (
        not np.isfinite(data).all()
        or data[:, 0].min() < 0
        or data[:, 0].max() >= spans
        or data[:, 3].min() < 0
        or data[:, 4].min() <= 0
    ):
        raise ValueError("invalid samples")
    if backend == "cpu":
        threads = min(
            batch, threads or int(os.getenv("OMP_NUM_THREADS", os.cpu_count() or 1))
        )
        if threads <= 0:
            raise ValueError("threads")
        sky = np.empty((batch, p), "d")
        mask = np.zeros_like(sky, dtype="B")
        status = _native()(
            batch,
            p,
            2 * (spans + 3),
            passes,
            threads,
            int(fixed),
            sigma,
            ridge,
            data.ctypes.data,
            sky.ctypes.data,
            mask.ctypes.data,
        )
        if status < 0:
            raise ValueError("invalid samples")
        if status:
            raise np.linalg.LinAlgError("nonpositive pivot")
    elif backend == "cuda":
        sky, mask = _device(data, spans, passes, sigma, ridge, fixed)
    elif backend == "scipy":
        sky, mask = _reference(data, spans, passes, sigma, ridge, fixed=fixed)
    else:
        raise ValueError("backend")
    if not np.isfinite(sky).all():
        raise np.linalg.LinAlgError("nonfinite model")
    return sky, mask


def kelson_sky_bspline(
    wavelength, y, flux, error, *, spacing=0.5, exclude=False, backend="cpu", **kwargs
):
    """Fit one slit. Supply dispersion coordinates and spacing in matching units,
    normalized spatial coordinates, flux, 1-sigma errors and a boolean exclusion
    mask. Nonfinite samples or nonpositive errors return NaN model. Excluded
    finite pixels are predicted but cannot enter the fit. Returns (sky, first_cut).
    """
    x, y, f, e, skip = np.broadcast_arrays(
        np.asarray(wavelength, float),
        np.asarray(y, float),
        np.asarray(flux, float),
        np.asarray(error, float),
        np.asarray(exclude, bool),
    )
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(f) & np.isfinite(e) & (e > 0)
    if not np.any(ok & ~skip) or spacing <= 0:
        raise ValueError("no data or invalid spacing")
    u = (x[ok] - x[ok].min()) / spacing
    w = np.where(skip[ok], 0, (np.median(e[ok]) / e[ok]) ** 2)
    pred, it = fit_packed(
        np.stack((u, y[ok], f[ok], w, e[ok]))[None], int(u.max()) + 1, backend, **kwargs
    )
    sky = np.full(x.shape, np.nan)
    cuts = np.zeros(x.shape, "B")
    sky[ok] = pred[0]
    cuts[ok] = it[0]
    return sky, cuts
