"""Unweighted spherical spin pairs. Angles in radians, distances in Mpc."""

import ctypes
import subprocess
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag

ROOT = Path(__file__).resolve().parent


def catalog(ra, dec, g, patch, pop=-1, chi=0, da=0):
    a, b = np.cos(ra), np.sin(ra)
    c, d = np.cos(dec), np.sin(dec)
    v = np.empty((len(a), 16))
    v[:, :11] = np.stack(
        [a * c, b * c, d, b, -a, 0 * a, -a * d, -b * d, c, g.real, g.imag], 1
    )
    v[:, 11:] = np.stack(np.broadcast_arrays(patch, pop, chi, da, np.arange(len(a))), 1)
    return v


def boundaries(v, edges, mode):
    angles = np.asarray(edges, float)
    if mode == 2:
        angles = angles / np.where(v[:, 12:13] == 0, v[:, 14:15], 1e30)
    if not (np.all(np.diff(angles) > 0) and angles.min() > 0 and angles.max() < np.pi):
        raise ValueError("invalid separations")
    return np.ascontiguousarray((2 * np.sin(angles / 2)) ** 2)


def tiles(v, r, mode):
    # Encode integer 3D cells in a collision-free mixed radix hash.
    base = int(2 / r) + 5
    if base > 2000000:
        raise ValueError("cell keys would overflow")
    stride = np.array([base**2, base, 1])
    key = (np.floor((v[:, :3] + 1) / r).astype(np.int64) + 1) @ stride
    order = key.argsort()
    keys, start, count = np.unique(key[order], return_index=True, return_counts=True)
    rows = []
    for off in np.asarray(list(product(range(-1, 2), repeat=3))) @ stride:
        if not mode and off < 0:
            continue
        j = np.searchsorted(keys, keys + off).clip(max=len(keys) - 1)
        i = np.flatnonzero(keys[j] == keys + off)
        j = j[i]
        rows.append(
            np.stack([start[i], start[i] + count[i], start[j], start[j] + count[j]], 1)
        )
    return v[order], np.ascontiguousarray(np.concatenate(rows), np.int32)


@cache
def backend(name):
    if name == "gpu":
        import cupy as cp

        return cp.RawKernel(
            (ROOT / "spin.cu").read_text(),
            "spin",
            options=("--fmad=false", "--std=c++17"),
        )
    if name != "cpu":
        raise ValueError(name)
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        lib = tmp + "/spin.so"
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
                str(ROOT / "spin.cpp"),
                "-o",
                lib,
            ],
            check=True,
        )
        f = ctypes.CDLL(lib).spin
        f.restype = None
        return f


def finish(count, s, mode):
    # Each incident pair is subtracted once from each affected replicate.
    s[1:] = s[0] - s[1:]
    n = [3, 2, 1][mode]
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.asarray(s[:, :, 1 : n + 1] / s[:, :, :1], float) * (
            1000 if mode == 2 else 1
        )
    jk = means[1:].reshape(len(s) - 1, -1)
    delta = jk - jk.mean(0)
    cov = delta.T @ delta * ((len(jk) - 1) / len(jk))
    return count, means[0], np.sqrt(cov.diagonal()).reshape(means[0].shape), cov


def correlate(v, edges, mode=0, device="cpu", threads=4, cell_factor=1.0, prune=False):
    """Modes 0 GG, 1 NG, 2 DeltaSigma. Return counts, means, errors, bin-major covariance."""
    v = np.ascontiguousarray(v, float)
    if (
        v.ndim != 2
        or v.shape[1] != 16
        or not np.isfinite(v).all()
        or mode not in (0, 1, 2)
    ):
        raise ValueError("invalid catalog or mode")
    if (
        not np.array_equal(np.unique(v[:, 11]), np.arange(v[:, 11].max() + 1))
        or v[:, 11].max() < 1
    ):
        raise ValueError("need consecutive patch IDs from zero")
    if threads < 1 or np.max(np.hypot(v[:, 9], v[:, 10])) > 2:
        raise ValueError("input bounds")
    if not 1 <= cell_factor <= 4:
        raise ValueError("cell factor out of range")
    patches = int(v[:, 11].max()) + 1
    if prune and mode:
        v = v[(v[:, 12] == 0) | (v[:, 12] == 1)]
    if mode == 2:
        v = v.copy()
        v[:, 15] = np.arange(len(v))
        if not (
            0 < v[v[:, 12] == 0, 13].max() < v[v[:, 12] == 1, 13].min()
            and v[:, 14].max() < 5000
        ):
            raise ValueError("require separated distance ranges")
    e = boundaries(v, edges, mode)
    a, t = tiles(v, cell_factor * np.sqrt(e.max()) * (1 + 1e-12), mode)
    nb = len(edges) - 1
    h = np.zeros((patches + 1, nb, 13), np.int64)
    f = backend(device)
    if device == "cpu":
        ptr = lambda x: ctypes.c_void_p(x.ctypes.data)
        f(ptr(a), ptr(t), len(t), ptr(e), nb, mode, ptr(h), h.size, threads)
    else:
        import cupy as cp

        out = cp.asarray(h)
        f(
            (len(t),),
            (128,),
            (
                cp.asarray(a),
                cp.asarray(t),
                np.int32(len(t)),
                cp.asarray(e),
                np.int32(nb),
                np.int32(mode),
                out,
            ),
        )
        h = out.get()
    if h[0, :, 0].max() >= 2**30:
        raise OverflowError("limb capacity")
    s = (
        h[:, :, 1::3].astype(np.longdouble)
        + h[:, :, 2::3] * np.longdouble(2**-32)
        + h[:, :, 3::3] * np.longdouble(2**-64)
    )
    return finish(h[0, :, 0], s / 2**26, mode)
