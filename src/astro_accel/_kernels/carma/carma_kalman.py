"""Stationary zero-mean CARMA(p,q) likelihood and one-step predictions.

Use pole rows (M,p) and ascending real MA coefficient rows (M,q+1).
The driving Wiener process has unit variance per unit time. Fold its
standard deviation into the MA coefficients. Times and errors are observed
epochs and 1-sigma errors, respectively. No fitted mean or extra jitter.
"""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..._dispatch import avx2_flag

HERE = Path(__file__).resolve().parent


@lru_cache(None)
def _cpu():
    with tempfile.TemporaryDirectory() as tmp:
        lib = tmp + "/scan.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                avx2_flag(),
                "-mfma",
                "-fopenmp",
                str(HERE / "native.cpp"),
                "-lmvec",
                "-o",
                lib,
            ],
            check=True,
            timeout=60,
        )
        f = ct.CDLL(lib).run
        f.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 5
        return f


@lru_cache(None)
def _gpu(p, k):
    import cupy as cp

    src = (
        (HERE / "device.cu")
        .read_text()
        .replace('#include "filter.h"', (HERE / "filter.h").read_text())
    )
    return cp.RawKernel(
        src, "run", options=("--std=c++17", f"-DORDER={p}", f"-DPAIRS={k}")
    )


def _companion(r, b):
    from scipy.linalg import solve_continuous_lyapunov

    p = len(r)
    a = np.eye(p, k=1)
    a[-1] = -np.poly(r)[1:][::-1].real
    w = np.zeros_like(a)
    w[-1, -1] = 1.0
    v = solve_continuous_lyapunov(a, -w)
    return a, w, (v + v.T) * 0.5


def _transitions(systems, t, m):
    from scipy.linalg import expm

    p = len(systems[0][0])
    # Exceptional close poles only. Cache exact increments across common grids.
    dt, ind = np.unique(np.diff(t, axis=1, prepend=t[:, :1]), return_inverse=True)
    table = np.empty((len(dt), 2, p, p, m))
    for j, (a, w, v) in enumerate(systems):
        small = dt * np.linalg.norm(a, np.inf) < 0.5
        block = np.block([[a, w], [w * 0, -a.T]])
        for i, d in enumerate(dt):
            if small[i]:
                z = expm(block * d)
                f = z[:p, :p]
                q = z[:p, p:] @ f.T
            else:
                f = expm(a * d)
                q = v - f @ v @ f.T
            table[i, 0, :, :, j] = f
            table[i, 1, :, :, j] = (q + q.T) * 0.5
    table[..., len(systems) :] = table[..., :1]
    return np.ascontiguousarray(table[ind.reshape(t.shape)])


def _modes(r, b, k):
    # E[X_i X_j] for X_i = integral exp(r_i u) dW; no conjugation here.
    m, p = r.shape
    v = -1 / (r[:, :, None] + r[:, None, :])
    diff = r[:, :, None] - r[:, None, :] + np.eye(p)
    w = sum(c[:, None] * r**i for i, c in enumerate(b.T)) / diff.prod(axis=2)
    u = np.eye(p, dtype=complex)
    h = w.real.copy()
    rate = r.real.copy()
    for i in range(0, 2 * k, 2):
        u[i : i + 2, i : i + 2] = [[0.5, 0.5], [-0.5j, 0.5j]]
        h[:, i] = 2 * w[:, i].real
        h[:, i + 1] = -2 * w[:, i].imag
        rate[:, i + 1] = r[:, i].imag
    return rate, h, (u @ v @ u.T).real


class Bank:
    """Reusable model bank. V and H are in real eigenmode or companion coordinates."""

    def __init__(self, roots, ma):
        if np.iscomplexobj(ma):
            raise ValueError("MA must be real")
        r = np.atleast_2d(np.asarray(roots, complex))
        b = np.atleast_2d(np.asarray(ma, float))
        if (
            r.ndim != 2
            or b.ndim != 2
            or not 1 <= r.shape[1] <= 4
            or not 1 <= b.shape[1] <= r.shape[1]
            or not len(b)
            or len(b) != len(r)
        ):
            raise ValueError("expected (models,p), (models,q+1), 0<=q<p<=4")
        if not np.isfinite(b).all() or not np.isfinite(r).all() or np.any(r.real >= 0):
            raise ValueError("finite parameters and stable poles required")
        m, p = r.shape
        self.V = np.empty((m, p, p))
        self.H = np.zeros((m, p))
        self.groups = []
        # Canonical complex pairs followed by real poles in input order.
        positive = r.imag > 0
        negative = r.imag < 0
        pairs = positive.sum(axis=1)
        pos = np.sort(np.where(positive, r, np.inf), axis=1)
        neg = np.sort(np.where(negative, r.conj(), np.inf), axis=1)
        if not np.array_equal(pos, neg):
            raise ValueError("complex poles require conjugate partners")
        close = np.zeros(m, dtype=bool)
        for i in range(p):
            for j in range(i):
                close |= abs(r[:, i] - r[:, j]) <= 0.002 * np.maximum(
                    abs(r[:, i]), abs(r[:, j])
                )
        # Close poles take the companion path, irrespective of pair count.
        kinds = np.where(close, -1, pairs)
        canonical = np.empty_like(r)
        for k in np.unique(pairs):
            idx = np.flatnonzero(pairs == k)
            canonical[idx, : 2 * k : 2] = pos[idx, :k]
            canonical[idx, 1 : 2 * k : 2] = pos[idx, :k].conj()
            real = r[idx]
            canonical[idx, 2 * k :] = real[real.imag == 0].reshape(len(idx), p - 2 * k)
        for k in np.unique(kinds):
            k = int(k)
            idx = np.flatnonzero(kinds == k)
            rr = canonical[idx]
            systems = []
            if k < 0:
                systems = [_companion(canonical[j], b[j]) for j in idx]
                rate = rr.real
                self.H[idx, : b.shape[1]] = b[idx]
                self.V[idx] = [s[2] for s in systems]
            else:
                rate, self.H[idx], self.V[idx] = _modes(rr, b[idx], k)
            pack = np.column_stack(
                (rate, self.H[idx], self.V[idx].reshape(len(idx), -1))
            )
            if not np.isfinite(pack).all():
                raise FloatingPointError("ill-conditioned model")
            buf = np.ascontiguousarray(
                np.pad(pack.T, ((0, 0), (0, -len(idx) % 4)), mode="edge")
            )
            self.groups.append((idx, k, buf, systems))

    def evaluate(self, t, y, dy, *, backend="cpu", predict=False):
        """Return (curves,models) logL. With predict=True also return
        observed-minus-predicted residual and variance (curves,models,epochs).
        A single time grid or error vector may be shared across curves."""
        if backend not in ("cpu", "cuda"):
            raise ValueError("expected cpu or cuda")
        if any(np.iscomplexobj(z) for z in (t, y, dy)):
            raise ValueError("real observations required")
        t, y, dy = np.broadcast_arrays(
            *[np.atleast_2d(np.asarray(z, float)) for z in (t, y, dy)]
        )
        if (
            t.ndim != 2
            or not t.size
            or np.any(np.diff(t, axis=1) < 0)
            or np.any(dy <= 0)
        ):
            raise ValueError("need sorted epochs and positive errors")
        x = np.ascontiguousarray(np.stack((t, y, dy), axis=1))
        if not np.isfinite(x).all():
            raise ValueError("nonfinite data")
        c, n = t.shape
        count, p = self.H.shape
        if c > 65535 or n > 2**29 or count > 2**25:
            raise ValueError("split large batches")
        ll = np.empty((c, count))
        if predict:
            stats = np.empty((c, count, n, 2))
        for idx, k, pack, systems in self.groups:
            m = pack.shape[1]
            tab = _transitions(systems, t, m) if systems else None
            shape = (c, n, 2, m)
            if backend == "cpu":
                z = np.empty((c, m))
                pred = np.empty(shape) if predict else None
                if _cpu()(
                    p,
                    k,
                    n,
                    m,
                    c,
                    *[
                        a.ctypes.data if a is not None else None
                        for a in (x, pack, tab, z, pred)
                    ],
                ):
                    raise RuntimeError("unsupported specialization")
            else:
                import cupy as cp

                z = cp.empty((c, m), dtype=cp.float64)
                pred = cp.empty(shape, dtype=cp.float64) if predict else np.uint64(0)
                args = (
                    np.int32(n),
                    np.int32(m),
                    cp.asarray(x),
                    cp.asarray(pack),
                    cp.asarray(tab) if systems else np.uint64(0),
                    z,
                    pred,
                )
                _gpu(p, k)(((m + 127) // 128, c), (128,), args)
                z = z.get()
                if predict:
                    pred = pred.get()
            ll[:, idx] = z[:, : len(idx)]
            if predict:
                stats[:, idx] = pred[..., : len(idx)].transpose(0, 3, 1, 2)
        if not np.isfinite(ll).all() or (
            predict and (not np.isfinite(stats).all() or np.any(stats[..., 1] <= 0))
        ):
            raise FloatingPointError("invalid innovation likelihood or variance")
        return (ll, stats[..., 0], stats[..., 1]) if predict else ll


@lru_cache(maxsize=8)
def _packed_bank(rshape, roots, bshape, ma):
    return Bank(
        np.frombuffer(roots, complex).reshape(rshape),
        np.frombuffer(ma, float).reshape(bshape),
    )


CarmaBank = Bank


def carma_kalman(t, y, dy, roots, ma, *, backend="cpu", predict=False):
    """Evaluate a model grid. Use CarmaBank.evaluate for explicit reuse."""
    if np.iscomplexobj(ma):
        raise ValueError("MA must be real")
    r, b = np.asarray(roots, complex), np.asarray(ma, float)
    # Byte keys preserve signed zeros and invalidate on in-place edits.
    # Avoid retaining large one-off banks.
    if r.nbytes + b.nbytes <= 2**20:
        bank = _packed_bank(r.shape, r.tobytes(), b.shape, b.tobytes())
    else:
        bank = Bank(r, b)
    return bank.evaluate(t, y, dy, backend=backend, predict=predict)
