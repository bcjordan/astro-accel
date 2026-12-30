"""Five-period point-source profiles and reproducible sky scrambles."""

import ctypes as ct
import operator
from functools import wraps
from threading import RLock

import numpy as np

from ..._dispatch import use_gpu
from ..build import native_library


def _array(value, shape):
    a = np.ascontiguousarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite array of shape {shape}")
    return a


def _locked(fn):
    @wraps(fn)
    def call(self, *args, **kwargs):
        with self._lock:
            if not self.handle:
                raise RuntimeError("Catalog is closed")
            return fn(self, *args, **kwargs)

    return call


class IceCubeStack:
    """Reusable catalog with five detector periods. Close after use, or use with."""

    handle = None

    def __init__(self, data, *, backend="cpu"):
        self._lock = RLock()
        gpu = use_gpu(backend)
        n = np.size(data["ra_rad"])
        g = np.size(data["gamma_grid"])
        if not 0 < n < 2**31 // 128 or not 1 <= g <= 32:
            raise ValueError("Invalid event or spectral grid size")
        self.n_events, self.n_gamma = n, g
        self.gamma_grid = _array(data["gamma_grid"], (g,)).copy()
        ra, dec, sig, period, b = (
            _array(data[key], (n,))
            for key in ("ra_rad", "dec_rad", "sigma_rad", "period", "b_spat")
        )
        er = _array(data["e_ratio"], (n, g))
        if np.any(period != np.floor(period)) or np.any((period < 0) | (period >= 5)):
            raise ValueError("Period indices must be integers in [0,4]")
        per = period.astype(np.int32)
        counts = np.bincount(per, minlength=5).astype(np.int64)
        if np.any(counts == 0) or not np.array_equal(
            counts, data.get("period_counts", counts)
        ):
            raise ValueError("Expected five nonempty periods with consistent counts")
        self._counts = counts
        if (
            np.any(abs(dec) > np.pi / 2)
            or np.any(sig <= 0)
            or np.any(b <= 0)
            or np.any(er < 0)
        ):
            raise ValueError(
                "Invalid declinations, angular errors, background or energy ratios"
            )
        lib = native_library(
            __file__,
            "icecube_stack_gpu.cu" if gpu else "icecube_stack_cpu.cpp",
            gpu=gpu,
        )
        prefix = "ic_gpu" if gpu else "ic_cpu"
        ptr, i, d = ct.c_void_p, ct.c_int, ct.c_double

        def bind(name, args, result=None):
            fn = getattr(lib, prefix + "_" + name)
            fn.argtypes = args
            fn.restype = result
            return fn

        create = bind("create_catalog", [i, i] + [ptr] * 7, ptr)
        self._destroy = bind("destroy_catalog", [ptr])
        self._eval = bind("eval_stack_profile", [ptr, i] + [ptr] * 4 + [i] + [ptr] * 6)
        trial = [i, ct.c_uint64, ptr, ptr, ptr]
        self._single = bind("scramble_trials_single", [ptr, d, d, ptr] + trial)
        self._stack = bind("scramble_trials_stack", [ptr, i] + [ptr] * 4 + trial)
        self.handle = create(
            n, g, *(a.ctypes.data for a in (ra, dec, sig, per, b, er, counts))
        )
        if not self.handle:
            raise RuntimeError("Catalog initialization failed")

    def close(self):
        with self._lock:
            if self.handle:
                self._destroy(self.handle)
                self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        if self.handle:
            self.close()

    def _sources(self, src_ra, src_dec, f_k, w_tilde):
        m = np.size(src_ra)
        if not 1 <= m <= 128:
            raise ValueError("Expected 1 to 128 sources")
        ra = _array(src_ra, (m,)) % (2 * np.pi)
        dec = _array(src_dec, (m,))
        f = _array(f_k, (5, self.n_gamma))
        w = _array(w_tilde, (5, m, self.n_gamma))
        if (
            np.any(abs(dec) > np.pi / 2)
            or np.any(f < 0)
            or np.any(w < 0)
            or not np.allclose(f.sum(0), 1, rtol=0, atol=1e-12)
            or not np.allclose(w.sum(1), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError(
                "Expected physical declinations and normalized period and source weights"
            )
        return ra, dec, f, w

    @_locked
    def eval_stack_profile(self, src_ra, src_dec, f_k, w_tilde, ns_grid=None):
        """Return the TS grid, per-index optima and global best fit. Angles in radians."""
        ra, dec, f, w = self._sources(src_ra, src_dec, f_k, w_tilde)
        ns = _array(
            [] if ns_grid is None else ns_grid,
            (0 if ns_grid is None else np.size(ns_grid),),
        )
        if len(ns) and (
            ns.size * self.n_gamma >= 2**31
            or ns.min() < 0
            or ns.max() > 500
            or np.any(ns.max() * f > 0.5 * self._counts[:, None])
        ):
            raise ValueError("Signal grid outside the mixture domain")
        grid = np.empty((self.n_gamma, len(ns)))
        ts = np.empty(self.n_gamma)
        counts = np.empty_like(ts)
        best = np.full(3, np.nan)
        matched = ct.c_int()
        self._eval(
            self.handle,
            len(ra),
            ra.ctypes.data,
            dec.ctypes.data,
            f.ctypes.data,
            w.ctypes.data,
            len(ns),
            ns.ctypes.data,
            grid.ctypes.data,
            ts.ctypes.data,
            counts.ctypes.data,
            best.ctypes.data,
            ct.byref(matched),
        )
        if not all(np.isfinite(a).all() for a in (best, ts, counts, grid)):
            raise RuntimeError("Profile evaluation failed")
        idx = int(best[2])
        return dict(
            ts_best=float(best[0]),
            ns_best=float(best[1]),
            gamma_best=float(self.gamma_grid[idx]),
            gamma_idx=idx,
            opt_ts_per_g=ts,
            opt_ns_per_g=counts,
            ts_grid=grid if len(ns) else None,
            n_matched=matched.value,
        )

    def _trials(self, fn, args, n_trials, seed):
        n = operator.index(n_trials)
        if not 0 < n < 2**31 - 512:
            raise ValueError("Invalid trial count")
        ts = np.full(n, np.nan)
        ns = np.full(n, np.nan)
        idx = np.full(n, -1, np.int32)
        fn(
            self.handle,
            *args,
            n,
            operator.index(seed),
            ts.ctypes.data,
            ns.ctypes.data,
            idx.ctypes.data,
        )
        if (
            not np.isfinite(ts).all()
            or not np.isfinite(ns).all()
            or np.any((idx < 0) | (idx >= self.n_gamma))
        ):
            raise RuntimeError("Scramble evaluation failed")
        return dict(ts=ts, ns=ns, gamma_idx=idx)

    @_locked
    def scramble_trials_single(self, src_ra, src_dec, f_k, n_trials, seed=4105):
        """Return best TS, signal counts and spectral indices for each scrambled sky."""
        ra, dec, f, _ = self._sources(
            [src_ra], [src_dec], f_k, np.ones((5, 1, self.n_gamma))
        )
        return self._trials(
            self._single, (ra[0], dec[0], f.ctypes.data), n_trials, seed
        )

    @_locked
    def scramble_trials_stack(self, src_ra, src_dec, f_k, w_tilde, n_trials, seed=4105):
        """Scramble one catalog against a weighted source stack."""
        ra, dec, f, w = self._sources(src_ra, src_dec, f_k, w_tilde)
        return self._trials(
            self._stack,
            (len(ra), ra.ctypes.data, dec.ctypes.data, f.ctypes.data, w.ctypes.data),
            n_trials,
            seed,
        )


def icecube_stack(data, *, backend="cpu"):
    """Prepare a catalog for profile likelihood and deterministic scramble calls."""
    return IceCubeStack(data, backend=backend)
