"""Paired weighted H and fixed-profile score. Inputs are already folded in turns."""

import ctypes as ct

import numpy as np

from ._backend import gpu, library, resolve


def moments(p, w):
    x = 2 * np.pi * np.asarray(p, dtype=np.float64)
    return np.array(
        [(np.dot(np.cos(k * x), w), np.dot(np.sin(k * x), w)) for k in range(1, 21)]
    )


def train(p, w):
    """Fit a tapered 20-harmonic profile on independent training data."""
    p, w = _data(p, w)
    if p.ndim != 1 or not w.any():
        raise ValueError("expected one training stream with positive weight")
    v = (moments(p, w) * (1 - np.arange(1, 21)[:, None] / 21)).ravel()
    length = np.linalg.norm(v)
    if length == 0:
        raise ValueError("undefined profile")
    return v / length


def _data(p, w):
    p, w = (np.ascontiguousarray(x, dtype=np.float64) for x in (p, w))
    if (
        p.shape != w.shape
        or not p.size
        or not (p.min() >= 0 and p.max() < 1 and w.min() >= 0 and w.max() <= 1)
    ):
        raise ValueError("expected matching finite phases [0,1) and weights [0,1]")
    return p, w


def checked(p, w, t):
    p, w = _data(p, w)
    t = np.ascontiguousarray(t, dtype=np.float64)
    if (
        p.ndim != 2
        or t.shape != (len(p), 40)
        or not np.isfinite(t).all()
        or (np.sum(w * w, 1) == 0).any()
    ):
        raise ValueError(
            "need (B,N) event arrays with nonzero mass and (B,40) profiles"
        )
    if max(p.shape) > 2**31 - 256 or len(p) > 2**31 // 40 - 1:
        raise ValueError("batch too large")
    return p, w, t


def reference(p, w, t):
    from pint.eventstats import hmw

    p, w, t = checked(p, w, t)
    return np.asarray(
        [
            (hmw(x, y), moments(x, y).ravel() @ z * np.sqrt(2 / (y @ y)))
            for x, y, z in zip(p, w, t)
        ]
    )


class Scorer:
    """Reusable scorer. CUDA uses CuPy NVRTC and returns host FP64 arrays."""

    def __init__(self, cuda=None, workers=1, *, backend="auto"):
        if not isinstance(workers, int) or not 1 <= workers <= 2**31 - 1:
            raise ValueError("positive worker count required")
        if cuda is not None:
            if backend != "auto":
                raise ValueError("specify cuda or backend")
            backend = "cuda" if cuda else "cpu"
        self.workers = workers
        self.backend = resolve("harmonic.cpp", backend)
        self.cuda = self.backend == "cuda"
        if self.backend == "cpu":
            self.fn = library("harmonic.cpp").scores
            self.fn.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 4 + [ct.c_int]
            self.fn.restype = None

    def _device(self, p, w, t, warps, replicas=1):
        import cupy as cp

        if warps not in (1, 2, 4, 8):
            raise ValueError("expected 1,2,4,8 warps")
        out = cp.empty((len(p), 2), dtype=cp.float64)
        fn = gpu("harmonic.cpp").get_function(f"paired{warps}")
        fn(
            (len(p),),
            (32 * warps,),
            (
                np.int32(p.shape[1]),
                np.int32(replicas),
                cp.asarray(p),
                cp.asarray(w),
                cp.asarray(t),
                out,
            ),
        )
        return out.get()

    def resamples(self, p, w, t, warps=4):
        """Share B weights and profiles over R phase realizations (B,R,N)."""
        p = np.ascontiguousarray(p, dtype=np.float64)
        if p.ndim != 3 or not p.size or not (p.min() >= 0 and p.max() < 1):
            raise ValueError("expected (B,R,N) finite phases in [0,1)")
        b, r, n = p.shape
        if b * r > 2**31 - 1:
            raise ValueError("batch too large")
        _, w, t = checked(p[:, 0], w, t)
        if not self.cuda:
            return np.stack([self(p[:, i], w, t) for i in range(r)], axis=1)
        return self._device(p.reshape(-1, n), w, t, warps, r).reshape(b, r, 2)

    def __call__(self, p, w, t, warps=4):
        """Return (B,2) float64 H and signed profile scores."""
        p, w, t = checked(p, w, t)
        if self.cuda:
            return self._device(p, w, t, warps)
        if self.backend == "numpy":
            out = []
            for x, y, z in zip(p, w, t):
                a = moments(x, y)
                scale = 2 / (y @ y)
                h = np.max(np.cumsum((a * a).sum(1)) * scale - 4 * np.arange(20))
                out.append((h, a.ravel() @ z * np.sqrt(scale)))
            return np.asarray(out)
        out = np.empty((len(p), 2))
        self.fn(*p.shape, *(x.ctypes.data for x in (p, w, t, out)), self.workers)
        return out


def decisions(cal, test):
    """Axis 1 holds exactly 999 null values. Ties count against rejection."""
    if cal.shape[1] != 999 or not np.isfinite(cal).all() or not np.isfinite(test).all():
        raise ValueError("expected 999 finite calibrators per statistic")
    return test > np.partition(cal, -10, axis=1)[:, [-10], :]
