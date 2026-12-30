"""Forced photometry. Leading batch dimensions (e.g. exposure, channel) are arbitrary."""

import ctypes as ct

import numpy as np

from ._backend import gpu, library, resolve


def cuda():
    mod = gpu("blend.cpp")
    return mod.get_function("products"), mod.get_function("small")


def _nnls(g, b):
    # Active-set NNLS with the three signed sky terms always free.
    k = len(b) - 3
    free = np.arange(len(b)) >= k

    def solve():
        z = np.zeros_like(b)
        z[free] = np.linalg.solve(g[np.ix_(free, free)], b[free])
        return z

    x = solve()
    for _ in range(8 * k * k):
        grad = b - g @ x
        eligible = ~free & (grad > 1e-13 * (abs(b) + abs(g) @ abs(x)))
        if not eligible.any():
            return x
        free[np.argmax(np.where(eligible, grad, -np.inf))] = True
        for _ in range(k + 1):
            z = solve()
            bad = np.flatnonzero(free[:k] & (z[:k] <= 0))
            if not len(bad):
                x = z
                break
            frac = np.divide(
                x[bad], x[bad] - z[bad], out=np.zeros(len(bad)), where=x[bad] > 0
            )
            j = bad[frac.argmin()]
            x += frac.min() * (z - x)
            x[j] = 0
            free[j] = False
    raise np.linalg.LinAlgError("NNLS non-convergence")


def array_module(backend):
    if backend == "cuda":
        import cupy as cp

        return cp
    if backend not in ("cpu", "numpy"):
        raise ValueError("expected cpu, numpy or cuda")
    return np


def design(psfs):
    """Append a centered plane to (..., K, height, width) PSF stamps."""
    a = np.asarray(psfs, dtype=float)
    h, w = a.shape[-2:]
    y, x = np.indices((h, w))
    plane = np.stack([np.ones_like(x), x - (w - 1) / 2, y - (h - 1) / 2])
    return np.concatenate([a, np.broadcast_to(plane, a.shape[:-3] + plane.shape)], -3)


def from_sky(wcs, radec, origins, epsf, size=19, oversample=5):
    """One WCS. Origins are zero-based (x,y) of pixel [0,0]. Supply unit-integral oversampled ePSF."""
    try:
        from scipy.ndimage import map_coordinates
    except ImportError:
        from ._interpolate import map_coordinates

    rd = np.asarray(radec)
    xy = (
        wcs.all_world2pix(rd.reshape(-1, 2), 0).reshape(rd.shape)
        - np.asarray(origins)[..., None, :]
    )
    y, x = np.indices((size, size))
    coords = [
        (v - xy[..., i, None, None]) * oversample + (epsf.shape[1 - i] - 1) / 2
        for v, i in [(y, 1), (x, 0)]
    ]
    return design(
        oversample**2
        * map_coordinates(np.asarray(epsf, float), coords, order=1, mode="constant")
    )


class Plan:
    """One cached weighted design per batch member. Rebuild on ANY PSF, mask or weight change.
    covariance is the full unconstrained inverse Gram, not a boundary posterior.
    """

    def __init__(self, A, weights, backend="auto"):
        self.backend = backend = resolve("blend.cpp", backend)
        xp = self.xp = array_module(backend)
        a = xp.asarray(A, dtype=xp.float64, order="C")
        self.shape = a.shape[:-3]
        n, h, w = a.shape[-3:]
        self.data_shape = self.shape + (h, w)
        if not 4 <= n <= 15 or h * w < n or not a.size or a.size >= 2**31:
            raise ValueError(a.shape)
        weight = xp.broadcast_to(xp.asarray(weights, dtype=xp.float64), self.data_shape)
        if self.backend == "cpu":
            weight = np.ascontiguousarray(weight)
            self.aw = np.empty_like(a).reshape(-1, n, h * w)
            self.mask = np.empty(self.data_shape, dtype=bool)
            bad = library("blend.cpp").prepare(
                len(self.aw),
                n,
                h * w,
                *(ct.c_void_p(z.ctypes.data) for z in (a, weight, self.aw, self.mask)),
            )
            if bad:
                raise ValueError("invalid design/weights")
        else:
            if not bool(
                xp.isfinite(a).all() & xp.isfinite(weight).all() & (weight >= 0).all()
            ):
                raise ValueError("invalid design/weights")
            self.aw = xp.ascontiguousarray(a * weight[..., None, :, :]).reshape(
                -1, n, h * w
            )
            self.mask = weight > 0
        self.gram = xp.empty(self.shape + (n, n), dtype=xp.float64)
        self.covariance = xp.empty_like(self.gram)
        self._run(a, -1)

    def _run(self, y, mode):
        xp = self.xp
        m, n, p = self.aw.shape
        x = xp.empty(self.shape + (n,), dtype=xp.float64)
        err = xp.empty(m, dtype=xp.int32)
        g, c = self.gram, self.covariance
        if self.backend == "numpy":
            if mode < 0:
                g.reshape(m, n, n)[:] = self.aw @ y.reshape(m, n, p).transpose(0, 2, 1)
                if np.any(
                    np.linalg.cholesky(g).diagonal(axis1=-2, axis2=-1) ** 2
                    <= 1e-12 * g.diagonal(axis1=-2, axis2=-1)
                ):
                    raise np.linalg.LinAlgError("singular Gram")
                c[:] = np.linalg.inv(g)
                return
            b = (self.aw @ y.reshape(m, p, 1)).reshape(self.shape + (n,))
            x[:] = (c @ b[..., None])[..., 0]
            if mode:
                for gi, bi, xi in zip(
                    g.reshape(m, n, n), b.reshape(m, n), x.reshape(m, n)
                ):
                    if (xi[:-3] < 0).any():
                        xi[:] = _nnls(gi, bi)
            return x
        if xp is np:
            f = library("blend.cpp").batch
            f.restype = None
            f(
                m,
                n,
                p,
                mode,
                *(ct.c_void_p(z.ctypes.data) for z in (self.aw, y, g, c, x, err)),
            )
        else:
            dot, solve = cuda()
            b = xp.empty_like(x)
            rows = m * n * (n if mode < 0 else 1)
            dot(
                ((rows + 7) // 8,),
                (256,),
                (
                    *map(np.int32, (rows, n, p, mode < 0)),
                    self.aw,
                    y,
                    g if mode < 0 else b,
                ),
            )
            solve(
                ((m + 63) // 64,),
                (64,),
                (*map(np.int32, (m, n, mode)), g, c, b, x, err),
            )
        if bool(err.any()):
            raise np.linalg.LinAlgError("singular Gram or NNLS non-convergence")
        return x

    def solve(self, data, nonnegative=True):
        xp = self.xp
        y = xp.asarray(data, dtype=xp.float64, order="C")
        if y.shape != self.data_shape:
            raise ValueError(y.shape)
        if not bool(xp.isfinite(y).all()):
            y = xp.where(self.mask, y, 0.0)
            if not bool(xp.isfinite(y).all()):
                raise ValueError("nonfinite unmasked data")
        return self._run(y, int(bool(nonnegative)))
