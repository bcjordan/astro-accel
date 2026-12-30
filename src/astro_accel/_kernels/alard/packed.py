"""Fit and apply the spatial kernel on the selected device."""

import numpy as np
from scipy import ndimage as nd

from .native import Backend
from .reference import K, fit


class Packed(Backend):
    def subtract(self, data, stress):
        if self.gpu:
            return self._device(data, stress)
        r, s, vr, vs, bad = data
        h, w = r.shape
        valid = ~nd.maximum_filter(bad, 3, mode="constant", cval=1)
        idx = np.flatnonzero(
            valid & ((np.arange(h)[:, None] % 64) < 16) & ((np.arange(w) % 64) < 16)
        )
        y, x = np.divmod(idx, w)
        p = np.array([np.ones(len(x)), 2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1])
        b = np.zeros((9, h, w))
        self.call("basis", r.shape, r, b)
        rows = b.reshape(9, -1)[:, idx]
        c, tr, used = fit(
            rows,
            p,
            np.arange(len(idx)),
            s.ravel()[idx],
            vr.ravel()[idx] + vs.ravel()[idx],
            stress,
            self.gram,
        )
        d, n = self.apply(b, None, s, vr, vs, c)
        d[~valid] = 0
        n[~valid] = np.inf
        score = d / n
        pix = score >= 5
        return d, n, pix, pix & (score == nd.maximum_filter(score, 3)), tr, idx[used]

    def _device(self, data, stress):
        from cupyx import errstate
        from cupyx.scipy import ndimage
        from cupyx.scipy.linalg import solve_triangular

        cp = self.cp
        r, s, vr, vs, bad = map(cp.asarray, data)
        h, w = r.shape
        valid = ~ndimage.maximum_filter(bad, 3, mode="constant", cval=1)
        stamp = (cp.arange(h)[:, None] % 64 < 16) & (cp.arange(w) % 64 < 16)
        idx = cp.flatnonzero(valid & stamp)
        y, x = cp.divmod(idx, w)
        u = cp.stack(
            (cp.ones(len(idx)), 2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1), axis=1
        )
        b = cp.zeros((9, h, w))
        self.call("basis", r.shape, r, b)
        rows = b.reshape(9, -1)[:, idx].T
        a = cp.column_stack(((rows[:, :, None] * u[:, None, :]).reshape(-1, 27), u))
        z = s.ravel()[idx]
        weight = 1 / cp.sqrt(vr.ravel()[idx] + vs.ravel()[idx])
        keep = cp.arange(len(idx))
        history = []
        # Solver selection and rank checks use scalar diagnostics.
        # The tall design, normalized columns and retained rows stay resident.
        with errstate(linalg="raise"):
            for it in range(3):
                if len(keep) < 30:
                    raise np.linalg.LinAlgError("too few valid stamp rows")
                m = a[keep] * weight[keep, None]
                t = z[keep] * weight[keep]
                scale = cp.linalg.norm(m, axis=0)
                if not bool(cp.all(cp.isfinite(scale) & (scale > 0))):
                    raise np.linalg.LinAlgError("invalid stamp column norm")
                m /= scale
                g = m.T @ m
                singular = cp.linalg.svd(g, compute_uv=False)
                cond = float(singular[0] / singular[-1])
                if stress or cond > 1e6:
                    q, upper = cp.linalg.qr(m, mode="reduced")
                    if bool(cp.any(abs(upper.diagonal()) <= np.finfo(float).eps)):
                        raise np.linalg.LinAlgError("rank-deficient stamp design")
                    sol = solve_triangular(upper, q.T @ t)
                    solver = "QR"
                else:
                    lower = cp.linalg.cholesky(g)
                    rhs = solve_triangular(lower, m.T @ t, lower=True)
                    sol = solve_triangular(lower.T, rhs)
                    solver = "Cholesky"
                coeff = sol / scale
                history.append(dict(rows=len(keep), condition=cond, solver=solver))
                if it < 2:
                    keep = keep[abs((z[keep] - a[keep] @ coeff) * weight[keep]) <= 4]

        c = coeff.reshape(10, 3)
        params = cp.vstack((c, cp.asarray(K).T @ c[:9]))
        d, v = cp.zeros_like(s), cp.zeros_like(s)
        self.call("apply_kernel", r.shape, b, s, vr, vs, params, d, v)
        d = cp.where(valid, d, 0.0)
        n = cp.where(valid, cp.sqrt(v), cp.inf)
        score = d / n
        pix = score >= 5
        peaks = pix & (score == ndimage.maximum_filter(score, 3))
        return (*map(cp.asnumpy, (d, n, pix, peaks)), history, cp.asnumpy(idx[keep]))
