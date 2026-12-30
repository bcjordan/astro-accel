import numpy as np
from scipy import linalg as la
from scipy import ndimage as nd

H = np.array([[1, 2, 1], [-1, 0, 1], [1, -2, 1]], float)
K = np.kron(H, H)


def bank(r, slow):
    if slow:
        return np.array([nd.correlate(r, k.reshape(3, 3), mode="constant") for k in K])
    return np.array(
        [
            nd.correlate1d(t, h, axis=0, mode="constant")
            for h in H
            for t in [nd.correlate1d(r, g, axis=1, mode="constant") for g in H]
        ]
    )


def geometry(shape):
    y, x = np.indices(shape)
    return np.array(
        [np.ones(shape), 2 * x / (shape[1] - 1) - 1, 2 * y / (shape[0] - 1) - 1]
    ), (y % 64 < 16) & (x % 64 < 16)


def design(b, p, idx):
    u = p.reshape(3, -1)[:, idx].T
    return np.column_stack(
        ((b.reshape(9, -1)[:, idx].T[:, :, None] * u[:, None, :]).reshape(-1, 27), u)
    )


def fit(b, p, idx, s, v, stress=False, gram=None):
    a = design(b, p, idx)
    z = s.ravel()[idx]
    w = 1 / np.sqrt(v.ravel()[idx])
    keep = np.ones(len(z), bool)
    trace = []
    for it in range(3):
        m = a[keep] * w[keep, None]
        t = z[keep] * w[keep]
        scale = la.norm(m, axis=0)
        m /= scale
        if gram is None:
            g = m.T @ m
            rhs = m.T @ t
        else:
            g, rhs = gram(m, t)
        cond = np.linalg.cond(g)
        info = dict(rows=len(t), condition=float(cond))
        if stress:
            # Near-duplicate normalized basis pair, condition set on the Gram.
            lo, hi = 1e-9, 1.0
            for _ in range(42):
                eps = np.sqrt(lo * hi)
                transform = np.eye(30)
                transform[0, 3] = 1
                transform[3, 3] = eps
                c = np.linalg.cond(transform.T @ g @ transform)
                if c > 1e11:
                    lo = eps
                else:
                    hi = eps
            h = m @ transform
            f = h.astype("f")
            info.update(
                epsilon=float(eps),
                stress_condition=float(np.linalg.cond(h.T @ h)),
                fp32_pivot=int(la.lapack.spotrf(f.T @ f)[1]),
                fp64_pivot=int(la.lapack.dpotrf(h.T @ h)[1]),
            )
            # Solve after analytically undoing the column mixing.
        if stress or cond > 1e6:
            sol, _, rank, _ = la.lstsq(m, t, lapack_driver="gelsy")
            assert rank == 30
            info["solver"] = "QR"
        else:
            sol = la.solve(g, rhs, assume_a="pos")
            info["solver"] = "Cholesky"
        coeff = sol / scale
        trace.append(info)
        if it < 2:
            keep &= abs((z - a @ coeff) * w) <= 4
    return coeff.reshape(10, 3), trace, idx[keep]


def apply(b, p, s, vr, vs, c, slow=False):
    u = (c @ p.reshape(3, -1)).reshape((10,) + s.shape)
    model = u[9].copy()
    var = vs.copy()
    if slow:
        for i in range(9):
            model += u[i] * b[i]
            k = sum(K[j, i] * u[j] for j in range(9))
            var += k * k * np.roll(vr, (1 - i // 3, 1 - i % 3), (0, 1))
    else:
        model += np.einsum("ijk,ijk->jk", u[:9], b)
        d = K.T @ c[:9]
        for i, row in enumerate(d):
            k = np.einsum("i,ijk->jk", row, p)
            var += k * k * np.roll(vr, (1 - i // 3, 1 - i % 3), (0, 1))
    return s - model, np.sqrt(var)


def subtract(data, mode="numpy", stress=False, backend=None):
    r, s, vr, vs, bad = data
    valid = ~nd.maximum_filter(bad, 3, mode="constant", cval=1)
    p, stamp = geometry(r.shape)
    idx = np.flatnonzero(valid & stamp)
    slow = mode == "scipy"
    b = bank(r, slow) if backend is None else backend.bank(r)
    c, tr, used = fit(
        b, p, idx, s, vr + vs, stress, None if backend is None else backend.gram
    )
    d, n = (
        apply(b, p, s, vr, vs, c, slow)
        if backend is None
        else backend.apply(b, p, s, vr, vs, c)
    )
    d[~valid] = 0
    n[~valid] = np.inf
    score = d / n
    pix = score >= 5
    peaks = pix & (score == nd.maximum_filter(score, 3))
    return d, n, pix, peaks, tr, used
