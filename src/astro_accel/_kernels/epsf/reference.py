"""NumPy specification. Grid axes [polynomial, y, x]. No native kernels."""

import numpy as np

W = 45
L = W * W
Y, X = np.mgrid[-4:5, -4:5].reshape(2, -1)
GY, GX = np.mgrid[-22:23, -22:23] / 4
TRAIN = 6
INNER = 3
TOL = 1.0e-5


def initialize(data, xy, dtype):
    a = np.asarray(data, dtype).reshape(-1, 81)
    x, y = np.asarray(xy, dtype).T
    phi = np.ascontiguousarray(
        np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
    )
    flux = a.sum(1)
    if (flux <= 0).any():
        raise ValueError("positive net stamp flux required")
    centers = (a @ np.stack([X, Y]).astype(dtype).T) / flux[:, None]
    state = np.column_stack(
        [centers.clip(-0.74, 0.74), flux, np.zeros((len(a), 2), dtype)]
    )
    # A highly concentrated single-pixel spike cannot be a starlike profile.
    state[:, 3] = a.max(axis=1) > 0.72 * flux
    base = np.exp(-0.5 * (GX**2 + GY**2) / 0.85**2)
    base = (base * (16 / base.sum())).astype(dtype)
    grid = np.zeros((6, W, W), dtype)
    grid[0] = base
    return a, phi, state, grid, base


def cubic(z):
    i = np.floor(z)
    t = z - i
    w = np.stack(
        [
            t * (-0.5 + t * (1 - 0.5 * t)),
            1 + t * t * (-2.5 + 1.5 * t),
            t * (0.5 + t * (2 - 1.5 * t)),
            t * t * (-0.5 + 0.5 * t),
        ]
    )
    dw = -4 * np.stack(
        [
            -0.5 + t * (2 - 1.5 * t),
            t * (-5 + 4.5 * t),
            0.5 + t * (4 - 4.5 * t),
            t * (-1 + 1.5 * t),
        ]
    )
    return i.astype(int), w, dw


def sample(grid, phi, state):
    ix, u, du = cubic(-4 * state[:, 0])
    iy, v, dv = cubic(-4 * state[:, 1])
    index = (21 + 4 * Y + iy[:, None]) * W + 21 + 4 * X + ix[:, None]
    out = np.zeros((3, len(phi), 81), grid.dtype)
    for j in range(4):
        for i in range(4):
            nodes = grid.reshape(6, L)[:, index + j * W + i]
            pix = np.einsum("knp,nk->np", nodes, phi)
            out[0] += pix * (v[j] * u[i])[:, None]
            out[1] += pix * (v[j] * du[i])[:, None]
            out[2] += pix * (dv[j] * u[i])[:, None]
    return out


def fit_step(a, phi, state, grid):
    m = sample(grid, phi, state)
    r = a / state[:, 2, None] - m[0]
    normal = np.einsum("inp,jnp->nij", m, m)
    normal[:, range(3), range(3)] += 1.0e-10
    rhs = np.einsum("inp,np->ni", m, r)
    d = np.linalg.solve(normal, rhs[..., None])[..., 0]
    active = state[:, 3] == 0
    state[active, 2] *= 1 + d[active, 0].clip(-0.4, 0.4)
    state[active, :2] = (state[active, :2] + d[active, 1:].clip(-0.22, 0.22)).clip(
        -0.74, 0.74
    )
    return active & (abs(d[:, 1:]).max(axis=1) < TOL)


def assess(a, phi, state, grid):
    r = a / state[:, 2, None] - sample(grid, phi, state)[0]
    state[:, 4] = np.sqrt((r * r).sum(axis=1))
    state[state[:, 4] > 0.10, 3] = 1
    return r


def update(r, phi, state, grid, base):
    # Nearest-node residual deposition, one regularized 6x6 system per cell.
    ok = state[:, 3] == 0
    offset = np.floor(0.5 - 4 * state[ok, :2]).astype(int)
    ind = (22 + 4 * Y + offset[:, 1, None]) * W + 22 + 4 * X + offset[:, 0, None]
    p = phi[ok]
    gram = np.zeros((L, 6, 6), grid.dtype)
    rhs = np.zeros((L, 6), grid.dtype)
    np.add.at(gram, ind, (p[:, :, None] * p[:, None, :])[:, None])
    np.add.at(rhs, ind, p[:, None, :] * r[ok, :, None])
    gram[:, range(6), range(6)] += 0.25
    delta = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0].T.reshape(grid.shape)
    g = grid + 0.85 * delta

    def lap(f):
        t = np.pad(f, ((0, 0), (1, 1), (1, 1)))
        return (
            t[:, 1:-1, :-2] + t[:, 1:-1, 2:] + t[:, :-2, 1:-1] + t[:, 2:, 1:-1] - 4 * f
        )

    g -= 0.002 * lap(lap(g))
    excess = g.sum((1, 2)) / 16
    excess[0] -= 1
    return np.ascontiguousarray(g - excess[:, None, None] * base)


def reference(data, xy, model=None, dtype=np.float64):
    a, p, s, g, b = initialize(data, xy, dtype)
    trace = []
    if model is not None:
        g = np.asarray(model, dtype)
        steps = 8
    else:
        r = a / s[:, 2, None] - sample(g, p, s)[0]
        steps = INNER
    for _ in range(TRAIN if model is None else 1):
        if model is None:
            g = update(r, p, s, g, b)
        for _ in range(steps):
            trace.append(fit_step(a, p, s, g))
        r = assess(a, p, s, g)
        trace.append(s[:, 3].copy())
    return dict(grid=g, state=s, trace=np.asarray(trace, bool), residual=r)
