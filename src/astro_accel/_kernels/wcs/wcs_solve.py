"""Batched blind plate solving. Input points are flux ranked, in FITS pixels.
Each static tile is ranked TAN (east, north) in arcseconds.
"""

import ctypes as ct
import math
import subprocess
import tempfile
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from ..._dispatch import avx2_flag

RECORD = np.dtype(
    [("code", "f8", 4), ("tile", "i4"), ("sign", "i4"), ("quad", "i4", 4)]
)
PAIRS = np.array(list(combinations(range(4), 2)))


@lru_cache(None)
def quads(n):
    return np.array(list(combinations(range(n), 4)), np.int32)


@lru_cache(None)
def native(mode):
    if mode not in ("cpu", "cuda"):
        raise ValueError(mode)
    with tempfile.TemporaryDirectory() as d:
        so = d + "/plate.so"
        flags = (
            ["g++", "-x", "c++", avx2_flag(), "-ffp-contract=off", "-fopenmp", "-fPIC"]
            if mode == "cpu"
            else ["nvcc", "-arch=sm_89", "--fmad=false", "-Xcompiler=-fPIC"]
        )
        subprocess.run(
            flags
            + [
                "-std=c++17",
                "-O3",
                "-shared",
                str(Path(__file__).with_name("plate.cu")),
                "-o",
                so,
            ],
            check=True,
        )
        lib = ct.CDLL(so)
        lib.blind.argtypes = (
            [ct.c_int] * 4 + [ct.c_void_p] * 6 + [ct.c_double, ct.c_void_p]
        )
        lib.solve.argtypes = [ct.c_int] * 3 + [ct.c_void_p]
        lib.clipped.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 3
        lib.neighbors.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 6
        return lib


def canonical(x, ids):
    """Choose diameter, put midpoint of CD to left of bisector, reflect C up."""
    a = x[ids]
    dx = a[:, PAIRS[:, 1]] - a[:, PAIRS[:, 0]]
    d2 = np.sum(dx * dx, axis=-1)
    ends = PAIRS[d2.argmax(1)]
    rest = np.where(~((np.arange(4) == ends[:, :, None]).any(1)))[1].reshape(-1, 2)
    q = np.take_along_axis(ids, np.column_stack((ends, rest)), axis=1)
    s, c, d = (x[q[:, 1:]] - x[q[:, 0, None]]).transpose(1, 0, 2)
    ss = np.sum(s * s, axis=1)
    if (ss == 0).any():
        raise ValueError("Repeated quad")
    u, v = [(f * s).sum(1) / ss for f in (c, d)]
    w, z = [(s[:, 0] * f[:, 1] - s[:, 1] * f[:, 0]) / ss for f in (c, d)]
    m = u + v > 1
    q[m, :2] = q[m, 1::-1]
    u[m], v[m], w[m], z[m] = 1 - u[m], 1 - v[m], -w[m], -z[m]
    m = u > v
    u[m], v[m], w[m], z[m] = v[m], u[m], z[m], w[m]
    sign = np.where(w < 0, -1, 1)
    return np.stack((u, v, w * sign, z * sign), 1), q, sign


def transform(p, r, q, h, sign):
    a, b = p[q[:2]]
    c, d = r[h[:2]]
    x, y = b - a
    u, v = d - c
    mat = (
        np.array([[x, -y * sign], [y, x * sign]])
        @ np.array([[u, v], [-v, u]])
        / (x * x + y * y)
    )
    return mat, c - a @ mat


class Index:
    def __init__(self, tiles, rank=24):
        if not 4 <= rank <= 64:
            raise ValueError("invalid index rank")
        self.tiles = [np.ascontiguousarray(t, float) for t in tiles]
        self.ref = np.ascontiguousarray([t[:64] for t in self.tiles])
        if self.ref.shape != (len(tiles), 64, 2) or not np.isfinite(self.ref).all():
            raise ValueError("Need 64 finite points per tile")
        self.offsets = np.r_[0, np.cumsum(list(map(len, self.tiles)))].astype(np.int32)
        self.full = np.concatenate(self.tiles)
        self.trees = [cKDTree(t) for t in self.tiles]
        self.tol = (np.ptp(self.ref, axis=1).min(axis=1) * 0.006) ** 2
        self.buckets = np.zeros(
            len(tiles), dtype=[("params", "f8", 4), ("bits", "u8", (2, 128))]
        )
        rows = []
        for i, t in enumerate(self.ref):
            radius = np.sqrt(self.tol[i])
            if radius == 0:
                raise ValueError("degenerate field")
            low = t.min(0) - 2 * radius
            f = 127 / (np.ptp(t, axis=0).max() + 4 * radius)
            self.buckets["params"][i] = [*low, f, self.tol[i]]
            for j, point in enumerate(t):
                for a, v in enumerate((point - low) * f):
                    lo = int(v - f * radius)
                    hi = int(v + f * radius)
                    self.buckets["bits"][i, a, lo : hi + 1] |= np.uint64(1 << j)

            a = np.empty(len(quads(rank)), RECORD)
            a["code"], a["quad"], a["sign"] = canonical(t, quads(rank))
            a["tile"] = i
            rows.append(a)
        a = np.concatenate(rows)
        keys = ((a["code"][:, :3] * 64).astype(int).clip(0, 63) @ [8192, 128, 1]) + 64
        self.start = np.r_[0, np.bincount(keys, minlength=524288).cumsum()].astype(
            np.int32
        )
        self.records = a[keys.argsort(kind="stable")]
        self.tree = cKDTree(self.records["code"])

    def neighbors(self, x, tile, mode):
        x = np.ascontiguousarray(x, float)
        size, n, _ = x.shape
        k = np.empty((size, n), np.int32)
        dist = np.empty((size, n))
        if mode == "python":
            for i, t in enumerate(tile):
                dist[i], k[i] = self.trees[t].query(x[i])
                k[i] += self.offsets[t]
        else:
            err = native(mode).neighbors(
                size,
                n,
                len(self.tiles),
                *[a.ctypes.data for a in (x, tile, self.offsets, self.full, k, dist)],
            )
            if err:
                raise RuntimeError(("nearest", err))
        return dist, k

    def _reference(self, x, ids, eps):
        result = np.zeros((len(ids), 2), np.int32)
        code, qq, sg = canonical(x, ids)
        for i, js in enumerate(
            self.tree.query_ball_point(code, eps, p=np.inf, return_sorted=True)
        ):
            q = qq[i]
            for j in js:
                h = self.records[j]
                t = h["tile"]
                r = self.ref[t]
                M, b = transform(x, r, q, h["quad"], sg[i] * h["sign"])
                ok = cdist(x @ M + b, r, "sqeuclidean") < self.tol[t]
                ok[q] = False
                ok[:, h["quad"]] = False
                rows, cols = np.nonzero(ok)
                nd = 0
                used = set()
                last = -1
                for row, col in zip(rows, cols):
                    if row >= 24 and nd < 2:
                        break
                    if row != last and col not in used:
                        used.add(col)
                        last = row
                        nd += 1
                if nd >= 2 and nd > result[i, 0]:
                    result[i] = nd, j
        return result

    def lookup(self, frames, mode="cpu", rank=20, eps=0.006):
        if not 4 <= rank <= 64 or not 0 < eps < 0.1:
            raise ValueError("rank or tolerance")
        x = np.ascontiguousarray([f[:64] for f in frames], float)
        if x.shape != (len(frames), 64, 2) or not np.isfinite(x).all():
            raise ValueError("Need 64 finite points per query")
        ids = quads(rank)
        if mode == "python":
            out = np.stack([self._reference(p, ids, eps) for p in x])
        else:
            out = np.empty((len(x), len(ids), 2), np.int32)
            args = [
                v.ctypes.data
                for v in (x, self.ref, ids, self.records, self.start, self.buckets)
            ]
            err = native(mode).blind(
                len(x),
                len(ids),
                len(self.ref),
                len(self.records),
                *args,
                eps,
                out.ctypes.data,
            )
            if err:
                raise RuntimeError(("blind", err))
        results = []
        # Conservative disk union bound for uniform-background coincidences.
        p0 = 64 * np.pi * 0.006**2
        winners = out[:, :, 0].argmax(axis=1)
        valid = np.where(out[np.arange(len(x)), winners, 0] >= 16)[0]
        if len(valid):
            _, qs, signs = canonical(
                x.reshape(-1, 2), ids[winners[valid]] + 64 * valid[:, None]
            )
            qs %= 64
        ix = 0
        for p, o, i in zip(x, out, winners):
            n, j = map(int, o[i])
            ll = n * math.log(0.5 / p0) + (60 - n) * math.log(0.5 / (1 - p0))
            if n < 16 or ll < 30:
                results.append(None)
                continue
            q, s = qs[ix], signs[ix]
            ix += 1
            h = self.records[j]
            t = int(h["tile"])
            mat, b = transform(p, self.ref[t], q, h["quad"], s * h["sign"])
            results.append((t, mat, b, n, ll))
        return results


@lru_cache(None)
def powers(degree):
    if degree not in (1, 2, 3, 4, 5):
        raise ValueError("order must be 1..5")
    return [(k - j, j) for k in range(degree + 1) for j in range(k + 1)]


def design(x, d):
    a, b = np.moveaxis(x, -1, 0)
    xs = [np.ones_like(a)]
    ys = [xs[0]]
    for _ in range(d):
        xs.append(xs[-1] * a)
        ys.append(ys[-1] * b)
    return np.stack([xs[i] * ys[j] for i, j in powers(d)], axis=-1)


def least(X, Y, mask, mode):
    """Batched full-rank QR with masked zero rows."""
    size, n, p = X.shape
    if np.any(mask.sum(1) < p):
        raise ValueError("insufficient constraints")
    if mode == "python":
        solutions = [
            linalg.lstsq(x[k], y[k], lapack_driver="gelsy")
            for x, y, k in zip(X, Y, mask)
        ]
        if any(r[2] != p for r in solutions):
            raise ValueError("rank deficient")
        c = np.stack([r[0] for r in solutions])
    else:
        m = np.empty((size, p + 2, n))
        m[:, :p] = X.transpose(0, 2, 1)
        m[:, p:] = Y.transpose(0, 2, 1)
        m *= mask[:, None, :]
        err = native(mode).solve(size, n, p, m.ctypes.data)
        if err:
            raise RuntimeError(("solve", err))
        c = m[:, p:, :p].transpose(0, 2, 1).copy()
        if np.any(abs(np.diagonal(m[:, :p, :p], axis1=1, axis2=2)) < 1e-13):
            raise ValueError("rank deficient")
    if not np.isfinite(c).all():
        raise ValueError("singular")
    return c


def fit(x, y, mask, mode, degree=4, clip=True):
    """Normalized x -> y. Gauss-Newton updates using the exact polynomial Jacobian."""
    J = design(x, degree)
    if mode != "python" and clip:
        size, n, p = J.shape
        data = np.empty((size, p + 2, n))
        data[:, :p] = J.transpose(0, 2, 1)
        data[:, p:] = y.transpose(0, 2, 1)
        mask = mask.copy(order="C")
        dest = np.empty((size, 2, p))
        err = native(mode).clipped(
            size, n, p, data.ctypes.data, mask.ctypes.data, dest.ctypes.data
        )
        if err:
            raise RuntimeError(("refine", err))
        if not np.isfinite(dest).all() or (mask.sum(1) < p).any():
            raise ValueError("Rank deficient")
        return dest.transpose(0, 2, 1).copy(), mask
    c = np.zeros((len(x), J.shape[2], 2))
    for i in range(7):
        c += least(J, y - J @ c, mask, mode)
        if not clip or i == 6:
            break
        r2 = np.sum((y - J @ c) ** 2, axis=-1)
        sigma2 = (r2 * mask).sum(1) / (2 * (mask.sum(1) - J.shape[2]).clip(1))
        new = mask & (r2 <= np.maximum(9 * sigma2[:, None], 1e-18))
        if np.array_equal(mask, new):
            break
        mask = new
    return c, mask


def translate(c, h, d):
    """Polynomial coefficients after x -> x+h."""
    powers_d = powers(d)
    out = np.zeros_like(c)
    for k, (i, j) in enumerate(powers_d):
        for u in range(i + 1):
            for v in range(j + 1):
                f = (
                    math.comb(i, u)
                    * math.comb(j, v)
                    * h[:, 0] ** (i - u)
                    * h[:, 1] ** (j - v)
                )
                out[:, powers_d.index((u, v))] += c[:, k] * f[:, None]
    return out


def sip(c, x, mask, center, scale, d, mode):
    # CRVAL fixed at tile center. Newton solve for the corresponding CRPIX
    # rather than silently absorbing the tangent-plane intercept into CRVAL.
    h = np.zeros((len(c), 2))
    for _ in range(8):
        shifted = translate(c, h, d)
        delta = (shifted[:, :1] @ np.linalg.inv(shifted[:, 1:3]))[:, 0]
        h -= delta
        if abs(delta).max() < 1e-14:
            break
    else:
        raise ValueError("SIP origin did not converge")
    shifted = translate(c, h, d)
    lin = shifted[:, 1:3]
    ab = shifted[:, 3:] @ np.linalg.inv(lin)
    off = x - h[:, None]
    correction = design(off, d)[:, :, 3:] @ ab
    apbp = least(design(off + correction, d)[:, :, 3:], -correction, mask, mode)
    factor = np.array([scale ** (1 - i - j) for i, j in powers(d)[3:]])
    return dict(
        crpix=center + scale * h,
        cd=lin.transpose(0, 2, 1) / scale / 3600,
        coeff=np.concatenate((ab, apbp), axis=2) * factor[None, :, None],
    )


def header(solution, crval, i=0, tpv=False):
    """Astropy-compatible WCS keywords for one fitted field. crval in degrees."""
    coeff = solution["coeff"][i]
    cd = solution["cd"][i]
    d = next(k for k in range(2, 6) if len(powers(k)) == len(coeff) + 3)
    out = {}
    for a, label in enumerate(["RA---", "DEC--"]):
        out[f"CTYPE{a + 1}"] = label + ("TPV" if tpv else "TAN-SIP")
        out[f"CRPIX{a + 1}"] = float(solution["crpix"][i, a])
        out[f"CRVAL{a + 1}"] = float(crval[a])
        for b in range(2):
            out[f"CD{a + 1}_{b + 1}"] = float(cd[a, b])
    if not tpv:
        for l, name in enumerate(["A", "B", "AP", "BP"]):
            out[name + "_ORDER"] = d
            for (p, q), value in zip(powers(d)[3:], coeff[:, l]):
                out[f"{name}_{p}_{q}"] = float(value)
    else:
        # Substitute CD^-1 into each monomial then rotate correction back to degrees.
        inv = np.linalg.inv(cd)
        out["PV1_1"] = out["PV2_1"] = 1.0
        for (p, q), ab in zip(powers(d)[3:], coeff[:, :2]):
            for u in range(p + 1):
                for v in range(q + 1):
                    weight = (
                        math.comb(p, u)
                        * math.comb(q, v)
                        * inv[0, 0] ** u
                        * inv[0, 1] ** (p - u)
                        * inv[1, 0] ** v
                        * inv[1, 1] ** (q - v)
                    )
                    first = {2: 4, 3: 7, 4: 12, 5: 17}[p + q]
                    for axis, k in enumerate([p + q - u - v, u + v]):
                        key = f"PV{axis + 1}_{first + k}"
                        out[key] = out.get(key, 0.0) + float(weight * (cd @ ab)[axis])
    return out


def wcs_solve(
    index,
    frames,
    mode="cpu",
    degree=4,
    center=(1536.5, 1540.5),
    scale=1536.0,
    rank=20,
    eps=0.006,
):
    """Solve a batch. Return successful indices, seeds, SIP and validation arrays.
    Targets use TAN arcsec relative to the indexed tile center.
    """
    if degree not in (3, 4, 5):
        raise ValueError("degree")
    seeds = index.lookup(frames, mode, rank, eps)
    ids = [i for i, s in enumerate(seeds) if s is not None]
    if not ids:
        return dict(ids=[], seeds=seeds)
    chosen = [seeds[i] for i in ids]
    m = max(len(frames[i]) for i in ids)
    x = np.zeros((len(ids), m, 2))
    tile = np.array([s[0] for s in chosen], np.int32)
    counts = np.array([len(frames[i]) for i in ids])
    for j, i in enumerate(ids):
        x[j, : counts[j]] = frames[i]
    center = np.asarray(center, float)
    matrices = np.stack([s[1] for s in chosen])
    offsets = np.stack([s[2] for s in chosen])
    distance, k = index.neighbors(x @ matrices + offsets[:, None], tile, mode)
    x = (x - center) / scale
    valid = np.arange(m)[None, :] < counts[:, None]
    # Closest detection owns each catalog source. Stable ties go to lower rank.
    matched = valid & (distance < 1.5 * np.sqrt(index.tol[tile])[:, None])
    for j in range(len(ids)):
        ii = np.flatnonzero(matched[j])
        order = ii[np.argsort(distance[j, ii], kind="stable")]
        keep = order[np.unique(k[j, order], return_index=True)[1]]
        matched[j] = False
        matched[j, keep] = True
    hold = matched & (matched.cumsum(axis=1) % 5 == 0)
    y = index.full[k]
    base = np.concatenate(
        (center @ matrices[:, :, :] + offsets, scale * matrices.reshape(len(ids), 4)),
        axis=1,
    ).reshape(-1, 3, 2)
    pred = design(x, 1) @ base
    c, mask = fit(x, y - pred, matched & ~hold, mode, degree)
    c[:, :3] += base
    projected = design(x, degree) @ c
    # Fixed 0.7 pixel association radius applied before final training.
    dist, k = index.neighbors(projected, tile, mode)
    y = index.full[k]
    matched &= dist < (0.7 * np.sqrt(abs(np.linalg.det(c[:, 1:3]))) / scale)[:, None]
    c, mask = fit(x, y - pred, matched & ~hold, mode, degree)
    c[:, :3] += base
    out = sip(c, x, mask, center, scale, degree, mode)
    out.update(
        ids=ids,
        seeds=seeds,
        c=c,
        mask=mask,
        x=x,
        y=y,
        assigned=matched,
        initial_hold=hold,
        hold=hold & matched,
        residual=design(x, degree) @ c - y,
    )
    return out
