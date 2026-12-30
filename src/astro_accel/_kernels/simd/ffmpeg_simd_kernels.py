"""Runtime-dispatched CPU kernels."""

import ctypes as ct
import math
from contextvars import ContextVar
from functools import cache
from operator import index
from pathlib import Path

import numpy as np

NAMES = (
    "lacosmic_reject",
    "rolling_sky_threshold",
    "fof_knn",
    "dedisperse",
    "xray_blocks",
    "lomb_scargle_exact",
)
ISA = ("scalar", "avx2", "avx512")
policy = {}
guarded = ContextVar("guarded", default=False)
I = ct.c_int
D = ct.c_double
P = ct.c_void_p


class Job(ct.Structure):
    _fields_ = [("p", P * 10), ("n", I * 6), ("f", D * 2)]


@cache
def library():
    from ..._dispatch import avx2_flag
    avx2_flag()
    import subprocess
    import tempfile

    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(
            ["bash", root / "build.sh", root], cwd=work, timeout=90, check=True
        )
        a = ct.CDLL(str(Path(work) / "kernels.so"))
    a.dispatch.argtypes = [I, I, I, ct.POINTER(Job)]
    a.compare64.argtypes = [P, P, ct.c_size_t, D, ct.POINTER(D)]
    a.compare64.restype = ct.c_longlong
    return a


@cache
def available():
    mask = library().cpu_flags()
    return tuple(name for i, name in enumerate(ISA) if mask & (1 << i))


def select(name, threads, isa="auto"):
    if isa == "auto":
        isa = policy.get((name, threads), available()[-1])
    if isa not in available():
        raise RuntimeError(f"unsupported ISA {isa}")
    return isa


def _call(k, isa, threads, arrays, n, f=()):
    threads = index(threads)
    if not 1 <= threads <= 256 or any(not 0 < v < 2**31 - 512 for v in n):
        raise ValueError("size")
    path = select(NAMES[k], threads, isa)
    buffers = []
    if guarded.get():
        # Element-aligned but always unaligned to 16, 32 and 64 bytes.
        for x in arrays:
            buf = np.full(x.nbytes + 192, 0xA5, "u1")
            start = 64 - buf.ctypes.data % 64 + x.itemsize
            a = buf[start : start + x.nbytes].view(x.dtype).reshape(x.shape)
            a[...] = x
            buffers.append((a, buf[:start], buf[start + x.nbytes :]))
        ptrs = [a.ctypes.data for a, _, _ in buffers]
    else:
        ptrs = [a.ctypes.data for a in arrays]
    job = Job((P * 10)(*ptrs), (I * 6)(*n), (D * 2)(*f))
    rc = library().dispatch(k, ISA.index(path), threads, ct.byref(job))
    for x, (a, left, right) in zip(arrays, buffers):
        if not ((left == 0xA5).all() and (right == 0xA5).all()):
            raise BufferError(NAMES[k])
        if x.flags.writeable:
            x[...] = a
    if rc:
        raise ValueError(f"{NAMES[k]} status {rc}")


def _finite(x, nd):
    a = np.require(x, dtype=float, requirements=["A", "C"])
    if a.ndim != nd or not 0 < a.size < 2**30 or not np.isfinite(a).all():
        raise ValueError("invalid array")
    return a


def lacosmic_reject(image, *, isa="auto", threads=1):
    a = _finite(image, 2).copy()
    mask = np.zeros_like(a, bool)
    _call(
        0,
        isa,
        threads,
        [a]
        + [np.empty_like(a) for _ in range(5)]
        + [np.empty_like(mask) for _ in range(2)]
        + [mask],
        a.shape,
    )
    return mask, a


def rolling_sky_threshold(image, *, isa="auto", threads=1):
    x = np.asarray(image)
    if x.ndim != 2 or x.dtype != np.int16 or min(x.shape) < 41 or x.size >= 2**29:
        raise ValueError("int16 image required")
    x = np.require(x, requirements=["A", "C"])
    shape = tuple(i - 40 for i in x.shape)
    q, z, mask = np.empty((3, *shape), "i2"), np.empty(shape), np.empty(shape, bool)
    _call(1, isa, threads, [x, q, z, mask], x.shape)
    return q, z, mask


def fof_knn(x, b, width=16, *, isa="auto", threads=1):
    a = _finite(x, 2)
    n = len(a)
    if (
        a.shape != (n, 3)
        or n < 11
        or not (
            0 < b < 1e150
            and 0 < width < 1e150
            and np.max(np.abs(a)) < min(width * 2**62, 1e150)
        )
    ):
        raise ValueError("invalid field")
    p, c = np.empty(n, "i4"), np.empty(n)
    _call(2, isa, threads, [a, p, c], [n], [b, width])
    return p, c


def dedisperse(x, delays, widths, *, isa="auto", threads=1):
    x = np.require(x, requirements=["A", "C"])
    d, w = map(np.asarray, (delays, widths))
    if (
        x.ndim != 2
        or x.dtype != np.uint8
        or not x.size
        or len(x) > 2**24
        or x.size >= 2**31
        or d.ndim != 2
        or not d.size
        or d.shape[1] != len(x)
        or d.size >= 2**30
        or w.ndim != 1
        or not w.size
        or any(
            a.dtype.kind not in "iu" or a.min() < -(2**30) or a.max() >= 2**30
            for a in (w, d)
        )
    ):
        raise ValueError("packed data and integer delays required")
    d = np.array(d, dtype="i4", order="C", copy=True)
    d -= min(0, int(d.min()))
    w = np.require(w, dtype="i4", requirements=["A", "C"])
    n = x.shape[1] - int(d.max())
    if not 1 <= w.min() <= w.max() <= n or len(d) * len(w) * n >= 2**31:
        raise ValueError("window")
    scale = 1 / np.sqrt(len(x) * w.astype(float))
    out = np.empty((len(d), len(w), n))
    _call(3, isa, threads, [x, d, w, scale, out], [*x.shape, len(d), n, len(w)])
    return out


def lomb_scargle_exact(t, y, dy, start, step, count, *, isa="auto", threads=1):
    t, y, dy = [_finite(a, 1) for a in (t, y, dy)]
    count = index(count)
    if not (
        len(t) == len(y) == len(dy) >= 4
        and np.all(dy > 0)
        and np.ptp(y) > 0
        and 0 < count < 2**31 - 512
        and start > 0
        and step > 0
        and np.isfinite(start + step * count)
    ):
        raise ValueError("series")
    out = np.empty(count)
    _call(5, isa, threads, [t - t[0], y, dy, out], [len(t), count], [start, step])
    return out


# v3 xray_events cell construction and traceback, with optional debug predecessors.
def _cells(t, T, compat):
    r, n = t.shape
    if compat and n > 240:
        e = np.linspace(0, T, 241)
        cnt = np.stack([np.histogram(x, bins=e)[0] for x in t])
        return np.broadcast_to(e, (r, 241)), cnt, np.full(r, 240, np.int32)
    fresh = np.ones_like(t, bool)
    fresh[:, 1:] = t[:, 1:] != t[:, :-1]
    ids = np.cumsum(fresh, axis=1) - 1
    m = ids[:, -1] + 1
    ii, jj = np.where(fresh)
    u = np.zeros((r, n))
    u[ii, ids[ii, jj]] = t[ii, jj]
    one = m == 1
    first = t[:, 0]
    last = t[:, -1]
    pre = first > np.where(one, 1.0, 20.0)
    left = np.where(
        one,
        np.maximum(0.5, first - 0.5),
        np.maximum(1.0, first - np.minimum(10.0, 0.5 * (u[:, 1] - first))),
    )
    right = np.where(
        one,
        np.minimum(T, last + 0.5),
        np.minimum(
            T - 1.0, last + np.minimum(10.0, 0.5 * (last - u[np.arange(r), m - 2]))
        ),
    )
    post = np.where(one, right < T, T - last > 20.0)
    size = (m + pre + post).astype(np.int32)
    w = int(size.max())
    e = np.zeros((r, w + 1))
    e[pre, 1] = left[pre]
    sel = jj > 0
    i = ii[sel]
    j = jj[sel]
    e[i, ids[i, j] + pre[i]] = 0.5 * (t[i, j] + t[i, j - 1])
    e[post, size[post] - 1] = right[post]
    e[np.arange(r), size] = T
    key = ids + (np.arange(r) * w + pre)[:, None]
    return e, np.bincount(key.ravel(), minlength=r * w).reshape(r, w), size


def xray_blocks(
    times,
    T,
    p0=1.0e-4,
    *,
    compat=False,
    isa="auto",
    threads=1,
    trace=False,
    debug=False,
):
    """Rows share active exposure T. Return list of edges and final penalized scores.
    compat=True applies the production 240-cell histogram for n>240.
    trace=True also returns all prefix scores and cell counts for diagnostics.
    """
    t = np.asarray(times, float)
    if (
        t.ndim != 2
        or not len(t)
        or t.size >= 2**29
        or not np.isfinite(t).all()
        or not np.isfinite(T)
        or not 0 < p0 < 1
    ):
        raise ValueError("invalid input")
    r, n = t.shape
    if n < 2 or T <= 0:
        trivial = ([np.array([0.0, max(1.0, T)]) for _ in range(r)], np.zeros(r))
        return trivial + (np.zeros((r, 1)), np.zeros(r, int)) if trace else trivial
    e, c, size = _cells(np.clip(np.sort(t, axis=1), 0, T), T, compat)
    w = e.shape[1]

    def prefix(a):
        x = np.zeros((r, w))
        np.cumsum(a, axis=1, out=x[:, 1:])
        return x

    dp = np.zeros((r, w))
    prev = np.zeros((r, w), np.int32)
    prior = np.full(r, 4.0 - math.log(73.53 * p0 * n ** (-0.478)))
    _call(
        4,
        isa,
        threads,
        [prefix(c), prefix(np.maximum(1.0e-6, np.diff(e))), prior, size, dp, prev],
        [r, w],
    )
    if debug:
        return dp, prev, size
    edges = []
    for i, k in enumerate(size):
        cp = [e[i, k]]
        while k:
            k = prev[i, k]
            cp.append(e[i, k])
        edges.append(np.array(cp[::-1]))
    result = (edges, dp[np.arange(r), size])
    return result + (dp, size) if trace else result


def calibrate(name, *args, threads=1, repeats=5, seed=43, **kwargs):
    """Time a representative input once per workload, caching by name/thread count."""
    import time

    fn = globals()[NAMES[NAMES.index(name)]]
    if repeats < 1:
        raise ValueError("calibration needs positive repeats")
    rng = np.random.default_rng(seed)
    samples = {path: [] for path in available()}
    for _ in range(repeats):
        for path in rng.permutation(available()):
            start = time.perf_counter_ns()
            out = fn(*args, isa=path, threads=threads, **kwargs)
            samples[path].append((time.perf_counter_ns() - start) * 1.0e-6)
            del out
    policy[name, threads] = min(samples, key=lambda path: np.median(samples[path]))
    return samples
