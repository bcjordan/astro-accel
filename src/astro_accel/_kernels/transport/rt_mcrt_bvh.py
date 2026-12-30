"""FP64 transport and variable-radius gather. CUDA compiled on demand on the worker."""

import ctypes as ct
import os
import subprocess
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent


from functools import lru_cache


@lru_cache(None)
def module(name, pixels=128):
    import cupy as cp

    return cp.RawModule(
        code=(here / name).read_text(),
        options=(
            f"-DMAP_SIZE={pixels}",
            "-std=c++17",
            "--fmad=false",
            "-I" + str(here),
        ),
    )


class Optix:
    """One active GAS, default CUDA stream. Build before launch, close after use."""

    def __init__(self, name, work):
        import cupy as cp

        # Fail early on workers without the ray tracing driver.
        ct.CDLL("libnvoptix.so.1")
        cp.cuda.runtime.free(0)
        cc = [
            "nvcc",
            "-std=c++17",
            "-I" + os.environ.get("OPTIX_INCLUDE_DIR", "/opt/optix/include"),
            "-arch=sm_89",
            "--fmad=false",
            "-O3",
        ]
        subprocess.run(
            cc + ["--ptx", "-DRT", str(here / name), "-o", str(work / "program.ptx")],
            check=True,
            timeout=75,
        )
        subprocess.run(
            cc
            + [
                "-shared",
                "-Xcompiler",
                "-fPIC",
                str(here / "optix_host.cu"),
                "-ldl",
                "-o",
                str(work / "pipeline.so"),
            ],
            check=True,
            timeout=75,
        )
        self.lib = ct.CDLL(str(work / "pipeline.so"))
        self.check(self.lib.setup((work / "program.ptx").read_bytes()))

    def check(self, rc):
        if rc:
            raise RuntimeError(f"OptiX status {rc}")

    def build(self, boxes):
        self.active = None
        handle = ct.c_uint64()
        self.check(
            self.lib.build(ct.c_void_p(boxes.data.ptr), len(boxes), ct.byref(handle))
        )
        self.handle = handle.value

    def launch(self, n, *args):
        import cupy as cp

        params = cp.asarray(
            np.array(
                [self.handle]
                + [
                    a.data.ptr if hasattr(a, "data") and hasattr(a.data, "ptr") else a
                    for a in args
                ],
                np.uint64,
            )
        )
        self.check(self.lib.launch(ct.c_void_p(params.data.ptr), params.nbytes, n))

    def close(self):
        self.check(self.lib.release())


def kernel(mod, name, n, *args):
    mod.get_function(name)(
        ((n + 127) // 128,),
        (128,),
        tuple(np.int32(x) if isinstance(x, int) else x for x in args),
    )


def reduce_boxes(mod, boxes, base):
    while base > 1:
        base //= 2
        kernel(mod, "level", base, boxes, base)


def neighbors(points, q, h, method="bvh", rt=None, token=None):
    """Return CSR offsets and original neighbor IDs. Unit cube [-.5,.5]^3, nonperiodic.
    Integer method = uniform cells per side. optix requires Optix('gather.cu').
    """
    import cupy as cp

    n, m = len(points), len(q)
    p, q, h = [cp.asarray(x, dtype=cp.float64, order="C") for x in (points, q, h)]
    assert p.shape == (n, 3) and q.shape == (m, 3) and h.shape == (m,)
    count = cp.zeros(m + 1, np.int32)
    if method == "optix":
        # Reverse point queries. Inflate float AABBs, retain double distance tests.
        # A pipeline has one mutable acceleration structure. Rebuild it on
        # every ordinary call, or when another plan displaced this one.
        if token is None or getattr(rt, "active", None) is not token:
            boxes = cp.concatenate(
                (q - h[:, None] - 2e-7, q + h[:, None] + 2e-7), axis=1
            ).astype(cp.float32)
            rt.build(boxes)
            rt.active = token

        def query(offset, out, write):
            count.fill(0)
            rt.launch(n, p, q, h, count, offset, out if write else 0)
    else:
        w = 0 if method == "bvh" else int(method)
        mod = module("gather.cu")

        def sortkey(a, width):
            key = cp.empty(len(a), cp.uint64)
            kernel(mod, "keys", len(a), a, key, len(a), width)
            return key, cp.argsort(key).astype(cp.int32)

        key, idx = sortkey(p, w)
        p = p[idx]
        _, order = sortkey(q, 0)
        base = 1 << (((n + 7) // 8 - 1).bit_length())
        boxes = cells = count
        if w:
            cells = cp.searchsorted(
                key[idx], cp.arange(w**3 + 1, dtype=cp.uint64)
            ).astype(cp.int32)
        else:
            boxes = cp.empty((2 * base, 6), cp.float64)
            kernel(mod, "leaves", base, p, n, boxes, base)
            reduce_boxes(mod, boxes, base)

        def query(offset, out, write):
            kernel(
                mod,
                "search",
                m,
                p,
                idx,
                n,
                q,
                order,
                h,
                m,
                boxes,
                base,
                cells,
                w,
                count,
                offset,
                out,
                write,
            )

    query(count, count, 0)
    offset = cp.cumsum(count, dtype=cp.int64)
    size = int(offset[-1])
    if size >= 2**31:
        raise OverflowError("CSR exceeds int32")
    offset = cp.roll(offset, 1).astype(cp.int32)
    offset[0] = 0
    out = cp.empty(size, cp.int32)
    query(offset, out, 1)
    return offset.get(), out.get()


def disk_grid():
    """Nonuniform edges and extinction per AU per unit equatorial optical depth."""

    def edges(inner):
        half = np.geomspace(inner, 1000.0, 32)
        return np.r_[-half[::-1], 0.0, half]

    def mid(e):
        return (e[1:] + e[:-1]) / 2

    e, z = edges(0.5), edges(0.02)
    r = np.hypot(mid(e)[:, None], mid(e)[None, :])[:, :, None]
    power = np.pi / 4 * (mid(z) / (125 * (r / 500) ** 1.125)) ** 2
    rho = np.where((r >= 1) & (r <= 1000) & (power < 40), np.exp(-power) / r, 0.0)
    rho /= rho[32:, 32, 32] @ np.diff(e)[32:]
    return np.r_[e, z], rho


def summary(tot, n, elapsed, wall):
    e, a, c, steps, sc, invalid = tot.T
    return dict(
        n=n,
        seconds=elapsed,
        wall=wall,
        steps=int(sum(steps)),
        steps_s=sum(steps) / elapsed,
        packets_s=n / elapsed,
        scatters=int(sum(sc)),
        invalid=int(sum(invalid)),
        escape=(4 * e / n).tolist(),
        absorb=(4 * a / n).tolist(),
        camera=(4 * c / n).tolist(),
        closure=float(max(abs(4 * (e + a) / n - 1))),
    )


def transfer(depth, n):
    """Trace n packets (multiple of four), return per-band statistics and peel-off maps."""
    import cupy as cp

    mode, pixels, first_id = "plain", 128, 0
    mod = module("disk.cu", pixels)
    sync = cp.cuda.runtime.deviceSynchronize
    sync()
    start = time.perf_counter()
    edges, rho = map(cp.asarray, disk_grid())
    boxes, bricks, base, occupied = rho, rho, 0, 0
    pack = cp.empty((n, 8), cp.float64)
    stats = cp.empty((n, 6), cp.float64)
    image = cp.zeros((4, pixels, pixels), cp.float64)
    q1, q2 = cp.empty(n, cp.int32), cp.empty(n, cp.int32)
    count = cp.empty(1, cp.int32)
    tau = int(np.float64(depth).view(np.uint64))
    sync()
    t = time.perf_counter()
    left = n
    for wave in range(128):
        count.fill(0)
        args = [
            edges,
            rho,
            boxes,
            bricks,
            base,
            pack,
            stats,
            image,
            q1,
            q2,
            count,
            wave,
            left,
            first_id,
            tau,
        ]
        par = cp.asarray(
            np.array(
                [0] + [a.data.ptr if hasattr(a, "data") else a for a in args], np.uint64
            )
        )
        kernel(mod, mode, left, par)
        left = int(count.get()[0])
        if left == 0:
            break
        q1, q2 = q2, q1
    elapsed = time.perf_counter() - t
    tot = stats.reshape(-1, 4, 6).sum(axis=0).get()
    image = image.get() * 4 / n
    s = summary(tot, n, elapsed, time.perf_counter() - start)
    s.update(capped=left, waves=wave + 1, bricks=occupied, depth=depth)

    return s, image
