"""Bounded uncompressed FITS ingest. Supply a validated HDU descriptor.
Byte intervals are half-open. One Ring per device, not safe for concurrent callers.
"""

import ssl
import struct
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPSConnection
from urllib.parse import quote

import numpy as np

SLOT = 32 << 20
GAP = 128 << 10


def plan(spans, capacity=SLOT, gap=GAP):
    """Pack (start,stop,tag) into (start,stop,list of original spans)."""
    groups = []
    for a, b, tag in sorted(spans, key=lambda t: t[0]):
        if not (0 <= a < b <= a + capacity):
            raise ValueError("invalid or oversized range")
        if groups and a <= groups[-1][1] + gap and b <= groups[-1][0] + capacity:
            groups[-1][1] = max(b, groups[-1][1])
            groups[-1][2].append((a, b, tag))
        else:
            groups.append([a, b, [(a, b, tag)]])
    return groups


def layout(meta):
    bp = meta["bitpix"]
    if bp not in (-32, -64, 16, 32):
        raise ValueError("unsupported BITPIX")
    return abs(bp) // 8, np.dtype("f4" if bp in (-32, 16) else "f8")


def make_plan(meta, centers=None, radius=20, merge=True, capacity=SLOT):
    h, w = meta["shape"]
    step, _ = layout(meta)
    if (
        capacity % step
        or meta["offset"] % step
        or meta["offset"] + h * w * step > meta["size"]
    ):
        raise ValueError("invalid layout")
    if centers is None:
        return [
            (i, min(meta["size"], i + capacity), [])
            for i in range(0, meta["size"], capacity)
        ]
    spans = []
    if radius < 0 or not len(centers):
        raise ValueError("invalid cutout")
    for i, (x, y) in enumerate(centers):
        if min(x, y, w - 1 - x, h - 1 - y) < radius:
            raise ValueError("edge cutout")
        a = meta["offset"] + ((int(y) - radius) * w + int(x) - radius) * step
        b = a + (2 * radius * w + 2 * radius + 1) * step
        if b - a > capacity:
            raise ValueError("cutout exceeds slot")
        spans.append((a, b, i))
    return (
        plan(spans, capacity) if merge else [(a, b, [(a, b, i)]) for a, b, i in spans]
    )


# Permute integer words before any floating point operations. Bypass identity
# transforms to retain the sign of zero and untouched NaN payloads.
CUDA = r"""
extern "C" __global__ void unpack(const unsigned char* src, void *dst, int bp,
 long long base, long long count, int width, int stride, double scale, double zero,
 long long blank) {
 long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=count) return;
 long long j=(i/width)*stride+i%width;
 if(bp==-32 || bp==16){
   float v;
   if(bp==16){
     int s=(short)__byte_perm(((const unsigned short*)src)[j],0,0x5401);
     if(s==blank){((float*)dst)[base+i]=__int_as_float(0x7fc00000); return;}
     v=(float)s;
   }else v=__uint_as_float(__byte_perm(((const unsigned*)src)[j],0,0x0123));
   if(bp==-32 && isnan(v)){((float*)dst)[base+i]=v; return;}
   if(scale!=1.) v=__fmul_rn(v,(float)scale);
   if(zero!=0.) v=__fadd_rn(v,(float)zero);
   ((float*)dst)[base+i]=v;
 }else{
   double v;
   const unsigned* p=(const unsigned*)src;
   if(bp==32){
     int s=(int)__byte_perm(p[j],0,0x0123);
     if(s==blank){((double*)dst)[base+i]=__hiloint2double(0x7ff80000,0); return;}
     v=(double)s;
   }else v=__hiloint2double(__byte_perm(p[2*j],0,0x0123),__byte_perm(p[2*j+1],0,0x0123));
   if(bp==-64 && isnan(v)){((double*)dst)[base+i]=v; return;}
   if(scale!=1.) v=__dmul_rn(v,scale);
   if(zero!=0.) v=__dadd_rn(v,zero);
   ((double*)dst)[base+i]=v;
 }
}
"""


class _Slot:
    def __init__(self, cp, n, ctx):
        self.host = cp.cuda.alloc_pinned_memory(n)
        self.buf = memoryview(self.host).cast("B")
        self.dev = cp.empty(n, dtype="u1")
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.done = cp.cuda.Event(disable_timing=True)
        self.ctx = ctx
        self.con = None
        self.host_name = None

    def close(self):
        if self.con:
            self.con.close()
        self.con = None

    def fetch(self, meta, a, b):
        host = meta["bucket"] + ".s3.us-east-1.amazonaws.com"
        if self.host_name != host:
            self.close()
            self.host_name = host
        for attempt in (1, 2):
            try:
                if self.con is None:
                    self.con = HTTPSConnection(host, timeout=20, context=self.ctx)
                self.con.request(
                    "GET",
                    "/" + quote(meta["key"]),
                    headers={
                        "Range": f"bytes={a}-{b - 1}",
                        "If-Match": meta["etag"],
                        "Accept-Encoding": "identity",
                    },
                )
                with self.con.getresponse() as r:
                    if (
                        r.status != 206
                        or r.getheader("Content-Range")
                        != f"bytes {a}-{b - 1}/{meta['size']}"
                        or r.getheader("ETag") != meta["etag"]
                        or r.length != b - a
                    ):
                        raise OSError(
                            f"unexpected range response {r.status} {r.getheader('Content-Range')}"
                        )
                    pos = 0
                    while pos < b - a:
                        n = r.readinto(self.buf[pos : min(pos + (1 << 20), b - a)])
                        if not n:
                            raise EOFError("short GET")
                        pos += n
                return attempt
            except Exception:
                self.close()
                if attempt == 2:
                    raise


class Ring:
    def __init__(self, slots=4, capacity=SLOT):
        import cupy as cp

        if not 1 <= slots <= 32 or capacity <= 0:
            raise ValueError("invalid capacity")
        self.cp = cp
        self.capacity = capacity
        self.unpack = cp.RawKernel(CUDA, "unpack", options=("--fmad=false",))
        self.unpack.compile()
        ctx = ssl.create_default_context()
        self.slots = [_Slot(cp, capacity, ctx) for _ in range(slots)]
        self.pool = ThreadPoolExecutor(max_workers=slots)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.pool.shutdown(wait=True)
        for s in self.slots:
            s.stream.synchronize()
            s.close()
        self.slots.clear()

    def convert(self, slot, ptr, out, meta, base, count, width, stride):
        self.unpack(
            ((count + 255) // 256,),
            (256,),
            (
                np.uint64(ptr),
                out,
                np.int32(meta["bitpix"]),
                np.int64(base),
                np.int64(count),
                np.int32(width),
                np.int32(stride),
                np.float64(meta.get("scale", 1)),
                np.float64(meta.get("zero", 0)),
                np.int64(
                    meta["blank"] if meta.get("blank") is not None else -(1 << 40)
                ),
            ),
            stream=slot.stream,
        )

    def read(self, meta, centers=None, radius=20, merge=True):
        jobs = make_plan(meta, centers, radius, merge, self.capacity)
        return self.execute(meta, jobs, radius)

    def execute(self, meta, jobs, radius=20):
        """Use only unchanged make_plan output with corresponding metadata and radius."""
        step, dtype = layout(meta)
        cp = self.cp
        side = 2 * radius + 1
        n = sum(len(j[2]) for j in jobs)
        out = cp.empty((n, side, side) if n else tuple(meta["shape"]), dtype=dtype)
        digest = sha256()
        requests = 0
        total = 0
        if not jobs or not self.slots or radius < 0:
            raise ValueError("empty plan, closed ring or invalid radius")
        tags = set()
        for a, b, cuts in jobs:
            if not (
                0 <= a < b <= meta["size"] and b - a <= self.capacity and a % step == 0
            ):
                raise ValueError("invalid job bounds")
            if bool(cuts) != bool(n):
                raise ValueError("mixed extraction and plane jobs")
            for start, stop, k in cuts:
                if not (
                    a <= start < stop <= b
                    and start % step == 0
                    and 0 <= k < n
                    and k not in tags
                    and stop - start == step * ((side - 1) * meta["shape"][1] + side)
                ):
                    raise ValueError("invalid extraction")
                tags.add(k)
        if not n and (
            jobs[0][0] != 0
            or jobs[-1][1] != meta["size"]
            or any(left[1] != right[0] for left, right in zip(jobs, jobs[1:]))
        ):
            raise ValueError("incomplete plane plan")
        size = len(self.slots)
        futures = {}

        def submit(i):
            a, b, _ = jobs[i]
            s = self.slots[i % size]
            futures[i] = self.pool.submit(s.fetch, meta, a, b)

        for i in range(min(size, len(jobs))):
            submit(i)
        try:
            for i, (a, b, cuts) in enumerate(jobs):
                s = self.slots[i % size]
                requests += futures.pop(i).result()
                total += b - a
                cp.cuda.runtime.memcpyAsync(
                    s.dev.data.ptr,
                    s.host.ptr,
                    b - a,
                    cp.cuda.runtime.memcpyHostToDevice,
                    s.stream.ptr,
                )
                s.done.record(s.stream)
                if cuts:
                    for start, stop, k in cuts:
                        self.convert(
                            s,
                            s.dev.data.ptr + start - a,
                            out,
                            meta,
                            k * side * side,
                            side * side,
                            side,
                            meta["shape"][1],
                        )
                else:
                    start = max(a, meta["offset"])
                    stop = min(b, meta["offset"] + out.size * step)
                    if stop > start:
                        count = (stop - start) // step
                        self.convert(
                            s,
                            s.dev.data.ptr + start - a,
                            out,
                            meta,
                            (start - meta["offset"]) // step,
                            count,
                            count,
                            count,
                        )
                # Ordered incremental SHA over the same pinned views, concurrent
                # with immutable H2D reads. No Python payload bytes materialized.
                digest.update(s.buf[: b - a])
                if i + size < len(jobs):
                    s.done.synchronize()
                    submit(i + size)
        finally:
            for f in futures.values():
                f.cancel()
                if not f.cancelled():
                    f.exception()
            for s in self.slots:
                s.stream.synchronize()
        return out, {
            "sha256": digest.hexdigest(),
            "wire_bytes": total,
            "requests": requests,
            "ranges": len(jobs),
        }


# Cache payload: codec bytes, sorted exceptional indices and original bit patterns.
_HEADER = struct.Struct("<4sQII")


def encode(frame, epsilon=None):
    """Return cache record and audit of pre-repair finite errors. Trusted local data."""
    import zfpy

    x = np.ascontiguousarray(frame)
    if x.dtype not in (np.float32, np.float64) or x.ndim != 2 or x.size >= 2**32:
        raise ValueError("expected native 2D float array")
    if epsilon is not None and not (0 < epsilon < np.inf):
        raise ValueError("invalid tolerance")
    special = ~np.isfinite(x)
    packed = zfpy.compress_numpy(
        np.where(special, 0, x), **({} if epsilon is None else {"tolerance": epsilon})
    )
    y = zfpy.decompress_numpy(packed)
    diff = np.abs(x[~special].astype(float) - y[~special].astype(float))
    bits = np.dtype(f"u{x.itemsize}")
    if epsilon is None:
        bad = (x.view(bits) != y.view(bits)) & ~special
    else:
        bad = np.zeros_like(special)
        bad[~special] = (~np.isfinite(diff)) | (diff > epsilon)
    idx = np.concatenate([np.flatnonzero(special), np.flatnonzero(bad)]).astype("<u4")
    extra = x.ravel()[idx].astype(x.dtype.newbyteorder("<"), copy=False)
    block = (
        _HEADER.pack(b"FR01", len(packed), int(special.sum()), int(bad.sum()))
        + packed
        + idx.tobytes()
        + extra.tobytes()
    )
    return block, {
        "payload_bytes": len(packed),
        "special": int(special.sum()),
        "repairs": int(bad.sum()),
        "bare_max_error": float(diff.max(initial=0)),
    }


def decode(block, *, repair=True):
    """Decode trusted FR01 records. repair=False is for bare-codec auditing only."""
    import zfpy

    magic, n, s, r = _HEADER.unpack_from(block)
    if magic != b"FR01":
        raise ValueError("unknown format")
    p = _HEADER.size
    y = zfpy.decompress_numpy(block[p : p + n])
    p += n
    if len(block) != p + (s + r) * (4 + y.itemsize):
        raise ValueError("bad cache length")
    count = s + r if repair else s
    idx = np.frombuffer(block, "<u4", count, p)
    y.ravel()[idx] = np.frombuffer(
        block, y.dtype.newbyteorder("<"), count, p + 4 * (s + r)
    )
    return y
