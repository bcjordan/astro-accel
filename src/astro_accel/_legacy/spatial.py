"""Compatibility routines for spatial."""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import io
import os
import platform
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from .._cache import workspace

_PKG_DIR = Path(__file__).resolve().parent
_CPP_SRC = _PKG_DIR / "src" / "spatial_kernels.cpp"
_CUDA_SRC = _PKG_DIR / "src" / "cuda_kernels.cu"

_CPP_LIB = None
_CUDA_MOD = None


class _PairResult(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_int64),
        ("idx1", ctypes.POINTER(ctypes.c_int32)),
        ("idx2", ctypes.POINTER(ctypes.c_int32)),
        ("sep_arcsec", ctypes.POINTER(ctypes.c_double)),
        ("build_ms", ctypes.c_double),
        ("query_ms", ctypes.c_double),
    ]


def _load_cpp_lib():
    global _CPP_LIB
    if _CPP_LIB is not None:
        return _CPP_LIB
    if not _CPP_SRC.exists():
        raise FileNotFoundError(f"Missing C++ kernel source: {_CPP_SRC}")

    src_hash = hashlib.sha256(_CPP_SRC.read_bytes()).hexdigest()[:12]
    sys_tag = f"{platform.system().lower()}_{platform.machine().lower()}"
    cache_dir = workspace()
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libspatial_kernels_{sys_tag}_{src_hash}.so"

    if not so_path.exists():
        compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        if not compiler:
            raise RuntimeError("No C++17 compiler (g++/clang++) found on PATH")
        is_mac = platform.system() == "Darwin"
        is_arm = platform.machine().lower() in ("arm64", "aarch64")
        base_flags = [
            compiler,
            "-O3",
            "-std=c++17",
            "-fno-math-errno",
            "-funroll-loops",
            "-shared",
            "-fPIC",
        ]
        if is_arm:
            base_flags.append("-mcpu=native")
        else:
            base_flags.append("-march=native")

        tmp_so = so_path.with_suffix(".tmp.so")
        compiled = False
        if not is_mac:
            try:
                subprocess.check_call(
                    base_flags + ["-fopenmp", str(_CPP_SRC), "-o", str(tmp_so)]
                )
                compiled = True
            except subprocess.CalledProcessError:
                compiled = False
        else:
            # macOS Apple Silicon: try Homebrew libomp first, then fall back cleanly to single-thread NEON
            for omp_flags in (
                [
                    "-Xpreprocessor",
                    "-fopenmp",
                    "-I/opt/homebrew/opt/libomp/include",
                    "-L/opt/homebrew/opt/libomp/lib",
                    "-lomp",
                ],
                [
                    "-Xpreprocessor",
                    "-fopenmp",
                    "-I/usr/local/opt/libomp/include",
                    "-L/usr/local/opt/libomp/lib",
                    "-lomp",
                ],
            ):
                try:
                    subprocess.check_call(
                        base_flags + omp_flags + [str(_CPP_SRC), "-o", str(tmp_so)],
                        stderr=subprocess.DEVNULL,
                    )
                    compiled = True
                    break
                except subprocess.CalledProcessError:
                    continue
        if not compiled:
            subprocess.check_call(base_flags + [str(_CPP_SRC), "-o", str(tmp_so)])
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    p64 = ctypes.POINTER(ctypes.c_double)
    p32 = ctypes.POINTER(ctypes.c_int32)
    lib.cone_join_morton_cpp.argtypes = [
        p64,
        p64,
        ctypes.c_int32,
        p64,
        p64,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(_PairResult),
    ]
    lib.all_pairs_morton_cpp.argtypes = [
        p64,
        p64,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.POINTER(_PairResult),
    ]
    lib.knn1_morton_cpp.argtypes = [
        p64,
        p64,
        ctypes.c_int32,
        p64,
        p64,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_int32,
        p32,
        p64,
        p64,
        p64,
    ]
    lib.propagate_pm_cpp.argtypes = [
        p64,
        p64,
        p64,
        p64,
        p64,
        p64,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_int32,
        p64,
        p64,
    ]
    lib.deduplicate_sky_cpp.argtypes = [
        p64,
        p64,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_int32,
        p32,
        p64,
    ]
    lib.deduplicate_sky_cpp.restype = ctypes.c_int32
    lib.free_pair_result.argtypes = [ctypes.POINTER(_PairResult)]
    _CPP_LIB = lib
    return _CPP_LIB


def _load_cuda_mod():
    global _CUDA_MOD
    if _CUDA_MOD is not None:
        return _CUDA_MOD
    import cupy as cp

    _CUDA_MOD = cp.RawModule(code=_CUDA_SRC.read_text(), options=())
    return _CUDA_MOD


def available_backends() -> list[str]:
    """Return ordered list of usable acceleration backends on this machine."""
    avail = []
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() > 0 and _CUDA_SRC.exists():
            avail.append("cuda")
    except Exception:
        pass
    try:
        _load_cpp_lib()
        avail.append("cpp_omp")
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            avail.append("torch_cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            avail.append("torch_mps")
        else:
            avail.append("torch_cpu")
    except Exception:
        pass
    avail.append("scipy")
    return avail


def _resolve_backend(backend: str, n_work: int = 0) -> str:
    if backend != "auto":
        return backend
    avail = available_backends()
    # For small workloads (<50k), C++ OpenMP avoids GPU PCIe transfer latency
    if n_work < 50_000 and "cpp_omp" in avail:
        return "cpp_omp"
    return avail[0]


def _default_cell_scale(radius_arcsec: float, n_t: int) -> float:
    if radius_arcsec <= 10.0 and n_t >= 500_000:
        return 16.0
    if radius_arcsec <= 30.0:
        return 4.0
    return 1.0


def _build_cuda_morton_index(ra_t_d, dec_t_d, cell_h: float):
    import cupy as cp

    mod = _load_cuda_mod()
    n_t = int(ra_t_d.size)
    h = max(cell_h, 2.0 / 1048500.0)
    inv_h = np.float64(1.0 / h)
    max_grid = np.int32(min(1048570, int(np.ceil(2.0 / h)) + 1))

    ux = cp.empty(n_t, dtype=cp.float64)
    uy = cp.empty(n_t, dtype=cp.float64)
    uz = cp.empty(n_t, dtype=cp.float64)
    keys = cp.empty(n_t, dtype=cp.uint64)
    tpb = 256
    grid = (n_t + tpb - 1) // tpb
    mod.get_function("radec_to_xyz_morton_kernel")(
        (grid,),
        (tpb,),
        (ra_t_d, dec_t_d, np.int32(n_t), inv_h, max_grid, ux, uy, uz, keys),
    )
    order = cp.argsort(keys).astype(cp.int32)
    keys_s = keys[order]

    tx32 = cp.empty(n_t, dtype=cp.float32)
    ty32 = cp.empty(n_t, dtype=cp.float32)
    tz32 = cp.empty(n_t, dtype=cp.float32)
    tx64 = cp.empty(n_t, dtype=cp.float64)
    ty64 = cp.empty(n_t, dtype=cp.float64)
    tz64 = cp.empty(n_t, dtype=cp.float64)
    mod.get_function("gather_soa_kernel")(
        (grid,),
        (tpb,),
        (ux, uy, uz, order, np.int32(n_t), tx32, ty32, tz32, tx64, ty64, tz64),
    )

    diff = cp.flatnonzero(keys_s[1:] != keys_s[:-1]).astype(cp.int32) + 1
    run_starts = cp.concatenate([cp.zeros(1, dtype=cp.int32), diff])
    run_ends = cp.concatenate([diff, cp.array([n_t], dtype=cp.int32)])
    run_keys = keys_s[run_starts]
    n_runs = int(run_keys.size)

    cap = 64
    while cap < n_runs * 2 + 16:
        cap <<= 1
    mask = np.uint32(cap - 1)
    shift = np.uint32(64 - (cap.bit_length() - 1))
    ht_keys = cp.full(cap, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)
    ht_starts = cp.zeros(cap, dtype=cp.int32)
    ht_ends = cp.zeros(cap, dtype=cp.int32)
    mod.get_function("insert_hash_table_kernel")(
        ((n_runs + tpb - 1) // tpb,),
        (tpb,),
        (
            run_keys,
            run_starts,
            run_ends,
            np.int32(n_runs),
            mask,
            shift,
            ht_keys,
            ht_starts,
            ht_ends,
        ),
    )
    return dict(
        inv_h=inv_h,
        max_grid=max_grid,
        mask=mask,
        shift=shift,
        ht_keys=ht_keys,
        ht_starts=ht_starts,
        ht_ends=ht_ends,
        tx32=tx32,
        ty32=ty32,
        tz32=tz32,
        tx64=tx64,
        ty64=ty64,
        tz64=tz64,
        orig_idx=order,
    )


def cone_join(
    ra_q: np.ndarray,
    dec_q: np.ndarray,
    ra_t: np.ndarray,
    dec_t: np.ndarray,
    radius_arcsec: float,
    backend: str = "auto",
    cell_scale: Optional[float] = None,
    n_threads: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact all-match spherical cone join returning (idx_q, idx_t, sep_arcsec)."""
    rq = np.ascontiguousarray(ra_q, dtype=np.float64)
    dq = np.ascontiguousarray(dec_q, dtype=np.float64)
    rt = np.ascontiguousarray(ra_t, dtype=np.float64)
    dt = np.ascontiguousarray(dec_t, dtype=np.float64)
    if len(rq) == 0 or len(rt) == 0 or radius_arcsec < 0.0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )

    be = _resolve_backend(backend, n_work=max(len(rq), len(rt)))
    cs = (
        float(cell_scale)
        if cell_scale is not None
        else _default_cell_scale(radius_arcsec, len(rt))
    )

    if be == "cuda":
        import cupy as cp

        mod = _load_cuda_mod()
        rq_d, dq_d = cp.asarray(rq), cp.asarray(dq)
        rt_d, dt_d = cp.asarray(rt), cp.asarray(dt)
        d_max = 2.0 * np.sin(0.5 * radius_arcsec * (np.pi / (180.0 * 3600.0)))
        d2_max = np.float64(d_max * d_max)
        d2_f32_hi = np.float32((d_max + 2.0e-6) ** 2)
        idx = _build_cuda_morton_index(rt_d, dt_d, d_max * cs)

        n_q = int(rq_d.size)
        qx = cp.empty(n_q, dtype=cp.float64)
        qy = cp.empty(n_q, dtype=cp.float64)
        qz = cp.empty(n_q, dtype=cp.float64)
        q_keys = cp.empty(n_q, dtype=cp.uint64)
        tpb = 256
        gq = (n_q + tpb - 1) // tpb
        mod.get_function("radec_to_xyz_morton_kernel")(
            (gq,),
            (tpb,),
            (
                rq_d,
                dq_d,
                np.int32(n_q),
                idx["inv_h"],
                idx["max_grid"],
                qx,
                qy,
                qz,
                q_keys,
            ),
        )
        q_order = cp.argsort(q_keys).astype(cp.int32)
        counts = cp.empty(n_q, dtype=cp.int32)
        use_warp = radius_arcsec >= 60.0
        if use_warp:
            gw = (n_q + 7) // 8
            mod.get_function("cone_join_warp_count_kernel")(
                (gw,),
                (256,),
                (
                    qx,
                    qy,
                    qz,
                    q_order,
                    np.int32(1),
                    np.int32(n_q),
                    idx["ht_keys"],
                    idx["ht_starts"],
                    idx["ht_ends"],
                    idx["mask"],
                    idx["shift"],
                    idx["inv_h"],
                    idx["max_grid"],
                    idx["tx32"],
                    idx["ty32"],
                    idx["tz32"],
                    idx["tx64"],
                    idx["ty64"],
                    idx["tz64"],
                    d2_f32_hi,
                    d2_max,
                    counts,
                ),
            )
        else:
            mod.get_function("cone_join_1tpq_count_kernel")(
                (gq,),
                (tpb,),
                (
                    qx,
                    qy,
                    qz,
                    q_order,
                    np.int32(1),
                    np.int32(n_q),
                    idx["ht_keys"],
                    idx["ht_starts"],
                    idx["ht_ends"],
                    idx["mask"],
                    idx["shift"],
                    idx["inv_h"],
                    idx["max_grid"],
                    idx["tx32"],
                    idx["ty32"],
                    idx["tz32"],
                    idx["tx64"],
                    idx["ty64"],
                    idx["tz64"],
                    d2_f32_hi,
                    d2_max,
                    counts,
                ),
            )
        offs = cp.empty(n_q + 1, dtype=cp.int64)
        offs[0] = 0
        cp.cumsum(counts, dtype=cp.int64, out=offs[1:])
        total = int(offs[-1].get())
        if total == 0:
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
            )
        o1 = cp.empty(total, dtype=cp.int32)
        o2 = cp.empty(total, dtype=cp.int32)
        os_ = cp.empty(total, dtype=cp.float64)
        if use_warp:
            mod.get_function("cone_join_warp_emit_kernel")(
                (gw,),
                (256,),
                (
                    qx,
                    qy,
                    qz,
                    q_order,
                    np.int32(1),
                    np.int32(n_q),
                    idx["ht_keys"],
                    idx["ht_starts"],
                    idx["ht_ends"],
                    idx["mask"],
                    idx["shift"],
                    idx["inv_h"],
                    idx["max_grid"],
                    idx["tx32"],
                    idx["ty32"],
                    idx["tz32"],
                    idx["tx64"],
                    idx["ty64"],
                    idx["tz64"],
                    idx["orig_idx"],
                    d2_f32_hi,
                    d2_max,
                    offs,
                    o1,
                    o2,
                    os_,
                ),
            )
        else:
            mod.get_function("cone_join_1tpq_emit_kernel")(
                (gq,),
                (tpb,),
                (
                    qx,
                    qy,
                    qz,
                    q_order,
                    np.int32(1),
                    np.int32(n_q),
                    idx["ht_keys"],
                    idx["ht_starts"],
                    idx["ht_ends"],
                    idx["mask"],
                    idx["shift"],
                    idx["inv_h"],
                    idx["max_grid"],
                    idx["tx32"],
                    idx["ty32"],
                    idx["tz32"],
                    idx["tx64"],
                    idx["ty64"],
                    idx["tz64"],
                    idx["orig_idx"],
                    d2_f32_hi,
                    d2_max,
                    offs,
                    o1,
                    o2,
                    os_,
                ),
            )
        return o1.get(), o2.get(), os_.get()

    if be == "cpp_omp":
        lib = _load_cpp_lib()
        p64 = ctypes.POINTER(ctypes.c_double)
        pr = _PairResult()
        # mode_flags=5: FP32 SIMD coarse filter + cell-batched Morton lookup
        lib.cone_join_morton_cpp(
            rq.ctypes.data_as(p64),
            dq.ctypes.data_as(p64),
            len(rq),
            rt.ctypes.data_as(p64),
            dt.ctypes.data_as(p64),
            len(rt),
            float(radius_arcsec),
            cs,
            5,
            int(n_threads),
            ctypes.byref(pr),
        )
        n = pr.count
        if n > 0:
            i1 = np.ctypeslib.as_array(pr.idx1, shape=(n,)).copy()
            i2 = np.ctypeslib.as_array(pr.idx2, shape=(n,)).copy()
            sp = np.ctypeslib.as_array(pr.sep_arcsec, shape=(n,)).copy()
        else:
            i1 = np.empty(0, dtype=np.int32)
            i2 = np.empty(0, dtype=np.int32)
            sp = np.empty(0, dtype=np.float64)
        lib.free_pair_result(ctypes.byref(pr))
        return i1, i2, sp

    if be.startswith("torch"):
        import torch

        dev_name = (
            be.split("_", 1)[1]
            if "_" in be
            else (
                "cuda"
                if torch.cuda.is_available()
                else (
                    "mps"
                    if hasattr(torch.backends, "mps")
                    and torch.backends.mps.is_available()
                    else "cpu"
                )
            )
        )
        dev = torch.device(dev_name)
        r_rad = radius_arcsec * (np.pi / (180.0 * 3600.0))
        d_max = 2.0 * np.sin(0.5 * r_rad)
        d2_max = d_max * d_max
        d2_f32_hi = float((d_max + 2.0e-6) ** 2)
        h = max(d_max * cs, 2.0 / 260000.0)
        inv_h = 1.0 / h
        max_g = int(np.ceil(2.0 * inv_h)) + 2
        sy = max_g + 2
        sx = sy * sy

        # Compute exact FP64 unit vectors on CPU if MPS (MPS has no float64), else on target device
        def _xyz64_np(r_arr, d_arr):
            a, b = np.deg2rad(r_arr), np.deg2rad(d_arr)
            cb = np.cos(b)
            return np.cos(a) * cb, np.sin(a) * cb, np.sin(b)

        tx64_np, ty64_np, tz64_np = _xyz64_np(rt, dt)
        qx64_np, qy64_np, qz64_np = _xyz64_np(rq, dq)

        tx32 = torch.as_tensor(tx64_np.astype(np.float32), device=dev)
        ty32 = torch.as_tensor(ty64_np.astype(np.float32), device=dev)
        tz32 = torch.as_tensor(tz64_np.astype(np.float32), device=dev)
        ix = torch.clamp(((tx32 + 1.0) * inv_h).to(torch.int64), 0, max_g)
        iy = torch.clamp(((ty32 + 1.0) * inv_h).to(torch.int64), 0, max_g)
        iz = torch.clamp(((tz32 + 1.0) * inv_h).to(torch.int64), 0, max_g)
        tk = ix * sx + iy * sy + iz
        order = torch.argsort(tk)
        tk_s = tk[order]
        tx32 = tx32[order]
        ty32 = ty32[order]
        tz32 = tz32[order]
        uk, uc = torch.unique_consecutive(tk_s, return_counts=True)
        ce = torch.cumsum(uc, dim=0)
        cs_ = ce - uc

        qx32 = torch.as_tensor(qx64_np.astype(np.float32), device=dev)
        qy32 = torch.as_tensor(qy64_np.astype(np.float32), device=dev)
        qz32 = torch.as_tensor(qz64_np.astype(np.float32), device=dev)
        qbase = (
            torch.clamp(((qx32 + 1.0) * inv_h).to(torch.int64), 0, max_g) * sx
            + torch.clamp(((qy32 + 1.0) * inv_h).to(torch.int64), 0, max_g) * sy
            + torch.clamp(((qz32 + 1.0) * inv_h).to(torch.int64), 0, max_g)
        )
        offs27 = torch.tensor(
            [
                dx * sx + dy * sy + dz
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            ],
            dtype=torch.int64,
            device=dev,
        )
        order_np = order.cpu().numpy()
        n_u = int(uk.numel())
        out_q, out_t, out_s = [], [], []
        for b0 in range(0, len(rq), 250_000):
            b1 = min(len(rq), b0 + 250_000)
            fk = (qbase[b0:b1, None] + offs27[None, :]).reshape(-1)
            pos = torch.searchsorted(uk, fk)
            pos_c = torch.clamp(pos, 0, n_u - 1)
            valid = (pos < n_u) & (uk[pos_c] == fk)
            hidx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            if hidx.numel() == 0:
                continue
            ql = (hidx // 27) + b0
            ui = pos_c[hidx]
            st = cs_[ui]
            ln = uc[ui]
            tot = int(ln.sum().item())
            if tot == 0:
                continue
            cq = torch.repeat_interleave(ql, ln)
            ge = torch.cumsum(ln, dim=0)
            gs = ge - ln
            ct = (
                torch.arange(tot, device=dev, dtype=torch.int64)
                - torch.repeat_interleave(gs, ln)
                + torch.repeat_interleave(st, ln)
            )
            dxf = qx32[cq] - tx32[ct]
            dyf = qy32[cq] - ty32[ct]
            dzf = qz32[cq] - tz32[ct]
            keep = (dxf * dxf + dyf * dyf + dzf * dzf) <= d2_f32_hi
            cq_np = cq[keep].cpu().numpy()
            ct_orig = order_np[ct[keep].cpu().numpy()]
            if len(cq_np) == 0:
                continue
            dx = qx64_np[cq_np] - tx64_np[ct_orig]
            dy = qy64_np[cq_np] - ty64_np[ct_orig]
            dz = qz64_np[cq_np] - tz64_np[ct_orig]
            d2 = dx * dx + dy * dy + dz * dz
            ok = d2 <= d2_max
            out_q.append(cq_np[ok].astype(np.int32))
            out_t.append(ct_orig[ok].astype(np.int32))
            out_s.append(
                2.0
                * np.arcsin(np.clip(0.5 * np.sqrt(d2[ok]), 0.0, 1.0))
                * 206264.80624709636
            )
        if not out_q:
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
            )
        return np.concatenate(out_q), np.concatenate(out_t), np.concatenate(out_s)

    # SciPy exact fallback
    from scipy.spatial import cKDTree

    def _xyz(r, d):
        a, b = np.deg2rad(r), np.deg2rad(d)
        cb = np.cos(b)
        return np.column_stack((np.cos(a) * cb, np.sin(a) * cb, np.sin(b)))

    xyz_t = _xyz(rt, dt)
    xyz_q = _xyz(rq, dq)
    chord = 2.0 * np.sin(0.5 * radius_arcsec * (np.pi / (180.0 * 3600.0)))
    res = cKDTree(xyz_t).query_ball_point(
        xyz_q, r=chord, workers=(n_threads if n_threads > 0 else -1)
    )
    lens = np.fromiter((len(x) for x in res), dtype=np.int64, count=len(rq))
    tot = int(lens.sum())
    if tot == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
    i1 = np.repeat(np.arange(len(rq), dtype=np.int32), lens)
    i2 = np.fromiter((j for sub in res for j in sub), dtype=np.int32, count=tot)
    d2 = np.sum((xyz_q[i1] - xyz_t[i2]) ** 2, axis=1)
    sep = 2.0 * np.arcsin(np.clip(0.5 * np.sqrt(d2), 0.0, 1.0)) * 206264.80624709636
    return i1, i2, sep


def all_pairs(
    ra: np.ndarray,
    dec: np.ndarray,
    r_max_arcsec: float,
    r_min_arcsec: float = 0.0,
    backend: str = "auto",
    cell_scale: float = 2.0,
    n_threads: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact unordered all-pairs spherical neighbor search (i < j, r_min <= sep <= r_max)."""
    r = np.ascontiguousarray(ra, dtype=np.float64)
    d = np.ascontiguousarray(dec, dtype=np.float64)
    if len(r) <= 1 or r_max_arcsec <= 0.0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )

    be = _resolve_backend(backend, n_work=len(r))
    if be == "cuda":
        import cupy as cp

        mod = _load_cuda_mod()
        ra_d, dec_d = cp.asarray(r), cp.asarray(d)
        d_max = 2.0 * np.sin(0.5 * r_max_arcsec * (np.pi / (180.0 * 3600.0)))
        d2_max = np.float64(d_max * d_max)
        d_min = (
            2.0 * np.sin(0.5 * r_min_arcsec * (np.pi / (180.0 * 3600.0)))
            if r_min_arcsec > 0
            else 0.0
        )
        d2_min = np.float64(d_min * d_min)
        d2_f32_hi = np.float32((d_max + 2.0e-6) ** 2)
        idx = _build_cuda_morton_index(ra_d, dec_d, d_max * cell_scale)
        n = int(ra_d.size)
        counts = cp.empty(n, dtype=cp.int32)
        gw = (n + 7) // 8
        mod.get_function("all_pairs_warp_count_kernel")(
            (gw,),
            (256,),
            (
                np.int32(n),
                idx["ht_keys"],
                idx["ht_starts"],
                idx["ht_ends"],
                idx["mask"],
                idx["shift"],
                idx["inv_h"],
                idx["max_grid"],
                idx["tx32"],
                idx["ty32"],
                idx["tz32"],
                idx["tx64"],
                idx["ty64"],
                idx["tz64"],
                d2_f32_hi,
                d2_min,
                d2_max,
                counts,
            ),
        )
        offs = cp.empty(n + 1, dtype=cp.int64)
        offs[0] = 0
        cp.cumsum(counts, dtype=cp.int64, out=offs[1:])
        total = int(offs[-1].get())
        if total == 0:
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
            )
        o1 = cp.empty(total, dtype=cp.int32)
        o2 = cp.empty(total, dtype=cp.int32)
        os_ = cp.empty(total, dtype=cp.float64)
        mod.get_function("all_pairs_warp_emit_kernel")(
            (gw,),
            (256,),
            (
                np.int32(n),
                idx["ht_keys"],
                idx["ht_starts"],
                idx["ht_ends"],
                idx["mask"],
                idx["shift"],
                idx["inv_h"],
                idx["max_grid"],
                idx["tx32"],
                idx["ty32"],
                idx["tz32"],
                idx["tx64"],
                idx["ty64"],
                idx["tz64"],
                idx["orig_idx"],
                d2_f32_hi,
                d2_min,
                d2_max,
                offs,
                o1,
                o2,
                os_,
            ),
        )
        return o1.get(), o2.get(), os_.get()

    if be == "cpp_omp":
        lib = _load_cpp_lib()
        p64 = ctypes.POINTER(ctypes.c_double)
        pr = _PairResult()
        lib.all_pairs_morton_cpp(
            r.ctypes.data_as(p64),
            d.ctypes.data_as(p64),
            len(r),
            float(r_min_arcsec),
            float(r_max_arcsec),
            float(cell_scale),
            int(n_threads),
            ctypes.byref(pr),
        )
        n = pr.count
        if n > 0:
            i1 = np.ctypeslib.as_array(pr.idx1, shape=(n,)).copy()
            i2 = np.ctypeslib.as_array(pr.idx2, shape=(n,)).copy()
            sp = np.ctypeslib.as_array(pr.sep_arcsec, shape=(n,)).copy()
        else:
            i1 = np.empty(0, dtype=np.int32)
            i2 = np.empty(0, dtype=np.int32)
            sp = np.empty(0, dtype=np.float64)
        lib.free_pair_result(ctypes.byref(pr))
        return i1, i2, sp

    from scipy.spatial import cKDTree

    a, b = np.deg2rad(r), np.deg2rad(d)
    cb = np.cos(b)
    xyz = np.column_stack((np.cos(a) * cb, np.sin(a) * cb, np.sin(b)))
    c_max = 2.0 * np.sin(0.5 * r_max_arcsec * (np.pi / (180.0 * 3600.0)))
    pairs = cKDTree(xyz).query_pairs(r=c_max, output_type="ndarray")
    if len(pairs) == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
    d2 = np.sum((xyz[pairs[:, 0]] - xyz[pairs[:, 1]]) ** 2, axis=1)
    sep = 2.0 * np.arcsin(np.clip(0.5 * np.sqrt(d2), 0.0, 1.0)) * 206264.80624709636
    if r_min_arcsec > 0.0:
        m = sep >= r_min_arcsec
        return pairs[m, 0].astype(np.int32), pairs[m, 1].astype(np.int32), sep[m]
    return pairs[:, 0].astype(np.int32), pairs[:, 1].astype(np.int32), sep


def knn_sky(
    ra_q: np.ndarray,
    dec_q: np.ndarray,
    ra_t: np.ndarray,
    dec_t: np.ndarray,
    k: int = 1,
    backend: str = "auto",
    n_threads: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact spherical k-NN returning (idx_t, sep_arcsec)."""
    rq = np.ascontiguousarray(ra_q, dtype=np.float64)
    dq = np.ascontiguousarray(dec_q, dtype=np.float64)
    rt = np.ascontiguousarray(ra_t, dtype=np.float64)
    dt = np.ascontiguousarray(dec_t, dtype=np.float64)
    be = _resolve_backend(backend, n_work=len(rq))
    if k == 1 and be in ("cpp_omp", "cuda"):
        try:
            lib = _load_cpp_lib()
            p64 = ctypes.POINTER(ctypes.c_double)
            p32 = ctypes.POINTER(ctypes.c_int32)
            oi = np.empty(len(rq), dtype=np.int32)
            os_ = np.empty(len(rq), dtype=np.float64)
            bm, qm = ctypes.c_double(), ctypes.c_double()
            lib.knn1_morton_cpp(
                rq.ctypes.data_as(p64),
                dq.ctypes.data_as(p64),
                len(rq),
                rt.ctypes.data_as(p64),
                dt.ctypes.data_as(p64),
                len(rt),
                0.0,
                int(n_threads),
                oi.ctypes.data_as(p32),
                os_.ctypes.data_as(p64),
                ctypes.byref(bm),
                ctypes.byref(qm),
            )
            return oi, os_
        except Exception:
            pass
    from scipy.spatial import cKDTree

    def _xyz(r, d):
        a, b = np.deg2rad(r), np.deg2rad(d)
        cb = np.cos(b)
        return np.column_stack((np.cos(a) * cb, np.sin(a) * cb, np.sin(b)))

    dd, ii = cKDTree(_xyz(rt, dt)).query(
        _xyz(rq, dq), k=k, workers=(n_threads if n_threads > 0 else -1)
    )
    sep = 2.0 * np.arcsin(np.clip(0.5 * dd, 0.0, 1.0)) * 206264.80624709636
    return ii.astype(np.int32), sep


def propagate_pm(
    ra: np.ndarray,
    dec: np.ndarray,
    pmra: np.ndarray,
    pmdec: np.ndarray,
    dt_yr: float,
    plx: Optional[np.ndarray] = None,
    rv: Optional[np.ndarray] = None,
    backend: str = "auto",
    n_threads: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rigorous 3D spherical Hipparcos/Gaia triad proper-motion epoch propagation."""
    r = np.ascontiguousarray(ra, dtype=np.float64)
    d = np.ascontiguousarray(dec, dtype=np.float64)
    pr = np.ascontiguousarray(pmra, dtype=np.float64)
    pd = np.ascontiguousarray(pmdec, dtype=np.float64)
    has_rv = (plx is not None) and (rv is not None)
    plx_a = np.ascontiguousarray(plx, dtype=np.float64) if has_rv else None
    rv_a = np.ascontiguousarray(rv, dtype=np.float64) if has_rv else None
    be = _resolve_backend(backend, n_work=len(r))

    if be == "cuda":
        import cupy as cp

        mod = _load_cuda_mod()
        rd, dd, prd, pdd = cp.asarray(r), cp.asarray(d), cp.asarray(pr), cp.asarray(pd)
        plxd = cp.asarray(plx_a) if has_rv else cp.zeros(1, dtype=cp.float64)
        rvd = cp.asarray(rv_a) if has_rv else cp.zeros(1, dtype=cp.float64)
        ora = cp.empty_like(rd)
        odec = cp.empty_like(dd)
        n = int(len(r))
        mod.get_function("propagate_pm_cuda_kernel")(
            ((n + 255) // 256,),
            (256,),
            (
                rd,
                dd,
                prd,
                pdd,
                plxd,
                rvd,
                np.int32(1 if has_rv else 0),
                np.int32(n),
                np.float64(dt_yr),
                ora,
                odec,
            ),
        )
        return ora.get(), odec.get()

    if be == "cpp_omp":
        lib = _load_cpp_lib()
        p64 = ctypes.POINTER(ctypes.c_double)
        ora = np.empty_like(r)
        odec = np.empty_like(d)
        null_p = ctypes.cast(0, p64)
        lib.propagate_pm_cpp(
            r.ctypes.data_as(p64),
            d.ctypes.data_as(p64),
            pr.ctypes.data_as(p64),
            pd.ctypes.data_as(p64),
            plx_a.ctypes.data_as(p64) if has_rv else null_p,
            rv_a.ctypes.data_as(p64) if has_rv else null_p,
            len(r),
            float(dt_yr),
            int(n_threads),
            ora.ctypes.data_as(p64),
            odec.ctypes.data_as(p64),
        )
        return ora, odec

    # NumPy exact fallback
    a, b = np.deg2rad(r), np.deg2rad(d)
    sa, ca = np.sin(a), np.cos(a)
    sb, cb = np.sin(b), np.cos(b)
    k = (np.pi / (180.0 * 3600.0 * 1000.0)) * dt_yr
    ma, md = pr * k, pd * k
    rs = 1.0
    if has_rv:
        kms_mas_to_rad_yr = (
            (86400.0 * 365.25 / 149597870.7) * 1e-3 * (np.pi / (180.0 * 3600.0))
        )
        valid = (plx_a > 0.0) & np.isfinite(rv_a)
        rs = np.where(valid, 1.0 + rv_a * plx_a * kms_mas_to_rad_yr * dt_yr, 1.0)
    x = rs * (cb * ca) - sa * ma - sb * ca * md
    y = rs * (cb * sa) + ca * ma - sb * sa * md
    z = rs * sb + cb * md
    return np.rad2deg(np.arctan2(y, x)) % 360.0, np.rad2deg(
        np.arctan2(z, np.hypot(x, y))
    )


def deduplicate_sky(
    ra: np.ndarray,
    dec: np.ndarray,
    radius_arcsec: float = 5.0,
    backend: str = "auto",
    n_threads: int = 0,
) -> Tuple[np.ndarray, int]:
    """Fused spherical neighbor graph + parallel Union-Find sky deduplication.
    Returns (canonical_root_labels, n_unique_clusters).
    """
    r = np.ascontiguousarray(ra, dtype=np.float64)
    d = np.ascontiguousarray(dec, dtype=np.float64)
    n = len(r)
    if n == 0:
        return np.empty(0, dtype=np.int32), 0
    be = _resolve_backend(backend, n_work=n)

    if be == "cuda":
        import cupy as cp

        mod = _load_cuda_mod()
        i1, i2, _ = all_pairs(r, d, radius_arcsec, 0.0, backend="cuda", cell_scale=4.0)
        parent = cp.empty(n, dtype=cp.int32)
        g_n = (n + 255) // 256
        mod.get_function("uf_init_kernel")((g_n,), (256,), (parent, np.int32(n)))
        if len(i1) > 0:
            p1_d, p2_d = cp.asarray(i1), cp.asarray(i2)
            m = int(len(i1))
            mod.get_function("uf_union_edges_kernel")(
                ((m + 255) // 256,), (256,), (p1_d, p2_d, np.int64(m), parent)
            )
        mod.get_function("uf_flatten_kernel")((g_n,), (256,), (parent, np.int32(n)))
        n_comp = int(cp.sum(parent == cp.arange(n, dtype=cp.int32)).get())
        return parent.get(), n_comp

    if be == "cpp_omp":
        lib = _load_cpp_lib()
        p64 = ctypes.POINTER(ctypes.c_double)
        p32 = ctypes.POINTER(ctypes.c_int32)
        labels = np.empty(n, dtype=np.int32)
        out_ms = ctypes.c_double()
        n_comp = lib.deduplicate_sky_cpp(
            r.ctypes.data_as(p64),
            d.ctypes.data_as(p64),
            n,
            float(radius_arcsec),
            int(n_threads),
            labels.ctypes.data_as(p32),
            ctypes.byref(out_ms),
        )
        return labels, int(n_comp)

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    i1, i2, _ = all_pairs(r, d, radius_arcsec, 0.0, backend="scipy")
    g = csr_matrix((np.ones(len(i1), dtype=np.int8), (i1, i2)), shape=(n, n))
    nc, labs = connected_components(g, directed=False)
    min_root = np.full(nc, n, dtype=np.int32)
    np.minimum.at(min_root, labs, np.arange(n, dtype=np.int32))
    return min_root[labs], int(nc)


def stream_hats_pruned(
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
    shard_keys: Sequence[str],
    s3_bucket: str,
    columns: Sequence[str],
    ra_col: str = "objra",
    dec_col: str = "objdec",
    region: str = "us-east-1",
    engine: str = "auto",
):
    """Stream spatially pruned Parquet rows from S3 HATS/HEALPix archives with row-group pushdown.

    Supports:
      - 'obstore': async Rust S3 footer + coalesced byte-range row-group pruning (lowest wire bytes)
      - 'polars': parallel Rust scan_parquet with column projection + predicate pushdown
      - 'duckdb': multi-threaded httpfs Parquet pushdown
    """
    if engine == "auto":
        try:
            import obstore  # noqa: F401

            engine = "obstore"
        except ImportError:
            try:
                import polars  # noqa: F401

                engine = "polars"
            except ImportError:
                engine = "duckdb"

    if engine == "polars":
        import polars as pl

        urls = [f"s3://{s3_bucket}/{k}" for k in shard_keys]
        return (
            pl.scan_parquet(
                urls,
                storage_options={"aws_region": region, "aws_skip_signature": "true"},
            )
            .filter(
                (pl.col(ra_col) >= ra_min)
                & (pl.col(ra_col) <= ra_max)
                & (pl.col(dec_col) >= dec_min)
                & (pl.col(dec_col) <= dec_max)
            )
            .select(list(columns))
            .collect()
            .to_arrow()
        )

    if engine == "duckdb":
        import duckdb

        con = duckdb.connect()
        con.execute(
            f"INSTALL httpfs; LOAD httpfs; SET s3_region='{region}'; SET s3_access_key_id=''; SET s3_secret_access_key='';"
        )
        urls = [
            f"https://{s3_bucket}.s3.{region}.amazonaws.com/{k}" for k in shard_keys
        ]
        cols_sql = ", ".join(columns)
        return con.execute(
            f"SELECT {cols_sql} FROM read_parquet({urls}) "
            f"WHERE {ra_col} BETWEEN {ra_min} AND {ra_max} AND {dec_col} BETWEEN {dec_min} AND {dec_max}"
        ).fetch_arrow_table()

    # obstore async footer + row-group min/max pruning + coalesced range reads
    import obstore as obs
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from obstore.store import S3Store

    store = S3Store(s3_bucket, region=region, skip_signature=True)
    req_cols = list(dict.fromkeys(list(columns) + [ra_col, dec_col]))

    async def _fetch_one(key: str):
        meta_obj = await obs.head_async(store, key)
        fsize = meta_obj["size"]
        tail_len = min(fsize, 65536)
        tail = bytes(
            await obs.get_range_async(store, key, start=fsize - tail_len, end=fsize)
        )
        flen = struct.unpack("<I", tail[-8:-4])[0]
        if flen + 8 > tail_len:
            tail = bytes(
                await obs.get_range_async(
                    store, key, start=fsize - (flen + 8), end=fsize
                )
            )

        class _Foot(io.RawIOBase):
            def __init__(self, sz, tl):
                self._sz = sz
                self._tl = tl
                self._ts = sz - len(tl)
                self._p = 0

            def readable(self):
                return True

            def seekable(self):
                return True

            def seek(self, o, w=0):
                self._p = o if w == 0 else (self._p + o if w == 1 else self._sz + o)
                return self._p

            def tell(self):
                return self._p

            def readinto(self, b):
                if self._p == 0 and len(b) == 4:
                    b[:4] = b"PAR1"
                    self._p += 4
                    return 4
                rel = self._p - self._ts
                av = min(len(b), len(self._tl) - rel)
                b[:av] = self._tl[rel : rel + av]
                self._p += av
                return av

        pf_meta = pq.ParquetFile(_Foot(fsize, tail)).metadata
        cset = set(req_cols)
        kept_rgs, raw_r = [], []
        for rgi in range(pf_meta.num_row_groups):
            rg = pf_meta.row_group(rgi)
            skip = False
            for ci in range(rg.num_columns):
                c = rg.column(ci)
                if (
                    c.path_in_schema == ra_col
                    and c.is_stats_set
                    and (c.statistics.max < ra_min or c.statistics.min > ra_max)
                ):
                    skip = True
                    break
                if (
                    c.path_in_schema == dec_col
                    and c.is_stats_set
                    and (c.statistics.max < dec_min or c.statistics.min > dec_max)
                ):
                    skip = True
                    break
            if skip:
                continue
            kept_rgs.append(rgi)
            for ci in range(rg.num_columns):
                c = rg.column(ci)
                if c.path_in_schema in cset:
                    st = (
                        c.dictionary_page_offset
                        if (
                            c.has_dictionary_page
                            and c.dictionary_page_offset is not None
                            and c.dictionary_page_offset < c.data_page_offset
                        )
                        else c.data_page_offset
                    )
                    raw_r.append((st, st + c.total_compressed_size))

        if not kept_rgs:
            return None
        raw_r.sort()
        coal = []
        for st, en in raw_r:
            if coal and st - coal[-1][1] <= 131072:
                coal[-1] = (coal[-1][0], max(coal[-1][1], en))
            else:
                coal.append((st, en))
        bufs = await obs.get_ranges_async(
            store, key, starts=[x[0] for x in coal], ends=[x[1] for x in coal]
        )
        segs = [(st, bytes(b)) for (st, _), b in zip(coal, bufs)]

        class _Sp(io.RawIOBase):
            def __init__(self, sz, tl, sg):
                self._sz = sz
                self._tl = tl
                self._ts = sz - len(tl)
                self._sg = sg
                self._p = 0

            def readable(self):
                return True

            def seekable(self):
                return True

            def seek(self, o, w=0):
                self._p = o if w == 0 else (self._p + o if w == 1 else self._sz + o)
                return self._p

            def tell(self):
                return self._p

            def readinto(self, b):
                p = self._p
                if p == 0 and len(b) == 4:
                    b[:4] = b"PAR1"
                    self._p += 4
                    return 4
                if p >= self._ts:
                    rel = p - self._ts
                    av = min(len(b), len(self._tl) - rel)
                    b[:av] = self._tl[rel : rel + av]
                    self._p += av
                    return av
                for st, d in self._sg:
                    if st <= p < st + len(d):
                        rel = p - st
                        av = min(len(b), len(d) - rel)
                        b[:av] = d[rel : rel + av]
                        self._p += av
                        return av
                raise IOError(f"Unfetched byte {p}")

        tab = pq.ParquetFile(_Sp(fsize, tail, segs)).read_row_groups(
            kept_rgs, columns=req_cols, use_threads=False
        )
        mask = pc.and_(
            pc.and_(
                pc.greater_equal(tab[ra_col], ra_min),
                pc.less_equal(tab[ra_col], ra_max),
            ),
            pc.and_(
                pc.greater_equal(tab[dec_col], dec_min),
                pc.less_equal(tab[dec_col], dec_max),
            ),
        )
        return tab.filter(mask).select(list(columns))

    async def _run():
        tabs = [
            t
            for t in await asyncio.gather(*[_fetch_one(k) for k in shard_keys])
            if t is not None and t.num_rows > 0
        ]
        return pa.concat_tables(tabs) if tabs else pa.table({})

    return asyncio.run(_run())
