"""Compatibility routines for firewall."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .._cache import workspace

MODULE_DIR = Path(__file__).resolve().parent
SRC_DIR = MODULE_DIR / "src"
DEG_SCALE = 1e7

RE_JNAME_FULL = re.compile(
    r"J(\d{2})(\d{2})(\d{2}(?:\.\d+)?)([+-])(\d{2})(\d{2})(\d{2}(?:\.\d+)?)"
)
RE_JNAME_2MASS = re.compile(r"J(\d{2})(\d{2})(\d{4})([+-])(\d{2})(\d{2})(\d{3})")
RE_JSHORT = re.compile(r"J(\d{4})([+-])(\d{4})")
RE_NUMID = re.compile(r"(?<!\d)(\d{17,19})(?!\d)")
RE_ARXIV = re.compile(r"(?:arXiv[:\s]?|abs/|e-print/)?(\d{4}\.\d{4,5})", re.I)


def _shlib_path() -> Path:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    return workspace() / f"libfirewall_accel.{ext}"


def ensure_compiled(force: bool = False) -> Optional[Path]:
    """Compile libfirewall_accel.{so,dylib} automatically for the current OS/architecture."""
    out = _shlib_path()
    src = SRC_DIR / "firewall_engine.cpp"
    hdr = SRC_DIR / "firewall_engine.hpp"
    if not src.exists():
        return out if out.exists() else None
    if (
        not force
        and out.exists()
        and out.stat().st_mtime >= max(src.stat().st_mtime, hdr.stat().st_mtime)
    ):
        return out

    sys_name = platform.system()
    mach = platform.machine().lower()
    if sys_name == "Darwin":
        cxx = os.environ.get("CXX", "clang++")
        arch_flag = (
            "-mcpu=native" if "arm" in mach or "aarch64" in mach else "-march=native"
        )
        cmd = [
            cxx,
            "-std=c++17",
            "-O3",
            arch_flag,
            "-pthread",
            "-fPIC",
            "-dynamiclib",
            str(src),
            "-o",
            str(out),
        ]
    else:
        cxx = os.environ.get("CXX", "g++")
        arch_flag = "-march=native" if mach in ("x86_64", "amd64") else "-O3"
        cmd = [
            cxx,
            "-std=c++17",
            "-O3",
            arch_flag,
            "-pthread",
            "-fopenmp",
            "-fPIC",
            "-shared",
            str(src),
            "-o",
            str(out),
        ]
    try:
        subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return out
    except Exception:
        # Portable fallback without -march=native / -fopenmp
        try:
            shflag = "-dynamiclib" if sys_name == "Darwin" else "-shared"
            subprocess.check_call(
                [
                    cxx,
                    "-std=c++17",
                    "-O3",
                    "-pthread",
                    "-fPIC",
                    shflag,
                    str(src),
                    "-o",
                    str(out),
                ]
            )
            return out
        except Exception:
            return None


_CACHED_LIB: Optional[ctypes.CDLL] = None


def load_native_lib() -> Optional[ctypes.CDLL]:
    global _CACHED_LIB
    if _CACHED_LIB is not None:
        return _CACHED_LIB
    p = ensure_compiled()
    if p is None or not p.exists():
        return None
    lib = ctypes.CDLL(str(p))

    lib.fw_extract_buffer_c.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_uint32,
    ]
    lib.fw_extract_buffer_c.restype = ctypes.c_void_p
    lib.fw_extract_n_coords.argtypes = [ctypes.c_void_p]
    lib.fw_extract_n_coords.restype = ctypes.c_size_t
    lib.fw_extract_ra_ptr.argtypes = [ctypes.c_void_p]
    lib.fw_extract_ra_ptr.restype = ctypes.POINTER(ctypes.c_uint32)
    lib.fw_extract_dec_ptr.argtypes = [ctypes.c_void_p]
    lib.fw_extract_dec_ptr.restype = ctypes.POINTER(ctypes.c_int32)
    lib.fw_extract_ids_ptr.argtypes = [ctypes.c_void_p]
    lib.fw_extract_ids_ptr.restype = ctypes.c_char_p
    lib.fw_extract_ids_len.argtypes = [ctypes.c_void_p]
    lib.fw_extract_ids_len.restype = ctypes.c_size_t
    lib.fw_extract_free.argtypes = [ctypes.c_void_p]

    lib.fw_builder_new.restype = ctypes.c_void_p
    lib.fw_builder_add_doc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_uint64,
    ]
    lib.fw_builder_write.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.fw_builder_write.restype = ctypes.c_int
    lib.fw_builder_free.argtypes = [ctypes.c_void_p]

    lib.fw_build_dir.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.fw_build_dir.restype = ctypes.c_int

    lib.fw_update_dir.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.fw_update_dir.restype = ctypes.c_int

    lib.fw_idx_open.argtypes = [ctypes.c_char_p]
    lib.fw_idx_open.restype = ctypes.c_void_p
    lib.fw_idx_close.argtypes = [ctypes.c_void_p]
    lib.fw_idx_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.fw_idx_file_path.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.fw_idx_file_path.restype = ctypes.c_char_p

    lib.fw_idx_query_cones_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.c_double,
    ]
    lib.fw_idx_query_cones_batch.restype = ctypes.c_void_p
    lib.fw_idx_query_ids_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
    ]
    lib.fw_idx_query_ids_batch.restype = ctypes.c_void_p

    lib.fw_batch_offsets.argtypes = [ctypes.c_void_p]
    lib.fw_batch_offsets.restype = ctypes.POINTER(ctypes.c_uint32)
    lib.fw_batch_fids.argtypes = [ctypes.c_void_p]
    lib.fw_batch_fids.restype = ctypes.POINTER(ctypes.c_uint32)
    lib.fw_batch_seps.argtypes = [ctypes.c_void_p]
    lib.fw_batch_seps.restype = ctypes.POINTER(ctypes.c_float)
    lib.fw_batch_free.argtypes = [ctypes.c_void_p]

    _CACHED_LIB = lib
    return lib


def normalize_id_tokens(raw_id: str) -> Tuple[List[str], Optional[Tuple[float, float]]]:
    """Normalize any astronomical identifier into canonical FWIDX02 lookup keys (+ optional parsed J-coord)."""
    s = raw_id.strip()
    if not s:
        return [], None
    tokens: List[str] = []
    coord: Optional[Tuple[float, float]] = None

    # Already canonicalized (e.g. "NGC:5683", "NUMID:1451197916638959872", "ARXIV:2611.37777")
    if (
        ":" in s
        and s.split(":", 1)[0].isupper()
        and s.split(":", 1)[0]
        in {
            "NUMID",
            "TIC",
            "4FGL",
            "NGC",
            "IC",
            "MRK",
            "HD",
            "HIP",
            "TYC",
            "KIC",
            "EPIC",
            "TOI",
            "JSHORT",
            "ARXIV",
            "K1A0",
        }
    ):
        tokens.append(s.upper())
        return tokens, None

    # 17-19 digit Gaia SOURCE_ID / DESI TARGETID / Euclid ID
    m_num = RE_NUMID.search(s)
    if m_num:
        tokens.append(f"NUMID:{m_num.group(1)}")

    # 4FGL
    m_4fgl = re.search(r"4FGL[\s_-]?(J\d{4}\.\d[+-]\d{4}[a-z]?)", s, re.I)
    if m_4fgl:
        tokens.append(f"4FGL:{m_4fgl.group(1).upper()}")

    # TIC
    m_tic = re.search(r"\bTIC[\s_-]?(\d{5,12})\b", s, re.I)
    if m_tic:
        tokens.append(f"TIC:{m_tic.group(1)}")

    # Named catalogs
    m_cat = re.search(
        r"\b(NGC|IC|Mrk|HD|HIP|TYC|KIC|EPIC|TOI)[\s_-]?(\d{1,6}(?:-\d{1,5}-\d{1,2})?)\b",
        s,
        re.I,
    )
    if m_cat:
        tokens.append(f"{m_cat.group(1).upper()}:{m_cat.group(2).upper()}")

    if re.search(r"\bK1A0\b", s):
        tokens.append("K1A0:K1A0")

    # arXiv
    m_ax = re.search(r"(?:arXiv[:\s]?|^)(\d{4}\.\d{4,5})(?:v\d+)?$", s, re.I)
    if m_ax:
        tokens.append(f"ARXIV:{m_ax.group(1)}")

    # J-name (full, 2MASS, or short)
    m_j2m = RE_JNAME_2MASS.search(s)
    m_jf = RE_JNAME_FULL.search(s)
    if m_j2m:
        hh, mm, ss = (
            int(m_j2m.group(1)),
            int(m_j2m.group(2)),
            int(m_j2m.group(3)) / 100.0,
        )
        sgn = -1.0 if m_j2m.group(4) == "-" else 1.0
        dd, dm, ds = (
            int(m_j2m.group(5)),
            int(m_j2m.group(6)),
            int(m_j2m.group(7)) / 10.0,
        )
        if hh < 24 and mm < 60 and ss < 60 and dd <= 90 and dm < 60 and ds < 60:
            coord = (
                15.0 * (hh + mm / 60.0 + ss / 3600.0),
                sgn * (dd + dm / 60.0 + ds / 3600.0),
            )
        tokens.append(
            f"JSHORT:J{m_j2m.group(1)}{m_j2m.group(2)}{m_j2m.group(4)}{m_j2m.group(5)}{m_j2m.group(6)}"
        )
    elif m_jf:
        hh, mm, ss = int(m_jf.group(1)), int(m_jf.group(2)), float(m_jf.group(3))
        sgn = -1.0 if m_jf.group(4) == "-" else 1.0
        dd, dm, ds = int(m_jf.group(5)), int(m_jf.group(6)), float(m_jf.group(7))
        if hh < 24 and mm < 60 and ss < 60 and dd <= 90 and dm < 60 and ds < 60:
            coord = (
                15.0 * (hh + mm / 60.0 + ss / 3600.0),
                sgn * (dd + dm / 60.0 + ds / 3600.0),
            )
        tokens.append(
            f"JSHORT:J{m_jf.group(1)}{m_jf.group(2)}{m_jf.group(4)}{m_jf.group(5)}{m_jf.group(6)}"
        )
    else:
        m_js = RE_JSHORT.search(s)
        if m_js:
            tokens.append(f"JSHORT:J{m_js.group(1)}{m_js.group(2)}{m_js.group(3)}")

    return sorted(set(tokens)), coord


def extract_from_bytes(
    raw_bytes: bytes, latex_mode: bool = True, dedup_step_u32: int = 100
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Zero-copy C++17 extraction of (ra_deg, dec_deg, canonical_ids) from raw in-memory bytes."""
    lib = load_native_lib()
    if lib is None:
        raise RuntimeError(
            "C++17 native library libfirewall_accel could not be compiled/loaded."
        )
    h = lib.fw_extract_buffer_c(
        raw_bytes, len(raw_bytes), 1 if latex_mode else 0, dedup_step_u32
    )
    try:
        nc = lib.fw_extract_n_coords(h)
        if nc > 0:
            ra_u = np.ctypeslib.as_array(lib.fw_extract_ra_ptr(h), shape=(nc,)).copy()
            dec_i = np.ctypeslib.as_array(lib.fw_extract_dec_ptr(h), shape=(nc,)).copy()
            ras = ra_u.astype(np.float64) / DEG_SCALE
            decs = dec_i.astype(np.float64) / DEG_SCALE
        else:
            ras = np.empty(0, dtype=np.float64)
            decs = np.empty(0, dtype=np.float64)
        id_len = lib.fw_extract_ids_len(h)
        ids = (
            ctypes.string_at(lib.fw_extract_ids_ptr(h), id_len)
            .decode("utf-8", errors="ignore")
            .split("\n")
            if id_len > 0
            else []
        )
        return ras, decs, ids
    finally:
        lib.fw_extract_free(h)


def build_or_update_repo_index(
    repo_dir: str | Path,
    idx_path: str | Path,
    n_threads: int = 0,
    dedup_step_u32: int = 100,
) -> Dict[str, Any]:
    """Build a compact FWIDX02 index from scratch, or run an incremental mtime/git-HEAD delta update."""
    lib = load_native_lib()
    if lib is None:
        raise RuntimeError("C++17 native library unavailable.")
    repo = Path(repo_dir)
    idx = Path(idx_path)
    idx.parent.mkdir(parents=True, exist_ok=True)
    try:
        git_head = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_head = ""

    t0 = time.perf_counter()
    if idx.exists():
        reused, rescan, deleted = (
            ctypes.c_uint64(),
            ctypes.c_uint64(),
            ctypes.c_uint64(),
        )
        ok = lib.fw_update_dir(
            str(repo).encode(),
            str(idx).encode(),
            git_head.encode(),
            n_threads,
            dedup_step_u32,
            ctypes.byref(reused),
            ctypes.byref(rescan),
            ctypes.byref(deleted),
        )
        if ok == 1:
            return {
                "mode": "incremental_update",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "reused": int(reused.value),
                "rescan": int(rescan.value),
                "deleted": int(deleted.value),
                "index_mb": round(idx.stat().st_size / 1e6, 3),
                "git_head": git_head,
            }

    f_all, f_txt, tot_b, nc, ni = (ctypes.c_uint64() for _ in range(5))
    ok = lib.fw_build_dir(
        str(repo).encode(),
        str(idx).encode(),
        git_head.encode(),
        n_threads,
        0,
        dedup_step_u32,
        ctypes.byref(f_all),
        ctypes.byref(f_txt),
        ctypes.byref(tot_b),
        ctypes.byref(nc),
        ctypes.byref(ni),
    )
    if ok != 1:
        raise RuntimeError(f"Failed to build FWIDX02 index at {idx}")
    return {
        "mode": "full_build",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "files_total": int(f_all.value),
        "files_text": int(f_txt.value),
        "bytes_scanned": int(tot_b.value),
        "n_coords": int(nc.value),
        "n_id_postings": int(ni.value),
        "index_mb": round(idx.stat().st_size / 1e6, 3),
        "git_head": git_head,
    }


class PriorityFirewallIndex:
    """Zero-copy memory-mapped FWIDX02 spatial + inverted ID firewall index."""

    def __init__(self, index_paths: str | Path | Sequence[str | Path]):
        if isinstance(index_paths, (str, Path)):
            paths = [Path(index_paths)]
        else:
            paths = [Path(p) for p in index_paths]
        self.paths = paths
        self._lib = load_native_lib()
        self._handles: List[Tuple[str, Any]] = []
        if self._lib is None:
            raise RuntimeError("C++17 native library unavailable.")
        for p in paths:
            h = self._lib.fw_idx_open(str(p).encode("utf-8"))
            if not h:
                raise IOError(f"Failed to mmap FWIDX02 index: {p}")
            self._handles.append((p.stem, h))

    def close(self) -> None:
        if self._lib is not None:
            for _, h in self._handles:
                self._lib.fw_idx_close(h)
        self._handles.clear()

    def __enter__(self) -> "PriorityFirewallIndex":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def stats(self) -> List[Dict[str, Any]]:
        out = []
        for name, h in self._handles:
            nf, nc, nu, npst, ns = (
                ctypes.c_uint32(),
                ctypes.c_uint64(),
                ctypes.c_uint32(),
                ctypes.c_uint64(),
                ctypes.c_uint32(),
            )
            self._lib.fw_idx_stats(
                h,
                ctypes.byref(nf),
                ctypes.byref(nc),
                ctypes.byref(nu),
                ctypes.byref(npst),
                ctypes.byref(ns),
            )
            out.append(
                {
                    "index": name,
                    "n_files": int(nf.value),
                    "n_coords": int(nc.value),
                    "n_unique_ids": int(nu.value),
                    "n_id_postings": int(npst.value),
                    "nside": int(ns.value),
                }
            )
        return out

    def query_batch(
        self,
        candidates: Sequence[Dict[str, Any]],
        radius_primary_arcsec: float = 5.0,
        radius_audit_arcsec: float = 15.0,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Batch-query candidates across ALL loaded .fwidx indexes (coordinates + normalized IDs).
        Returns (results_per_candidate, elapsed_ms).
        """
        t0 = time.perf_counter()
        len(candidates)
        # Collect query coordinates (including parsed J-name coordinates when ra/dec omitted!)
        valid_coord_idx: List[int] = []
        ras_list: List[float] = []
        decs_list: List[float] = []

        flat_ids: List[bytes] = []
        flat_id_owner: List[int] = []
        flat_id_str: List[str] = []

        for i, c in enumerate(candidates):
            ra = c.get("ra")
            dec = c.get("dec")
            parsed_jcoord = None
            seen_toks = set()
            for raw_id in c.get("ids", []):
                toks, jc = normalize_id_tokens(str(raw_id))
                if jc is not None and parsed_jcoord is None:
                    parsed_jcoord = jc
                for tok in toks:
                    if tok not in seen_toks:
                        seen_toks.add(tok)
                        flat_ids.append(tok.encode("utf-8"))
                        flat_id_owner.append(i)
                        flat_id_str.append(tok)
            if ra is None or dec is None:
                if parsed_jcoord is not None:
                    ra, dec = parsed_jcoord
            if ra is not None and dec is not None:
                valid_coord_idx.append(i)
                ras_list.append(float(ra))
                decs_list.append(float(dec))

        ras_arr = np.ascontiguousarray(ras_list, dtype=np.float64)
        decs_arr = np.ascontiguousarray(decs_list, dtype=np.float64)
        c_id_arr = (ctypes.c_char_p * len(flat_ids))(*flat_ids) if flat_ids else None

        res: List[Dict[str, Any]] = [
            {
                "cand_id": c.get("cand_id", f"C{i:04d}"),
                "coord_hits_primary": [],
                "coord_hits_audit": [],
                "id_hits": [],
                "scooped": False,
            }
            for i, c in enumerate(candidates)
        ]

        r_max = max(radius_primary_arcsec, radius_audit_arcsec)
        for idx_name, h in self._handles:
            if valid_coord_idx:
                bc = self._lib.fw_idx_query_cones_batch(
                    h,
                    ras_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    decs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    len(valid_coord_idx),
                    r_max,
                )
                c_off = self._lib.fw_batch_offsets(bc)
                c_fids = self._lib.fw_batch_fids(bc)
                c_seps = self._lib.fw_batch_seps(bc)
                for qk, ci in enumerate(valid_coord_idx):
                    for k in range(c_off[qk], c_off[qk + 1]):
                        src = self._lib.fw_idx_file_path(h, c_fids[k]).decode("utf-8")
                        sep = round(float(c_seps[k]), 3)
                        rec = {"index": idx_name, "source": src, "sep_arcsec": sep}
                        if sep <= radius_primary_arcsec:
                            res[ci]["coord_hits_primary"].append(rec)
                        if sep <= radius_audit_arcsec:
                            res[ci]["coord_hits_audit"].append(rec)
                self._lib.fw_batch_free(bc)

            if flat_ids:
                bi = self._lib.fw_idx_query_ids_batch(h, c_id_arr, len(flat_ids))
                i_off = self._lib.fw_batch_offsets(bi)
                i_fids = self._lib.fw_batch_fids(bi)
                for qk in range(len(flat_ids)):
                    ci = flat_id_owner[qk]
                    tok = flat_id_str[qk]
                    for k in range(i_off[qk], i_off[qk + 1]):
                        src = self._lib.fw_idx_file_path(h, i_fids[k]).decode("utf-8")
                        res[ci]["id_hits"].append(
                            {"index": idx_name, "source": src, "token": tok}
                        )
                self._lib.fw_batch_free(bi)

        for r in res:
            r["scooped"] = bool(r["coord_hits_primary"] or r["id_hits"])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return res, elapsed_ms


def check_external_mirrors_fail_closed(timeout_s: int = 20) -> Dict[str, Any]:
    """Fail-closed health check for NED TAP, VizieR CfA (STDB_ERR + * / ** wildcards), SIMBAD, TNS, and DJA."""
    UA = {"User-Agent": "AstroFirewallAccel/1.0"}
    report: Dict[str, Any] = {
        "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }

    def _vizier_ok(body: str) -> Tuple[bool, str, int]:
        if re.search(r"(STDB_ERR|#INFO\s+Error=|#ERROR)", body, re.I):
            return False, "SILENT_HTTP200_STDB_OR_INFO_ERR", 0
        lines = [
            ln
            for ln in body.splitlines()
            if ln.strip() and not ln.startswith("#") and not ln.startswith("-")
        ]
        nrows = max(0, len(lines) - 2)
        return (nrows > 0, "OK" if nrows > 0 else "EMPTY_TABLE", nrows)

    # 1. NED TAP (exact NGC 5683 coords: 218.71857, +48.66187)
    t0 = time.perf_counter()
    try:
        q = "SELECT prefname,ra,dec FROM objdir WHERE CONTAINS(POINT('J2000',ra,dec),CIRCLE('J2000',218.71857,48.66187,0.008333))=1"
        u = "https://ned.ipac.caltech.edu/tap/sync?" + urllib.parse.urlencode(
            {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q}
        )
        with urllib.request.urlopen(
            urllib.request.Request(u, headers=UA), timeout=timeout_s
        ) as r:
            rows = json.loads(r.read().decode("utf-8", errors="ignore")).get("data", [])
            ok = r.status == 200 and any("5683" in str(x[0]) for x in rows)
            report["NED_TAP"] = {
                "status": "HEALTHY" if ok else "FAIL_CLOSED_BAD_PAYLOAD",
                "http": r.status,
                "n_rows": len(rows),
                "ngc5683_verified": ok,
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            }
    except Exception as e:
        report["NED_TAP"] = {
            "status": "FAIL_CLOSED_OFFLINE",
            "error": f"{type(e).__name__}: {str(e)[:100]}",
        }

    # 2. VizieR CfA: verify BOTH -out=* AND -out=** wildcards + fail-closed silent HTTP 200 STDB_ERR/#INFO Error= trap!
    t0 = time.perf_counter()
    try:
        p1 = urllib.parse.urlencode(
            {
                "-source": "I/355/gaiadr3",
                "-c": "218.71857 +48.66187",
                "-c.rs": "30",
                "-out": "*",
                "-out.max": "5",
            }
        )
        with urllib.request.urlopen(
            urllib.request.Request(
                f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{p1}", headers=UA
            ),
            timeout=timeout_s,
        ) as r:
            ok1, r1, n1 = _vizier_ok(r.read().decode("utf-8", errors="ignore"))
        p2 = urllib.parse.urlencode(
            {
                "-source": "I/355/gaiadr3",
                "-c": "218.71857 +48.66187",
                "-c.rs": "30",
                "-out": "**",
                "-out.max": "5",
            }
        )
        with urllib.request.urlopen(
            urllib.request.Request(
                f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{p2}", headers=UA
            ),
            timeout=timeout_s,
        ) as r:
            ok2, r2, n2 = _vizier_ok(r.read().decode("utf-8", errors="ignore"))
        p3 = urllib.parse.urlencode(
            {"-source": "NONEXISTENT/99999/fake_stdb", "-out.max": "5"}
        )
        with urllib.request.urlopen(
            urllib.request.Request(
                f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{p3}", headers=UA
            ),
            timeout=timeout_s,
        ) as r:
            ok3, r3, _ = _vizier_ok(r.read().decode("utf-8", errors="ignore"))
        report["VizieR_CfA"] = {
            "status": "HEALTHY"
            if (ok1 and ok2 and not ok3)
            else "FAIL_CLOSED_DEGRADED",
            "wildcard_star_ok": ok1,
            "wildcard_star_rows": n1,
            "wildcard_starstar_ok": ok2,
            "wildcard_starstar_rows": n2,
            "silent_http200_err_trap_ok": not ok3,
            "negative_probe_reason": r3,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    except Exception as e:
        report["VizieR_CfA"] = {
            "status": "FAIL_CLOSED_OFFLINE",
            "error": f"{type(e).__name__}: {str(e)[:100]}",
        }

    # 3. SIMBAD CDS
    t0 = time.perf_counter()
    try:
        u = (
            "https://simbad.cds.unistra.fr/simbad/sim-tap/sync?"
            + urllib.parse.urlencode(
                {
                    "REQUEST": "doQuery",
                    "LANG": "ADQL",
                    "FORMAT": "json",
                    "QUERY": "SELECT TOP 1 main_id FROM basic WHERE main_id='NGC  5683'",
                }
            )
        )
        with urllib.request.urlopen(
            urllib.request.Request(u, headers=UA), timeout=12
        ) as r:
            rows = json.loads(r.read().decode("utf-8", errors="ignore")).get("data", [])
            report["SIMBAD_CDS"] = {
                "status": "HEALTHY" if rows else "FAIL_CLOSED_EMPTY",
                "http": r.status,
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            }
    except Exception as e:
        report["SIMBAD_CDS"] = {
            "status": "FAIL_CLOSED_OFFLINE",
            "error": f"{type(e).__name__}: {str(e)[:100]}",
        }

    # 4. TNS (Direct + VizieR B/tns/tns)
    t0 = time.perf_counter()
    tns_direct_ok = False
    tns_direct_err = ""
    try:
        with urllib.request.urlopen(
            urllib.request.Request("https://www.wis-tns.org/", headers=UA), timeout=12
        ) as r:
            tns_direct_ok = r.status == 200
    except Exception as e:
        tns_direct_err = f"{type(e).__name__}: {str(e)[:80]}"
    tns_viz_ok, tns_viz_reason, tns_viz_rows = False, "OFFLINE", 0
    try:
        pv = urllib.parse.urlencode(
            {"-source": "B/tns/tns", "-out": "Name,RAJ2000,DEJ2000", "-out.max": "3"}
        )
        with urllib.request.urlopen(
            urllib.request.Request(
                f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{pv}", headers=UA
            ),
            timeout=timeout_s,
        ) as r:
            tns_viz_ok, tns_viz_reason, tns_viz_rows = _vizier_ok(
                r.read().decode("utf-8", errors="ignore")
            )
    except Exception as e:
        tns_viz_reason = f"{type(e).__name__}: {str(e)[:80]}"
    report["TNS"] = {
        "status": "HEALTHY" if (tns_direct_ok or tns_viz_ok) else "FAIL_CLOSED_OFFLINE",
        "direct_wis_tns_ok": tns_direct_ok,
        "direct_err": tns_direct_err,
        "vizier_B_tns_ok": tns_viz_ok,
        "vizier_B_tns_reason": tns_viz_reason,
        "vizier_B_tns_rows": tns_viz_rows,
        "ms": round((time.perf_counter() - t0) * 1000, 1),
    }

    # 5. DJA NIRSpec v4.4 Last-Modified freshness check
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(
            "https://s3.amazonaws.com/msaexp-nirspec/extractions/dja_msaexp_emission_lines_v4.4.csv.gz",
            method="HEAD",
            headers=UA,
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            cl = int(r.headers.get("Content-Length", "0"))
            lm = r.headers.get("Last-Modified", "")
            report["DJA_NIRSpec_v4_4"] = {
                "status": "HEALTHY"
                if (r.status == 200 and cl > 10_000_000 and lm)
                else "FAIL_CLOSED",
                "size_mb": round(cl / 1e6, 2),
                "last_modified": lm,
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            }
    except Exception as e:
        report["DJA_NIRSpec_v4_4"] = {
            "status": "FAIL_CLOSED_OFFLINE",
            "error": f"{type(e).__name__}: {str(e)[:100]}",
        }

    return report
