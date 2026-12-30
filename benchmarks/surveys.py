"""Replay public archive slices. Run prepare once, then score on each backend."""

import argparse
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from astropy.io import fits

import astro_accel as aa


def prepare():
    import boto3
    import pyarrow.parquet as pq
    from botocore import UNSIGNED
    from botocore.config import Config
    from pyarrow import fs

    client = boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(
            signature_version=UNSIGNED, retries={"max_attempts": 2}, read_timeout=30
        ),
    )
    results = {}
    for survey in ["ZTF", "TESS", "Euclid"]:
        start = perf_counter()
        if survey == "ZTF":
            key = "ipac-irsa-ztf/ztf/enhanced/dr24/lc/hats/ztf_dr24_lc-hats/dataset/Norder=3/Dir=0/Npix=385/part0.snappy.parquet"
            parquet = pq.ParquetFile(
                key, filesystem=fs.S3FileSystem(anonymous=True, region="us-east-1")
            )
            rows = parquet.read_row_group(
                0,
                columns=[
                    "lightcurve.hmjd",
                    "lightcurve.mag",
                    "lightcurve.magerr",
                    "lightcurve.catflags",
                ],
            )
            mid = perf_counter()
            curves = []
            for row in rows["lightcurve"]:
                t, y, e, flags = (
                    np.asarray(row[k].values)
                    for k in ("hmjd", "mag", "magerr", "catflags")
                )
                good = (
                    np.isfinite(t)
                    & np.isfinite(y)
                    & np.isfinite(e)
                    & (e > 0)
                    & (flags == 0)
                )
                if good.sum() >= 50 and np.ptp(y[good]) > 0:
                    curves.append((t[good], y[good], e[good]))
                if len(curves) == 4096:
                    break
        if survey == "TESS":
            keys = client.list_objects_v2(
                Bucket="stpubdata", Prefix="tess/public/tid/s0001/", MaxKeys=100
            )
            keys = [
                x["Key"] for x in keys["Contents"] if x["Key"].endswith("_lc.fits")
            ][:8]
            files = [
                client.get_object(Bucket="stpubdata", Key=k)["Body"].read()
                for k in keys
            ]
            mid = perf_counter()
            curves = []
            for block in files:
                with fits.open(io.BytesIO(block)) as hdus:
                    t, y, e, flags = (
                        hdus[1].data[k]
                        for k in ("TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "QUALITY")
                    )
                    good = (
                        np.isfinite(t)
                        & np.isfinite(y)
                        & np.isfinite(e)
                        & (e > 0)
                        & (flags == 0)
                    )
                    curves.append((t[good], y[good], e[good]))
        if survey == "Euclid":
            key = "dr1/VIS/10/EUC_VIS_SWL-STK-000-000000-0000000__20250608T154417.538165Z.fits"

            def read(lo, hi, key=key):
                return client.get_object(
                    Bucket="nasa-irsa-euclid-dr1", Key=key, Range=f"bytes={lo}-{hi - 1}"
                )["Body"].read()

            header = read(0, 28800)
            end = header.index(b"END" + 77 * b" ")
            offset = ((end + 80 + 2879) // 2880) * 2880
            h = fits.Header.fromstring(header[:offset].decode("ascii"))
            assert h["BITPIX"] == -32
            nx = h["NAXIS1"]
            lo = offset + 4 * nx * (h["NAXIS2"] // 2)
            buf = read(lo, lo + 4 * nx * 98)
            mid = perf_counter()
            strip = np.frombuffer(buf, dtype=">f4").reshape(14, 7, nx)
            tiles = (
                strip[:, :, : nx // 7 * 7]
                .reshape(14, 7, -1, 7)
                .transpose(0, 2, 1, 3)
                .reshape(-1, 49)
            )
            d = tiles[np.isfinite(tiles).all(1) & (np.ptp(tiles, axis=1) > 0)].astype(
                float
            )
            x, y = np.indices((7, 7)) - 3
            arrays = (d, np.exp(-(x * x + y * y) / 3).ravel(), np.ones(49))
            n = len(d)
            samples = d.size
        else:
            o = np.r_[0, np.cumsum([len(a[0]) for a in curves])]
            t, y, e = map(np.concatenate, zip(*curves))
            arrays = (t, y, o, np.arange(1, 4097) / 512, e)
            n = len(curves)
            samples = len(t)
        stop = perf_counter()
        np.savez(survey + ".npz", *arrays)
        results[survey] = {
            "frequencies": 4096 if survey != "Euclid" else None,
            "units": n,
            "samples": samples,
            "read_ms": 1000 * (mid - start),
            "pack_ms": 1000 * (stop - mid),
        }
        print(survey, results[survey], flush=True)
    Path("survey.json").write_text(json.dumps(results, indent=2))


def score(backend):
    results = json.loads(Path("survey.json").read_text())
    for name, row in results.items():
        with np.load(name + ".npz") as data:
            args = list(data.values())
        if name == "Euclid":
            fn, kw = aa.forced_psf_photometry, {}
        else:
            fn, kw = aa.batched_lomb_scargle, {"mode": "native"}
        times = []
        for _ in range(4):
            start = perf_counter()
            result = fn(*args, **kw, backend=backend)
            times.append((perf_counter() - start) * 1000)
        row[backend + "_ms"] = times
        row[backend + "_iqr_ms"] = float(
            np.subtract(*np.percentile(times[1:], [75, 25]))
        )
        if backend == "cpu":
            np.savez(name + "-cpu.npz", **result.values)
        else:
            with np.load(name + "-cpu.npz") as ref:
                row["max_abs"] = {
                    k: float(np.max(np.abs(v.astype(float) - ref[k])))
                    for k, v in result.values.items()
                }
    Path("survey.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "cpu", "cuda"])
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    else:
        score(action)
