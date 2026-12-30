"""Join runs from separate hosts and compare all array elements, including ties."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from run_benchmarks import differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", nargs="+", type=Path, help="JSON files with adjacent array dumps"
    )
    parser.add_argument("--output", type=Path, default=Path("matrix.json"))
    options = parser.parse_args()
    rows = []
    hosts = []
    files = {}
    for path in options.runs:
        run = json.loads(path.read_text())
        host = run["host"]
        if host not in hosts:
            hosts.append(host)
        for row in run["rows"]:
            row["host"] = hosts.index(host)
            rows.append(row)
            file = path.with_name("{case}-{n}-{method}.npz".format(**row))
            digest = row["sha256"][-1]
            if file.exists():
                if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                    raise ValueError("array fingerprint changed")
                files[digest] = file

    def arrays(row):
        with np.load(files[row["sha256"][-1]], allow_pickle=False) as f:
            return dict(f)

    def key(row):
        return row["case"], row["n"]

    refs = {key(r): r for r in rows if r["method"] == "ref1"}
    cpu = {key(r): r for r in rows if r["method"] == "cpu"}
    for row in rows:
        ref = refs[key(row)]
        row["speedup"] = ref["warm_ms"] / row["warm_ms"]
        if row["method"] in {"cuda", "cufinufft"}:
            values = arrays(row)
            row.update(differences(values, arrays(ref)))
            row["vs_cpu"] = differences(values, arrays(cpu[key(row)]))
    options.output.write_text(
        json.dumps({"hosts": hosts, "rows": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
