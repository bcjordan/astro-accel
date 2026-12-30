"""Check within-host LS equality and separately instrument the NUFFT memory pool."""

import json
from pathlib import Path

import cupy as cp
import run_benchmarks as bench

import astro_accel as aa


class Peak(cp.cuda.MemoryHook):
    def __init__(self):
        self.live = {}
        self.peak = 0

    def malloc_postprocess(self, **kw):
        self.live[kw["mem_ptr"]] = kw["mem_size"]
        self.peak = max(self.peak, sum(self.live.values()))

    def free_postprocess(self, **kw):
        self.live.pop(kw["mem_ptr"], None)


def main():
    args, kw = bench.inputs("exact", 1000)
    cpu = aa.batched_lomb_scargle(*args, compute_hash=True, **kw)
    cuda = aa.batched_lomb_scargle(*args, compute_hash=True, **kw, backend="cuda")
    result = {
        "exact_same_host": bench.differences(cuda.values, cpu.values),
        "digests_equal": cpu.run_info.output_sha256 == cuda.run_info.output_sha256,
    }
    bench.ARGS, _ = bench.inputs("grid", 100)
    ref = aa.batched_lomb_scargle(*bench.ARGS).values
    tests = []
    for _ in range(3):
        with Peak() as memory:
            v, _ = bench.execute("cufinufft", 100, None)
        tests.append({"pool_mb": memory.peak / 1e6, **bench.differences(v, ref)})
    result["nifty"] = tests
    print(result, flush=True)
    Path("validation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
