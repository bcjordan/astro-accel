"""Fixed signal injections and noise controls on a fixed grid."""

import json
from pathlib import Path

import numpy as np

import astro_accel as aa


def checks(backend):
    rng = np.random.default_rng(841)
    n = 128
    o = np.arange(n + 1) * 256
    t = np.tile(np.arange(256), n)
    noise = rng.normal(size=len(t))
    pos = np.arange(len(t)) < len(t) // 2
    ls = aa.batched_lomb_scargle(
        t,
        noise + pos * np.sin(2 * np.pi * t / 16),
        o,
        np.arange(1, 16) / 64,
        backend=backend,
        mode="native",
    ).values["power_1f"]
    box = aa.batched_bls(
        t,
        noise - 2 * pos * (t % 16 < 2),
        o,
        [13, 14, 15, 16, 17, 18, 19],
        bins=16,
        widths=[1, 2, 4],
        backend=backend,
    ).values["snr"]
    e = np.tile(np.arange(256), n * 2)
    y = rng.normal(size=len(e)) + 4 * (
        (np.arange(len(e)) < len(e) // 2) & (e >= 80) & (e <= 92)
    )
    dip = aa.batched_occultation_filter(
        e,
        y,
        np.ones_like(y),
        np.arange(n * 2 + 1) * 256,
        days=256,
        widths=[12],
        floor=0.0,
        backend=backend,
    ).values
    result = {}
    for kind, correct, high in [
        ("LS", ls.argmax(1) == 3, ls.max(1) > 0.1),
        ("BLS", box.argmax(1) == 3, box.max(1) > 6),
        ("events", dip["start"][:, 0, 0] == 80, dip["snr"][:, 0, 0] > 6),
    ]:
        result[kind] = {
            "each": n // 2,
            "injected_correct_above_cut": int((correct & high)[: n // 2].sum()),
            "null_any_above_cut": int(high[n // 2 :].sum()),
        }
    return result


if __name__ == "__main__":
    results = {k: checks(k) for k in ("cpu", "cuda")}
    print(results)
    Path("controls.json").write_text(json.dumps(results, indent=2) + "\n")
