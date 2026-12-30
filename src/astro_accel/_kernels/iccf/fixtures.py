import numpy as np

LAGS = np.arange(-200, 201, dtype=float) / 2


def draws(n, m, rng):
    # One row per realization. Counts on the full grid preserve epoch order.
    sel = rng.integers(n, size=(m, n), dtype=np.int32)
    counts = np.bincount(
        (sel + np.arange(m)[:, None] * n).ravel(), minlength=m * n
    ).reshape(m, n)
    return counts.astype(np.int32), rng.standard_normal((m, n))
