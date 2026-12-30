import numpy as np


def prep(t, y, f, mode="double"):
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    f = np.asarray(f, float)
    if (
        t.ndim != 1
        or t.shape != y.shape
        or len(t) <= 32
        or f.ndim != 1
        or not len(f)
        or not all(np.isfinite(z).all() for z in (t, y, f))
        or np.ptp(y) == 0
    ):
        raise ValueError("expected finite vectors, variable flux and N>32")
    if mode == "raw32":
        t = t.astype("f")
    t = t - t[0]
    if mode != "double":
        t, f = t.astype("f"), f.astype("f")
    y = y - y.mean()
    return (*map(np.ascontiguousarray, (t, y, f)), np.sum(y * y))
