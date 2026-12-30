import numpy as np
from scipy import ndimage as nd


def reference(image, dtype=np.float64, diagnostics=None):
    x = image.astype(dtype)
    bad = x >= 65000
    mask = np.zeros_like(bad)
    med = lambda a, k: nd.median_filter(a, k, mode="nearest")
    grow = lambda a: nd.maximum_filter(a, 3, mode="nearest")
    for i in range(4):
        up = x.repeat(2, 0).repeat(2, 1)
        lap = nd.convolve(up, [[0, -1, 0], [-1, 4, -1], [0, -1, 0]], mode="nearest")
        a = np.maximum(lap, 0)
        down = (a[::2, ::2] + a[::2, 1::2] + a[1::2, ::2] + a[1::2, 1::2]) / 4
        m = med(x, 5)
        noise = np.sqrt(np.maximum(m, 0.00001) + 25)
        s = down / (2 * noise)
        sp = s - med(s, 5)
        small = med(x, 3)
        ratio = sp / np.maximum((small - med(small, 7)) / noise, 0.01)
        if diagnostics is not None and i == 0:
            diagnostics.extend([sp, ratio])
        high = (sp > 4.5) & ~bad
        seed = high & (ratio > 5)
        mask |= grow(grow(seed) & high) & (sp > 0.3 * 4.5) & ~bad
        y, z = np.where(mask)
        if y.size:
            src = np.pad(np.where(mask | bad, np.nan, x), 2, constant_values=np.nan)
            windows = np.lib.stride_tricks.sliding_window_view(src, (5, 5))[y, z]
            valid = np.isfinite(windows).any((1, 2))
            x[y, z] = m[y, z]
            x[y[valid], z[valid]] = np.nanmedian(windows[valid], axis=(1, 2))
    return mask, x
