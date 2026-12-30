import numpy as np
from scipy.ndimage import convolve
from scipy.signal import convolve2d

u = np.arange(96) * 0.5 - 23.75
Y, X = np.meshgrid(u, u, indexing="ij")
v = np.arange(-2, 3)
PSF = np.exp(-(v[:, None] ** 2 + v**2) / 1.62)
PSF /= PSF.sum()


def source(p, offset=0.0):
    b, q, t, g, h, sx, sy = p.T[:, :, None, None]
    x, y = X + offset, Y + offset
    c, s = np.cos(t), np.sin(t)
    a, d = c * x + s * y, c * y - s * x
    r = np.sqrt((q * a) ** 2 + d * d)
    r = np.where(r == 0, 1, r)
    f = np.sqrt((1 - q) * (1 + q))
    z = b * np.sqrt(q) / np.where(f == 0, 1, f)
    ax = np.where(f == 0, b * a / r, z * np.arctan(f * a / r))
    ay = np.where(f == 0, b * d / r, z * np.arctanh(f * d / r))
    dx = x - g * x - h * y - c * ax + s * ay - sx
    dy = y - h * x + g * y - s * ax - c * ay - sy
    return (
        np.exp(-np.sqrt(dx**2 + (dy / 0.8) ** 2) / 0.75)
        .reshape(-1, 48, 2, 48, 2)
        .mean((2, 4))
    )


def reference(p, data, w, offset=0.0, batch=1, psf=PSF):
    out = []
    for i in range(0, len(p), batch):
        a = source(p[i : i + batch], offset)
        m = (
            convolve2d(a[0], psf, mode="same")[None]
            if batch == 1
            else convolve(a, psf[None], mode="constant")
        )
        amp = (w * m * data).sum((1, 2)) / (w * m * m).sum((1, 2))
        chi = (w * (data - amp[:, None, None] * m) ** 2).sum((1, 2))
        out.append(np.stack([chi, amp], axis=1))
    return np.concatenate(out)
