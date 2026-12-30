import numpy as np

from astro_accel import spectral_cube as sc


def nod():
    y, x = np.mgrid[-12:13, -12:13]
    lam = 2 * (1 + np.arange(-40, 41) * 90 / sc.C_KMS)
    cube = 100 * np.exp(-(x * x + y * y) / 5) + np.random.default_rng(4).normal(
        3, 0.2, (81, 25, 25)
    )
    return cube, None, lam, 2.0, 0.1
