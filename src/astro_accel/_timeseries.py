import numpy as np
from scipy.integrate import quad

from ._dispatch import dispatch
from ._kernels import period, tls, transit


def _flux(z, p, u, v):
    if p == 0 or z >= 1 + p:
        return 1.0
    if z <= p - 1:
        return 0.0

    def ring(r):
        mu = np.sqrt(1 - r * r)
        angle = (
            np.pi
            if z == 0 and r < p
            else 0.0
            if z == 0
            else np.arccos(np.clip((r * r + z * z - p * p) / (2 * r * z), -1, 1))
        )
        return 2 * angle * r * (1 - u * (1 - mu) - v * (1 - mu) ** 2)

    area = quad(ring, 0, 1, points=[abs(z - p), z + p], epsabs=1e-13, epsrel=1e-13)[0]
    return 1 - area / (np.pi * (1 - u / 3 - v / 6))


@dispatch(cuda=False)
def mandel_agol(t, y, err, geometry, ld, width=0.0, *, backend="auto"):
    """Return chi-square and seven-sample integrated quadratic limb-darkened flux."""
    return transit.evaluate(
        t,
        y,
        err,
        geometry,
        ld,
        width,
        threads=4,
        emit=True,
        reference=_integrate if backend == "numpy" else None,
    )


def _integrate(t, y, err, geometry, ld, width):
    flux = np.empty((len(geometry), len(ld), len(t)))
    offsets = width * np.arange(-3, 4) / 7
    for i, (p, b, epoch, speed) in enumerate(geometry):
        separations = np.hypot(b, speed * ((t - epoch)[:, None] + offsets))
        for j, (u, v) in enumerate(ld):
            flux[i, j] = [
                np.mean([_flux(z, p, u, v) for z in row]) for row in separations
            ]
    return (((flux - y) / err) ** 2).sum(-1), flux


@dispatch
def pdm_aov(t, y, frequencies, *, backend="auto"):
    """Return PDM theta and AoV F with two-pass residual repair at unstable bins and ties."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if backend == "numpy":
            out = np.zeros((len(frequencies), 2))
            period.repair(out, t, y, frequencies, full=True)
            return out
        return period.stable_scan(t, y, frequencies, threads=4, gpu=backend == "cuda")


@dispatch
def tls_search(t, y, w, periods, templates, *, backend="auto"):
    """Depth and score per period, template and epoch on a 512-bin grid."""
    data = (t, y, w, periods, templates)
    if backend == "cuda":
        return tls.gpu(data, fused=False)
    return (tls.cpu if backend == "cpu" else tls.reference)(data)


__all__ = ["mandel_agol", "pdm_aov", "tls_search"]


from ._kernels.iccf.iccf import iccf_reverberation
from ._kernels.multiband.multiband_ls import multiband_ls
from ._kernels.occult.starry_occult import starry_occult

__all__ += ["iccf_reverberation", "multiband_ls", "starry_occult"]
