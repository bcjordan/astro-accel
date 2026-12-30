from ._dispatch import dispatch
from ._kernels import lss_pk, sht
from ._kernels.build import has_fftw


@dispatch
def map2alm(x, nside, lmax, *, backend="auto"):
    """Return scalar RING alm[m,l] and pseudo-Cl for an already masked map."""
    if backend == "cpu" and not has_fftw():
        return sht.Plan(nside, lmax).transform(x, "avx")
    return sht.Plan(nside, lmax).transform(
        x, {"cpu": "fftw", "numpy": "reference", "cuda": "cuda"}[backend]
    )


def interlaced_power(x, p=2, n=128, L=6000, ordered=False, *, backend="auto"):
    """CIC or TSC interlaced monopole and quadrupole, mass errors and shot noise."""
    if ordered and backend == "auto":
        return _ordered(x, p, n, L)
    return _power(x, p, n, L, ordered, backend=backend)


@dispatch(cuda=False)
def _ordered(x, p, n, L, *, backend="auto"):
    return _power(x, p, n, L, True, backend=backend)


@dispatch
def _power(x, p, n, L, ordered, *, backend="auto"):
    if ordered or (backend == "cpu" and not has_fftw()):
        if backend == "cuda":
            raise ValueError("ordered scatter requires CPU")
        if backend == "cpu":
            return lss_pk.OrderedSpectrum(p, n, L)(x)
    return lss_pk.Spectrum(p, n, L)(x, "add" if backend == "numpy" else backend)


from ._dispatch import use_gpu
from ._kernels.halomf.halomf import Plan as HaloPlan
from ._kernels.halomf.halomf import halomf_sigma as halomf_sigma
from ._kernels.threepcf.threepcf import ThreePCF
from ._kernels.threepcf.threepcf import isotropic as isotropic_3pcf
from ._kernels.wigner.primitives import master as _master


def threepcf_slepian(data, *, threads=4, backend="cpu"):
    """Return harmonic DDD coefficients for rows of x,y,z,weight in Mpc/h."""
    return ThreePCF(use_gpu(backend))(data, threads)


def master_coupling(w, L, *, threads=4, backend="cpu"):
    """Scalar MASTER coupling from mask powers through degree 2L."""
    return _master(w, L, threads, use_gpu(backend), tile=(16, 16))


__all__ = [
    "HaloPlan",
    "halomf_sigma",
    "interlaced_power",
    "isotropic_3pcf",
    "map2alm",
    "master_coupling",
    "threepcf_slepian",
]
