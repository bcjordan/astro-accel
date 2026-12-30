import numpy as np

from ._dispatch import dispatch
from ._kernels import gravity as direct
from ._kernels import whfast as kdk
from ._kernels.whfast.reference import reference


@dispatch
def whfast(x, m, H, h, n, *, backend="auto"):
    """Advance Jacobi states and return terminal states and encounter flags."""
    x, m, H = [np.asarray(a, float) for a in (x, m, H)]
    if (
        x.ndim != 3
        or x.shape[-1] != 6
        or not 1 <= x.shape[1] <= 9
        or not len(x)
        or m.shape != (len(x), x.shape[1] + 1)
        or H.shape != (len(x), x.shape[1], x.shape[1])
        or not 1 <= n < 2**31
    ):
        raise ValueError("invalid Jacobi state or step count")
    if backend == "numpy":
        return reference(x, m, H, h, n)
    return kdk.kernel(x.shape[1], "gpu_stream" if backend == "cuda" else "avx")(
        x, m, H, h, n
    )


@dispatch
def gravity(x, m, eps, G=4.30091e-3, *, backend="auto"):
    """Direct Plummer-softened acceleration and potential with self terms excluded."""
    if (
        np.ndim(m) != 1
        or not np.size(m)
        or np.shape(x) != (3, np.size(m))
        or not eps > 0
    ):
        raise ValueError("invalid mass, coordinates or softening")
    if backend != "numpy":
        return direct.gravity(x, m, eps, "gpu8" if backend == "cuda" else "sqrt", G)
    x, m = np.asarray(x, float), np.asarray(m, float)
    out = np.empty((4, len(m)))
    for i, r in enumerate(x.T):
        d = x - r[:, None]
        inv = 1 / np.sqrt((d * d).sum(0) + eps**2)
        inv[i] = 0
        out[:3, i] = d @ (m * inv**3)
        out[3, i] = -m @ inv
    return G * out


from ._dispatch import use_gpu
from ._kernels.fmm.fmm_gravity import fmm_gravity as _fmm


def ias15_ttv(x, t, r, h, *, backend="cpu"):
    """Gauss–Radau integration of three-body systems in G=1 units."""
    from ._kernels.ias.ias import build

    return build("gpu" if use_gpu(backend) else "cpu")(x, t, r, h)


def fmm_gravity(x, m, eps, G=4.30091e-3, *, p=10, backend="cpu", return_stats=False):
    """Cartesian multipole acceleration and potential on (3,N) positions."""
    return _fmm(x, m, eps, G, p=p, backend=backend, return_stats=return_stats)
