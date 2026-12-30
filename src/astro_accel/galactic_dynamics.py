"""Actions in MWPotential2014 with prolate focal distances."""

from ._dispatch import use_gpu
from ._kernels.actions.staeckel import actions
from ._kernels.actions.staeckel import prepare as prepare_staeckel


def actions_staeckel(
    prepared, *, backend="cpu", workers=None, order=64, logradial=True
):
    """Bound (R,vR,vT,z,vz,Delta²) orbits in units of 8 kpc and 220 km/s."""
    if not isinstance(order, int) or not 1 <= order <= 1024:
        raise ValueError("invalid Gauss order")
    return actions(prepared, use_gpu(backend), workers, order, logradial)


__all__ = ["actions_staeckel", "prepare_staeckel"]
