"""Reusable exact primitives and a separately guarded large product."""

from ._kernels.dust.bayestar_los import coefficients as coefficients
from ._kernels.dust.bayestar_los import cubic_interp_nd as cubic_interp_p5
from ._kernels.wigner.primitives import wigner3j as wigner3j_sg
from .statistics import kde_dualtree as dualtree_p3


def ozaki_dgemm(A, B, *, mode="auto", return_stats=False):
    """Opt-in nine-slice product. Auto replays unsafe data in FP64. Recheck close decisions independently."""
    if (
        mode != "auto"
        or A.ndim != 2
        or B.ndim != 2
        or A.shape[1] != B.shape[0]
        or min(*A.shape, B.shape[1]) < 2048
    ):
        raise ValueError(
            "requires compatible matrices with M,N,K >= 2048 and guarded auto mode"
        )
    from ._kernels.ozaki.ozaki_gemm import ozaki_dgemm as product

    return product(A, B, mode="auto", return_stats=return_stats)


__all__ = [
    "coefficients",
    "cubic_interp_p5",
    "dualtree_p3",
    "ozaki_dgemm",
    "wigner3j_sg",
]
