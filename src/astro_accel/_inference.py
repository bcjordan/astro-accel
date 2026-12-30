import numpy as np

from ._dispatch import dispatch
from ._kernels import engine


@dispatch
def cosmo_mcmc(rows, covariance, steps=100, draws=None, *, backend="auto"):
    """Stretch moves for 128 walkers on a fixed twelve-row BAO likelihood."""
    if len(rows) != 12 or np.shape(covariance) != (12, 12) or steps < 1:
        raise ValueError("invalid chain configuration")
    d = engine.pack(rows, covariance)
    inputs = engine.draws(steps) if draws is None else draws
    engine.check(d, inputs)
    if backend == "numpy":
        return engine.python_chain(d, inputs, "ordered")
    if backend == "cuda":
        return engine.GPU().chain(d, inputs)[0]
    return engine.CPU().chain(d, inputs, simd=False)


__all__ = ["cosmo_mcmc"]


from ._dispatch import use_gpu
from ._kernels.carma.carma_kalman import carma_kalman
from ._kernels.celerite.gp import symmetric
from ._kernels.nystrom.randomized_nla import cholesky, guarded_solve


def celerite_semi_separable(x, p, *, backend="cpu"):
    """Strict SHO + shared-rate OU likelihood. Supply noise variance, not standard deviation."""
    return symmetric(x, p, use_gpu(backend))


def nystrom_pcg(K, mu, b, rank=128, *, backend="cpu", seed=6301, maxiter=256):
    """Solve (K + mu I)x=b for PSD K. Replay on Cholesky if any precision screen fails."""
    use_gpu(backend)
    K, b = np.asarray(K, float), np.asarray(b, float)
    if (
        b.ndim != 1
        or not b.size
        or K.shape != (b.size, b.size)
        or not np.isfinite(K).all()
        or not np.isfinite(b).all()
        or not np.isfinite(mu)
        or mu <= 0
        or rank < 1
        or maxiter < 1
    ):
        raise ValueError("invalid PSD system")
    try:
        x, info = guarded_solve(
            K,
            mu,
            b,
            min(rank, len(b)),
            backend=backend,
            seed=seed,
            maxiter=maxiter,
            audit=True,
        )
        if info["accepted"]:
            return x, dict(info, fallback=False)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        info = {"accepted": False, "stop": str(exc)}
    x, ld = cholesky(K, mu, b, backend)
    residual = float(np.linalg.norm(b - K @ x - mu * x) / np.linalg.norm(b))
    if not residual <= 1e-12 or not np.isfinite(ld):
        raise ArithmeticError(
            "Cholesky replay failed residual or log determinant check"
        )
    return x, dict(fallback=True, pcg=info, res=residual, logdet=ld, ok=True)


__all__ += ["celerite_semi_separable", "carma_kalman", "nystrom_pcg"]
