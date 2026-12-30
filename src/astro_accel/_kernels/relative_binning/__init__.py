"""Fixed-sky, restricted TaylorF2 likelihood. Phase is in GW radians, times in seconds."""

import ctypes
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..build import native_library

PI = np.pi
MTSUN = 4.925490947641267e-6
MPC = 3.085677581491367e22
C = 299792458.0


# Phase basis columns 0..11. Frequencies must be strictly positive.
def basis(f):
    f = np.asarray(f, dtype=np.float64)
    if f.ndim != 1 or not np.isfinite(f).all() or np.any(f <= 0):
        raise ValueError("Expected a vector of finite positive frequencies")
    u = np.cbrt(f)
    return np.ascontiguousarray(
        [
            1 / u**5,
            1 / f,
            1 / u**2,
            1 / u,
            np.ones_like(f),
            np.log(f),
            u,
            u * np.log(f),
            u * u,
            u**5,
            u**7,
            f,
        ]
    )


def coefficients(mass, eta, tidal=0.0, delta_tidal=0.0):
    """Coefficients of the positive PN phase, excluding time and -pi/4."""
    m, e, l, d = np.broadcast_arrays(
        np.atleast_1d(np.asarray(mass, float)), eta, tidal, delta_tidal
    )
    if np.any((m <= 0) | (e <= 0) | (e > 0.25)) or not np.isfinite([m, e, l, d]).all():
        raise ValueError("Unphysical TaylorF2 parameters")
    w = np.cbrt(PI * MTSUN * m / e**0.6)
    logw = np.log(w)
    p5 = PI * (38645 / 756 - 65 * e / 9)
    p6 = (
        11583231236531 / 4694215680
        - 640 * PI**2 / 3
        - 6848 / 21 * (np.euler_gamma + np.log(4) + logw)
        + (-15737765635 / 3048192 + 2255 * PI**2 / 12) * e
        + 76055 * e**2 / 1728
        - 127825 * e**3 / 1296
    )
    return (
        3
        / (128 * e)
        * np.array(
            [
                w**-5,
                (3715 / 756 + 55 * e / 9) / w**3,
                -16 * PI / w**2,
                (15293365 / 508032 + 27145 * e / 504 + 3085 * e * e / 72) / w,
                p5 * (1 + 3 * logw),
                p5,
                w * p6,
                -6848 / 63 * w,
                PI
                * (77096675 / 254016 + 378515 * e / 1512 - 74045 * e**2 / 756)
                * w
                * w,
                -39 / 2 * l * w**5,
                (-3115 / 64 * l + 6595 / 364 * np.sqrt(1 - 4 * e) * d) * w**7,
                np.zeros_like(w),
            ]
        )
    ).T


@dataclass(frozen=True)
class Source:
    mass: float
    eta: float
    distance: float
    tidal: float = 0.0
    delta_tidal: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.distance) or self.distance <= 0:
            raise ValueError("Distance must be positive and finite")
        self.pn()

    def pn(self):
        return coefficients(self.mass, self.eta, self.tidal, self.delta_tidal)[0]

    def strain(self, f, t, response, delays):
        """Detector by frequency complex Fourier strain, positive frequencies."""
        f = np.asarray(f, float)
        if (
            np.ndim(response) != 1
            or np.shape(response) != np.shape(delays)
            or not np.isfinite([response, delays]).all()
            or not np.isfinite(t)
        ):
            raise ValueError(
                "Expected finite per-detector responses and delays and a finite time"
            )
        amp = (
            np.sqrt(5 / 24)
            * PI ** (-2 / 3)
            * (MTSUN * self.mass) ** (5 / 6)
            * C
            / (MPC * self.distance)
        )
        phase = (
            PI / 4
            - self.pn() @ basis(f)
            - 2 * PI * (t + np.asarray(delays)[:, None]) * f
        )
        # Match LAL TaylorF2 polarization convention at zero orbital phase.
        return -amp * np.asarray(response)[:, None] * f ** (-7 / 6) * np.exp(1j * phase)

    def prepare(self, draws):
        """Rows Mc, eta, distance Mpc, LambdaT, deltaLambdaT, dt, GW phase."""
        x = np.asarray(draws, dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != 7
            or not np.isfinite(x).all()
            or (x[:, 2] <= 0).any()
        ):
            raise ValueError("Expected finite (N,7) draws with positive distance")
        m, e, r, l, d, t, p = x.T
        delta = self.pn() - coefficients(m, e, l, d)
        delta[:, 4] += p
        delta[:, 11] = -2 * PI * t
        return np.ascontiguousarray(
            np.column_stack((delta, (m / self.mass) ** (5 / 6) * self.distance / r))
        )


def edges(f, ref, dm, dt, chi):
    """Bound cumulative phase variation and snap to native FFT frequencies."""
    f = np.asarray(f, float)
    if (
        f.ndim != 1
        or len(f) < 2
        or not np.isfinite(f).all()
        or f[0] <= 0
        or np.any(np.diff(f) <= 0)
        or not np.isfinite([dm, dt, chi]).all()
    ):
        raise ValueError("Invalid frequencies or phase envelope")
    if chi == 0:
        return np.arange(len(f))
    if chi < 0:
        raise ValueError("chi must be nonnegative")
    diff = (
        coefficients(ref.mass + dm, ref.eta, ref.tidal, ref.delta_tidal)[0] - ref.pn()
    )
    length = np.cumsum(
        np.r_[0, abs(np.diff(diff @ basis(f))) + 2 * PI * abs(dt) * np.diff(f)]
    )
    # A fine phase spacing may cross many thresholds in a single FFT interval.
    # Find those crossings without allocating a vector proportional to 1/chi.
    if length[-1] > chi * len(f):
        crossings = np.flatnonzero(np.diff(np.floor(length / chi)) > 0) + 1
        return np.unique(np.r_[0, crossings, len(f) - 1])
    return np.unique(
        np.r_[0, np.searchsorted(length, np.arange(chi, length[-1], chi)), len(f) - 1]
    )


@dataclass
class Summary:
    x: np.ndarray
    norm: float
    moments: tuple = ()

    def __post_init__(self):
        self.x = np.ascontiguousarray(self.x, dtype=np.float64)
        if (
            self.x.ndim != 2
            or self.x.shape[0] != 14
            or not 0 < self.x.size < 2**31
            or not np.isfinite(self.x).all()
            or not np.isfinite(self.norm)
        ):
            raise ValueError("Invalid summary")

    def numpy(self, params):
        # Independent vectorized evaluation, bounded temporary arrays.
        z = self.x[-2] + 1j * self.x[-1]
        out = np.empty(len(params))
        block = max(1, 500000 // len(z))
        for j in range(0, len(params), block):
            p = params[j : j + block]
            a = p[:, 12]
            phi = p[:, :12] @ self.x[:12]
            out[j : j + block] = a * ((np.exp(1j * phi) @ z).real - 0.5 * a * self.norm)
        return out

    def cpu(self, params):
        fun = native_library(__file__, "relbin.cpp", flags=("-mfma",)).likelihood
        arr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
        fun.argtypes = [
            arr,
            arr,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
        ]
        fun.restype = None
        out = np.empty(len(params))
        if params.shape != (len(out), 13) or self.x.shape[0] != 14:
            raise ValueError("Invalid kernel shape")
        fun(params, self.x, len(out), self.x.shape[1], self.norm, out)
        return out

    def cuda(self):
        """Return a host-to-host evaluator retaining only fixed summaries on device."""
        import cupy as cp

        k = cp.RawKernel(
            Path(__file__).with_name("relbin.cu").read_text(),
            "likelihood",
            options=("--std=c++17",),
        )
        k.compile()
        x = cp.asarray(self.x)

        def call(params):
            p = cp.asarray(params, dtype=cp.float64, order="C")
            n = len(p)
            if p.shape != (n, 13) or x.shape[0] != 14:
                raise ValueError("Invalid kernel shape")
            y = cp.empty(n, dtype=cp.float64)
            if n:
                k(
                    ((n + 3) // 4,),
                    (128,),
                    (p, x, np.int32(n), np.int32(x.shape[1]), np.float64(self.norm), y),
                )
            return y.get()

        return call


def summarize(f, data, fiducial, inv_psd, indices, degree=3):
    """Precontract detector and cubic weights. A convention is conj(data)*h0.
    The ratio is independent of detector for fixed geometry. B1 is retained
    for Bilby's linear expansion, but |h/h0| is constant in this model.
    """
    f = np.asarray(f, float)
    i = np.asarray(indices)
    if (
        f.ndim != 1
        or len(f) < 2
        or not np.isfinite(f).all()
        or degree not in (1, 3)
        or i.ndim != 1
        or len(i) < degree + 1
        or i[0] != 0
        or i[-1] != len(f) - 1
        or not np.issubdtype(i.dtype, np.integer)
        or np.any(i[1:] <= i[:-1])
        or f[0] <= 0
        or not np.allclose(np.diff(f), f[1] - f[0])
        or f[1] <= f[0]
    ):
        raise ValueError("Invalid grid, edges, or interpolation degree")
    if np.iscomplexobj(inv_psd):
        raise ValueError("Expected real inverse spectral densities")
    data, fiducial, inv_psd = (
        np.asarray(data, complex),
        np.asarray(fiducial, complex),
        np.asarray(inv_psd, float),
    )
    if (
        data.shape != fiducial.shape
        or data.shape != inv_psd.shape
        or data.ndim != 2
        or not len(data)
        or data.shape[1] != len(f)
        or np.any(inv_psd < 0)
        or not np.isfinite([data, fiducial, inv_psd]).all()
    ):
        raise ValueError("Invalid detector arrays")
    i = i.astype(np.intp, copy=False)
    w = 4 * (f[1] - f[0]) * inv_psd
    a = w * data.conj() * fiducial
    b = w * abs(fiducial) ** 2
    edge = f[i]
    j = np.minimum(np.searchsorted(i, np.arange(len(f)), side="right") - 1, len(i) - 2)
    offset = f - (edge[j] + edge[j + 1]) / 2
    moments = tuple(
        np.add.reduceat(t, i[:-1], axis=1) for t in (a, a * offset, b, b * offset)
    )
    # Apply the transpose of the local Lagrange interpolation operator once.
    start = np.clip(j - degree // 2, 0, len(i) - degree - 1)
    z = np.zeros(len(i), complex)
    network = a.sum(axis=0)
    for k in range(degree + 1):
        v = network.copy()
        for l in range(degree + 1):
            if l != k:
                v *= (f - edge[start + l]) / (edge[start + k] - edge[start + l])
        np.add.at(z, start + k, v)
    return Summary(np.vstack((basis(edge), z.real, z.imag)), float(b.sum()), moments)


def relative_binning(summary, reference, draws, backend="cpu"):
    """Convenience entry point. For repeated CUDA calls cache summary.cuda()."""
    p = reference.prepare(draws)
    if backend == "cuda":
        return summary.cuda()(p)
    if backend == "cpu":
        return summary.cpu(p)
    if backend == "numpy":
        return summary.numpy(p)
    raise ValueError(backend)
