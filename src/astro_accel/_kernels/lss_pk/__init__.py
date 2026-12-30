"""Periodic box P0/P2. Inputs are contiguous (x,y,z,weight) in grid units."""

import ctypes as ct
import itertools

import numpy as np
from scipy.fft import rfftn

from ..build import build


class Spectrum:
    def __init__(self, p, n=128, L=6000):
        if p not in (2, 3) or n < 16 or n > 512 or n & (n - 1) or L <= 0:
            raise ValueError("Require CIC/TSC, power of two 16..512 and L>0")
        self.p, self.n, self.volume = p, n, L**3
        m = np.fft.fftfreq(n) * n
        a, b, c = (
            m[:, None, None],
            m[None, :, None],
            np.arange(n // 2 + 1)[None, None, :],
        )
        r2 = a * a + b * b + c * c
        j = np.where((r2 > 0) & (r2 < (n // 2) ** 2), np.sqrt(r2) // (n // 16), -1)
        phase = -np.pi * (a + b + c) / n
        win = (np.sinc(a / n) * np.sinc(b / n) * np.sinc(c / n)) ** p
        self.g = np.stack(
            [
                j + 0.5 * (c > 0) * (j >= 0),
                np.cos(phase),
                np.sin(phase),
                0.25 / win**2,
                2.5 * (3 * c * c / np.maximum(1, r2) - 1),
            ],
            -1,
        ).reshape(-1, 5)
        self.indices = [np.flatnonzero(j.ravel() == i) for i in range(8)]
        self.count = np.array(
            [np.sum(1 + (self.g[idx, 0] > i)) for i, idx in enumerate(self.indices)]
        )

    def mesh(self, x, shift, method):
        p, n = self.p, self.n
        d = x[:, :3].T.copy() - shift
        center = np.floor(d + (0.5 if p == 3 else 0))
        d -= center
        w = (
            [1 - d, d]
            if p == 2
            else [0.5 * (0.5 - d) ** 2, 0.75 - d * d, 0.5 * (0.5 + d) ** 2]
        )
        start = center.astype(np.int64) - (p == 3)
        idx = [(start + i) % n for i in range(p)]
        grid = np.zeros(n**3, dtype=x.dtype)
        for i, j, k in itertools.product(range(p), repeat=3):
            cell = (idx[i][0] * n + idx[j][1]) * n + idx[k][2]
            val = x[:, 3] * w[i][0] * w[j][1] * w[k][2]
            if method == "bincount":
                grid += np.bincount(cell, val, minlength=n**3)
            else:
                np.add.at(grid, cell, val)
        return grid.reshape((n,) * 3)

    def __call__(self, x, method="add", threads=4):
        if method not in ("add", "bincount", "float32", "cpu", "cuda", "radix"):
            raise ValueError(method)
        x = np.ascontiguousarray(
            x, dtype=np.float32 if method == "float32" else np.float64
        )
        if (
            x.ndim != 2
            or x.shape[1] != 4
            or not 0 < len(x) < 2**29
            or not np.isfinite(x).all()
            or np.max(np.abs(x[:, :3])) > 1e8
            or not 1 <= threads <= 256
        ):
            raise ValueError("Invalid catalog or thread count")
        mass = x[:, 3].sum()
        if mass <= 0:
            raise ValueError("Nonpositive mass")
        shot = (x[:, 3] ** 2).sum()
        n = self.n
        if method in ("cpu", "cuda", "radix"):
            gpu = method != "cpu"
            lib = build(__file__, gpu)
            blocks = (len(self.g) + 255) // 256
            out = np.zeros(18 + blocks * (128 if gpu else 16))
            ptr = lambda a: ct.c_void_p(a.ctypes.data)
            err = lib.run(
                ptr(x),
                len(x),
                n,
                self.p,
                ptr(self.g),
                ct.c_double(shot),
                ptr(out),
                int(method == "radix") if gpu else threads,
            )
            if err:
                raise RuntimeError((method, err))
            sums = out[18:].reshape(-1, 16).T.copy().sum(axis=1).reshape(2, 8)
            masses = out[16:18]
        else:
            grids = [self.mesh(x, s, method) for s in (0.0, 0.5)]
            masses = np.array([a.sum() for a in grids])
            f, b = [rfftn(a, workers=threads).ravel() for a in grids]
            j, co, si, inv, leg = self.g.astype(x.dtype, copy=False).T
            f = f + (co + 1j * si) * b
            v = ((f.real**2 + f.imag**2) * inv - shot) * (1 + (j > np.floor(j))).astype(
                x.dtype
            )
            sums = np.array(
                [[u[idx].sum() for idx in self.indices] for u in (v, v * leg)]
            )
        scale = x.dtype.type(self.volume) / (mass * mass)
        return dict(
            P=(sums / self.count.astype(x.dtype) * scale).tolist(),
            mass_error=(masses / mass - 1).tolist(),
            shot=float(shot * scale),
        )


class OrderedSpectrum(Spectrum):
    """Stable FP64 scatter with the same SciPy FFT and sums as the reference."""

    def __init__(self, p, n=128, L=6000):
        super().__init__(p, n, L)
        self.deposit = build(__file__, ordered=True).deposit
        self.deposit.restype = None
        self.deposit.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_double,
            ct.c_void_p,
            ct.c_int,
        ]

    def __call__(self, x, threads=4):
        self.nt = threads
        return super().__call__(x, "add", threads)

    def mesh(self, x, shift, method):
        grid = np.zeros((self.n,) * 3)
        self.deposit(
            x.ctypes.data, len(x), self.n, self.p, shift, grid.ctypes.data, self.nt
        )
        return grid
