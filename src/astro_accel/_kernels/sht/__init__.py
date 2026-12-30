"""Scalar RING quadrature. Output alm[m,l] (zero below l=m), Cl[l]."""

import ctypes as ct
from pathlib import Path

import numpy as np
from scipy.fft import fft

from ..build import build


class Plan:
    def __init__(self, N=128, L=256):
        if not (1 <= N <= 512 and 0 <= L <= 256):
            raise ValueError("validated scaling range requires N<=512, L<=256")
        self.N, self.L = N, L
        r = np.arange(1, 4 * N)
        i = np.minimum(r, 4 * N - r)
        n = 4 * np.minimum(N, i)
        self.z = np.where(
            i < N, 1 - i * i / (3 * N * N), (2 * N - i) * (2 / (3 * N))
        ) * np.where(r > 2 * N, -1, 1)
        m = np.arange(L + 1)[:, None]
        self.start = np.cumsum(n) - n
        self.index = self.start + m % n
        self.phase = np.exp(-1j * m * (np.pi / n * ((i < N) | ((i - N) % 2 == 0)))) * (
            np.pi / (3 * N * N)
        )
        self.n = n
        self.a = np.zeros((L + 1, L + 1))
        self.b = np.zeros_like(self.a)
        for k in range(L + 1):
            l = np.arange(k + 1, L + 1)
            self.a[k, l] = np.sqrt((4 * l * l - 1) / (l * l - k * k))
            self.b[k, k + 2 :] = self.a[k, k + 2 :] / self.a[k, k + 1 : -1]
        self.d = np.empty((L + 1, len(n)))
        self.e = np.zeros_like(self.d, dtype=np.int32)
        self.d[0] = 1 / np.sqrt(4 * np.pi)
        s = np.sqrt(1 - self.z**2)
        for k in range(1, L + 1):
            self.d[k] = -np.sqrt((2 * k + 1) / (2 * k)) * s * self.d[k - 1]
            tiny = np.abs(self.d[k]) < 2.0**-450
            self.d[k, tiny] *= 2.0**450
            self.e[k] = self.e[k - 1] - 450 * tiny
        self.args = [
            np.ascontiguousarray(x)
            for x in (
                self.z[: 2 * N],
                self.d[:, : 2 * N],
                self.e[:, : 2 * N],
                self.a,
                self.b,
            )
        ]
        self.single = [
            x.astype(np.float32) if x.dtype.kind == "f" else x for x in self.args
        ]
        mant, shift = np.frexp(self.args[1])
        self.single[1] = mant.astype("f")
        self.single[2] = self.args[2] + shift
        self.phase32 = self.phase.astype("complex64")
        self.native = None
        self.gpu = None

    def fourier(self, x, single):
        N = self.N
        x = np.asarray(x, dtype="f" if single else "d")
        if x.shape != (12 * N * N,):
            raise ValueError("expected real RING map of length 12*N*N")
        h = np.empty(x.size, dtype="F" if single else "D")
        for j in range(N - 1):
            n = self.n[j]
            a, b = self.start[j], self.start[-1 - j]
            h[a : a + n] = fft(x[a : a + n])
            h[b : b + n] = fft(x[b : b + n])
        mid = slice(self.start[N - 1], self.start[3 * N] if N > 1 else x.size)
        h[mid] = fft(x[mid].reshape(-1, 4 * N)).ravel()
        return h[self.index] * (self.phase32 if single else self.phase)

    def fast(self, x):
        import weakref

        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.shape != (12 * self.N * self.N,):
            raise ValueError("invalid RING map length")
        if not hasattr(self, "rings"):
            lib = build(__file__)
            lib.create_rings.argtypes = [ct.c_int]
            lib.create_rings.restype = ct.c_void_p
            lib.free_rings.argtypes = [ct.c_void_p]
            lib.free_rings.restype = None
            lib.fold.argtypes = [ct.c_void_p, ct.c_int, ct.c_int] + [ct.c_void_p] * 4
            lib.fold.restype = None
            self.rings = lib.create_rings(self.N)
            weakref.finalize(self, lib.free_rings, self.rings)
            self.fold = lib.fold
        f = np.empty((self.L + 1, 2, 2 * self.N), dtype="D")
        self.fold(
            self.rings,
            self.N,
            self.L,
            *(v.ctypes.data for v in (x, self.start, self.phase, f)),
        )
        return f

    def transform(self, x, method="avx"):
        single = method == "fp32"
        F = self.fast(x) if method == "fftw" else self.fourier(x, single)
        n, L = 2 * self.N, self.L
        out = np.zeros((L + 1, L + 1), dtype=F.dtype)
        if method == "reference":
            self.recur(F, out, (self.z, self.d, self.e, self.a, self.b), False)
        else:
            if method == "fftw":
                f = F
            else:
                f = np.empty((L + 1, n, 2), dtype=F.dtype)
                f[:] = F[:, :n, None]
                f[:, :-1, 0] += F[:, n:][:, ::-1]
                f[:, :-1, 1] -= F[:, n:][:, ::-1]
            if method in ("numpy", "fp32"):
                self.recur(f, out, self.single if single else self.args, True)
            elif method in ("scalar", "avx", "fftw"):
                if self.native is None:
                    self.native = build(__file__).project
                    self.native.restype = None
                    self.native.argtypes = (
                        [ct.c_int] * 2 + [ct.c_void_p] * 7 + [ct.c_int]
                    )
                if method != "fftw":
                    f = np.ascontiguousarray(f.transpose(0, 2, 1))
                self.native(
                    n,
                    L,
                    *(v.ctypes.data for v in [*self.args, f, out]),
                    int(method != "scalar"),
                )
            elif method == "cuda":
                import cupy as cp

                if self.gpu is None:
                    code = Path(__file__).with_name("sht_kernel.cu").read_text()
                    self.gpu = (
                        cp.RawKernel(code, "latitude", options=("--fmad=false",)),
                        list(map(cp.asarray, self.args)),
                    )
                kernel, args = self.gpu
                tiles = (n + 31) // 32
                parts = cp.zeros((tiles, L + 1, L + 1), dtype="D")
                kernel(
                    (L + 1, tiles),
                    (32,),
                    (np.int32(n), np.int32(L), *args, cp.asarray(f), parts),
                )
                out = parts.sum(axis=0).get()
            else:
                raise ValueError(method)
        power = np.abs(out) ** 2
        return out, (power[0] + 2 * power[1:].sum(axis=0)) / (
            2 * np.arange(L + 1, dtype=power.dtype) + 1
        )

    def recur(self, F, out, args, fold):
        z, d, e, a, b = args
        for m in range(self.L + 1):
            p, q = d[m], np.zeros_like(z)
            exponent = e[m]
            for l in range(m, self.L + 1):
                if l > m:
                    p, q = a[m, l] * z * p - b[m, l] * q, p
                    if p.dtype == np.float32 and (l - m) % 8 == 0:
                        shift = np.frexp(np.maximum(abs(p), abs(q)))[1]
                        p, q = np.ldexp(p, -shift), np.ldexp(q, -shift)
                        exponent = exponent + shift
                h = F[m, :, (l - m) % 2] if fold else F[m]
                out[m, l] = np.sum(np.ldexp(p, exponent) * h)
