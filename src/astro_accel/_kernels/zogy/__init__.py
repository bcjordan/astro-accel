"""Fixed-PSF ZOGY for unit-scale, periodic, registered images."""

import ctypes as ct
from pathlib import Path

import numpy as np
from scipy import fft

from ..build import build


class Plan:
    """psf is [new, reference] normalized with origin at (0,0).
    Inputs [batch,4,H,W] contain N,R,V_N,V_R. Return D,P_D,S,S_corr.

    """

    def __init__(
        self, psf, sigma, jitter=0.03, backend="scipy", single=False, workers=4
    ):
        if backend not in ("scipy", "native", "cupy", "cuda") or (
            single and backend == "native"
        ):
            raise ValueError("unsupported backend or precision")
        self.gpu = backend in ("cupy", "cuda")
        self.fused = backend in ("native", "cuda")
        self.dtype = np.float32 if single else np.float64
        self.j2 = self.dtype(jitter**2)
        self.workers = workers
        self.shape = psf.shape[-2:]
        if (
            min(sigma) <= 0
            or psf.shape != (2, *self.shape)
            or not np.allclose(psf.sum((1, 2)), 1)
        ):
            raise ValueError("positive noise and normalized PSFs required")
        if self.gpu:
            import cupy as xp

            self.fft = xp.fft
        else:
            xp = np
            self.fft = fft
        self.xp = xp
        pn, pr = self.forward(xp.asarray(psf, dtype=self.dtype))
        sn, sr = map(self.dtype, sigma)
        den = xp.sqrt(sn * sn * abs(pr) ** 2 + sr * sr * abs(pn) ** 2)
        if not bool(xp.all(den > 0)):
            raise ValueError("singular PSF frequency")
        a, b = pr / den, pn / den
        q = a * pn
        self.pd = self.inverse(q * np.hypot(sn, sr))
        kn, kr = a * q.conj(), b * q.conj()
        vn, vr = self.forward(self.inverse(xp.stack([kn, kr])) ** 2)
        self.k = xp.ascontiguousarray(xp.stack([a, b, kn, kr, vn, vr]))
        path = Path(__file__).with_name("zogy_kernel.cpp")
        if backend == "cuda":
            opts = ("-DGPU",) + (("-DSINGLE",) if single else ())
            module = xp.RawModule(code=path.read_text(), options=opts)
            self.spec, self.corr = [
                module.get_function(s) for s in ("spectral", "correct")
            ]
        elif backend == "native":
            lib = build(__file__)
            self.spec, self.corr = lib.spectral, lib.correct
            for fn in (self.spec, self.corr):
                fn.restype = None
        if self.gpu:
            xp.cuda.get_current_stream().synchronize()

    def forward(self, x):
        return self.fft.rfft2(x, **({} if self.gpu else {"workers": self.workers}))

    def inverse(self, x):
        return self.fft.irfft2(
            x, s=self.shape, **({} if self.gpu else {"workers": self.workers})
        )

    def launch(self, fn, arrays, *args):
        if self.gpu:
            fn(
                ((args[0] * args[1] * (args[2] if len(args) > 2 else 1) + 255) // 256,),
                (256,),
                (
                    *arrays,
                    *(np.int32(i) for i in args),
                    *((self.j2,) if len(args) > 2 else ()),
                ),
            )
        else:
            fn(
                *(ct.c_void_p(a.ctypes.data) for a in arrays),
                *args,
                *((ct.c_double(self.j2),) if len(args) > 2 else ()),
            )

    def __call__(self, images):
        xp = self.xp
        batch, c, h, w = images.shape
        if (
            (c, h, w) != (4, *self.shape)
            or batch < 1
            or batch * 4 * h * (w + 2) >= 2**31
        ):
            raise ValueError("invalid batch dimensions")
        f = xp.ascontiguousarray(
            self.forward(xp.asarray(images, dtype=self.dtype, order="C"))
        )
        if self.fused:
            g = xp.empty_like(f)
            self.launch(self.spec, (f, self.k, g), batch, h * (w // 2 + 1))
            x = xp.ascontiguousarray(self.inverse(g))
            out = xp.empty_like(x)
            self.launch(self.corr, (x, self.pd, out), batch, h, w)
        else:
            a, b, kn, kr, vn, vr = self.k
            n, r, nv, rv = f.transpose(1, 0, 2, 3)
            x = self.inverse(
                xp.stack([a * n - b * r, kn * n, kr * r, vn * nv + vr * rv])
            )
            d, u, v, var = x
            s = u - v
            for t in (u, v):
                for i in (-2, -1):
                    var += self.j2 * ((xp.roll(t, 1, i) - xp.roll(t, -1, i)) * 0.5) ** 2
            out = xp.stack(
                [d, xp.broadcast_to(self.pd, d.shape), s, s / xp.sqrt(var)], axis=1
            )
        return xp.asnumpy(out) if self.gpu else out
