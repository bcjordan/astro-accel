"""Exactness, physics, and CPU/CUDA parity tests for Kerr BHPT and modular series kernels."""

from __future__ import annotations

import math
import shutil
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import eigh

import astro_accel as aa
from astro_accel import _dispatch, gw


def _has_cuda() -> bool:
    return bool(_dispatch.cuda_available() and shutil.which("nvcc"))


cuda_only = pytest.mark.skipif(not _has_cuda(), reason="CUDA device and nvcc required")


# ---------------------------------------------------------------------------
# Independent 50-digit mpmath Kerr geodesic reference (equatorial eccentric)
# ---------------------------------------------------------------------------
def _mp_kerr_geodesic(a_f: float, p_f: float, e_f: float) -> tuple[float, float, float, float]:
    """50-digit mpmath reference for equatorial Kerr (E, Lz, Omega_r, Omega_phi)."""
    with mp.workdps(50):
        a = mp.mpf(repr(a_f))
        p = mp.mpf(repr(p_f))
        e = mp.mpf(repr(e_f))
        r1 = p / (1 - e)
        r2 = p / (1 + e)

        def delta(r):
            return r * r - 2 * r + a * a

        # Circular limit (e == 0)
        if e == 0:
            s = mp.sqrt(p)
            E = (p * p - 2 * p + a * s) / (p * mp.sqrt(p * p - 3 * p + 2 * a * s))
            Lz = s * (p * p - 2 * a * s + a * a) / (p * mp.sqrt(p * p - 3 * p + 2 * a * s))
            Ophi = 1 / (p * s + a)
            Or = Ophi * mp.sqrt(1 - 6 / p + 8 * a / (p * s) - 3 * a * a / (p * p))
            return float(E), float(Lz), float(Or), float(Ophi)

        # General eccentric equatorial Kerr in 50-digit precision
        s = mp.sqrt(p)
        E0 = (p * p - 2 * p + a * s) / (p * mp.sqrt(p * p - 3 * p + 2 * a * s))
        L0 = s * (p * p - 2 * a * s + a * a) / (p * mp.sqrt(p * p - 3 * p + 2 * a * s))

        def R_poly(r, Ev, Lv):
            return ((r * r + a * a) * Ev - a * Lv) ** 2 - delta(r) * (
                r * r + (Lv - a * Ev) ** 2
            )

        sol = mp.findroot(
            lambda Ev, Lv: (R_poly(r1, Ev, Lv), R_poly(r2, Ev, Lv)), (E0, L0)
        )
        E, Lz = sol[0], sol[1]
        r3 = 2 / (1 - E * E) - r1 - r2

        def integrand_lambda(chi):
            c = mp.cos(chi)
            r = p / (1 + e * c)
            return mp.sqrt(1 - e * e) / (
                (1 + e * c) * mp.sqrt((1 - E * E) * (r - r3) * r)
            )

        def integrand_t(chi):
            c = mp.cos(chi)
            r = p / (1 + e * c)
            d = delta(r)
            vt = E * ((r * r + a * a) ** 2 / d - a * a) - 2 * a * r * Lz / d
            return vt * integrand_lambda(chi)

        def integrand_phi(chi):
            c = mp.cos(chi)
            r = p / (1 + e * c)
            d = delta(r)
            vphi = Lz + a / d * (2 * r * E - a * Lz)
            return vphi * integrand_lambda(chi)

        half_T = mp.quad(integrand_t, [0, mp.pi])
        half_Phi = mp.quad(integrand_phi, [0, mp.pi])

        Or = mp.pi / half_T
        Ophi = half_Phi / half_T
        return float(E), float(Lz), float(Or), float(Ophi)


# ---------------------------------------------------------------------------
# Independent spectral matrix reference for s=-2 SWSH eigenvalue lambda_{lm}(c)
# ---------------------------------------------------------------------------
def _swsh_reference_lambda(l_target: int, m: int, c: float, n_dim: int = 36) -> float:
    """Exact spectral tridiagonal/pentadiagonal eigenvalue for s=-2 SWSH."""
    s = -2
    lmin = max(abs(m), abs(s))
    j_vals = np.arange(lmin, lmin + n_dim, dtype=np.float64)

    def c1(j):
        if j < lmin:
            return 0.0
        num = (j * j - m * m) * (j * j - s * s)
        den = j * j * (4.0 * j * j - 1.0)
        return math.sqrt(num / den) if num > 0 else 0.0

    def a0(j):
        return -m * s / (j * (j + 1.0)) if j > 0 else 0.0

    # Matrix of cos(theta) in _{s}Y_{jm} basis: tridiagonal symmetric
    C = np.zeros((n_dim, n_dim), dtype=np.float64)
    for i, j in enumerate(j_vals):
        C[i, i] = a0(j)
        if i + 1 < n_dim:
            v = c1(j + 1.0)
            C[i, i + 1] = v
            C[i + 1, i] = v

    # Teukolsky angular operator eigenvalue E_lm of diag(j(j+1)) + 2*c*s*C - c^2 * C^2
    H = np.diag(j_vals * (j_vals + 1.0)) + 2.0 * c * s * C - (c * c) * (C @ C)
    evals = eigh(H, eigvals_only=True)
    # lambda = E_lm - 2*m*c + c^2 - s(s+1)
    E_lm = float(evals[l_target - lmin])
    return E_lm - 2.0 * m * c + c * c - s * (s + 1)


# ---------------------------------------------------------------------------
# Pure Python exact Fraction MST helpers (for 4-prime CRT verification)
# ---------------------------------------------------------------------------
def _frac_series_mul(A, B, Nv, Ne):
    C = [[Fraction(0) for _ in range(Ne)] for _ in range(Nv)]
    for iv in range(Nv):
        for jv in range(Nv - iv):
            for ie in range(Ne):
                av = A[iv][ie]
                if av == 0:
                    continue
                for je in range(Ne - ie):
                    bv = B[jv][je]
                    if bv != 0:
                        C[iv + jv][ie + je] += av * bv
    return C


def _frac_series_inv(A, Nv, Ne):
    B = [[Fraction(0) for _ in range(Ne)] for _ in range(Nv)]
    inv0 = Fraction(1) / A[0][0]
    B[0][0] = inv0
    for iv in range(Nv):
        for ie in range(Ne):
            if iv == 0 and ie == 0:
                continue
            s = Fraction(0)
            for u in range(iv + 1):
                for w in range(ie + 1):
                    if u == 0 and w == 0:
                        continue
                    s += A[u][w] * B[iv - u][ie - w]
            B[iv][ie] = -s * inv0
    return B


def _make_pn_eps_lam(q: Fraction, l_mode: int, m_mode: int, Nv: int, Ne: int):
    c_e = [Fraction(0)] * Ne
    c_e[0] = Fraction(1)
    cur = Fraction(1)
    for k in range(1, (Ne + 1) // 2):
        cur = cur * (Fraction(3, 2) - (k - 1)) / Fraction(k) * Fraction(-1)
        if 2 * k < Ne:
            c_e[2 * k] = cur

    eps = [[Fraction(0) for _ in range(Ne)] for _ in range(Nv)]
    for ie in range(Ne):
        if c_e[ie] != 0 and 3 < Nv:
            eps[3][ie] += Fraction(2 * m_mode) * c_e[ie]
    if 6 < Nv:
        for deg, coeff in ((0, 1), (2, -3), (4, 3), (6, -1)):
            if deg < Ne:
                eps[6][deg] += Fraction(-2 * m_mode) * q * Fraction(coeff)

    lam = [[Fraction(0) for _ in range(Ne)] for _ in range(Nv)]
    lam[0][0] = Fraction(l_mode * (l_mode + 1) - 2)
    c_lin = (
        Fraction(-2 * m_mode)
        * (Fraction(1) + Fraction(4, l_mode * (l_mode + 1)))
        * (q / Fraction(2))
    )
    for iv in range(Nv):
        for ie in range(Ne):
            if eps[iv][ie] != 0:
                lam[iv][ie] += c_lin * eps[iv][ie]
    return eps, lam


def _frac_to_mod(series, p: int, Nv: int, Ne: int) -> np.ndarray:
    arr = np.zeros((Nv, Ne), dtype=np.uint32)
    for iv in range(Nv):
        for ie in range(Ne):
            f = series[iv][ie]
            if f != 0:
                arr[iv, ie] = (f.numerator * pow(f.denominator, p - 2, p)) % p
    return arr


def _exact_frac_mst(eps, lam, q, l_mode, m_mode, Nv, Ne, cf_depth, n_iters):
    def z():
        return [[Fraction(0) for _ in range(Ne)] for _ in range(Nv)]

    def add(x, y):
        return [[x[i][j] + y[i][j] for j in range(Ne)] for i in range(Nv)]

    def sub(x, y):
        return [[x[i][j] - y[i][j] for j in range(Ne)] for i in range(Nv)]

    def sc(x, c):
        return [[x[i][j] * c for j in range(Ne)] for i in range(Nv)]

    def addc(x, c):
        r = [row[:] for row in x]
        r[0][0] += c
        return r

    eps2 = _frac_series_mul(eps, eps, Nv, Ne)
    dnu = z()
    mq = Fraction(m_mode) * q
    omq2 = Fraction(1) - q * q

    def eval_beta(n_idx):
        k = addc(dnu, Fraction(n_idx + l_mode))
        kp1 = addc(dnu, Fraction(n_idx + l_mode + 1))
        kk1 = _frac_series_mul(k, kp1, Nv, Ne)
        out = add(sub(kk1, lam), eps2)
        out[0][0] -= Fraction(2)
        em = addc(eps, -mq)
        t1 = _frac_series_mul(eps, em, Nv, Ne)
        out = add(out, t1)
        inv_kk1 = _frac_series_inv(kk1, Nv, Ne)
        f4 = addc(eps2, Fraction(4))
        t3 = _frac_series_mul(t1, f4, Nv, Ne)
        return add(out, _frac_series_mul(t3, inv_kk1, Nv, Ne))

    def eval_C(n_idx):
        bkp1 = n_idx + l_mode + 1
        f1 = add(
            _frac_series_mul(addc(dnu, Fraction(bkp1 - 2)), addc(dnu, Fraction(bkp1 - 2)), Nv, Ne),
            eps2,
        )
        f2 = add(
            _frac_series_mul(addc(dnu, Fraction(bkp1 + 2)), addc(dnu, Fraction(bkp1 + 2)), Nv, Ne),
            eps2,
        )
        kp1 = addc(dnu, Fraction(bkp1))
        kp1_sq = _frac_series_mul(kp1, kp1, Nv, Ne)
        em = addc(eps, -mq)
        f3 = add(sc(kp1_sq, omq2), _frac_series_mul(em, em, Nv, Ne))
        num = _frac_series_mul(
            _frac_series_mul(f1, f2, Nv, Ne), _frac_series_mul(f3, eps2, Nv, Ne), Nv, Ne
        )
        twod = sc(dnu, Fraction(2))
        d1 = addc(twod, Fraction(2 * bkp1 - 1))
        d2 = addc(twod, Fraction(2 * bkp1 + 1))
        den = _frac_series_mul(kp1_sq, _frac_series_mul(d1, d2, Nv, Ne), Nv, Ne)
        return _frac_series_mul(num, _frac_series_inv(den, Nv, Ne), Nv, Ne)

    inv_2lp1 = Fraction(1, 2 * l_mode + 1)
    for _ in range(n_iters):
        Rcur = z()
        for n in range(cf_depth, 0, -1):
            bn = add(eval_beta(n), Rcur)
            Rcur = sc(
                _frac_series_mul(eval_C(n - 1), _frac_series_inv(bn, Nv, Ne), Nv, Ne),
                Fraction(-1),
            )
        Lcur = z()
        for n in range(-min(cf_depth, l_mode - 1), 0):
            bn = add(eval_beta(n), Lcur)
            Lcur = sc(
                _frac_series_mul(eval_C(n), _frac_series_inv(bn, Nv, Ne), Nv, Ne),
                Fraction(-1),
            )
        res = add(eval_beta(0), add(Rcur, Lcur))
        dnu = sub(dnu, sc(res, inv_2lp1))
    return dnu


# ===========================================================================
# 1. Kerr Geodesics Tests
# ===========================================================================
def test_kerr_geodesics_exact_mpmath_and_extremes():
    # First obtain exact p_sep for extreme spins so we can probe p - p_sep = 1e-3
    probe_a = np.array([0.0, 0.998, -0.998, 0.9, -0.9, 0.998])
    probe_e = np.array([0.0, 0.0, 0.0, 0.5, 0.6, 0.4])
    probe_p = np.array([10.0, 5.0, 12.0, 8.0, 14.0, 8.0])
    psep = gw.kerr_geodesics(probe_a, probe_p, probe_e, backend="cpu").p_sep

    # Schwarzschild circular ISCO is exactly 6.0
    assert_allclose(psep[0], 6.0, rtol=1e-14, atol=1e-14)
    # Retrograde high spin separatrix is near 9.0
    assert 8.9 < psep[2] < 9.0
    # Prograde high spin a=0.998 circular ISCO is ~1.23697
    assert 1.2 < psep[1] < 1.3

    cases = [
        (0.0, 10.0, 0.0),
        (0.0, 10.0, 0.5),
        (0.9, 8.0, 0.35),
        (-0.9, 14.0, 0.6),
        (0.998, float(psep[1] + 1e-3), 0.0),  # extreme prograde near-ISCO
        (0.998, float(psep[5] + 1e-3), 0.4),  # extreme prograde eccentric near-separatrix
        (-0.998, float(psep[2] + 1e-3), 0.0),  # extreme retrograde near-ISCO
    ]
    a_arr = np.array([c[0] for c in cases])
    p_arr = np.array([c[1] for c in cases])
    e_arr = np.array([c[2] for c in cases])

    res = gw.kerr_geodesics(a_arr, p_arr, e_arr, backend="cpu")
    for i, (av, pv, ev) in enumerate(cases):
        E_ref, Lz_ref, Or_ref, Ophi_ref = _mp_kerr_geodesic(av, pv, ev)
        assert_allclose(res.E[i], E_ref, rtol=1e-13, atol=1e-14)
        assert_allclose(res.Lz[i], Lz_ref, rtol=1e-13, atol=1e-14)
        assert_allclose(res.Omega_r[i], Or_ref, rtol=1e-13, atol=1e-14)
        assert_allclose(res.Omega_phi[i], Ophi_ref, rtol=1e-13, atol=1e-14)
        # Verify Mino-to-Boyer-Lindquist relation: Omega = Upsilon / Gamma
        assert_allclose(res.Upsilon_r[i] / res.Gamma[i], res.Omega_r[i], rtol=1e-14)
        assert_allclose(res.Upsilon_phi[i] / res.Gamma[i], res.Omega_phi[i], rtol=1e-14)


def test_kerr_geodesics_scalar_and_broadcast():
    r = gw.kerr_geodesics(0.0, 10.0, 0.0, backend="cpu")
    assert isinstance(r.Omega_r, float)
    assert_allclose(r.Omega_phi, 10.0 ** (-1.5), rtol=1e-14)
    assert_allclose(r.Omega_r, 10.0 ** (-1.5) * math.sqrt(0.4), rtol=1e-14)

    # Broadcast scalar a and e with 1D p
    p = np.array([8.0, 12.0, 20.0])
    rb = gw.kerr_geodesics(0.0, p, 0.0, backend="cpu")
    assert rb.Omega_phi.shape == (3,)
    assert_allclose(rb.Omega_phi, p ** (-1.5), rtol=1e-14)


@cuda_only
def test_kerr_geodesics_cuda_parity():
    rng = np.random.default_rng(123)
    n = 2048
    a = rng.uniform(-0.998, 0.998, size=n)
    e = rng.uniform(0.0, 0.75, size=n)
    psep = gw.kerr_geodesics(a, np.full(n, 20.0), e, backend="cpu").p_sep
    p = psep + rng.uniform(0.01, 25.0, size=n)

    cpu_r = gw.kerr_geodesics(a, p, e, backend="cpu")
    gpu_r = gw.kerr_geodesics(a, p, e, backend="cuda")
    auto_r = gw.kerr_geodesics(a, p, e, backend="auto")

    for field in cpu_r._fields:
        assert_allclose(getattr(gpu_r, field), getattr(cpu_r, field), rtol=1e-13, atol=1e-14)
        assert_allclose(getattr(auto_r, field), getattr(cpu_r, field), rtol=1e-13, atol=1e-14)


# ===========================================================================
# 2. Spin-Weighted Spheroidal Harmonics (s=-2) Tests
# ===========================================================================
def test_spheroidal_harmonics_exact_and_ode():
    # Spherical limit c = 0: lambda = l(l+1) - 2, exact _{-2}Y_{2,2}(pi/2, 0) = sqrt(5/(64*pi))
    lam, S, dS = gw.spheroidal_harmonics(2, 2, 0.0, backend="cpu")
    assert isinstance(lam, float)
    assert_allclose(lam, 4.0, rtol=1e-14, atol=1e-14)
    assert_allclose(abs(S), math.sqrt(5.0 / (64.0 * math.pi)), rtol=1e-14)
    # d/dtheta [sin^4(theta/2) * ...] at pi/2: for _{-2}Y_{22} ~ (1+cos theta)^2 -> d/dtheta = -2 sin(theta)(1+cos theta) = -2 at pi/2, ratio dS/S = -2!
    assert_allclose(dS / S, -2.0, rtol=1e-14)

    modes = [
        (2, 2, 0.5),
        (2, -2, -0.5),
        (2, 0, 1.75),
        (3, 2, -2.2),
        (4, 4, 3.1),
        (6, -3, -3.5),
        (8, 5, 2.8),
    ]
    l_arr = np.array([m[0] for m in modes], dtype=np.int32)
    m_arr = np.array([m[1] for m in modes], dtype=np.int32)
    c_arr = np.array([m[2] for m in modes], dtype=np.float64)

    lam_v, S_v, dS_v, d2S_v = gw.spheroidal_harmonics(
        l_arr, m_arr, c_arr, backend="cpu", return_d2=True
    )
    for i, (lv, mv, cv) in enumerate(modes):
        lam_ref = _swsh_reference_lambda(lv, mv, cv)
        assert_allclose(lam_v[i], lam_ref, rtol=1e-13, atol=1e-13)
        # Exact Teukolsky angular ODE at theta = pi/2 for s = -2:
        # S''(pi/2) + (lambda + 2*m*c - c^2 - m^2 + s) * S(pi/2) = 0
        ode_res = d2S_v[i] + (lam_v[i] + 2.0 * mv * cv - cv * cv - mv * mv - 2.0) * S_v[i]
        assert abs(ode_res) < 1e-12 * max(1.0, abs(d2S_v[i]))

    # Exact symmetry: lambda_{l, -m}(-c) == lambda_{l, m}(c)
    assert_allclose(lam_v[0], lam_v[1], rtol=1e-14, atol=1e-14)
    assert_allclose(abs(S_v[0]), abs(S_v[1]), rtol=1e-14, atol=1e-14)


@cuda_only
def test_spheroidal_harmonics_cuda_parity():
    rng = np.random.default_rng(77)
    n = 1024
    l_arr = rng.integers(2, 10, size=n, dtype=np.int32)
    m_arr = np.array([int(rng.integers(-lv, lv + 1)) for lv in l_arr], dtype=np.int32)
    c_arr = rng.uniform(-3.5, 3.5, size=n)

    cpu_r = gw.spheroidal_harmonics(l_arr, m_arr, c_arr, backend="cpu", return_d2=True)
    gpu_r = gw.spheroidal_harmonics(l_arr, m_arr, c_arr, backend="cuda", return_d2=True)
    auto_r = gw.spheroidal_harmonics(l_arr, m_arr, c_arr, backend="auto", return_d2=True)

    for field in cpu_r._fields:
        tol = 1e-12 if field == "d2S_eq" else 1e-13
        assert_allclose(getattr(gpu_r, field), getattr(cpu_r, field), rtol=tol, atol=tol)
        assert_allclose(getattr(auto_r, field), getattr(cpu_r, field), rtol=tol, atol=tol)


# ===========================================================================
# 3. Sasaki-Nakamura Flux Grid Tests (Infinity, Horizon, Hawking, Superradiance)
# ===========================================================================
def test_sasaki_nakamura_flux_physics_and_superradiance():
    # Mix of weak-field circular, eccentric prograde, retrograde, and superradiant high-spin
    a = np.array([0.0, 0.9, -0.9, 0.99, 0.99])
    p = np.array([50.0, 8.0, 14.0, 10.0, 6.0])
    e = np.array([0.0, 0.35, 0.4, 0.0, 0.25])

    F_inf, J_inf, F_H, J_H, diag = gw.sasaki_nakamura_flux(
        a, p, e, l_max=4, n_max_ecc=4, backend="cpu", return_diagnostics=True
    )

    # 1. Wronskian conservation strictly < 1e-11 across all orbits
    max_werr = diag["max_wronskian_err"]
    assert np.all(np.isfinite(max_werr))
    assert float(np.max(max_werr)) < 1e-11
    assert diag["total_modes"] > 0

    # 2. Infinity fluxes must be strictly positive
    assert np.all(F_inf > 0.0)
    assert np.all(J_inf > 0.0)

    # 3. Exact circular relation: F / J == Omega_phi to < 1e-13 (for e == 0 orbits)
    geo = gw.kerr_geodesics(a, p, e, backend="cpu")
    for idx in (0, 3):
        assert_allclose(F_inf[idx] / J_inf[idx], geo.Omega_phi[idx], rtol=1e-13)
        assert_allclose(F_H[idx] / J_H[idx], geo.Omega_phi[idx], rtol=1e-13)

    # 4. Weak-field Schwarzschild circular p=50 matches 1.5PN analytic flux within 0.5%
    # 0PN quadrupole: (32/5) * (1/p)^5; 1.5PN factor: 1 - 1247/(336*p) + 4*pi/p^(3/2)
    f_15pn = (32.0 / 5.0) * (50.0 ** -5) * (
        1.0 - 1247.0 / (336.0 * 50.0) + 4.0 * math.pi * (50.0 ** -1.5)
    )
    ratio = F_inf[0] / f_15pn
    assert 0.995 < ratio < 1.005

    # 5. Hawking area law (second law of black-hole thermodynamics): F_H - Omega_H * J_H >= 0
    r_plus = 1.0 + np.sqrt(1.0 - a * a)
    Omega_H = a / (2.0 * r_plus)
    area_rate = F_H - Omega_H * J_H
    assert np.all(area_rate >= -1e-18), f"Hawking area law violated: {area_rate}"

    # 6. Superradiance sign reversal at high prograde spin (a=0.99, p=10, e=0):
    # Omega_phi < Omega_H => energy is extracted from the black hole (F_H < 0)
    assert geo.Omega_phi[3] < Omega_H[3]
    assert F_H[3] < 0.0
    assert area_rate[3] > 0.0


def test_sasaki_nakamura_dd_replay_guard():
    # Tight threshold forces automatic double-double (~31-digit) replay and verifies parity
    fp64_res = gw.sasaki_nakamura_flux(
        0.9, 8.0, 0.25, l_max=2, n_max_ecc=2, backend="cpu", return_diagnostics=True
    )
    dd_res = gw.sasaki_nakamura_flux(
        0.9,
        8.0,
        0.25,
        l_max=2,
        n_max_ecc=2,
        wronskian_thresh=1e-16,
        backend="cpu",
        return_diagnostics=True,
    )
    assert dd_res.diagnostics["dd_replays"] > 0
    assert dd_res.diagnostics["max_wronskian_err"] < 1e-11
    assert_allclose(dd_res.F_inf, fp64_res.F_inf, rtol=1e-11)
    assert_allclose(dd_res.J_inf, fp64_res.J_inf, rtol=1e-11)
    assert_allclose(dd_res.F_H, fp64_res.F_H, rtol=1e-10)
    assert_allclose(dd_res.J_H, fp64_res.J_H, rtol=1e-10)


@cuda_only
def test_sasaki_nakamura_flux_cuda_parity():
    a = np.array([0.0, 0.9, -0.9, 0.99, 0.5, -0.5, 0.95, 0.99])
    p = np.array([25.0, 8.0, 14.0, 10.0, 12.0, 16.0, 6.0, 5.5])
    e = np.array([0.0, 0.35, 0.4, 0.0, 0.2, 0.5, 0.3, 0.15])

    cpu_r = gw.sasaki_nakamura_flux(
        a, p, e, l_max=3, n_max_ecc=3, backend="cpu", return_diagnostics=True
    )
    gpu_r = gw.sasaki_nakamura_flux(
        a, p, e, l_max=3, n_max_ecc=3, backend="cuda", return_diagnostics=True
    )
    auto_r = gw.sasaki_nakamura_flux(
        a, p, e, l_max=3, n_max_ecc=3, backend="auto", return_diagnostics=True
    )

    assert gpu_r.diagnostics["backend"] == "cuda"
    assert auto_r.diagnostics["backend"] == "cuda"
    assert float(np.max(gpu_r.diagnostics["max_wronskian_err"])) < 1e-11

    for field in ("F_inf", "J_inf", "F_H", "J_H"):
        assert_allclose(getattr(gpu_r, field), getattr(cpu_r, field), rtol=1e-12, atol=1e-18)
        assert_allclose(getattr(auto_r, field), getattr(cpu_r, field), rtol=1e-12, atol=1e-18)

    # Verify Hawking area law and superradiance on GPU output as well
    r_plus = 1.0 + np.sqrt(1.0 - a * a)
    Omega_H = a / (2.0 * r_plus)
    assert np.all(gpu_r.F_H - Omega_H * gpu_r.J_H >= -1e-18)
    assert gpu_r.F_H[3] < 0.0


# ===========================================================================
# 4. 30-Bit Modular Bivariate Series & MST Engine Tests
# ===========================================================================
@pytest.mark.parametrize("shape", [(16, 16), (20, 41), (41, 41), (64, 64)])
def test_modular_bivariate_mul_direct_vs_ntt_and_python_exact(shape):
    rng = np.random.default_rng(42 + shape[0] * 100 + shape[1])
    nv, ne = shape
    primes = np.array(gw.MODULAR_PRIMES, dtype=np.int64)
    A = np.stack([rng.integers(0, p, size=(nv, ne), dtype=np.uint32) for p in primes])
    B = np.stack([rng.integers(0, p, size=(nv, ne), dtype=np.uint32) for p in primes])

    c_dir = gw.modular_bivariate_mul(A, B, primes, method="direct", backend="cpu")
    c_ntt = gw.modular_bivariate_mul(A, B, primes, method="ntt", backend="cpu")
    c_auto = gw.modular_bivariate_mul(A, B, primes, method="auto", backend="cpu")

    assert c_dir.dtype == np.uint32 and c_dir.shape == (4, nv, ne)
    assert_array_equal(c_dir, c_ntt)
    assert_array_equal(c_dir, c_auto)

    # Independent pure Python exact modular convolution on batch item 0
    p0 = int(primes[0])
    a0 = A[0].tolist()
    b0 = B[0].tolist()
    c0 = c_ntt[0].tolist()
    for iv in range(min(nv, 12)):
        for ie in range(min(ne, 12)):
            s = 0
            for u in range(iv + 1):
                for w in range(ie + 1):
                    s += a0[u][w] * b0[iv - u][ie - w]
            assert (s % p0) == c0[iv][ie]

    # Single 2D convenience path
    c_2d = gw.modular_bivariate_mul(A[0], B[0], p0, method="auto", backend="cpu")
    assert c_2d.shape == (nv, ne)
    assert_array_equal(c_2d, c_dir[0])


def test_modular_bivariate_inv_exact():
    rng = np.random.default_rng(99)
    nv, ne = 32, 32
    primes = np.array(gw.MODULAR_PRIMES, dtype=np.int64)
    A = np.stack([rng.integers(0, p, size=(nv, ne), dtype=np.uint32) for p in primes])
    for i, p in enumerate(primes):
        A[i, 0, 0] = rng.integers(1, p, dtype=np.uint32)

    A_inv = gw.modular_bivariate_inv(A, primes, backend="cpu")
    prod = gw.modular_bivariate_mul(A, A_inv, primes, method="auto", backend="cpu")
    eye = np.zeros_like(A)
    eye[:, 0, 0] = 1
    assert_array_equal(prod, eye)

    # 2D single series
    inv_2d = gw.modular_bivariate_inv(A[0], int(primes[0]), backend="cpu")
    assert_array_equal(inv_2d, A_inv[0])


def test_modular_mst_4prime_crt_sasaki_tagoshi_recovery():
    nv, ne = 13, 13
    cases = [
        (
            "Schw_l2m2",
            Fraction(0, 1),
            2,
            2,
            (Fraction(-856, 105), Fraction(856, 35), Fraction(-856, 35)),
        ),
        (
            "Schw_l3m3",
            Fraction(0, 1),
            3,
            3,
            (Fraction(-78, 7), Fraction(234, 7), Fraction(-234, 7)),
        ),
        (
            "Kerr_q09_l2m2",
            Fraction(9, 10),
            2,
            2,
            (Fraction(-874, 105), Fraction(874, 35), Fraction(-874, 35)),
        ),
    ]
    n_cases = len(cases)
    batch = n_cases * 4
    eps_arr = np.zeros((batch, nv, ne), dtype=np.uint32)
    lam_arr = np.zeros((batch, nv, ne), dtype=np.uint32)
    q_arr = np.zeros(batch, dtype=np.uint32)
    l_arr = np.zeros(batch, dtype=np.int32)
    m_arr = np.zeros(batch, dtype=np.int32)
    p_arr = np.zeros(batch, dtype=np.int64)

    frac_inputs = []
    for ci, (_, qf, lm, mm, expected_v6) in enumerate(cases):
        ef, lf = _make_pn_eps_lam(qf, lm, mm, nv, ne)
        frac_inputs.append((ef, lf, qf, lm, mm, expected_v6))
        for pi, p in enumerate(gw.MODULAR_PRIMES):
            b = ci * 4 + pi
            eps_arr[b] = _frac_to_mod(ef, p, nv, ne)
            lam_arr[b] = _frac_to_mod(lf, p, nv, ne)
            q_arr[b] = (qf.numerator * pow(qf.denominator, p - 2, p)) % p
            l_arr[b] = lm
            m_arr[b] = mm
            p_arr[b] = p

    dnu_cpu, r1_cpu = gw.modular_mst_batch(
        eps_arr, lam_arr, q_arr, l_arr, m_arr, p_arr, cf_depth=4, n_iters=4, backend="cpu"
    )

    for ci, (ef, lf, qf, lm, mm, expected_v6) in enumerate(frac_inputs):
        # Verify exact analytical Sasaki-Tagoshi leading v^6 coefficients
        got_v6 = tuple(
            gw.crt_rational_reconstruct(
                [int(dnu_cpu[ci * 4 + k, 6, ie]) for k in range(4)]
            )
            for ie in (0, 2, 4)
        )
        assert got_v6 == expected_v6

        # Full 13x13 rational check against pure Python exact Fraction reference
        ref_dnu = _exact_frac_mst(ef, lf, qf, lm, mm, nv, ne, 4, 4)
        for iv in range(nv):
            for ie in range(ne):
                rec = gw.crt_rational_reconstruct(
                    [int(dnu_cpu[ci * 4 + k, iv, ie]) for k in range(4)]
                )
                assert rec == ref_dnu[iv][ie]

    assert r1_cpu.shape == (batch, nv, ne)


@cuda_only
def test_modular_series_cuda_bitwise_exactness():
    rng = np.random.default_rng(2026)
    batch = 64
    primes = np.array([gw.MODULAR_PRIMES[i % 4] for i in range(batch)], dtype=np.int64)

    for nv, ne in ((16, 16), (41, 41), (64, 64)):
        A = np.stack([rng.integers(0, p, size=(nv, ne), dtype=np.uint32) for p in primes])
        B = np.stack([rng.integers(0, p, size=(nv, ne), dtype=np.uint32) for p in primes])

        c_cpu = gw.modular_bivariate_mul(A, B, primes, method="auto", backend="cpu")
        c_gpu_dir = gw.modular_bivariate_mul(A, B, primes, method="direct", backend="cuda")
        c_gpu_ntt = gw.modular_bivariate_mul(A, B, primes, method="ntt", backend="cuda")
        c_auto = gw.modular_bivariate_mul(A, B, primes, method="auto", backend="auto")

        assert_array_equal(c_gpu_dir, c_cpu)
        assert_array_equal(c_gpu_ntt, c_cpu)
        assert_array_equal(c_auto, c_cpu)

    # Inversion GPU vs CPU
    A_inv = np.stack([rng.integers(0, p, size=(41, 41), dtype=np.uint32) for p in primes])
    for i, p in enumerate(primes):
        A_inv[i, 0, 0] = rng.integers(1, p, dtype=np.uint32)
    inv_cpu = gw.modular_bivariate_inv(A_inv, primes, backend="cpu")
    inv_gpu = gw.modular_bivariate_inv(A_inv, primes, backend="cuda")
    assert_array_equal(inv_gpu, inv_cpu)

    # MST GPU vs CPU bitwise parity
    nv, ne = 20, 21
    eps_arr = np.zeros((12, nv, ne), dtype=np.uint32)
    lam_arr = np.zeros((12, nv, ne), dtype=np.uint32)
    q_arr = np.zeros(12, dtype=np.uint32)
    l_arr = np.zeros(12, dtype=np.int32)
    m_arr = np.zeros(12, dtype=np.int32)
    p_arr = np.zeros(12, dtype=np.int64)
    for ci, (qf, lm, mm) in enumerate(
        [(Fraction(0, 1), 2, 2), (Fraction(0, 1), 3, 3), (Fraction(9, 10), 2, 2)]
    ):
        ef, lf = _make_pn_eps_lam(qf, lm, mm, nv, ne)
        for pi, p in enumerate(gw.MODULAR_PRIMES):
            b = ci * 4 + pi
            eps_arr[b] = _frac_to_mod(ef, p, nv, ne)
            lam_arr[b] = _frac_to_mod(lf, p, nv, ne)
            q_arr[b] = (qf.numerator * pow(qf.denominator, p - 2, p)) % p
            l_arr[b] = lm
            m_arr[b] = mm
            p_arr[b] = p

    dnu_cpu, r1_cpu = gw.modular_mst_batch(
        eps_arr, lam_arr, q_arr, l_arr, m_arr, p_arr, cf_depth=4, n_iters=4, backend="cpu"
    )
    dnu_gpu, r1_gpu = gw.modular_mst_batch(
        eps_arr, lam_arr, q_arr, l_arr, m_arr, p_arr, cf_depth=4, n_iters=4, backend="cuda"
    )
    assert_array_equal(dnu_gpu, dnu_cpu)
    assert_array_equal(r1_gpu, r1_cpu)


# ===========================================================================
# 5. API Contracts, Validation & Read-Only Site-Packages Hygiene
# ===========================================================================
def test_kerr_bhpt_validation_and_packaging_hygiene():
    with pytest.raises(ValueError, match="backend"):
        gw.kerr_geodesics(0.0, 10.0, 0.0, backend="invalid")
    with pytest.raises(ValueError, match="spin"):
        gw.kerr_geodesics(1.0, 10.0, 0.0, backend="cpu")
    with pytest.raises(ValueError, match="eccentricity"):
        gw.kerr_geodesics(0.0, 10.0, 1.0, backend="cpu")
    with pytest.raises(ValueError, match="s=-2"):
        gw.spheroidal_harmonics(2, 2, 0.0, s=-1, backend="cpu")
    with pytest.raises(ValueError, match="l >= 2"):
        gw.spheroidal_harmonics(1, 0, 0.0, backend="cpu")
    with pytest.raises(ValueError, match="Unsupported prime"):
        gw.modular_bivariate_mul(np.ones((4, 4), np.uint32), np.ones((4, 4), np.uint32), 17, backend="cpu")
    with pytest.raises(ValueError, match="Constant term"):
        gw.modular_bivariate_inv(np.zeros((4, 4), np.uint32), gw.MODULAR_PRIMES[0], backend="cpu")
    with pytest.raises(ValueError, match="method"):
        gw.modular_bivariate_mul(
            np.ones((4, 4), np.uint32),
            np.ones((4, 4), np.uint32),
            gw.MODULAR_PRIMES[0],
            method="fft",
            backend="cpu",
        )

    # Empty batches return correctly shaped empty arrays
    empty_geo = gw.kerr_geodesics([], [], [], backend="cpu")
    assert empty_geo.Omega_phi.shape == (0,)
    empty_swsh = gw.spheroidal_harmonics(np.array([], dtype=np.int32), np.array([], dtype=np.int32), [], backend="cpu")
    assert empty_swsh.lam.shape == (0,)
    empty_flux = gw.sasaki_nakamura_flux([], [], [], backend="cpu")
    assert empty_flux.F_inf.shape == (0,)

    # Zero compiled shared libraries inside the package tree
    assert not list(Path(aa.__file__).parent.rglob("*.so"))
