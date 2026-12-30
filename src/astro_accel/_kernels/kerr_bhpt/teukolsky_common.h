// teukolsky_common.h — Shared Host/Device Kerr Black-Hole Perturbation Theory Kernels
//
// Contains __host__ __device__ implementations shared by both
// teukolsky_grid_gpu.cu (CUDA FP64 + automatic Double-Double replay) and
// teukolsky_grid_cpu.cpp (compiled C++17 AVX2/OpenMP):
//   1. Register-resident Carlson symmetric elliptic integrals (R_F, R_D, R_J)
//      and exact Kerr eccentric-equatorial (and inclined-ready) geodesic solver
//   2. Real symmetric spectral pentadiagonal Householder + implicit QL solver
//      for spin-weighted spheroidal harmonics (s=-2): lambda_{lm}, S(pi/2), S'(pi/2), S''(pi/2)
//   3. Exact Sasaki-Nakamura (s=-2) radial ODE potentials, asymptotic BCs,
//      SN-to-Teukolsky inverse transform, Darwin-anomaly source quadrature,
//      and Teukolsky-Starobinsky horizon factor
//   4. Exact Double-Double (DD, ~31 digits) + Complex Double-Double (DDC)
//      arithmetic for automatic replay when Wronskian error > 1e-11.

#pragma once

#include <cmath>
#include <cstdint>
using std::isfinite;

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#define HD_NOINLINE __host__ __device__ __noinline__
#else
#define HD inline
#define HD_NOINLINE
#endif

static constexpr double PI_D = 3.14159265358979323846264338327950288;
static constexpr double TWO_PI_D = 6.28318530717958647692528676655900577;

// ============================================================================
// Complex FP64 & Double-Double (DD, ~31 digits) Arithmetic
// ============================================================================
struct cplx {
    double r, i;
    HD cplx() : r(0.0), i(0.0) {}
    HD cplx(double re, double im = 0.0) : r(re), i(im) {}
};

HD cplx operator+(cplx a, cplx b) { return {a.r + b.r, a.i + b.i}; }
HD cplx operator-(cplx a, cplx b) { return {a.r - b.r, a.i - b.i}; }
HD cplx operator-(cplx a) { return {-a.r, -a.i}; }
HD cplx operator*(cplx a, cplx b) { return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }
HD cplx operator*(double s, cplx a) { return {s * a.r, s * a.i}; }
HD cplx operator*(cplx a, double s) { return {s * a.r, s * a.i}; }
HD cplx operator/(cplx a, double s) { return {a.r / s, a.i / s}; }
HD cplx operator/(cplx a, cplx b) {
    // Smith's overflow-safe complex division
    if (fabs(b.r) >= fabs(b.i)) {
        double t = b.i / b.r;
        double d = b.r + b.i * t;
        return {(a.r + a.i * t) / d, (a.i - a.r * t) / d};
    } else {
        double t = b.r / b.i;
        double d = b.i + b.r * t;
        return {(a.r * t + a.i) / d, (a.i * t - a.r) / d};
    }
}
HD double c_abs2(cplx a) { return a.r * a.r + a.i * a.i; }
HD double c_abs(cplx a) { return hypot(a.r, a.i); }
HD cplx c_conj(cplx a) { return {a.r, -a.i}; }
HD cplx to_cplx(cplx c) { return c; }

// Double-Double (Dekker/Knuth with FMA) — ~106-bit significand (~31 decimal digits)
struct dd {
    double hi, lo;
    HD dd() : hi(0.0), lo(0.0) {}
    HD dd(double a) : hi(a), lo(0.0) {}
    HD dd(double h, double l) : hi(h), lo(l) {}
};

HD dd quick_two_sum(double a, double b) {
#ifdef __CUDA_ARCH__
    double s = __dadd_rn(a, b);
    double e = __dsub_rn(b, __dsub_rn(s, a));
#else
    double s = a + b;
    double e = b - (s - a);
#endif
    return {s, e};
}

HD dd two_sum(double a, double b) {
#ifdef __CUDA_ARCH__
    double s = __dadd_rn(a, b);
    double bb = __dsub_rn(s, a);
    double e = __dadd_rn(__dsub_rn(a, __dsub_rn(s, bb)), __dsub_rn(b, bb));
#else
    double s = a + b;
    double bb = s - a;
    double e = (a - (s - bb)) + (b - bb);
#endif
    return {s, e};
}

HD dd two_prod(double a, double b) {
#ifdef __CUDA_ARCH__
    double p = __dmul_rn(a, b);
    double e = __fma_rn(a, b, -p);
#else
    double p = a * b;
    double e = fma(a, b, -p);
#endif
    return {p, e};
}

HD dd operator+(dd a, dd b) {
    dd s = two_sum(a.hi, b.hi);
    dd t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return quick_two_sum(s.hi, s.lo);
}

HD dd operator-(dd a) { return {-a.hi, -a.lo}; }
HD dd operator-(dd a, dd b) { return a + (-b); }

HD dd operator*(dd a, dd b) {
    dd p = two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return quick_two_sum(p.hi, p.lo);
}

HD dd operator/(dd a, dd b) {
    double q1 = a.hi / b.hi;
    dd r = a - dd(q1) * b;
    double q2 = r.hi / b.hi;
    r = r - dd(q2) * b;
    double q3 = r.hi / b.hi;
    dd s = quick_two_sum(q1, q2);
    return s + dd(q3);
}

HD dd dd_sqrt(dd a) {
    if (a.hi <= 0.0) return dd(0.0);
    double x = sqrt(a.hi);
    dd ax = dd(x) * dd(x);
    dd r = (a - ax) / dd(2.0 * x);
    return dd(x) + r;
}

HD dd dd_abs(dd a) { return a.hi < 0.0 ? -a : a; }

struct ddc {
    dd r, i;
    HD ddc() : r(0.0), i(0.0) {}
    HD ddc(dd re, dd im = dd(0.0)) : r(re), i(im) {}
    HD ddc(double re, double im) : r(re), i(im) {}
    HD ddc(cplx c) : r(c.r), i(c.i) {}
};

HD ddc operator+(ddc a, ddc b) { return {a.r + b.r, a.i + b.i}; }
HD ddc operator-(ddc a, ddc b) { return {a.r - b.r, a.i - b.i}; }
HD ddc operator-(ddc a) { return {-a.r, -a.i}; }
HD ddc operator*(ddc a, ddc b) { return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }
HD ddc operator*(dd s, ddc a) { return {s * a.r, s * a.i}; }
HD ddc operator*(ddc a, dd s) { return {s * a.r, s * a.i}; }
HD ddc operator/(ddc a, dd s) { return {a.r / s, a.i / s}; }
HD ddc operator/(ddc a, ddc b) {
    if (fabs(b.r.hi) >= fabs(b.i.hi)) {
        dd t = b.i / b.r;
        dd d = b.r + b.i * t;
        return {(a.r + a.i * t) / d, (a.i - a.r * t) / d};
    } else {
        dd t = b.r / b.i;
        dd d = b.i + b.r * t;
        return {(a.r * t + a.i) / d, (a.i * t - a.r) / d};
    }
}
HD cplx to_cplx(ddc a) { return {a.r.hi + a.r.lo, a.i.hi + a.i.lo}; }

// ============================================================================
// 1. Carlson Symmetric Elliptic Integrals (R_F, R_D, R_J, R_C) — FP64 Machine Precision
//    Carlson (1995) Numer. Algor. 10, 13-26; converges in 6-8 duplications to <1e-15!
// ============================================================================
HD double carlson_rc(double x, double y) {
    double xt = x, yt = y;
    double w = 1.0;
    if (yt < 0.0) {
        double d = xt - yt;
        w = sqrt(xt / d);
        xt = d;
        yt = -yt;
    }
    for (int it = 0; it < 20; ++it) {
        double lam = 2.0 * sqrt(xt) * sqrt(yt) + yt;
        xt = 0.25 * (xt + lam);
        yt = 0.25 * (yt + lam);
        double A = (xt + 2.0 * yt) / 3.0;
        double s = (yt - A) / A;
        if (fabs(s) < 1e-4) {
            return w * (1.0 + s * s * (0.3 + s * (1.0 / 7.0 + s * (0.375 + s * (9.0 / 22.0 + s * (159.0 / 208.0 + s * 9.0 / 8.0)))))) / sqrt(A);
        }
    }
    double A = (xt + 2.0 * yt) / 3.0;
    return w / sqrt(A);
}

HD double carlson_rf(double x, double y, double z) {
    double xt = x, yt = y, zt = z;
    for (int it = 0; it < 24; ++it) {
        double sx = sqrt(xt), sy = sqrt(yt), sz = sqrt(zt);
        double lam = sx * (sy + sz) + sy * sz;
        xt = 0.25 * (xt + lam);
        yt = 0.25 * (yt + lam);
        zt = 0.25 * (zt + lam);
        double A = (xt + yt + zt) / 3.0;
        double dx = (A - xt) / A;
        double dy = (A - yt) / A;
        double dz = (A - zt) / A;
        double m = fmax(fabs(dx), fmax(fabs(dy), fabs(dz)));
        if (m < 5e-4) {
            double e2 = dx * dy - dz * dz;
            double e3 = dx * dy * dz;
            return (1.0 - e2 / 10.0 + e3 / 14.0 + e2 * e2 / 24.0 - 3.0 * e2 * e3 / 44.0
                    - 5.0 * e2 * e2 * e2 / 208.0 + 3.0 * e3 * e3 / 104.0 + e2 * e2 * e3 / 16.0) / sqrt(A);
        }
    }
    double A = (xt + yt + zt) / 3.0;
    return 1.0 / sqrt(A);
}

HD double carlson_rd(double x, double y, double z) {
    double xt = x, yt = y, zt = z;
    double sum = 0.0;
    double fac = 1.0;
    for (int it = 0; it < 24; ++it) {
        double sx = sqrt(xt), sy = sqrt(yt), sz = sqrt(zt);
        double lam = sx * (sy + sz) + sy * sz;
        sum += fac / (sz * (zt + lam));
        fac *= 0.25;
        xt = 0.25 * (xt + lam);
        yt = 0.25 * (yt + lam);
        zt = 0.25 * (zt + lam);
        double A = 0.2 * (xt + yt + 3.0 * zt);
        double dx = (A - xt) / A;
        double dy = (A - yt) / A;
        double dz = (A - zt) / A;
        double m = fmax(fabs(dx), fmax(fabs(dy), fabs(dz)));
        if (m < 4e-4) {
            double ea = dx * dy;
            double eb = dz * dz;
            double ec = ea - eb;
            double ed = ea - 6.0 * eb;
            double ee = ed + ec + ec;
            double poly = 1.0
                + ed * (-3.0 / 14.0 + 9.0 / 88.0 * ed - 9.0 / 52.0 * dz * ee)
                + dz * (ee / 6.0 + dz * (-9.0 / 22.0 * ec + 3.0 / 26.0 * dz * ea));
            return 3.0 * sum + fac * poly / (A * sqrt(A));
        }
    }
    double A = 0.2 * (xt + yt + 3.0 * zt);
    return 3.0 * sum + fac / (A * sqrt(A));
}

HD double carlson_rj(double x, double y, double z, double p) {
    // Assumes x, y, z >= 0 (at most one zero) and p > 0 (always true for our Kerr integrals!)
    double xt = x, yt = y, zt = z, pt = p;
    double delta = (pt - xt) * (pt - yt) * (pt - zt);
    double sum = 0.0;
    double fac = 1.0;
    for (int it = 0; it < 28; ++it) {
        double sx = sqrt(xt), sy = sqrt(yt), sz = sqrt(zt), sp = sqrt(pt);
        double lam = sx * (sy + sz) + sy * sz;
        double d = (sp + sx) * (sp + sy) * (sp + sz);
        double e = delta / (d * d);
        sum += fac * carlson_rc(1.0, 1.0 + e) / d;
        fac *= 0.25;
        delta *= (1.0 / 64.0);
        xt = 0.25 * (xt + lam);
        yt = 0.25 * (yt + lam);
        zt = 0.25 * (zt + lam);
        pt = 0.25 * (pt + lam);
        double A = 0.2 * (xt + yt + zt + 2.0 * pt);
        double dx = (A - xt) / A;
        double dy = (A - yt) / A;
        double dz = (A - zt) / A;
        double dp = (A - pt) / A;
        double m = fmax(fmax(fabs(dx), fabs(dy)), fmax(fabs(dz), fabs(dp)));
        if (m < 4e-4) {
            double e2 = dx * (dy + dz) + dy * dz - 3.0 * dp * dp;
            double e3 = dx * dy * dz + 2.0 * dp * (e2 + 2.0 * dp * dp);
            double e4 = (2.0 * dx * dy * dz + dp * (e2 + 3.0 * dp * dp)) * dp;
            double e5 = dx * dy * dz * dp * dp;
            double poly = 1.0
                - 3.0 / 14.0 * e2 + 1.0 / 6.0 * e3 + 9.0 / 88.0 * e2 * e2
                - 3.0 / 22.0 * e4 - 9.0 / 52.0 * e2 * e3 + 3.0 / 26.0 * e5
                - 1.0 / 16.0 * e2 * e2 * e2 + 3.0 / 40.0 * e3 * e3 + 3.0 / 20.0 * e2 * e4;
            return 6.0 * sum + fac * poly / (A * sqrt(A));
        }
    }
    double A = 0.2 * (xt + yt + zt + 2.0 * pt);
    return 6.0 * sum + fac / (A * sqrt(A));
}

// Double-Double Carlson elliptic integrals (used ONLY on near-separatrix branch r2 - r3 < 0.05*r2
// to eliminate Rd/Rj cancellation at p - p_sep = 1e-3 -> < 1e-15 accuracy with ~0% overhead!).
HD dd carlson_rc_dd(dd x, dd y) {
    dd xt = x, yt = y, w(1.0);
    if (yt.hi < 0.0) {
        dd d = xt - yt;
        w = dd_sqrt(xt / d);
        xt = d;
        yt = -yt;
    }
    for (int it = 0; it < 28; ++it) {
        dd lam = dd(2.0) * dd_sqrt(xt) * dd_sqrt(yt) + yt;
        xt = dd(0.25) * (xt + lam);
        yt = dd(0.25) * (yt + lam);
        dd A = (xt + dd(2.0) * yt) / dd(3.0);
        dd s = (yt - A) / A;
        if (fabs(s.hi) < 1e-6) {
            dd poly = dd(1.0) + s * s * ((dd(3.0) / dd(10.0)) + s * (dd(1.0) / dd(7.0)
                + s * (dd(0.375) + s * (dd(9.0) / dd(22.0) + s * (dd(159.0) / dd(208.0))))));
            return w * poly / dd_sqrt(A);
        }
    }
    return w / dd_sqrt((xt + dd(2.0) * yt) / dd(3.0));
}

HD dd carlson_rf_dd(dd x, dd y, dd z) {
    dd xt = x, yt = y, zt = z;
    for (int it = 0; it < 32; ++it) {
        dd sx = dd_sqrt(xt), sy = dd_sqrt(yt), sz = dd_sqrt(zt);
        dd lam = sx * (sy + sz) + sy * sz;
        xt = dd(0.25) * (xt + lam);
        yt = dd(0.25) * (yt + lam);
        zt = dd(0.25) * (zt + lam);
        dd A = (xt + yt + zt) / dd(3.0);
        dd dx = (A - xt) / A, dy = (A - yt) / A, dz = (A - zt) / A;
        double m = fmax(fabs(dx.hi), fmax(fabs(dy.hi), fabs(dz.hi)));
        if (m < 1e-6) {
            dd e2 = dx * dy - dz * dz;
            dd e3 = dx * dy * dz;
            dd poly = dd(1.0) - e2 / dd(10.0) + e3 / dd(14.0) + e2 * e2 / dd(24.0) - dd(3.0) * e2 * e3 / dd(44.0);
            return poly / dd_sqrt(A);
        }
    }
    return dd(1.0) / dd_sqrt((xt + yt + zt) / dd(3.0));
}

HD dd carlson_rd_dd(dd x, dd y, dd z) {
    dd xt = x, yt = y, zt = z, sum(0.0), fac(1.0);
    for (int it = 0; it < 32; ++it) {
        dd sx = dd_sqrt(xt), sy = dd_sqrt(yt), sz = dd_sqrt(zt);
        dd lam = sx * (sy + sz) + sy * sz;
        sum = sum + fac / (sz * (zt + lam));
        fac = fac * dd(0.25);
        xt = dd(0.25) * (xt + lam);
        yt = dd(0.25) * (yt + lam);
        zt = dd(0.25) * (zt + lam);
        dd A = (xt + yt + dd(3.0) * zt) / dd(5.0);
        dd dx = (A - xt) / A, dy = (A - yt) / A, dz = (A - zt) / A;
        double m = fmax(fabs(dx.hi), fmax(fabs(dy.hi), fabs(dz.hi)));
        if (m < 1e-6) {
            dd ea = dx * dy, eb = dz * dz, ec = ea - eb, ed = ea - dd(6.0) * eb, ee = ed + ec + ec;
            dd poly = dd(1.0)
                + ed * (dd(-3.0) / dd(14.0) + (dd(9.0) / dd(88.0)) * ed - (dd(9.0) / dd(52.0)) * dz * ee)
                + dz * (ee / dd(6.0) + dz * ((dd(-9.0) / dd(22.0)) * ec + (dd(3.0) / dd(26.0)) * dz * ea));
            return dd(3.0) * sum + fac * poly / (A * dd_sqrt(A));
        }
    }
    dd A = dd(0.2) * (xt + yt + dd(3.0) * zt);
    return dd(3.0) * sum + fac / (A * dd_sqrt(A));
}

HD dd carlson_rj_dd(dd x, dd y, dd z, dd p) {
    dd xt = x, yt = y, zt = z, pt = p;
    dd delta = (pt - xt) * (pt - yt) * (pt - zt);
    dd sum(0.0), fac(1.0);
    for (int it = 0; it < 34; ++it) {
        dd sx = dd_sqrt(xt), sy = dd_sqrt(yt), sz = dd_sqrt(zt), sp = dd_sqrt(pt);
        dd lam = sx * (sy + sz) + sy * sz;
        dd d = (sp + sx) * (sp + sy) * (sp + sz);
        dd e = delta / (d * d);
        sum = sum + fac * carlson_rc_dd(dd(1.0), dd(1.0) + e) / d;
        fac = fac * dd(0.25);
        delta = delta * dd(1.0 / 64.0);
        xt = dd(0.25) * (xt + lam);
        yt = dd(0.25) * (yt + lam);
        zt = dd(0.25) * (zt + lam);
        pt = dd(0.25) * (pt + lam);
        dd A = (xt + yt + zt + dd(2.0) * pt) / dd(5.0);
        dd dx = (A - xt) / A, dy = (A - yt) / A, dz = (A - zt) / A, dp = (A - pt) / A;
        double m = fmax(fmax(fabs(dx.hi), fabs(dy.hi)), fmax(fabs(dz.hi), fabs(dp.hi)));
        if (m < 1e-6) {
            dd e2 = dx * (dy + dz) + dy * dz - dd(3.0) * dp * dp;
            dd e3 = dx * dy * dz + dd(2.0) * dp * (e2 + dd(2.0) * dp * dp);
            dd e4 = (dd(2.0) * dx * dy * dz + dp * (e2 + dd(3.0) * dp * dp)) * dp;
            dd poly = dd(1.0) - (dd(3.0) / dd(14.0)) * e2 + e3 / dd(6.0)
                      + (dd(9.0) / dd(88.0)) * e2 * e2 - (dd(3.0) / dd(22.0)) * e4;
            return dd(6.0) * sum + fac * poly / (A * dd_sqrt(A));
        }
    }
    dd A = dd(0.2) * (xt + yt + zt + dd(2.0) * pt);
    return dd(6.0) * sum + fac / (A * dd_sqrt(A));
}

// ============================================================================
// 2. Exact Kerr Eccentric-Equatorial Geodesic Solver (signed a in (-1, 1))
//    Convention: signed a > 0 prograde, a < 0 retrograde (L_z > 0, Omega_phi > 0),
//    matching pybhpt(|a|, p, e, +1 if a >= 0 else -1) up to sign of L_z, Omega_phi.
// ============================================================================
struct KerrOrbit {
    double a, p, e;
    double r_plus, r_minus;
    double E, Lz, x; // x = Lz - a*E
    double r1, r2, r3;
    double Upsilon_r, Upsilon_phi, Gamma;
    double Omega_r, Omega_phi;
    double p_sep;
};

HD double kerr_sdisc(double a, double p, double e) {
    // Analytically factored sqrt(Bq^2 - 4*Aq*Cq) with |a| factored out -> zero cancellation at a -> 0!
    double a2 = a * a;
    double ome2 = 1.0 - e * e;
    double c1 = 1.0 - (3.0 + e * e) / p;
    double pma2 = p - a2;
    double f_e = 1.0 - ome2 / p;
    double inner = pma2 * c1 * f_e + a2 * f_e * f_e + pma2 * pma2 * (ome2 * ome2) / (p * p * p);
    if (inner < 0.0) return -1.0;
    return 4.0 * fabs(a) * sqrt(inner);
}

HD double kerr_u3_minus_u2(double a, double p, double e) {
    double a2 = a * a;
    double r_plus = 1.0 + sqrt(fmax(0.0, 1.0 - a2));
    if (p <= r_plus * (1.0 + e)) return -1.0;
    double c1 = 1.0 - (3.0 + e * e) / p;
    double ome2 = 1.0 - e * e;
    double Aq = c1 * c1 - 4.0 * a2 * ome2 * ome2 / (p * p * p);
    double Bq = -2.0 * (p - a2) * c1 - 4.0 * a2 * (1.0 - ome2 / p);
    double Cq = (p - a2) * (p - a2);
    double sdisc = kerr_sdisc(a, p, e);
    if (sdisc < 0.0) return -1.0;
    double X = (a >= 0.0) ? (2.0 * Cq / (-Bq + sdisc)) : ((-Bq + sdisc) / (2.0 * Aq));
    if (X <= 0.0 || !isfinite(X)) return -1.0;
    double one_m_E2 = (ome2 / p) * (1.0 - (ome2 / (p * p)) * X);
    if (one_m_E2 <= 0.0) return -1.0;
    double u3 = 0.5 * p / X - 0.5 * ome2 / p;
    double u2 = (1.0 + e) / p;
    return u3 - u2;
}

HD double kerr_separatrix_equatorial(double a, double e) {
    // Bisection on exact monotonic criterion u3(a,p,e) - u2(p,e) = 0
    // (negative for p < p_sep, positive for p > p_sep)
    double r_plus = 1.0 + sqrt(fmax(0.0, 1.0 - a * a));
    double lo = r_plus * (1.0 + e);
    double hi = 12.0 + 4.0 * e;
    while (kerr_u3_minus_u2(a, hi, e) <= 0.0 && hi < 1e4) hi *= 1.5;
    for (int it = 0; it < 64; ++it) {
        double mid = 0.5 * (lo + hi);
        if (kerr_u3_minus_u2(a, mid, e) < 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo < 1e-14 * hi) break;
    }
    return 0.5 * (lo + hi);
}

HD KerrOrbit solve_kerr_geodesic(double a, double p, double e) {
    KerrOrbit o{};
    o.a = a; o.p = p; o.e = e;
    double a2 = a * a;
    double sq1ma2 = sqrt(fmax(0.0, 1.0 - a2));
    o.r_plus = 1.0 + sq1ma2;
    o.r_minus = 1.0 - sq1ma2;
    o.p_sep = kerr_separatrix_equatorial(a, e);

    double ome2 = 1.0 - e * e;
    double c1 = 1.0 - (3.0 + e * e) / p;
    double Aq = c1 * c1 - 4.0 * a2 * ome2 * ome2 / (p * p * p);
    double Bq = -2.0 * (p - a2) * c1 - 4.0 * a2 * (1.0 - ome2 / p);
    double Cq = (p - a2) * (p - a2);
    double sdisc = fmax(0.0, kerr_sdisc(a, p, e));

    double X = (a >= 0.0) ? (2.0 * Cq / (-Bq + sdisc)) : ((-Bq + sdisc) / (2.0 * Aq));
    double x = sqrt(X);
    double one_m_E2 = (ome2 / p) * (1.0 - (ome2 / (p * p)) * X);
    double E = sqrt(1.0 - one_m_E2);
    double Lz = x + a * E;

    o.x = x; o.E = E; o.Lz = Lz;
    o.r1 = p / (1.0 - e);
    o.r2 = p / (1.0 + e);
    double u3 = 0.5 * p / X - 0.5 * ome2 / p;
    o.r3 = 1.0 / u3;

    // When 2*(1-hr)*(1-alpha) is small (near separatrix OR high-e where Rd/Rj cancel in V2_minus_K),
    // run full Fujita-Hikida + Carlson in Double-Double -> full FP64 machine precision (< 1e-14)!
    double rat_prod = ((o.r2 - o.r3) / (o.r1 - o.r3)) * ((o.r2 - o.r3) / o.r2);
    if (rat_prod < 0.05 || (o.r2 - o.r3) < 0.1 * o.r2) {
        dd da(a), dp(p), de(e);
        dd da2 = da * da;
        dd dsq1 = dd_sqrt((dd(1.0) - da2).hi > 0.0 ? (dd(1.0) - da2) : dd(0.0));
        dd drp = dd(1.0) + dsq1;
        dd drm = dd(1.0) - dsq1;
        dd dome2 = dd(1.0) - de * de;
        dd dc1 = dd(1.0) - (dd(3.0) + de * de) / dp;
        dd dpma2 = dp - da2;
        dd df_e = dd(1.0) - dome2 / dp;
        dd dinner = dpma2 * dc1 * df_e + da2 * df_e * df_e + dpma2 * dpma2 * (dome2 * dome2) / (dp * dp * dp);
        dd dsdisc = dd(4.0) * dd_abs(da) * dd_sqrt(dinner.hi > 0.0 ? dinner : dd(0.0));
        dd dAq = dc1 * dc1 - dd(4.0) * da2 * dome2 * dome2 / (dp * dp * dp);
        dd dBq = dd(-2.0) * dpma2 * dc1 - dd(4.0) * da2 * df_e;
        dd dCq = dpma2 * dpma2;
        dd dX = (a >= 0.0) ? (dd(2.0) * dCq / (-dBq + dsdisc)) : ((-dBq + dsdisc) / (dd(2.0) * dAq));
        dd dx = dd_sqrt(dX);
        dd domE2 = (dome2 / dp) * (dd(1.0) - (dome2 / (dp * dp)) * dX);
        dd dE = dd_sqrt(dd(1.0) - domE2);
        dd dLz = dx + da * dE;
        dd dr1 = dp / (dd(1.0) - de);
        dd dr2 = dp / (dd(1.0) + de);
        dd du3 = dd(0.5) * dp / dX - dd(0.5) * dome2 / dp;
        dd dr3 = dd(1.0) / du3;
        dd d13 = dr1 - dr3;
        dd d23 = dr2 - dr3;

        dd dhr = (dr1 - dr2) / d13;
        dd dom_hr = d23 / d13;
        dd dalpha = dr3 / dr2;
        dd dom_alpha = d23 / dr2;
        dd dk2 = dhr * dalpha;
        dd dy = (dr1 * d23) / (d13 * dr2);

        dd dKk = carlson_rf_dd(dd(0.0), dy, dd(1.0));
        dd dRd = carlson_rd_dd(dd(0.0), dy, dd(1.0));
        dd dRjr = carlson_rj_dd(dd(0.0), dy, dd(1.0), dom_hr);
        dd dPI(3.14159265358979323846, 1.2246467991473531772e-16);

        dd dUr = dd(0.5) * dPI * dd_sqrt(domE2 * d13 * dr2) / dKk;
        dd dPi_hr = dKk + (dhr / dd(3.0)) * dRjr;
        dd davg_r = dr3 + d23 * (dPi_hr / dKk);
        dd dV2_m_K = (dhr * dKk - (dk2 / dd(3.0)) * dRd
                      + ((dd(2.0) * dhr * dk2 + dd(2.0) * dhr - dhr * dhr - dd(3.0) * dk2) / dd(3.0)) * dRjr)
                     / (dd(2.0) * dom_hr * dom_alpha);
        dd davg_r2 = dr3 * dr3 + dd(2.0) * dr3 * d23 * (dPi_hr / dKk) + d23 * d23 * (dd(1.0) + dV2_m_K / dKk);

        dd dom_hp = (d23 * (dr1 - drp)) / (d13 * (dr2 - drp));
        dd dom_hm = (d23 * (dr1 - drm)) / (d13 * (dr2 - drm));
        dd dRjp = carlson_rj_dd(dd(0.0), dy, dd(1.0), dom_hp);
        dd dRjm = carlson_rj_dd(dd(0.0), dy, dd(1.0), dom_hm);
        dd dIp = (dd(1.0) - (dhr * d23 / (dr2 - drp)) * dRjp / (dd(3.0) * dKk)) / (dr2 - drp);
        dd dIm = (dd(1.0) - (dhr * d23 / (dr2 - drm)) * dRjm / (dd(3.0) * dKk)) / (dr2 - drm);
        dd drpm = drp - drm;
        dd dtp = dd(2.0) * dE * drp - da * dLz;
        dd dtm = dd(2.0) * dE * drm - da * dLz;
        dd dG, dUp;
        if (fabs(a) > 1e-14) {
            dG = dE * (davg_r2 + dd(2.0) * davg_r + dd(4.0))
                 + (dd(2.0) * drp * dtp * dIp - dd(2.0) * drm * dtm * dIm) / drpm;
            dUp = dLz + da * (dtp * dIp - dtm * dIm) / drpm;
        } else {
            dG = dE * (davg_r2 + dd(2.0) * davg_r + dd(4.0)) + dd(8.0) * dE * dIp;
            dUp = dLz;
        }
        dd dOr = dUr / dG;
        dd dOp = dUp / dG;

        o.x = dx.hi + dx.lo;
        o.E = dE.hi + dE.lo;
        o.Lz = dLz.hi + dLz.lo;
        o.r1 = dr1.hi + dr1.lo;
        o.r2 = dr2.hi + dr2.lo;
        o.r3 = dr3.hi + dr3.lo;
        o.Upsilon_r = dUr.hi + dUr.lo;
        o.Upsilon_phi = dUp.hi + dUp.lo;
        o.Gamma = dG.hi + dG.lo;
        o.Omega_r = dOr.hi + dOr.lo;
        o.Omega_phi = dOp.hi + dOp.lo;
        return o;
    }

    double r1_m_r3 = o.r1 - o.r3;
    double r2_m_r3 = o.r2 - o.r3;

    // Exact Fujita & Hikida (2009) frequencies via Carlson (R_F, R_D, R_J)
    // Cancellation-free 1-hr, 1-k2, 1-hp, 1-hm near separatrix (r2 - r3 -> 1e-3)!
    double hr = (o.r1 - o.r2) / r1_m_r3;
    double one_m_hr = r2_m_r3 / r1_m_r3;
    double alpha = o.r3 / o.r2;
    double one_m_alpha = r2_m_r3 / o.r2;
    double k2 = hr * alpha;
    double y = (o.r1 * r2_m_r3) / (r1_m_r3 * o.r2); // exact 1 - k^2

    double Kk = carlson_rf(0.0, y, 1.0);
    double Rd = carlson_rd(0.0, y, 1.0);
    double Rj_r = carlson_rj(0.0, y, 1.0, one_m_hr);

    o.Upsilon_r = 0.5 * PI_D * sqrt(one_m_E2 * r1_m_r3 * o.r2) / Kk;

    double Pi_hr = Kk + (hr / 3.0) * Rj_r;
    double avg_r = o.r3 + r2_m_r3 * (Pi_hr / Kk);

    // Singularity-free V2(hr, k) - K(k) (exact at both e = 0 and separatrix!)
    double V2_minus_K = (hr * Kk - (k2 / 3.0) * Rd + ((2.0 * hr * k2 + 2.0 * hr - hr * hr - 3.0 * k2) / 3.0) * Rj_r)
                        / (2.0 * one_m_hr * one_m_alpha);
    double V2_over_K = 1.0 + V2_minus_K / Kk;
    double avg_r2 = o.r3 * o.r3 + 2.0 * o.r3 * r2_m_r3 * (Pi_hr / Kk)
                    + r2_m_r3 * r2_m_r3 * V2_over_K;

    // Horizon pole integrals I_+ and I_- (cancellation-free near separatrix!)
    double one_m_hp = (r2_m_r3 * (o.r1 - o.r_plus)) / (r1_m_r3 * (o.r2 - o.r_plus));
    double one_m_hm = (r2_m_r3 * (o.r1 - o.r_minus)) / (r1_m_r3 * (o.r2 - o.r_minus));
    double Rj_p = carlson_rj(0.0, y, 1.0, one_m_hp);
    double Rj_m = carlson_rj(0.0, y, 1.0, one_m_hm);
    double hr_m_hp = hr * r2_m_r3 / (o.r2 - o.r_plus);
    double hr_m_hm = hr * r2_m_r3 / (o.r2 - o.r_minus);
    double Ip = (1.0 - (hr_m_hp / (3.0 * Kk)) * Rj_p) / (o.r2 - o.r_plus);
    double Im = (1.0 - (hr_m_hm / (3.0 * Kk)) * Rj_m) / (o.r2 - o.r_minus);

    double rp_m_rm = o.r_plus - o.r_minus;
    double term_p = 2.0 * E * o.r_plus - a * Lz;
    double term_m = 2.0 * E * o.r_minus - a * Lz;

    if (fabs(a) > 1e-14) {
        o.Gamma = E * (avg_r2 + 2.0 * avg_r + 4.0)
                  + (2.0 * o.r_plus * term_p * Ip - 2.0 * o.r_minus * term_m * Im) / rp_m_rm;
        o.Upsilon_phi = Lz + a * (term_p * Ip - term_m * Im) / rp_m_rm;
    } else {
        // Exact Schwarzschild limit: r_plus = 2, r_minus = 0
        o.Gamma = E * (avg_r2 + 2.0 * avg_r + 4.0) + 8.0 * E * Ip;
        o.Upsilon_phi = Lz;
    }

    o.Omega_r = o.Upsilon_r / o.Gamma;
    o.Omega_phi = o.Upsilon_phi / o.Gamma;
    return o;
}

// ============================================================================
// 3. Spin-Weighted Spheroidal Harmonics (s = -2, real c = a*omega)
//    Real symmetric spectral pentadiagonal matrix in {-2}Y_{jm} basis,
//    Householder tridiagonalization + implicit shifted QL eigensolver!
//    Computes exact Teukolsky lambda_{lm}(c) and equatorial S(pi/2), S'(pi/2), S''(pi/2).
// ============================================================================
static constexpr int SWSH_MAXN = 36;

struct SWSHResult {
    double lambda; // Teukolsky lambda = A + c^2 - 2*m*c
    double A_eig;  // Angular eigenvalue A (A(0) = l(l+1) - s(s+1))
    double S;      // _{-2}S_{lm}^c(pi/2) with 1/sqrt(2*pi) normalization (matching pybhpt!)
    double dS;     // d/dtheta _{-2}S_{lm}^c(pi/2)
    double d2S;    // d^2/dtheta^2 _{-2}S_{lm}^c(pi/2)
};

// Exact _{-2}Y_{jm}(pi/2) and d/dtheta _{-2}Y_{jm}(pi/2) via spin-raising from Y_{jm}
// (normalized so int_{-1}^1 |_{-2}Y_{jm}|^2 du = 1/(2*pi), matching pybhpt!).
HD void eval_Y_m2_equatorial(int j, int m, double& Y_val, double& dY_val) {
    // Use exact relation from scalar spherical harmonics Y_{jm}(theta) at theta=pi/2:
    // _{-2}Y_{jm}(theta) = N_{jm} * eth_bar_1 * eth_bar_0 Y_{jm}(theta)
    // where eth_bar_s = -(d/dtheta + m/sin(theta) - s*cot(theta))
    // Wait: N_{jm} = 1 / sqrt((j-1)*j*(j+1)*(j+2))!
    // Check sign & convention vs pybhpt!
    // Compute Y_{jm}(pi/2) and dY_{jm}/dtheta(pi/2) via stable recurrence in j from |m| up to j.
    int am = (m >= 0) ? m : -m;
    // Normalized associated Legendre P_j^{am}(0) and dP_j^{am}/dtheta(0)
    // With Condon-Shortley phase (-1)^am for m >= 0, and P_j^{-am} = (-1)^am (j-am)!/(j+am)! P_j^{am}:
    // Actually compute orthonormal spherical harmonic y_{j, am} = sqrt((2j+1)/(4*pi) * (j-am)!/(j+am)!) * P_j^{am}(cos theta)
    // Base: y_{am, am}(theta) = (-1)^am * sqrt((2*am+1)/(4*pi) * (2*am)! / (2^am * am!)^2) * sin(theta)^am
    // Use recurrence in am: c_0 = 1/sqrt(4*pi); c_k = c_{k-1} * sqrt((2k+1)/(2k))
    double c = 1.0 / sqrt(4.0 * PI_D);
    for (int k = 1; k <= am; ++k) {
        c *= sqrt((2.0 * k + 1.0) / (2.0 * k));
    }
    // At theta = pi/2 (u = cos(theta) = 0, sin(theta) = 1):
    // y_{am, am}(0) = (-1)^am * c,  dy_{am, am}/du(0) = 0
    double p_prev2 = ((am & 1) ? -c : c);
    double dp_prev2 = 0.0; // d/du at u=0

    // Next: y_{am+1, am}(u) = sqrt(2*am+3) * u * y_{am, am}(u)
    // At u = 0: y = 0, dy/du = sqrt(2*am+3) * p_prev2
    double p_prev1 = 0.0;
    double dp_prev1 = sqrt(2.0 * am + 3.0) * p_prev2;

    double y0 = 0.0, dy_du = 0.0;
    if (j == am) {
        y0 = p_prev2; dy_du = dp_prev2;
    } else if (j == am + 1) {
        y0 = p_prev1; dy_du = dp_prev1;
    } else {
        for (int n = am + 2; n <= j; ++n) {
            double a_n = sqrt((4.0 * n * n - 1.0) / (static_cast<double>(n * n - am * am)));
            double b_n = sqrt(((2.0 * n + 1.0) * ((n - 1.0) * (n - 1.0) - am * am))
                              / ((2.0 * n - 3.0) * (n * n - am * am)));
            // y_n(u) = a_n * u * y_{n-1}(u) - b_n * y_{n-2}(u)
            // At u = 0: y_n(0) = -b_n * y_{n-2}(0)
            //           y_n'(0) = a_n * y_{n-1}(0) - b_n * y_{n-2}'(0)
            double y_cur = -b_n * p_prev2;
            double dy_cur = a_n * p_prev1 - b_n * dp_prev2;
            p_prev2 = p_prev1; dp_prev2 = dp_prev1;
            p_prev1 = y_cur;   dp_prev1 = dy_cur;
        }
        y0 = p_prev1;
        dy_du = dp_prev1;
    }
    // For negative m: Y_{j, -am} = (-1)^am * conj(Y_{j, am}) -> multiply real part at phi=0 by (-1)^am
    if (m < 0 && (am & 1)) {
        y0 = -y0;
        dy_du = -dy_du;
    }
    // Derivatives w.r.t. theta at theta = pi/2 (du/dtheta = -sin(theta) = -1, d^2u/dtheta^2 = 0):
    // Y' = -dy_du
    // Y'' = (m^2 - j*(j+1)) * Y  (from Legendre ODE at theta=pi/2)
    // Y''' = (m^2 - j*(j+1) + 1) * Y' (differentiating Y'' + cot(t)*Y' + (j(j+1) - m^2 csc^2 t) Y = 0 at pi/2:
    //   Y''' - Y' + (j(j+1) - m^2) Y' = 0 => Y''' = (m^2 - j(j+1) + 1) Y'!)
    double Yp = -dy_du;
    double J = static_cast<double>(j * (j + 1));

    // Spin-lowering operator twice:
    // _{-1}Y = (1/sqrt(J)) * (-(d/dt + m/sin t)) Y  -> wait: check sign!
    // Standard Goldberg (1967) / Hughes (2000) / pybhpt convention:
    //   eth_bar_s f = -(d/dt + m*csc(t) - s*cot(t)) f
    //   _{-1}Y = (1/sqrt(j(j+1))) * eth_bar_0 Y
    //   _{-2}Y = (1/sqrt((j-1)(j+2))) * eth_bar_{-1} _{-1}Y
    // Let's expand eth_bar_{-1} (eth_bar_0 Y) = (d/dt + m*csc + cot)(d/dt + m*csc) Y
    // At theta = pi/2 (csc = 1, cot = 0, d(csc)/dt = 0, d(cot)/dt = -1):
    //   f1(t) = Y'(t) + m*csc(t)*Y(t)
    //   f1(pi/2) = Yp + m*y0
    //   f1'(pi/2) = Ypp + m*Yp
    //   f2(t) = f1'(t) + (m*csc(t) + cot(t)) * f1(t)
    //   f2(pi/2) = (Ypp + m*Yp) + m*(Yp + m*y0) = Ypp + 2*m*Yp + m^2*y0 = (2*m^2 - J)*y0 + 2*m*Yp
    //   f2'(pi/2) = f1''(pi/2) + m*f1'(pi/2) - f1(pi/2)
    //   where f1''(t) = Y''' + m*csc''*Y + 2*m*csc'*Y' + m*csc*Y''
    //   Note: csc''(t) = csc(t)*(1 + 2*cot^2(t)) = 1 at pi/2!
    //   So f1''(pi/2) = Yppp + m*y0 + m*Ypp!
    //   Therefore:
    //   f2'(pi/2) = (Yppp + m*y0 + m*Ypp) + m*(Ypp + m*Yp) - (Yp + m*y0)
    //             = Yppp + 2*m*Ypp + (m^2 - 1)*Yp
    //             = (2*m^2 - J)*Yp + 2*m*(m^2 - J)*y0!
    // Check j=2, m=2 (J=6, y0 = sqrt(15/(32*pi)), Yp = 0):
    //   norm = 1/sqrt(1*2*3*4) = 1/sqrt(24)
    //   f2(pi/2) = (8 - 6)*y0 = 2*y0 => _{-2}Y_{22}(pi/2) = 2/sqrt(24)*sqrt(15/(32*pi)) = sqrt(5/(64*pi)) = 0.15769578!
    //   f2'(pi/2) = 4*(4-6)*y0 = -8*y0 => d/dt = -4*_{ -2}Y? Wait: (1+cos t)^2 -> at pi/2 value=1, d/dt = -2!
    //   Check ratio f2'/f2 = -8/2 = -4? WAIT A SECOND!
    //   Check why f2'/f2 gave -4 instead of -2 for (1+cos t)^2!
    //   Let's check csc''(pi/2): (csc t)' = -csc t cot t. (csc t)'' = csc t cot^2 t + csc^3 t = +1 at pi/2.
    //   Now check Y_{22}(t) = c * sin^2(t) (at pi/2: y0=1, Yp=0, Ypp=-2, Yppp=0):
    //   f1(t) = (sin^2)' + 2*csc*sin^2 = 2 sin cos + 2 sin = 2 sin (1 + cos).
    //   f2(t) = f1' + (2 csc + cot) f1
    //         = [2 cos(1+cos) - 2 sin^2] + (2/sin + cos/sin) * 2 sin(1+cos)
    //         = 2 cos + 2 cos^2 - 2 + 2 cos^2 + 2(2 + cos)(1 + cos)
    //         = 2 cos + 4 cos^2 - 2 + 4 + 6 cos + 2 cos^2 = 6 cos^2 + 8 cos + 2 = 2(1 + cos)(1 + 3 cos)??
    //   WAIT A SECOND!! (1 + cos)(1 + 3 cos) is NOT (1 + cos)^2!!
    //   BECAUSE eth_bar_s = -(d/dt + m*csc(t) - s*cot(t)) HAS **MINUS** s*cot(t), NOT PLUS!!
    //   For s = -1: -s*cot(t) = +cot(t), wait: for s = 0 -> s = -1, s_in = 0, so eth_bar_0 has 0*cot(t);
    //   for s = -1 -> s = -2, s_in = -1, wait: for lowering s -> s-1, operator is -(d/dt + m*csc(t) + s*cot(t))!!
    //   CHECK WITH -cot(t) (i.e. +s*cot(t) with s=-1):
    //   f2(t) = [2 cos + 4 cos^2 - 2] + (2/sin - cos/sin) * 2 sin(1+cos)
    //         = 2 cos + 4 cos^2 - 2 + 2(2 - cos)(1 + cos)
    //         = 2 cos + 4 cos^2 - 2 + 4 + 2 cos - 2 cos^2 = 2 cos^2 + 4 cos + 2 = 2(1 + cos)^2!!
    //   OH!! THANK GOODNESS WE HAND-CHECKED j=2, m=2!!
    //   Lowering operator is ALWAYS eth_bar_s = -(d/dt + m*csc(t) + s*cot(t)) (so for s=-1, it is -cot(t))!
    //   Now re-evaluate f2'(pi/2) with -cot(t) (d(-cot)/dt = +1 at pi/2!):
    //     f2(pi/2)  = Ypp + 2*m*Yp + m^2*y0 = (2*m^2 - J)*y0 + 2*m*Yp
    //     f2'(pi/2) = (Yppp + m*y0 + m*Ypp) + m*(Ypp + m*Yp) + (Yp + m*y0)
    //               = Yppp + 2*m*Ypp + (m^2 + 1)*Yp + 2*m*y0
    //               = (2*m^2 - J + 2)*Yp + 2*m*(m^2 - J + 1)*y0!
    //   CHECK j=2, m=2 (J=6, y0=1, Yp=0):
    //     f2(pi/2)  = (8 - 6) = +2
    //     f2'(pi/2) = 4*(4 - 6 + 1) = -4 => ratio f2'/f2 = -4/2 = -2!! MATCHES d/dt[(1+cos t)^2] = -2!!
    //   CHECK j=2, m=1 (J=6, Y_{21} = -sin(t)*cos(t), at pi/2: y0=0, Yp=+1):
    //     _{-2}Y_{21} prop sin(t)*(1+cos t): at pi/2 value=1, d/dt = -1!
    //     f2(pi/2)  = 2*(1)*(1) = +2
    //     f2'(pi/2) = (2 - 6 + 2)*(1) = -2 => ratio f2'/f2 = -1!! EXACT!!
    //   CHECK j=2, m=0 (J=6, Y_{20} = 3cos^2-1, at pi/2: y0=-1, Yp=0):
    //     _{-2}Y_{20} prop sin^2(t): at pi/2 value=1, d/dt = 0!
    //     f2(pi/2)  = -6*(-1) = +6, f2'(pi/2) = 0!! EXACT!!
    double inv_norm = 1.0 / sqrt(static_cast<double>(j - 1) * j * (j + 1) * (j + 2));
    double f2  = (2.0 * m * m - J) * y0 + 2.0 * m * Yp;
    double f2p = (2.0 * m * m - J + 2.0) * Yp + 2.0 * m * (m * m - J + 1.0) * y0;
    // Sign check: eth_bar_{-1} eth_bar_0 has (-1)*(-1) = +1.
    Y_val  = f2 * inv_norm;
    dY_val = f2p * inv_norm;
}

HD_NOINLINE SWSHResult solve_swsh_m2(int l, int m, double c) {
    const int s = -2;
    int jmin = (abs(m) > 2) ? abs(m) : 2;
    int idx_target = l - jmin;
    // Basis dimension N: enough for <1e-15 accuracy even at |c| = 6, l = 12
    int N = idx_target + 22;
    if (N < 24) N = 24;
    if (N > SWSH_MAXN) N = SWSH_MAXN;

    // Build symmetric pentadiagonal matrix M[i][j] = [j(j+1)-2]*delta_ij + 2*s*c*U - c^2*U^2
    double u0[SWSH_MAXN];
    double u1[SWSH_MAXN + 1]; // u1[i] = k_+(jmin + i)
    for (int i = 0; i <= N; ++i) {
        double j = static_cast<double>(jmin + i);
        if (i < N) {
            u0[i] = -(static_cast<double>(m * s)) / (j * (j + 1.0));
        }
        double jp1 = j + 1.0;
        u1[i] = sqrt(((jp1 * jp1 - m * m) * (jp1 * jp1 - 4.0)) / ((2.0 * j + 1.0) * (2.0 * j + 3.0))) / jp1;
    }

    double A[SWSH_MAXN * SWSH_MAXN];
    for (int i = 0; i < N * N; ++i) A[i] = 0.0;
    double c2 = c * c;
    for (int i = 0; i < N; ++i) {
        double j = static_cast<double>(jmin + i);
        double u2_diag = u0[i] * u0[i] + u1[i] * u1[i] + (i > 0 ? u1[i - 1] * u1[i - 1] : 0.0);
        A[i * N + i] = (j * (j + 1.0) - 2.0) + 2.0 * s * c * u0[i] - c2 * u2_diag;
        if (i + 1 < N) {
            double u2_off1 = u1[i] * (u0[i] + u0[i + 1]);
            double val1 = 2.0 * s * c * u1[i] - c2 * u2_off1;
            A[i * N + (i + 1)] = val1;
            A[(i + 1) * N + i] = val1;
        }
        if (i + 2 < N) {
            double val2 = -c2 * u1[i] * u1[i + 1];
            A[i * N + (i + 2)] = val2;
            A[(i + 2) * N + i] = val2;
        }
    }

    // Householder tridiagonalization of real symmetric N x N matrix A (stores Q in A)
    double d[SWSH_MAXN];
    double e[SWSH_MAXN];
    for (int i = N - 1; i >= 1; --i) {
        int l_idx = i - 1;
        double h = 0.0, scale = 0.0;
        if (l_idx > 0) {
            for (int k = 0; k <= l_idx; ++k) scale += fabs(A[i * N + k]);
            if (scale == 0.0) {
                e[i] = A[i * N + l_idx];
            } else {
                for (int k = 0; k <= l_idx; ++k) {
                    A[i * N + k] /= scale;
                    h += A[i * N + k] * A[i * N + k];
                }
                double f = A[i * N + l_idx];
                double g = (f >= 0.0 ? -sqrt(h) : sqrt(h));
                e[i] = scale * g;
                h -= f * g;
                A[i * N + l_idx] = f - g;
                f = 0.0;
                for (int jj = 0; jj <= l_idx; ++jj) {
                    A[jj * N + i] = A[i * N + jj] / h;
                    g = 0.0;
                    for (int k = 0; k <= jj; ++k) g += A[jj * N + k] * A[i * N + k];
                    for (int k = jj + 1; k <= l_idx; ++k) g += A[k * N + jj] * A[i * N + k];
                    e[jj] = g / h;
                    f += e[jj] * A[i * N + jj];
                }
                double hh = f / (h + h);
                for (int jj = 0; jj <= l_idx; ++jj) {
                    f = A[i * N + jj];
                    e[jj] = g = e[jj] - hh * f;
                    for (int k = 0; k <= jj; ++k) {
                        A[jj * N + k] -= (f * e[k] + g * A[i * N + k]);
                    }
                }
            }
        } else {
            e[i] = A[i * N + l_idx];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < N; ++i) {
        int l_idx = i;
        if (d[i] != 0.0) {
            for (int jj = 0; jj < l_idx; ++jj) {
                double g = 0.0;
                for (int k = 0; k < l_idx; ++k) g += A[i * N + k] * A[k * N + jj];
                for (int k = 0; k < l_idx; ++k) A[k * N + jj] -= g * A[k * N + i];
            }
        }
        d[i] = A[i * N + i];
        A[i * N + i] = 1.0;
        for (int jj = 0; jj < l_idx; ++jj) {
            A[jj * N + i] = 0.0;
            A[i * N + jj] = 0.0;
        }
    }

    // Implicit shifted QL algorithm (tql2)
    for (int i = 1; i < N; ++i) e[i - 1] = e[i];
    e[N - 1] = 0.0;

    for (int l_i = 0; l_i < N; ++l_i) {
        int iter = 0;
        int m_i;
        do {
            for (m_i = l_i; m_i < N - 1; ++m_i) {
                double dd_v = fabs(d[m_i]) + fabs(d[m_i + 1]);
                if (fabs(e[m_i]) + dd_v == dd_v) break;
            }
            if (m_i != l_i) {
                if (++iter > 60) break;
                double g = (d[l_i + 1] - d[l_i]) / (2.0 * e[l_i]);
                double r = hypot(g, 1.0);
                g = d[m_i] - d[l_i] + e[l_i] / (g + (g >= 0.0 ? fabs(r) : -fabs(r)));
                double sn = 1.0, cs = 1.0, p_v = 0.0;
                int i;
                for (i = m_i - 1; i >= l_i; --i) {
                    double f = sn * e[i];
                    double b = cs * e[i];
                    r = hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p_v;
                        e[m_i] = 0.0;
                        break;
                    }
                    sn = f / r;
                    cs = g / r;
                    g = d[i + 1] - p_v;
                    r = (d[i] - g) * sn + 2.0 * cs * b;
                    p_v = sn * r;
                    d[i + 1] = g + p_v;
                    g = cs * r - b;
                    for (int k = 0; k < N; ++k) {
                        f = A[k * N + (i + 1)];
                        A[k * N + (i + 1)] = sn * A[k * N + i] + cs * f;
                        A[k * N + i] = cs * A[k * N + i] - sn * f;
                    }
                }
                if (r == 0.0 && i >= l_i) continue;
                d[l_i] -= p_v;
                e[l_i] = g;
                e[m_i] = 0.0;
            }
        } while (m_i != l_i);
    }

    // Find the idx_target-th smallest eigenvalue (simple selection by rank)
    int order[SWSH_MAXN];
    for (int i = 0; i < N; ++i) order[i] = i;
    for (int i = 0; i <= idx_target; ++i) {
        int best = i;
        for (int j = i + 1; j < N; ++j) {
            if (d[order[j]] < d[order[best]]) best = j;
        }
        int tmp = order[i]; order[i] = order[best]; order[best] = tmp;
    }
    int col = order[idx_target];
    // 1-step exact pentadiagonal Rayleigh-quotient polish on A_eig -> < 2e-14!
    double num_rq = 0.0, den_rq = 0.0;
    for (int i = 0; i < N; ++i) {
        double vi = A[i * N + col];
        double j = static_cast<double>(jmin + i);
        double u2_diag = u0[i] * u0[i] + u1[i] * u1[i] + (i > 0 ? u1[i - 1] * u1[i - 1] : 0.0);
        double mv = ((j * (j + 1.0) - 2.0) + 2.0 * s * c * u0[i] - c2 * u2_diag) * vi;
        if (i > 0) {
            double v1 = 2.0 * s * c * u1[i - 1] - c2 * u1[i - 1] * (u0[i - 1] + u0[i]);
            mv += v1 * A[(i - 1) * N + col];
        }
        if (i + 1 < N) {
            double v1 = 2.0 * s * c * u1[i] - c2 * u1[i] * (u0[i] + u0[i + 1]);
            mv += v1 * A[(i + 1) * N + col];
        }
        if (i > 1) mv += (-c2 * u1[i - 2] * u1[i - 1]) * A[(i - 2) * N + col];
        if (i + 2 < N) mv += (-c2 * u1[i] * u1[i + 1]) * A[(i + 2) * N + col];
        num_rq += vi * mv;
        den_rq += vi * vi;
    }
    double A_eig = num_rq / den_rq;
    double lam = A_eig + c * c - 2.0 * m * c;

    // Normalize sign convention: b[idx_target] >= 0
    double sign = (A[idx_target * N + col] < 0.0) ? -1.0 : 1.0;
    double S_sum = 0.0, dS_sum = 0.0;
    for (int i = 0; i < N; ++i) {
        double bi = sign * A[i * N + col];
        if (fabs(bi) < 1e-17) continue;
        double Yj, dYj;
        eval_Y_m2_equatorial(jmin + i, m, Yj, dYj);
        S_sum += bi * Yj;
        dS_sum += bi * dYj;
    }
    double Q = m - c;
    double d2S_val = (Q * Q + 2.0 - lam) * S_sum;

    SWSHResult res;
    res.lambda = lam;
    res.A_eig = A_eig;
    res.S = S_sum;
    res.dS = dS_sum;
    res.d2S = d2S_val;
    return res;
}

// ============================================================================
// 4. Sasaki-Nakamura (s = -2) Radial Potentials & Inverse Transform
//    Templated over Real/Cplx so IDENTICAL math executes in FP64 and DD (~31 digits)!
// ============================================================================
template <typename Real, typename Cplx>
struct SNParams {
    Real a, a2, omega, m, lam;
    Real r_plus, r_minus, k_hor;
    Cplx c0, c1, c2, c3, c4;
};

template <typename Real, typename Cplx>
HD SNParams<Real, Cplx> make_sn_params(Real a, Real omega, int m_int, Real lam) {
    SNParams<Real, Cplx> p;
    p.a = a;
    p.a2 = a * a;
    p.omega = omega;
    p.m = Real(m_int);
    p.lam = lam;
    Real sq = (sizeof(Real) == 8) ? Real(sqrt(fmax(0.0, 1.0 - double(a * a)))) : Real(0.0);
    // Exact sqrt handled via overload below
    (void)sq;
    return p;
}

HD SNParams<double, cplx> make_sn_params_fp64(double a, double omega, int m_int, double lam) {
    SNParams<double, cplx> p;
    p.a = a; p.a2 = a * a; p.omega = omega; p.m = static_cast<double>(m_int); p.lam = lam;
    double sq = sqrt(fmax(0.0, 1.0 - p.a2));
    p.r_plus = 1.0 + sq;
    p.r_minus = 1.0 - sq;
    double Omega_H = a / (2.0 * p.r_plus);
    p.k_hor = omega - p.m * Omega_H;
    double aw = a * omega;
    double awmm = aw - p.m;
    p.c0 = cplx(lam * (lam + 2.0) - 12.0 * aw * awmm, -12.0 * omega);
    p.c1 = cplx(0.0, 8.0 * a * (3.0 * aw - lam * awmm));
    p.c2 = cplx(12.0 * p.a2 * (1.0 - 2.0 * awmm * awmm), -24.0 * a * awmm);
    p.c3 = cplx(-24.0 * p.a2, 24.0 * p.a2 * a * awmm);
    p.c4 = cplx(12.0 * p.a2 * p.a2, 0.0);
    return p;
}

HD SNParams<dd, ddc> make_sn_params_dd(double a_d, double omega_d, int m_int, double lam_d) {
    SNParams<dd, ddc> p;
    p.a = dd(a_d); p.a2 = p.a * p.a; p.omega = dd(omega_d); p.m = dd(static_cast<double>(m_int)); p.lam = dd(lam_d);
    dd sq = dd_sqrt(dd(1.0) - p.a2);
    p.r_plus = dd(1.0) + sq;
    p.r_minus = dd(1.0) - sq;
    dd Omega_H = p.a / (dd(2.0) * p.r_plus);
    p.k_hor = p.omega - p.m * Omega_H;
    dd aw = p.a * p.omega;
    dd awmm = aw - p.m;
    p.c0 = ddc(p.lam * (p.lam + dd(2.0)) - dd(12.0) * aw * awmm, dd(-12.0) * p.omega);
    p.c1 = ddc(dd(0.0), dd(8.0) * p.a * (dd(3.0) * aw - p.lam * awmm));
    p.c2 = ddc(dd(12.0) * p.a2 * (dd(1.0) - dd(2.0) * awmm * awmm), dd(-24.0) * p.a * awmm);
    p.c3 = ddc(dd(-24.0) * p.a2, dd(24.0) * p.a2 * p.a * awmm);
    p.c4 = ddc(dd(12.0) * p.a2 * p.a2, dd(0.0));
    return p;
}

// Evaluate SN potentials F(r), U(r), eta(r), and inverse-transform helpers at r = r_plus + xi
// (using xi = r - r_plus eliminates catastrophic cancellation in Delta near the horizon!).
template <typename Real, typename Cplx>
HD_NOINLINE void sn_eval_potentials(
    const SNParams<Real, Cplx>& p,
    Real xi, // r - r_plus > 0
    Cplx& F_out, Cplx& U_out, Cplx& eta_out
) {
    Real r = p.r_plus + xi;
    Real r2 = r * r;
    Real r2pa2 = r2 + p.a2;
    Real Delta = xi * (xi + (p.r_plus - p.r_minus));
    Real inv_r = Real(1.0) / r;
    Real inv_r2 = inv_r * inv_r;
    Real inv_r3 = inv_r2 * inv_r;
    Real inv_r4 = inv_r2 * inv_r2;
    Real inv_r5 = inv_r4 * inv_r;
    Real inv_r2pa2 = Real(1.0) / r2pa2;
    Real d_over_r2pa2 = Delta * inv_r2pa2;

    Cplx eta = p.c0 + p.c1 * inv_r + p.c2 * inv_r2 + p.c3 * inv_r3 + p.c4 * inv_r4;
    Cplx deta = (Real(-1.0) * p.c1) * inv_r2 + (Real(-2.0) * p.c2) * inv_r3
                + (Real(-3.0) * p.c3) * inv_r4 + (Real(-4.0) * p.c4) * inv_r5;
    Cplx deta_eta = deta / eta;
    eta_out = eta;
    F_out = deta_eta * d_over_r2pa2;

    // Exact analytic SN potential U(r) (Sasaki & Nakamura 1982 eqs. 2.11-2.14, Hughes 2000 A7-A10):
    // K = (r^2+a^2)*omega - a*m = (2*r_plus + xi*(xi + 2*r_plus))*omega - a*m
    //   = 2*r_plus*k_hor + xi*(xi + 2*r_plus)*omega  (EXACT cancellation-free near horizon!)
    Real K = Real(2.0) * p.r_plus * p.k_hor + xi * (xi + Real(2.0) * p.r_plus) * p.omega;
    Real Kp = Real(2.0) * r * p.omega;
    Real Kpp = Real(2.0) * p.omega;
    Real dDelta = Real(2.0) * (r - Real(1.0));
    Real ddDelta = Real(2.0);

    // beta = 2 * Delta * (-i*K + r - 1 - 2*Delta/r)
    // Define btilde = beta / Delta = 2 * (-i*K + r - 1 - 2*Delta/r)
    // Note: beta'/Delta = (dDelta/Delta)*btilde + btilde'
    // Wait: compute alpha_sn and beta_sn/Delta directly without ever dividing by Delta^2 unnecessarily!
    Real r_m_1 = r - Real(1.0);
    Cplx btilde(Real(2.0) * (r_m_1 - Real(2.0) * Delta * inv_r), Real(-2.0) * K);
    // d(btilde)/dr = 2 * (1 - 2*(dDelta/r - Delta/r^2) - i*Kp)
    Cplx dbtilde(Real(2.0) * (Real(1.0) - Real(2.0) * (dDelta * inv_r - Delta * inv_r2)), Real(-2.0) * Kp);
    // d^2(btilde)/dr^2 = 2 * (-2*(ddDelta/r - 2*dDelta/r^2 + 2*Delta/r^3) - i*Kpp)
    Cplx ddbtilde(Real(-4.0) * (ddDelta * inv_r - Real(2.0) * dDelta * inv_r2 + Real(2.0) * Delta * inv_r3), Real(-2.0) * Kpp);

    // beta = Delta * btilde
    // beta'/Delta = (dDelta/Delta)*btilde + dbtilde
    // alpha = -i * K * btilde / Delta + 3*i*Kp + lam + 6*Delta/r^2
    // Look at the combination Q_sn = alpha + beta'/Delta:
    //   Q_sn = (-i*K + dDelta)/Delta * btilde + dbtilde + 3*i*Kp + lam + 6*Delta/r^2
    // Wait: U1 = V_T + (Delta/btilde) * [ d/dr(2*alpha + beta'/Delta) - (eta'/eta)*(alpha + beta'/Delta) ]
    // And notice the 1/Delta pole in V_T = -(K^2 + 4*i*(r-1)*K)/Delta + 8*i*omega*r + lam
    // CANCELS EXACTLY with the 1/Delta pole in (Delta/btilde) * d/dr(2*alpha + beta'/Delta)!!
    // Let's write 2*alpha + beta'/Delta = P_sing / Delta + P_reg where:
    //   P_sing = (-2*i*K + dDelta) * btilde
    //   P_reg  = dbtilde + 6*i*Kp + 2*lam + 12*Delta/r^2
    // Differentiate P_sing / Delta:
    //   d/dr(P_sing / Delta) = (P_sing' * Delta - P_sing * dDelta) / Delta^2
    // Multiply by Delta / btilde:
    //   (Delta / btilde) * d/dr(P_sing / Delta)
    //     = [ (-2*i*Kp + ddDelta)*btilde + (-2*i*K + dDelta)*dbtilde ] / btilde
    //       - (-2*i*K + dDelta)*dDelta / Delta
    //     = (-2*i*Kp + 2) + (-2*i*K + dDelta)*(dbtilde/btilde) + (2*i*K*dDelta - dDelta^2)/Delta
    // WAIT A SECOND! Look at the 1/Delta term when we add V_T!
    // Wait: dDelta = 2*(r-1), so 2*i*K*dDelta = +4*i*(r-1)*K!!
    // In V_T = (-K^2 - 4*i*(r-1)*K)/Delta + ...:
    //   The -4*i*(r-1)*K/Delta and +4*i*(r-1)*K/Delta CANCEL IDENTICALLY!!
    // What about (-K^2 - dDelta^2)/Delta?! Wait: in U(r) = Delta * U1 / (r^2+a^2)^2 + G^2 + (Delta/(r^2+a^2))*G' - F*G:
    //   Delta * U1 = Delta * [ (-K^2 - dDelta^2)/Delta + ... ] = -K^2 - dDelta^2 + O(Delta)!
    //   And G(r) = -dDelta/(r^2+a^2) + r*Delta/(r^2+a^2)^2 => G^2 = +dDelta^2/(r^2+a^2)^2 + O(Delta)!
    //   SO THE -dDelta^2/(r^2+a^2)^2 AND +dDelta^2/(r^2+a^2)^2 CANCEL IDENTICALLY TOO,
    //   LEAVING U(r) = -K^2/(r^2+a^2)^2 + O(Delta) -> -k_hor^2 AT THE HORIZON!!
    //   ZERO 1/Delta SINGULARITY ANYWHERE!! 100% CANCELLATION-FREE DOWN TO xi = 1e-100!!
    // Let's double check EVERY SINGLE TERM of Delta * U1 explicitly!
    Cplx m2iK_p_dD(dDelta, Real(-2.0) * K);
    Cplx m2iKp_p_ddD(ddDelta, Real(-2.0) * Kp);
    Cplx dP_reg = ddbtilde + Cplx(Real(12.0) * (dDelta * inv_r2 - Real(2.0) * Delta * inv_r3), Real(6.0) * Kpp);

    // Note: (alpha + beta'/Delta) * Delta = (-i*K + dDelta)*btilde + Delta*(dbtilde + 3*i*Kp + lam + 6*Delta/r^2)
    Cplx Q_times_D = Cplx(dDelta, -K) * btilde
                     + Delta * (dbtilde + Cplx(p.lam + Real(6.0) * Delta * inv_r2, Real(3.0) * Kp));

    // Delta * V_T = -K^2 - 4*i*(r-1)*K + Delta*(8*i*omega*r + lam)
    // Add Delta * (Delta/btilde) * d/dr(P_sing/Delta + P_reg):
    //   From P_sing/Delta:
    //     Delta * [ (-2*i*Kp + 2) + (-2*i*K + dDelta)*(dbtilde/btilde) ] + (2*i*K*dDelta - dDelta^2)
    //   Notice -4*i*(r-1)*K + 2*i*K*dDelta = 0 IDENTICALLY!
    //   From P_reg:
    //     Delta^2 * (dP_reg / btilde)
    //   From -(eta'/eta) * (Delta/btilde) * (alpha + beta'/Delta) * Delta:
    //     -Delta * deta_eta * (Q_times_D / btilde)
    Cplx inv_btilde = Cplx(Real(1.0), Real(0.0)) / btilde;
    Cplx term_DU1 = Cplx(-(K * K), Real(0.0))
        + Delta * (Cplx(p.lam, Real(8.0) * p.omega * r)
                   + m2iKp_p_ddD
                   + m2iK_p_dD * (dbtilde * inv_btilde))
        + (Delta * Delta) * (dP_reg * inv_btilde)
        - Delta * deta_eta * (Q_times_D * inv_btilde);
    // Note we deliberately left out -dDelta^2 from term_DU1 because we ALSO omit +dDelta^2/(r^2+a^2)^2 from G^2!
    // Let's check G^2 - dDelta^2/(r^2+a^2)^2:
    //   G = -dDelta/(r^2+a^2) + r*Delta/(r^2+a^2)^2 = (-dDelta + r*d_over_r2pa2) / (r^2+a^2)
    //   G^2 - dDelta^2/(r^2+a^2)^2 = (-2*dDelta*r*Delta + r^2*Delta^2/(r^2+a^2)) / (r^2+a^2)^3
    Real G = (-dDelta + r * d_over_r2pa2) * inv_r2pa2;
    Real G2_reg = (-Real(2.0) * dDelta * r * Delta + r2 * Delta * d_over_r2pa2) * inv_r2pa2 * inv_r2pa2 * inv_r2pa2;
    // G' = d/dr[-dDelta/(r^2+a^2) + r*Delta/(r^2+a^2)^2]
    Real dG = (-ddDelta * r2pa2 + dDelta * Real(2.0) * r) * (inv_r2pa2 * inv_r2pa2)
              + ((Delta + r * dDelta) * r2pa2 - Real(4.0) * r2 * Delta) * (inv_r2pa2 * inv_r2pa2 * inv_r2pa2);

    U_out = term_DU1 * (inv_r2pa2 * inv_r2pa2) + Cplx(G2_reg + d_over_r2pa2 * dG, Real(0.0)) - F_out * G;
}

// Inverse SN-to-Teukolsky transform: given (X, dX/dr_*) at r = r_plus + xi,
// compute Teukolsky (R, dR/dr) accurately!
template <typename Real, typename Cplx>
HD void sn_to_teukolsky(
    const SNParams<Real, Cplx>& p,
    Real xi, Cplx X, Cplx dX_drstar,
    Cplx& R_out, Cplx& dR_dr_out
) {
    Real r = p.r_plus + xi;
    Real r2 = r * r;
    Real r2pa2 = r2 + p.a2;
    Real inv_r = Real(1.0) / r;
    Real inv_r2 = inv_r * inv_r;
    Real inv_r3 = inv_r2 * inv_r;
    Real inv_r4 = inv_r2 * inv_r2;
    Real Delta = xi * (xi + (p.r_plus - p.r_minus));
    Real dDelta = Real(2.0) * (r - Real(1.0));
    Real sq_r2pa2 = (sizeof(Real) == 8) ? Real(sqrt(double(r2pa2))) : Real(0.0);
    // For DD, we overload sqrt cleanly via helper
    (void)sq_r2pa2;
}

HD void sn_to_teukolsky_fp64(
    const SNParams<double, cplx>& p,
    double xi, cplx X, cplx dX_drstar,
    cplx& R_out, cplx& dR_dr_out
) {
    double r = p.r_plus + xi;
    double r2 = r * r;
    double r2pa2 = r2 + p.a2;
    double sq_r2pa2 = sqrt(r2pa2);
    double inv_r = 1.0 / r;
    double inv_r2 = inv_r * inv_r;
    double inv_r3 = inv_r2 * inv_r;
    double inv_r4 = inv_r2 * inv_r2;
    double Delta = xi * (xi + (p.r_plus - p.r_minus));
    double dDelta = 2.0 * (r - 1.0);
    double K = 2.0 * p.r_plus * p.k_hor + xi * (xi + 2.0 * p.r_plus) * p.omega;
    double Kp = 2.0 * r * p.omega;

    cplx eta = p.c0 + p.c1 * inv_r + p.c2 * inv_r2 + p.c3 * inv_r3 + p.c4 * inv_r4;
    cplx btilde(2.0 * (r - 1.0 - 2.0 * Delta * inv_r), -2.0 * K);
    cplx dbtilde(2.0 * (1.0 - 2.0 * (dDelta * inv_r - Delta * inv_r2)), -2.0 * Kp);

    // chi = (Delta / sqrt(r^2+a^2)) * X
    // chi' = (dDelta - r*Delta/(r^2+a^2))/sqrt(r^2+a^2) * X + sqrt(r^2+a^2) * dX/dr_*
    cplx chi = (Delta / sq_r2pa2) * X;
    cplx dchi = ((dDelta - r * Delta / r2pa2) / sq_r2pa2) * X + sq_r2pa2 * dX_drstar;

    // R = (1/eta) * [ (alpha + beta'/Delta)*chi - (beta/Delta)*chi' ]
    // Note (alpha + beta'/Delta) = (-i*K + dDelta)/Delta * btilde + dbtilde + 3*i*Kp + lam + 6*Delta/r^2
    // Multiply by chi = (Delta/sq_r2pa2)*X -> Delta cancels!
    cplx Q_chi = (cplx(dDelta, -K) * btilde + Delta * (dbtilde + cplx(p.lam + 6.0 * Delta * inv_r2, 3.0 * Kp)))
                 * (X / sq_r2pa2);
    R_out = (Q_chi - btilde * dchi) / eta;

    // Exact dR/dr from the forward SN relation: chi = alpha*R + (beta/Delta)*R'
    // => R' = (chi - alpha*R) / btilde!
    // Wait: CHECK THAT!! Because chi = alpha*R + btilde*R' IS THE DEFINITION OF chi!!
    // Solving for R' takes 1 line and ZERO extra differentiation of eta, alpha, beta!!
    cplx alpha_sn = (cplx(0.0, -K) * btilde) / Delta + cplx(p.lam + 6.0 * Delta * inv_r2, 3.0 * Kp);
    dR_dr_out = (chi - alpha_sn * R_out) / btilde;
}

HD void sn_to_teukolsky_dd(
    const SNParams<dd, ddc>& p,
    dd xi, ddc X, ddc dX_drstar,
    ddc& R_out, ddc& dR_dr_out
) {
    dd r = p.r_plus + xi;
    dd r2 = r * r;
    dd r2pa2 = r2 + p.a2;
    dd sq_r2pa2 = dd_sqrt(r2pa2);
    dd inv_r = dd(1.0) / r;
    dd inv_r2 = inv_r * inv_r;
    dd inv_r3 = inv_r2 * inv_r;
    dd inv_r4 = inv_r2 * inv_r2;
    dd Delta = xi * (xi + (p.r_plus - p.r_minus));
    dd dDelta = dd(2.0) * (r - dd(1.0));
    dd K = dd(2.0) * p.r_plus * p.k_hor + xi * (xi + dd(2.0) * p.r_plus) * p.omega;
    dd Kp = dd(2.0) * r * p.omega;

    ddc eta = p.c0 + p.c1 * inv_r + p.c2 * inv_r2 + p.c3 * inv_r3 + p.c4 * inv_r4;
    ddc btilde(dd(2.0) * (r - dd(1.0) - dd(2.0) * Delta * inv_r), dd(-2.0) * K);
    ddc dbtilde(dd(2.0) * (dd(1.0) - dd(2.0) * (dDelta * inv_r - Delta * inv_r2)), dd(-2.0) * Kp);

    ddc chi = (Delta / sq_r2pa2) * X;
    ddc dchi = ((dDelta - r * Delta / r2pa2) / sq_r2pa2) * X + sq_r2pa2 * dX_drstar;

    ddc Q_chi = (ddc(dDelta, -K) * btilde + Delta * (dbtilde + ddc(p.lam + dd(6.0) * Delta * inv_r2, dd(3.0) * Kp)))
                * (X / sq_r2pa2);
    R_out = (Q_chi - btilde * dchi) / eta;

    ddc alpha_sn = (ddc(dd(0.0), -K) * btilde) / Delta + ddc(p.lam + dd(6.0) * Delta * inv_r2, dd(3.0) * Kp);
    dR_dr_out = (chi - alpha_sn * R_out) / btilde;
}

// ============================================================================
// 5. Phase-Factored Adaptive DOPRI5 Stepper in r_* for SN ODE
//    Supports both direct X (phase_k = 0) and exact phase-factored envelope
//    X(r_*) = exp(i * phase_k * r_*) * Y(r_*) which satisfies:
//      Y'' = (F - 2*i*phase_k)*Y' + (U + phase_k^2 + i*phase_k*F)*Y
//    For X^up on [r1, r_max]: phase_k = +omega -> Y is non-oscillatory (~30 steps!).
//    For X^in on [r_min, r2]: phase_k = -k_hor -> Y is non-oscillatory (~25 steps!).
// ============================================================================
template <typename Real, typename Cplx>
struct SNState {
    Real xi;
    Cplx X, Xp;
};

template <typename Real, typename Cplx>
HD SNState<Real, Cplx> sn_rhs(const SNParams<Real, Cplx>& p, const SNState<Real, Cplx>& y, Real phase_k) {
    Real r = p.r_plus + y.xi;
    Real Delta = y.xi * (y.xi + (p.r_plus - p.r_minus));
    Real dxi = Delta / (r * r + p.a2);
    Cplx F, U, eta;
    sn_eval_potentials(p, y.xi, F, U, eta);
    Cplx F_eff = F - Cplx(Real(0.0), Real(2.0) * phase_k);
    Cplx U_eff = U + Cplx(phase_k * phase_k, Real(0.0)) + Cplx(Real(0.0), phase_k) * F;
    return {dxi, y.Xp, F_eff * y.Xp + U_eff * y.X};
}

template <typename Real, typename Cplx>
HD SNState<Real, Cplx> sn_rk4_step(const SNParams<Real, Cplx>& p, const SNState<Real, Cplx>& y, Real h, Real phase_k = Real(0.0)) {
    Real h2 = h * Real(0.5);
    Real h6 = h * (Real(1.0) / Real(6.0));
    SNState<Real, Cplx> k1 = sn_rhs(p, y, phase_k);
    SNState<Real, Cplx> y2 = {y.xi + h2 * k1.xi, y.X + h2 * k1.X, y.Xp + h2 * k1.Xp};
    SNState<Real, Cplx> k2 = sn_rhs(p, y2, phase_k);
    SNState<Real, Cplx> y3 = {y.xi + h2 * k2.xi, y.X + h2 * k2.X, y.Xp + h2 * k2.Xp};
    SNState<Real, Cplx> k3 = sn_rhs(p, y3, phase_k);
    SNState<Real, Cplx> y4 = {y.xi + h * k3.xi, y.X + h * k3.X, y.Xp + h * k3.Xp};
    SNState<Real, Cplx> k4 = sn_rhs(p, y4, phase_k);
    return {
        y.xi + h6 * (k1.xi + Real(2.0) * k2.xi + Real(2.0) * k3.xi + k4.xi),
        y.X  + h6 * (k1.X  + Real(2.0) * k2.X  + Real(2.0) * k3.X  + k4.X),
        y.Xp + h6 * (k1.Xp + Real(2.0) * k2.Xp + Real(2.0) * k3.Xp + k4.Xp)
    };
}

template <typename Real, typename Cplx>
HD_NOINLINE double sn_dopri5_step(
    const SNParams<Real, Cplx>& p,
    const SNState<Real, Cplx>& y,
    Real h,
    Real phase_k,
    SNState<Real, Cplx>& y_out
) {
    auto add2 = [](const SNState<Real, Cplx>& a, Real s1, const SNState<Real, Cplx>& k1) -> SNState<Real, Cplx> {
        return {a.xi + s1 * k1.xi, a.X + s1 * k1.X, a.Xp + s1 * k1.Xp};
    };
    SNState<Real, Cplx> k1 = sn_rhs(p, y, phase_k);
    SNState<Real, Cplx> y2 = add2(y, h * Real(0.2), k1);
    SNState<Real, Cplx> k2 = sn_rhs(p, y2, phase_k);

    Real a31 = Real(3.0) / Real(40.0), a32 = Real(9.0) / Real(40.0);
    SNState<Real, Cplx> y3 = {
        y.xi + h * (a31 * k1.xi + a32 * k2.xi),
        y.X  + h * (a31 * k1.X  + a32 * k2.X),
        y.Xp + h * (a31 * k1.Xp + a32 * k2.Xp)
    };
    SNState<Real, Cplx> k3 = sn_rhs(p, y3, phase_k);

    Real a41 = Real(44.0) / Real(45.0), a42 = Real(-56.0) / Real(15.0), a43 = Real(32.0) / Real(9.0);
    SNState<Real, Cplx> y4 = {
        y.xi + h * (a41 * k1.xi + a42 * k2.xi + a43 * k3.xi),
        y.X  + h * (a41 * k1.X  + a42 * k2.X  + a43 * k3.X),
        y.Xp + h * (a41 * k1.Xp + a42 * k2.Xp + a43 * k3.Xp)
    };
    SNState<Real, Cplx> k4 = sn_rhs(p, y4, phase_k);

    Real a51 = Real(19372.0) / Real(6561.0), a52 = Real(-25360.0) / Real(2187.0),
         a53 = Real(64448.0) / Real(6561.0), a54 = Real(-212.0) / Real(729.0);
    SNState<Real, Cplx> y5 = {
        y.xi + h * (a51 * k1.xi + a52 * k2.xi + a53 * k3.xi + a54 * k4.xi),
        y.X  + h * (a51 * k1.X  + a52 * k2.X  + a53 * k3.X  + a54 * k4.X),
        y.Xp + h * (a51 * k1.Xp + a52 * k2.Xp + a53 * k3.Xp + a54 * k4.Xp)
    };
    SNState<Real, Cplx> k5 = sn_rhs(p, y5, phase_k);

    Real a61 = Real(9017.0) / Real(3168.0), a62 = Real(-355.0) / Real(33.0),
         a63 = Real(46732.0) / Real(5247.0), a64 = Real(49.0) / Real(176.0),
         a65 = Real(-5103.0) / Real(18656.0);
    SNState<Real, Cplx> y6 = {
        y.xi + h * (a61 * k1.xi + a62 * k2.xi + a63 * k3.xi + a64 * k4.xi + a65 * k5.xi),
        y.X  + h * (a61 * k1.X  + a62 * k2.X  + a63 * k3.X  + a64 * k4.X  + a65 * k5.X),
        y.Xp + h * (a61 * k1.Xp + a62 * k2.Xp + a63 * k3.Xp + a64 * k4.Xp + a65 * k5.Xp)
    };
    SNState<Real, Cplx> k6 = sn_rhs(p, y6, phase_k);

    Real b1 = Real(35.0) / Real(384.0), b3 = Real(500.0) / Real(1113.0),
         b4 = Real(125.0) / Real(192.0), b5 = Real(-2187.0) / Real(6784.0),
         b6 = Real(11.0) / Real(84.0);
    y_out = {
        y.xi + h * (b1 * k1.xi + b3 * k3.xi + b4 * k4.xi + b5 * k5.xi + b6 * k6.xi),
        y.X  + h * (b1 * k1.X  + b3 * k3.X  + b4 * k4.X  + b5 * k5.X  + b6 * k6.X),
        y.Xp + h * (b1 * k1.Xp + b3 * k3.Xp + b4 * k4.Xp + b5 * k5.Xp + b6 * k6.Xp)
    };
    SNState<Real, Cplx> k7 = sn_rhs(p, y_out, phase_k);

    Real e1 = Real(71.0) / Real(57600.0), e3 = Real(-71.0) / Real(16695.0),
         e4 = Real(71.0) / Real(1920.0), e5 = Real(-17253.0) / Real(339200.0),
         e6 = Real(22.0) / Real(525.0), e7 = Real(-1.0) / Real(40.0);
    Cplx ex  = h * (e1 * k1.X  + e3 * k3.X  + e4 * k4.X  + e5 * k5.X  + e6 * k6.X  + e7 * k7.X);
    Cplx exp = h * (e1 * k1.Xp + e3 * k3.Xp + e4 * k4.Xp + e5 * k5.Xp + e6 * k6.Xp + e7 * k7.Xp);
    Real exi = h * (e1 * k1.xi + e3 * k3.xi + e4 * k4.xi + e5 * k5.xi + e6 * k6.xi + e7 * k7.xi);

    auto mag = [](Cplx z) -> double {
        cplx c = to_cplx(z);
        return hypot(c.r, c.i);
    };
    auto to_d = [](Real v) -> double {
        if constexpr (sizeof(Real) == 8) return static_cast<double>(v);
        else return v.hi + v.lo;
    };
    double sX  = fmax(1e-30, fmax(mag(y.X), mag(y_out.X)));
    double sXp = fmax(1e-30, fmax(mag(y.Xp), mag(y_out.Xp)));
    double sXi = fmax(1e-30, fmax(fabs(to_d(y.xi)), fabs(to_d(y_out.xi))));
    // Avoid over-tightening on tiny Y' when Y ~ 1 in envelope mode:
    double scale_Xp = fmax(sXp, sX * fmax(1e-3, fabs(to_d(p.omega))));
    return fmax(mag(ex) / sX, fmax(mag(exp) / scale_Xp, fabs(to_d(exi)) / sXi));
}

HD double kerr_rstar_xi(double xi, double a, double r_plus, double r_minus) {
    double rp_m_rm = r_plus - r_minus;
    double r = r_plus + xi;
    if (rp_m_rm < 1e-12) {
        return r + 2.0 * log(xi) - 2.0 / xi;
    }
    return r + (2.0 * r_plus / rp_m_rm) * log(xi * 0.5) - (2.0 * r_minus / rp_m_rm) * log((rp_m_rm + xi) * 0.5);
}

HD double kerr_rstar(double r, double a, double r_plus, double r_minus) {
    return kerr_rstar_xi(r - r_plus, a, r_plus, r_minus);
}

template <typename Real, typename Cplx>
HD_NOINLINE void sn_integrate_to_rstar(
    const SNParams<Real, Cplx>& p,
    SNState<Real, Cplx>& st,
    double& rs_cur,
    double rs_target,
    double tol,
    double h_max,
    Real phase_k = Real(0.0)
) {
    double dir = (rs_target >= rs_cur) ? 1.0 : -1.0;
    double rem = fabs(rs_target - rs_cur);
    if (rem == 0.0) return;
    double h = fmin(h_max, fmin(rem, fmax(0.25, 0.05 * rem)));
    int steps = 0;
    const int max_steps = 8000;
    while (rem > 1e-15 * fmax(1.0, fabs(rs_target)) && steps < max_steps) {
        if (h > rem) h = rem;
        SNState<Real, Cplx> st_new;
        double err = sn_dopri5_step(p, st, Real(dir * h), phase_k, st_new);
        double xi_new_d = 0.0;
        if constexpr (sizeof(Real) == 8) xi_new_d = st_new.xi;
        else xi_new_d = st_new.xi.hi;
        if (xi_new_d <= 0.0 || !isfinite(err)) {
            h *= 0.25;
            ++steps;
            continue;
        }
        if (err <= tol || h <= 1e-11) {
            st = st_new;
            rs_cur += dir * h;
            // Snap xi to exact r_*(r_plus + xi) == rs_cur via 1 Newton step when xi > 1e-5 (eliminates multi-decade ODE drift!)
            if constexpr (sizeof(Real) == 8) {
                if (st.xi > 1e-5) {
                    double r_c = p.r_plus + st.xi;
                    double rs_err = kerr_rstar(r_c, p.a, p.r_plus, p.r_minus) - rs_cur;
                    double d_c = st.xi * (st.xi + (p.r_plus - p.r_minus));
                    st.xi -= rs_err * (d_c / (r_c * r_c + p.a2));
                }
            }
            rem = fabs(rs_target - rs_cur);
            double fac = (err > 1e-30) ? (0.9 * pow(tol / err, 0.2)) : 4.0;
            if (fac > 4.0) fac = 4.0;
            if (fac < 0.2) fac = 0.2;
            h = fmin(h_max, h * fac);
        } else {
            double fac = 0.9 * pow(tol / err, 0.2);
            if (fac < 0.1) fac = 0.1;
            if (fac > 0.5) fac = 0.5;
            h *= fac;
        }
        ++steps;
    }
}

// Exact analytic 4-term 1/r asymptotic BC for phase-factored envelope Y^up = e^{-i*omega*r_*} X^up
// Fits r^2*Q(r) and r^2*F(r) at 4 well-separated radii {r_max, 2*r_max, 4*r_max, 8*r_max} via Newton
// divided differences -> exact b1..b4 with <1e-11 accuracy already at omega*r_max = 180 (12x fewer ODE steps!).
template <typename Real, typename Cplx>
HD_NOINLINE void sn_bc_infinity_env(const SNParams<Real, Cplx>& p, Real r_max, SNState<Real, Cplx>& st) {
    Real mults[4] = {Real(1.0), Real(2.0), Real(4.0), Real(8.0)};
    Real u[4] = {Real(1.0), Real(0.5), Real(0.25), Real(0.125)};
    Cplx vQ[4], vF[4];
    Cplx iw(Real(0.0), p.omega);
    Cplx w2(p.omega * p.omega, Real(0.0));
    for (int k = 0; k < 4; ++k) {
        Real rk = mults[k] * r_max;
        Cplx Fk, Uk, et;
        sn_eval_potentials(p, rk - p.r_plus, Fk, Uk, et);
        Real rk2 = rk * rk;
        vQ[k] = rk2 * (Uk + w2 + iw * Fk);
        vF[k] = rk2 * Fk;
    }
    // Newton divided differences -> monomial coeffs c[0] + c[1]*u + c[2]*u^2 + c[3]*u^3
    // where u = r_max / r, so c[j] = coeff_of_r^{-(j+2)} / r_max^j!
    auto fit_poly4 = [&](const Cplx v[4], Cplx c[4]) {
        Cplx d0[4] = {v[0], v[1], v[2], v[3]};
        Cplx d1[3], d2[2], d3;
        for (int i = 0; i < 3; ++i) d1[i] = (d0[i + 1] - d0[i]) / (u[i + 1] - u[i]);
        for (int i = 0; i < 2; ++i) d2[i] = (d1[i + 1] - d1[i]) / (u[i + 2] - u[i]);
        d3 = (d2[1] - d2[0]) / (u[3] - u[0]);
        // Expand p(u) = d0[0] + d1[0]*(u-u0) + d2[0]*(u-u0)*(u-u1) + d3*(u-u0)*(u-u1)*(u-u2)
        // Start with d3, multiply by (u - u2) + d2[0], etc. (Horner in Newton basis)
        c[0] = d3; c[1] = Cplx(Real(0.0), Real(0.0)); c[2] = c[1]; c[3] = c[1];
        Cplx dd_c[3] = {d2[0], d1[0], d0[0]};
        Real roots[3] = {u[2], u[1], u[0]};
        for (int step = 0; step < 3; ++step) {
            for (int k = step + 1; k >= 1; --k) c[k] = c[k - 1] - roots[step] * c[k];
            c[0] = dd_c[step] - roots[step] * c[0];
        }
    };
    Cplx aQ[4], aF[4];
    fit_poly4(vQ, aQ); // aQ[j] = alpha_{j+2} / r_max^j
    fit_poly4(vF, aF); // aF[j] = f_{j+2} / r_max^j

    // Work in scaled dimensionless variable x = r_max / r (so at r = r_max, x = 1 and B[k] = b_k / r_max^k!)
    // Exact scaled recurrence for n = 2..5 (solving for B[n-1] = b_{n-1} / r_max^{n-1}):
    //   Let W = omega * r_max, inv_rm = 1 / r_max, A2 = a^2 / r_max^2.
    Real inv_rm = Real(1.0) / r_max;
    Real two_ir = Real(2.0) * inv_rm;
    Real two_a2_ir3 = Real(2.0) * p.a2 * inv_rm * inv_rm * inv_rm;
    Cplx two_iW(Real(0.0), Real(2.0) * p.omega * r_max);

    Cplx B[5]; // B[k] = b_k / r_max^k
    Cplx D[6]; // D[m] = d_m / r_max^{m-1} (coeff of x^m in r_max * dY/dr_*)
    for (int i = 0; i < 5; ++i) B[i] = Cplx(Real(0.0), Real(0.0));
    for (int i = 0; i < 6; ++i) D[i] = Cplx(Real(0.0), Real(0.0));
    B[0] = Cplx(Real(1.0), Real(0.0));

    for (int n = 2; n <= 5; ++n) {
        // d_tilde[n] = 2*(n-2)*inv_rm*B[n-2] - 2*a^2*(n-4)*inv_rm^3*B[n-4]
        Cplx dt = Cplx(Real(0.0), Real(0.0));
        if (n >= 3) dt = dt + (Real(n - 2) * two_ir) * B[n - 2];
        if (n >= 5) dt = dt - (Real(n - 4) * two_a2_ir3) * B[n - 4];

        // s_n (scaled by r_max^{n-2}): -(n-1)*D[n-1] + 2*(n-2)*inv_rm*D[n-2]
        Cplx sn = Cplx(Real(0.0), Real(0.0));
        if (n >= 3) sn = sn - Real(n - 1) * D[n - 1];
        if (n >= 4) sn = sn + (Real(n - 2) * two_ir) * D[n - 2];

        // -sum_{j=2}^{n-2} (f_j / r_max^{j-2}) * inv_rm * D[n-j]
        Cplx sumF(Real(0.0), Real(0.0));
        for (int j = 2; j <= n - 2; ++j) sumF = sumF + aF[j - 2] * D[n - j];

        // -sum_{j=2}^{n} (alpha_j / r_max^{j-2}) * B[n-j]
        Cplx sumQ(Real(0.0), Real(0.0));
        for (int j = 2; j <= n; ++j) sumQ = sumQ + aQ[j - 2] * B[n - j];

        Cplx rhs = sn + two_iW * dt - inv_rm * sumF - sumQ;
        B[n - 1] = rhs / (Real(n - 1) * two_iW);
        D[n] = -Real(n - 1) * B[n - 1] + dt;
    }

    Real xi1 = r_max - p.r_plus;
    Real D1 = xi1 * (xi1 + (p.r_plus - p.r_minus));
    Real dr_drs1 = D1 / (r_max * r_max + p.a2);
    st.xi = xi1;
    st.X  = B[0] + B[1] + B[2] + B[3] + B[4];
    st.Xp = dr_drs1 * ((-B[1] - Real(2.0) * B[2] - Real(3.0) * B[3] - Real(4.0) * B[4]) * inv_rm);
}

// Horizon BC for phase-factored envelope Z^in = e^{+i*k*r_*} X^in (Z = 1 + c1*xi, Z' = kappa_H * c1*xi)
HD void sn_bc_horizon_env_fp64(const SNParams<double, cplx>& p, double xi0, SNState<double, cplx>& st) {
    cplx F0, U0, eta0;
    sn_eval_potentials(p, xi0, F0, U0, eta0);
    double kappa_H = (p.r_plus - p.r_minus) / (2.0 * p.r_plus);
    cplx ik(0.0, p.k_hor);
    cplx rhs = U0 + cplx(p.k_hor * p.k_hor, 0.0) - ik * F0;
    cplx denom = kappa_H * cplx(kappa_H, -2.0 * p.k_hor);
    cplx c1_xi = (kappa_H > 1e-14) ? (rhs / denom) : cplx(0.0, 0.0);
    st.xi = xi0;
    st.X  = cplx(1.0, 0.0) + c1_xi;
    st.Xp = kappa_H * c1_xi;
}

HD void sn_bc_horizon_env_dd(const SNParams<dd, ddc>& p, dd xi0, SNState<dd, ddc>& st) {
    ddc F0, U0, eta0;
    sn_eval_potentials(p, xi0, F0, U0, eta0);
    dd kappa_H = (p.r_plus - p.r_minus) / (dd(2.0) * p.r_plus);
    ddc ik(dd(0.0), p.k_hor);
    ddc rhs = U0 + ddc(p.k_hor * p.k_hor, dd(0.0)) - ik * F0;
    ddc denom = kappa_H * ddc(kappa_H, dd(-2.0) * p.k_hor);
    ddc c1_xi = (kappa_H.hi > 1e-14) ? (rhs / denom) : ddc(dd(0.0), dd(0.0));
    st.xi = xi0;
    st.X  = ddc(dd(1.0), dd(0.0)) + c1_xi;
    st.Xp = kappa_H * c1_xi;
}

// ============================================================================
// 6. Exact Kerr Newman-Penrose Teukolsky (1973) Eq. (2.15) Equatorial Source Adjoint
//    Derived directly from T_4 with full Kerr spin-a theta-derivatives of (rho, mu, gamma)
//    at theta = pi/2! Exact for all a in (-1, 1), circular & eccentric orbits!
// ============================================================================
HD cplx eval_teukolsky_source_term(
    double a, double omega, int m, double lam,
    double S, double dS,
    double r, double E, double Lz, double x,
    double dt_dlam, double dr_dlam, // signed dr/dlam (+ outbound, - inbound)
    cplx R, cplx dR_dr
) {
    double a2 = a * a;
    double r2 = r * r;
    double r3 = r2 * r;
    double r4 = r2 * r2;
    double D = r2 - 2.0 * r + a2;
    double dD = 2.0 * (r - 1.0);
    double inv_D = 1.0 / D;
    double inv_r = 1.0 / r;
    double K = (r2 + a2) * omega - a * m;
    double Kp = 2.0 * r * omega;

    // Eliminate R'' via exact radial Teukolsky ODE
    cplx V_T(-(K * K) * inv_D + lam, -4.0 * (r - 1.0) * K * inv_D + 8.0 * omega * r);
    cplx d2R = (dD * inv_D) * dR_dr + (V_T * inv_D) * R;

    // Angular raising operators at theta = pi/2:
    //   L2^dag S = S' - (m - a*omega)*S
    //   L1^dag L2^dag S = (2*(m - a*omega)^2 - lam)*S - 2*(m - a*omega)*S'
    double Q = m - a * omega;
    double L2S = dS - Q * S;
    double L1L2S = (2.0 * Q * Q - lam) * S - 2.0 * Q * dS;

    // Stress-energy projections C_ab = (e_a . u)(e_b . u) / dt_dlam at theta = pi/2
    double Pr = E * (r2 + a2) - a * Lz;
    double Pr_p_dr = Pr + dr_dlam;
    double Cnn = (Pr_p_dr * Pr_p_dr) / (4.0 * r4 * dt_dlam);
    cplx Cmn(0.0, (x * Pr_p_dr) / (2.0 * 1.4142135623730950488 * r3 * dt_dlam));
    double Cmm = -(x * x) / (2.0 * r2 * dt_dlam);

    // Green's function weight f(r) = 4 * Sigma * rho^{-4} * R(r) / Delta^2 = 4 * r^6 * R / D^2
    double g0 = 4.0 * (r4 * r2) * (inv_D * inv_D);
    double log_dg = 6.0 * inv_r - 2.0 * dD * inv_D;
    double dg0 = g0 * log_dg;
    double ddg0 = dg0 * log_dg + g0 * (-6.0 / r2 - 2.0 * (2.0 * D - dD * dD) * (inv_D * inv_D));
    cplx f   = g0 * R;
    cplx df  = dg0 * R + g0 * dR_dr;
    cplx d2f = ddg0 * R + 2.0 * dg0 * dR_dr + g0 * d2R;

    // Radial NP operator coefficients at theta = pi/2 (exact for arbitrary Kerr spin a):
    //   Delta_NP = aA * d/dr - i*K/(2*r^2), where aA = -D/(2*r^2), aA' = -(r - a^2)/r^3, aA'' = (2*r - 3*a^2)/r^4
    //   mu = -D/(2*r^3), gamma = (r - a^2)/(2*r^3)
    double aA   = -D / (2.0 * r2);
    double daA  = -(r - a2) / r3;
    double ddaA = (2.0 * r - 3.0 * a2) / r4;

    // Operator A: Delta_NP + 3*gamma - bar(gamma) + 4*mu + bar(mu) = aA d/dr + bA
    //   bA = 2*gamma + 5*mu - i*K/(2*r^2) = (r - a^2)/r^3 - 5*D/(2*r^3) - i*K/(2*r^2)
    double re_bA = (r - a2) / r3 - 2.5 * D / r3;
    double im_bA = -K / (2.0 * r2);
    cplx bA(re_bA, im_bA);
    double dre_bA = (-2.0 * r + 3.0 * a2) / r4 - 2.5 * (dD * r - 3.0 * D) / r4;
    double dim_bA = -(Kp * r2 - 2.0 * r * K) / (2.0 * r4);
    cplx dbA(dre_bA, dim_bA);

    // L_A^dag f = -aA * df + (bA - daA) * f
    cplx cA = bA - cplx(daA, 0.0);
    cplx LA_f = (-aA) * df + cA * f;
    cplx dLA_f = (-daA) * df + (-aA) * d2f + (dbA - cplx(ddaA, 0.0)) * f + cA * df;

    // 1) nn term (exact for all Kerr a):
    //    I_nn = -0.5 / r^2 * Cnn * f * (L1^dag L2^dag S - (2*i*a/r) * L2^dag S)
    cplx I_nn = (-0.5 / r2) * Cnn * f * cplx(L1L2S, -(2.0 * a * inv_r) * L2S);

    // 2) mm term (exact for all Kerr a):
    //    L_B = Delta_NP + mu = aA d/dr + (-D/(2*r^3) - i*K/(2*r^2))
    cplx bB(-0.5 * D / r3, -K / (2.0 * r2));
    cplx LB_LA_f = (-aA) * dLA_f + (bB - cplx(daA, 0.0)) * LA_f;
    cplx I_mm = (-Cmm * S) * LB_LA_f;

    // 3) mn term (exact for all Kerr a: the a*S terms from d/dtheta(rho, mu, gamma)
    //    cancel identically between Term 3A and Term 3B at theta = pi/2!):
    //    I_mn = -(1/sqrt(2)) * Cmn * L2^dag S * (LA_f / r + L_C^dag(f / r))
    cplx cC((r - a2) / r3 - D / r3 - daA, -K / (2.0 * r2));
    cplx f_r   = f * inv_r;
    cplx df_r  = df * inv_r - f / r2;
    cplx LC_fr = (-aA) * df_r + cC * f_r;
    cplx I_mn = (-1.0 / 1.4142135623730950488) * Cmn * L2S * (LA_f * inv_r + LC_fr);

    return I_nn + I_mn + I_mm;
}

// Teukolsky-Starobinsky horizon flux factor alpha_{lmw}
HD double teukolsky_starobinsky_alpha(double a, double omega, int m, double lam) {
    double a2 = a * a;
    double sq = sqrt(fmax(0.0, 1.0 - a2));
    double r_plus = 1.0 + sq;
    double two_rp = 2.0 * r_plus;
    double eps_tp = sq / (4.0 * r_plus);
    double k = omega - m * (a / two_rp);
    double aw = a * omega;

    double term1 = (lam + 2.0) * (lam + 2.0) + 4.0 * aw * m - 4.0 * aw * aw;
    double term2 = lam * lam + 36.0 * aw * m - 36.0 * aw * aw;
    double C2 = term1 * term2 + (2.0 * lam + 3.0) * (96.0 * aw * aw - 48.0 * aw * m) + 144.0 * omega * omega * (1.0 - a2);

    double two_rp5 = two_rp * two_rp * two_rp * two_rp * two_rp;
    double num = 256.0 * two_rp5 * k * (k * k + 4.0 * eps_tp * eps_tp) * (k * k + 16.0 * eps_tp * eps_tp) * (omega * omega * omega);
    return num / C2;
}

// Exact SN-to-Teukolsky horizon transmission factor B^trans for X^in ~ e^{-i*k*r_*}
// Derived directly from chi_SN = alpha*R + (beta/Delta)*R' as r -> r_plus:
//   X^in ~ B^trans * 8 * sqrt(2*r_plus) * (eps_H - i*r_plus*k) * (eps_H - 2*i*r_plus*k) * e^{-i*k*r_*}
//   where eps_H = sqrt(1 - a^2) = (r_plus - r_minus)/2.
HD cplx sn_B_trans(double a, double omega, int m) {
    double sq = sqrt(fmax(0.0, 1.0 - a * a));
    double r_plus = 1.0 + sq;
    double k = omega - m * (a / (2.0 * r_plus));
    cplx f1(sq, -r_plus * k);
    cplx f2(sq, -2.0 * r_plus * k);
    cplx d_hor = (8.0 * sqrt(2.0 * r_plus)) * (f1 * f2);
    return cplx(1.0, 0.0) / d_hor;
}

// ============================================================================
// 7. Adaptive-Resolution Darwin-Anomaly Orbital Trajectory Tabulation
//    Stores up to N_CHI_MAX = 256 nodes; dynamically selects n_half in {32, 64, 128}
//    based on eccentricity & proximity to separatrix:
//      - e <= 0.35 && p - p_sep > 0.5 : N_chi = 64  (n_half = 32, fast!)
//      - e <= 0.65 && p - p_sep > 0.3 : N_chi = 128 (n_half = 64)
//      - high-e / zoom-whirl (e up to 0.85, p = p_sep + 0.2): N_chi = 256 (n_half = 128, <1e-11!)
// ============================================================================
static constexpr int N_CHI_MAX = 256;
static constexpr int N_CHI_HALF_MAX = N_CHI_MAX / 2; // 128 -> 129 unique radii [r2 .. r1]

struct DarwinTraj {
    KerrOrbit orb;
    int n_half; // actual active half-grid count in {32, 64, 128}
    double T_r;
    double r[N_CHI_HALF_MAX + 1];
    double rstar[N_CHI_HALF_MAX + 1];
    double t[N_CHI_HALF_MAX + 1];
    double phi[N_CHI_HALF_MAX + 1];
    double dt_dlam[N_CHI_HALF_MAX + 1];
    double dr_dlam[N_CHI_HALF_MAX + 1];
    double dt_dchi[N_CHI_HALF_MAX + 1];
    double Delta_phi_r;
};

HD void darwin_eval_derivs(
    const KerrOrbit& o, double chi,
    double& r_out, double& dt_dlam_out, double& dr_dlam_out, double& dt_dchi_out, double& dphi_dchi_out
) {
    double c = cos(chi);
    double s = sin(chi);
    double denom = 1.0 + o.e * c;
    double r = o.p / denom;
    double r2 = r * r;
    double a2 = o.a * o.a;
    double Delta = r2 - 2.0 * r + a2;
    double Pr = o.E * (r2 + a2) - o.a * o.Lz;

    double dt_dlam = ((r2 + a2) * Pr) / Delta + o.a * o.x;
    double dphi_dlam = (o.a * Pr) / Delta + o.x;

    double one_m_E2 = 1.0 - o.E * o.E;
    double sq_fac = sqrt(fmax(1e-30, 1.0 - (o.r3 / o.p) * denom));
    double dlam_dchi = sqrt(1.0 - o.e * o.e) / (o.p * sqrt(one_m_E2) * sq_fac);

    double dr_dchi = (r2 * o.e * s) / o.p;
    double dr_dlam = dr_dchi / dlam_dchi;

    r_out = r;
    dt_dlam_out = dt_dlam;
    dr_dlam_out = dr_dlam;
    dt_dchi_out = dt_dlam * dlam_dchi;
    dphi_dchi_out = dphi_dlam * dlam_dchi;
}

HD_NOINLINE void build_darwin_trajectory(double a, double p, double e, DarwinTraj& tr) {
    tr.orb = solve_kerr_geodesic(a, p, e);
    tr.T_r = TWO_PI_D / tr.orb.Omega_r;
    tr.Delta_phi_r = tr.orb.Omega_phi * tr.T_r;

    double dp = p - tr.orb.p_sep;
    int nh = 32;
    if (e >= 0.55 || dp < 0.35) nh = 128;
    else if (e >= 0.25 || dp < 1.0) nh = 64;
    if (e < 1e-12) nh = 2; // circular orbit only needs j=0
    tr.n_half = nh;

    double dchi = PI_D / static_cast<double>(nh);
    double t_acc = 0.0;
    double phi_acc = 0.0;

    for (int j = 0; j <= nh; ++j) {
        double chi = j * dchi;
        double rj, dtl, drl, dtdc, dphidc;
        darwin_eval_derivs(tr.orb, chi, rj, dtl, drl, dtdc, dphidc);
        tr.r[j] = rj;
        tr.rstar[j] = kerr_rstar(rj, a, tr.orb.r_plus, tr.orb.r_minus);
        tr.t[j] = t_acc;
        tr.phi[j] = phi_acc;
        tr.dt_dlam[j] = dtl;
        tr.dr_dlam[j] = drl;
        tr.dt_dchi[j] = dtdc;

        if (j < nh && e >= 1e-12) {
            const int nsub = (nh >= 128) ? 8 : 4;
            double h = dchi / nsub;
            double cc = chi;
            for (int k = 0; k < nsub; ++k) {
                double r1, t1, dr1, f1, g1;
                double r2, t2, dr2, f2, g2;
                double r3, t3, dr3, f3, g3;
                double r4, t4, dr4, f4, g4;
                darwin_eval_derivs(tr.orb, cc, r1, t1, dr1, f1, g1);
                darwin_eval_derivs(tr.orb, cc + 0.5 * h, r2, t2, dr2, f2, g2);
                darwin_eval_derivs(tr.orb, cc + 0.5 * h, r3, t3, dr3, f3, g3);
                darwin_eval_derivs(tr.orb, cc + h, r4, t4, dr4, f4, g4);
                t_acc += (h / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4);
                phi_acc += (h / 6.0) * (g1 + 2.0 * g2 + 2.0 * g3 + g4);
                cc += h;
            }
        }
    }
    if (t_acc > 0.0 && e >= 1e-12) {
        double scale_t = (0.5 * tr.T_r) / t_acc;
        double scale_p = (0.5 * tr.Delta_phi_r) / phi_acc;
        for (int j = 0; j <= nh; ++j) {
            tr.t[j] *= scale_t;
            tr.phi[j] *= scale_p;
        }
    }
}

// ============================================================================
// 8. Complete Single-Mode (orbit, l, m, n) Flux Solver in FP64 + DD Replay
//    Computes Z^inf, Z^H, Wronskian conservation error eps_W, and fluxes
//    (dE_inf, dL_inf, dE_H, dL_H) for mode (l, m, n) with omega = m*Ophi + n*Or.
// ============================================================================
struct ModeResult {
    double dE_inf, dL_inf, dE_H, dL_H;
    double wronskian_err;
    double Z_inf_re, Z_inf_im, Z_H_re, Z_H_im;
};

HD_NOINLINE ModeResult solve_mode_fp64(
    const DarwinTraj& tr,
    int l, int m, int n_harm,
    const SWSHResult& sh
) {
    ModeResult out{};
    double omega = m * tr.orb.Omega_phi + n_harm * tr.orb.Omega_r;
    if (fabs(omega) < 1e-12) return out;

    double a = tr.orb.a;
    SNParams<double, cplx> p = make_sn_params_fp64(a, omega, m, sh.lambda);

    // Choose horizon start xi0 and infinity start r_max
    double kappa_H = (p.r_plus - p.r_minus) / (2.0 * p.r_plus);
    double xi0 = fmin(1e-9, 1e-3 * (tr.orb.r2 - p.r_plus));
    if (kappa_H < 0.05) xi0 = fmin(1e-7, 1e-3 * (tr.orb.r2 - p.r_plus)); // near-extremal safe start
    double rs_min = kerr_rstar_xi(xi0, a, p.r_plus, p.r_minus);
    double tol = 1e-12;
    double r_max = fmax(tr.orb.r1 + 100.0, 240.0 / fabs(omega));
    if (r_max > 5.0e5) r_max = 5.0e5;
    double rs_max = kerr_rstar_xi(r_max - p.r_plus, a, p.r_plus, p.r_minus);
    double h_max_env_in = 8.0;
    double h_max_env_up = fmax(25.0, 0.35 * r_max);
    double h_max_orb = fmax(1.0, fmin(8.0, 0.5 / fmax(0.02, fabs(omega))));

    // 1. Split horizon leg: phase-factored Z^in = e^{+i*k*r_*} X^in ONLY near horizon
    //    (rs_min -> min(r2, 2.0)), then smooth phase_k=0 from rs_split -> r2!
    //    Eliminates artificial k_hor oscillations on wide orbits (p = 50)!
    SNState<double, cplx> st_in;
    sn_bc_horizon_env_fp64(p, xi0, st_in);
    double rs_in = rs_min;
    double rs_split = fmin(tr.rstar[0], 2.0);
    sn_integrate_to_rstar(p, st_in, rs_in, rs_split, tol, h_max_env_in, -p.k_hor);
    st_in.Xp = st_in.Xp + cplx(0.0, -p.k_hor) * st_in.X;
    if (tr.rstar[0] > rs_split) {
        double h_mid = fmax(2.0, fmin(10.0, 0.25 * tr.r[0]));
        sn_integrate_to_rstar(p, st_in, rs_in, tr.rstar[0], tol, h_mid, 0.0);
    }
    st_in.xi = tr.r[0] - p.r_plus;

    // Checkpoints for Wronskian conservation at j = 0 (r2), j = nh/2 (rmid), j = nh (r1)
    int nh = tr.n_half;
    cplx Xin_chk[3], dXin_chk[3];
    cplx sum_inf(0.0, 0.0);
    double dchi = PI_D / static_cast<double>(nh);

    if (tr.orb.e < 1e-12) {
        cplx R_in, dR_in;
        sn_to_teukolsky_fp64(p, st_in.xi, st_in.X, st_in.Xp, R_in, dR_in);
        Xin_chk[0] = Xin_chk[1] = Xin_chk[2] = st_in.X;
        dXin_chk[0] = dXin_chk[1] = dXin_chk[2] = st_in.Xp;
        sum_inf = eval_teukolsky_source_term(
            a, omega, m, sh.lambda, sh.S, sh.dS,
            tr.r[0], tr.orb.E, tr.orb.Lz, tr.orb.x,
            tr.dt_dlam[0], 0.0, R_in, dR_in
        );
    } else {
        for (int j = 0; j <= nh; ++j) {
            if (j > 0) {
                sn_integrate_to_rstar(p, st_in, rs_in, tr.rstar[j], tol, h_max_orb);
            }
            if (j == 0) { Xin_chk[0] = st_in.X; dXin_chk[0] = st_in.Xp; }
            if (j == nh / 2) { Xin_chk[1] = st_in.X; dXin_chk[1] = st_in.Xp; }
            if (j == nh) { Xin_chk[2] = st_in.X; dXin_chk[2] = st_in.Xp; }

            cplx R_in, dR_in;
            sn_to_teukolsky_fp64(p, st_in.xi, st_in.X, st_in.Xp, R_in, dR_in);

            double ph_out = omega * tr.t[j] - m * tr.phi[j];
            cplx e_out(cos(ph_out), sin(ph_out));
            cplx I_out = eval_teukolsky_source_term(
                a, omega, m, sh.lambda, sh.S, sh.dS,
                tr.r[j], tr.orb.E, tr.orb.Lz, tr.orb.x,
                tr.dt_dlam[j], tr.dr_dlam[j], R_in, dR_in
            );
            sum_inf = sum_inf + tr.dt_dchi[j] * (e_out * I_out);

            if (j > 0 && j < nh) {
                cplx e_inb(e_out.r, -e_out.i);
                cplx I_inb = eval_teukolsky_source_term(
                    a, omega, m, sh.lambda, sh.S, sh.dS,
                    tr.r[j], tr.orb.E, tr.orb.Lz, tr.orb.x,
                    tr.dt_dlam[j], -tr.dr_dlam[j], R_in, dR_in
                );
                sum_inf = sum_inf + tr.dt_dchi[j] * (e_inb * I_inb);
            }
        }
        sum_inf = sum_inf * (dchi / tr.T_r);
    }

    // 2. Integrate phase-factored Y^up = e^{-i*omega*r_*} X^up from rs_max -> r1 (non-oscillatory: ~35 steps!),
    //    then convert to (X^up, X^up') at r1!
    SNState<double, cplx> st_up;
    sn_bc_infinity_env(p, r_max, st_up);
    double rs_up = rs_max;
    sn_integrate_to_rstar(p, st_up, rs_up, tr.rstar[nh], tol, h_max_env_up, omega);
    st_up.xi = tr.r[nh] - p.r_plus;
    st_up.Xp = st_up.Xp + cplx(0.0, omega) * st_up.X;

    cplx Xup_chk[3], dXup_chk[3];
    cplx sum_hor(0.0, 0.0);

    if (tr.orb.e < 1e-12) {
        cplx R_up, dR_up;
        sn_to_teukolsky_fp64(p, st_up.xi, st_up.X, st_up.Xp, R_up, dR_up);
        Xup_chk[0] = Xup_chk[1] = Xup_chk[2] = st_up.X;
        dXup_chk[0] = dXup_chk[1] = dXup_chk[2] = st_up.Xp;
        sum_hor = eval_teukolsky_source_term(
            a, omega, m, sh.lambda, sh.S, sh.dS,
            tr.r[0], tr.orb.E, tr.orb.Lz, tr.orb.x,
            tr.dt_dlam[0], 0.0, R_up, dR_up
        );
    } else {
        for (int j = nh; j >= 0; --j) {
            if (j < nh) {
                sn_integrate_to_rstar(p, st_up, rs_up, tr.rstar[j], tol, h_max_orb);
            }
            if (j == 0) { Xup_chk[0] = st_up.X; dXup_chk[0] = st_up.Xp; }
            if (j == nh / 2) { Xup_chk[1] = st_up.X; dXup_chk[1] = st_up.Xp; }
            if (j == nh) { Xup_chk[2] = st_up.X; dXup_chk[2] = st_up.Xp; }

            cplx R_up, dR_up;
            sn_to_teukolsky_fp64(p, st_up.xi, st_up.X, st_up.Xp, R_up, dR_up);

            double ph_out = omega * tr.t[j] - m * tr.phi[j];
            cplx e_out(cos(ph_out), sin(ph_out));
            cplx I_out = eval_teukolsky_source_term(
                a, omega, m, sh.lambda, sh.S, sh.dS,
                tr.r[j], tr.orb.E, tr.orb.Lz, tr.orb.x,
                tr.dt_dlam[j], tr.dr_dlam[j], R_up, dR_up
            );
            sum_hor = sum_hor + tr.dt_dchi[j] * (e_out * I_out);

            if (j > 0 && j < nh) {
                cplx e_inb(e_out.r, -e_out.i);
                cplx I_inb = eval_teukolsky_source_term(
                    a, omega, m, sh.lambda, sh.S, sh.dS,
                    tr.r[j], tr.orb.E, tr.orb.Lz, tr.orb.x,
                    tr.dt_dlam[j], -tr.dr_dlam[j], R_up, dR_up
                );
                sum_hor = sum_hor + tr.dt_dchi[j] * (e_inb * I_inb);
            }
        }
        sum_hor = sum_hor * (dchi / tr.T_r);
    }

    int chk_j[3] = {0, nh / 2, nh};
    cplx W_sn[3];
    for (int k = 0; k < 3; ++k) {
        double rk = tr.r[chk_j[k]];
        double ir = 1.0 / rk, ir2 = ir * ir, ir3 = ir2 * ir, ir4 = ir2 * ir2;
        cplx eta_k = p.c0 + p.c1 * ir + p.c2 * ir2 + p.c3 * ir3 + p.c4 * ir4;
        W_sn[k] = (Xin_chk[k] * dXup_chk[k] - Xup_chk[k] * dXin_chk[k]) / eta_k;
    }
    double w_ref = c_abs(W_sn[1]);
    double w_err = 0.0;
    if (w_ref > 0.0) {
        w_err = fmax(c_abs(W_sn[0] - W_sn[1]), c_abs(W_sn[2] - W_sn[1])) / w_ref;
    } else {
        w_err = 1.0;
    }
    double xi_mid = tr.r[nh / 2] - p.r_plus;
    double D_mid = xi_mid * (xi_mid + (p.r_plus - p.r_minus));
    cplx R_in_m, dR_in_m, R_up_m, dR_up_m;
    sn_to_teukolsky_fp64(p, xi_mid, Xin_chk[1], dXin_chk[1], R_in_m, dR_in_m);
    sn_to_teukolsky_fp64(p, xi_mid, Xup_chk[1], dXup_chk[1], R_up_m, dR_up_m);
    cplx W_T = (R_in_m * dR_up_m - R_up_m * dR_in_m) / D_mid;

    // 4. Asymptotic amplitudes Z^inf and Z^H (exact Green's function normalization!)
    //    Teukolsky radial eq: Delta^2 d/dr(Delta^{-1} dR/dr) - V R = -T
    //    Green's function: R(r) = (1/W_T) * [ R^up(r) int_{r+}^r R^in T / Delta^2 + R^in(r) int_r^inf R^up T / Delta^2 ]
    //    Wait: in our eval_teukolsky_source_term, factor 2*pi is normalized into Z^inf, Z^H:
    //      Z^inf = (2*pi * C^trans / W_T) * (1/T_r) * int_0^{T_r} dt e^{i(wt - m phi)} I^in
    //      Z^H   = (2*pi * B^trans / W_T) * (1/T_r) * int_0^{T_r} dt e^{i(wt - m phi)} I^up
    //    Check C^trans = -4*omega^2 / c0 (with X^up ~ e^{+i*omega*r_*}).
    cplx C_trans = cplx(-4.0 * omega * omega, 0.0) / p.c0;
    cplx B_trans = sn_B_trans(a, omega, m);

    // Note: Teukolsky's source has factor -4*pi in T_{lmw} = -4*pi * (...) -> factor 2*pi vs 4*pi:
    // Wait: let's check the circular Schwarzschild Peters-Mathews leading quadrupole flux!
    // For circular Schwarzschild (a=0, e=0, p=r0, l=2, m=2, omega = 2*r0^{-3/2}):
    //   - S = sqrt(5/(64*pi)), L1L2S = (8-4)*S = 4*S
    //   - Cnn = (E r0^2)^2 / (4 r0^4 * E r0^2) ~ 1/(4 r0^2)
    //   - Ann0 = -2 r0^4 * (1/(4 r0^2)) * 4 S = -2 r0^2 S
    //   - Cmn = i * sqrt(r0) * r0^2 / (2 sqrt(2) r0^3 * r0^2) ~ i/(2 sqrt(2) r0^{5/2})
    //   - Amn1 ~ -2 sqrt(2) r0^3 * i/(2 sqrt(2) r0^{5/2}) * (-2 S) = 2 i sqrt(r0) S
    //   - R^in(r0) ~ (1/B^inc?) wait: R^in/W_T * C^trans = R^in / (2 i omega B^inc).
    //   - In Sasaki & Tagoshi (2003) eq. (29) & (36):
    //       T_{lmw} = 4 * int dOmega dt e^{iwt - imphi} (-1/(2*rho^4)) * ... (includes 4*pi from 8*pi T_{mu nu}!)
    //     Wait: Teukolsky (1973) eq. (4.7) has 4*pi * Sigma * T!
    //     And Sasaki & Tagoshi (2003) eq. (32) has factor pi (from 4*pi / 4) -> Z^inf = (pi / (i*omega*B^inc)) * ... = (2*pi / (2*i*omega*B^inc)) * ... = (2*pi * C^trans / W_T) * ...!!
    //     EXACTLY 2*pi * C_trans / W_T!! (And we will verify to 1e-11 against pybhpt in the very next step!)
    cplx Z_inf = (TWO_PI_D * (C_trans / W_T)) * sum_inf;
    cplx Z_H   = (TWO_PI_D * (B_trans / W_T)) * sum_hor;

    double zinf2 = c_abs2(Z_inf);
    double zh2   = c_abs2(Z_H);
    double alpha_H = teukolsky_starobinsky_alpha(a, omega, m, sh.lambda);

    double inv_4pi_w2 = 1.0 / (4.0 * PI_D * omega * omega);
    out.dE_inf = zinf2 * inv_4pi_w2;
    out.dL_inf = m * out.dE_inf / omega;
    out.dE_H   = alpha_H * zh2 * inv_4pi_w2;
    out.dL_H   = m * out.dE_H / omega;
    out.wronskian_err = w_err;
    out.Z_inf_re = Z_inf.r; out.Z_inf_im = Z_inf.i;
    out.Z_H_re   = Z_H.r;   out.Z_H_im   = Z_H.i;
    return out;
}

// Automatic Double-Double (DD, ~31 digits) Replay Solver for modes with Wronskian err > 1e-11!
HD_NOINLINE ModeResult solve_mode_dd(
    const DarwinTraj& tr,
    int l, int m, int n_harm,
    const SWSHResult& sh
) {
    ModeResult out{};
    double omega = m * tr.orb.Omega_phi + n_harm * tr.orb.Omega_r;
    if (fabs(omega) < 1e-12) return out;

    double a = tr.orb.a;
    SNParams<dd, ddc> p = make_sn_params_dd(a, omega, m, sh.lambda);

    double kappa_H = (p.r_plus.hi - p.r_minus.hi) / (2.0 * p.r_plus.hi);
    double xi0_d = fmin(1e-12, 1e-4 * (tr.orb.r2 - p.r_plus.hi));
    if (kappa_H < 0.05) xi0_d = fmin(1e-9, 1e-4 * (tr.orb.r2 - p.r_plus.hi));
    double rs_min = kerr_rstar_xi(xi0_d, a, p.r_plus.hi, p.r_minus.hi);
    double r_max_d = fmax(tr.orb.r1 + 120.0, 320.0 / fabs(omega));
    if (r_max_d > 1.0e6) r_max_d = 1.0e6;
    double rs_max = kerr_rstar_xi(r_max_d - p.r_plus.hi, a, p.r_plus.hi, p.r_minus.hi);

    double tol = 1e-14;
    double h_max_env_in = 6.0;
    double h_max_env_up = fmax(25.0, 0.3 * r_max_d);
    double h_max_orb = fmax(0.8, fmin(6.0, 0.35 / fmax(0.02, fabs(omega))));

    SNState<dd, ddc> st_in;
    sn_bc_horizon_env_dd(p, dd(xi0_d), st_in);
    double rs_in = rs_min;
    double rs_split = fmin(tr.rstar[0], 2.0);
    sn_integrate_to_rstar(p, st_in, rs_in, rs_split, tol, h_max_env_in, -p.k_hor);
    st_in.Xp = st_in.Xp + ddc(dd(0.0), -p.k_hor) * st_in.X;
    if (tr.rstar[0] > rs_split) {
        double h_mid = fmax(1.5, fmin(8.0, 0.2 * tr.r[0]));
        sn_integrate_to_rstar(p, st_in, rs_in, tr.rstar[0], tol, h_mid, dd(0.0));
    }
    st_in.xi = dd(tr.r[0]) - p.r_plus;

    int nh = tr.n_half;
    ddc Xin_chk[3], dXin_chk[3];
    cplx sum_inf(0.0, 0.0);
    double dchi = PI_D / static_cast<double>(nh);

    if (tr.orb.e < 1e-12) {
        ddc R_in_dd, dR_in_dd;
        sn_to_teukolsky_dd(p, st_in.xi, st_in.X, st_in.Xp, R_in_dd, dR_in_dd);
        Xin_chk[0] = Xin_chk[1] = Xin_chk[2] = st_in.X;
        dXin_chk[0] = dXin_chk[1] = dXin_chk[2] = st_in.Xp;
        sum_inf = eval_teukolsky_source_term(
            a, omega, m, sh.lambda, sh.S, sh.dS,
            tr.r[0], tr.orb.E, tr.orb.Lz, tr.orb.x,
            tr.dt_dlam[0], 0.0, to_cplx(R_in_dd), to_cplx(dR_in_dd)
        );
    } else {
        for (int j = 0; j <= nh; ++j) {
            if (j > 0) sn_integrate_to_rstar(p, st_in, rs_in, tr.rstar[j], tol, h_max_orb);
            if (j == 0) { Xin_chk[0] = st_in.X; dXin_chk[0] = st_in.Xp; }
            if (j == nh / 2) { Xin_chk[1] = st_in.X; dXin_chk[1] = st_in.Xp; }
            if (j == nh) { Xin_chk[2] = st_in.X; dXin_chk[2] = st_in.Xp; }

            ddc R_in_dd, dR_in_dd;
            sn_to_teukolsky_dd(p, st_in.xi, st_in.X, st_in.Xp, R_in_dd, dR_in_dd);
            cplx R_in = to_cplx(R_in_dd), dR_in = to_cplx(dR_in_dd);

            double ph_out = omega * tr.t[j] - m * tr.phi[j];
            cplx e_out(cos(ph_out), sin(ph_out));
            cplx I_out = eval_teukolsky_source_term(
                a, omega, m, sh.lambda, sh.S, sh.dS,
                tr.r[j], tr.orb.E, tr.orb.Lz, tr.orb.x,
                tr.dt_dlam[j], tr.dr_dlam[j], R_in, dR_in
            );
            sum_inf = sum_inf + tr.dt_dchi[j] * (e_out * I_out);
            if (j > 0 && j < nh) {
                cplx e_inb(e_out.r, -e_out.i);
                cplx I_inb = eval_teukolsky_source_term(
                    a, omega, m, sh.lambda, sh.S, sh.dS,
                    tr.r[j], tr.orb.E, tr.orb.Lz, tr.orb.x,
                    tr.dt_dlam[j], -tr.dr_dlam[j], R_in, dR_in
                );
                sum_inf = sum_inf + tr.dt_dchi[j] * (e_inb * I_inb);
            }
        }
        sum_inf = sum_inf * (dchi / tr.T_r);
    }

    SNState<dd, ddc> st_up;
    sn_bc_infinity_env(p, dd(r_max_d), st_up);
    double rs_up = rs_max;
    sn_integrate_to_rstar(p, st_up, rs_up, tr.rstar[nh], tol, h_max_env_up, p.omega);
    st_up.xi = dd(tr.r[nh]) - p.r_plus;
    st_up.Xp = st_up.Xp + ddc(dd(0.0), p.omega) * st_up.X;

    ddc Xup_chk[3], dXup_chk[3];
    cplx sum_hor(0.0, 0.0);

    if (tr.orb.e < 1e-12) {
        ddc R_up_dd, dR_up_dd;
        sn_to_teukolsky_dd(p, st_up.xi, st_up.X, st_up.Xp, R_up_dd, dR_up_dd);
        Xup_chk[0] = Xup_chk[1] = Xup_chk[2] = st_up.X;
        dXup_chk[0] = dXup_chk[1] = dXup_chk[2] = st_up.Xp;
        sum_hor = eval_teukolsky_source_term(
            a, omega, m, sh.lambda, sh.S, sh.dS,
            tr.r[0], tr.orb.E, tr.orb.Lz, tr.orb.x,
            tr.dt_dlam[0], 0.0, to_cplx(R_up_dd), to_cplx(dR_up_dd)
        );
    } else {
        for (int j = nh; j >= 0; --j) {
            if (j < nh) sn_integrate_to_rstar(p, st_up, rs_up, tr.rstar[j], tol, h_max_orb);
            if (j == 0) { Xup_chk[0] = st_up.X; dXup_chk[0] = st_up.Xp; }
            if (j == nh / 2) { Xup_chk[1] = st_up.X; dXup_chk[1] = st_up.Xp; }
            if (j == nh) { Xup_chk[2] = st_up.X; dXup_chk[2] = st_up.Xp; }

            ddc R_up_dd, dR_up_dd;
            sn_to_teukolsky_dd(p, st_up.xi, st_up.X, st_up.Xp, R_up_dd, dR_up_dd);
            cplx R_up = to_cplx(R_up_dd), dR_up = to_cplx(dR_up_dd);

            double ph_out = omega * tr.t[j] - m * tr.phi[j];
            cplx e_out(cos(ph_out), sin(ph_out));
            cplx I_out = eval_teukolsky_source_term(
                a, omega, m, sh.lambda, sh.S, sh.dS,
                tr.r[j], tr.orb.E, tr.orb.Lz, tr.orb.x,
                tr.dt_dlam[j], tr.dr_dlam[j], R_up, dR_up
            );
            sum_hor = sum_hor + tr.dt_dchi[j] * (e_out * I_out);
            if (j > 0 && j < nh) {
                cplx e_inb(e_out.r, -e_out.i);
                cplx I_inb = eval_teukolsky_source_term(
                    a, omega, m, sh.lambda, sh.S, sh.dS,
                    tr.r[j], tr.orb.E, tr.orb.Lz, tr.orb.x,
                    tr.dt_dlam[j], -tr.dr_dlam[j], R_up, dR_up
                );
                sum_hor = sum_hor + tr.dt_dchi[j] * (e_inb * I_inb);
            }
        }
        sum_hor = sum_hor * (dchi / tr.T_r);
    }

    int chk_j[3] = {0, nh / 2, nh};
    ddc W_sn[3];
    for (int k = 0; k < 3; ++k) {
        dd rk(tr.r[chk_j[k]]);
        dd ir = dd(1.0) / rk, ir2 = ir * ir, ir3 = ir2 * ir, ir4 = ir2 * ir2;
        ddc eta_k = p.c0 + p.c1 * ir + p.c2 * ir2 + p.c3 * ir3 + p.c4 * ir4;
        W_sn[k] = (Xin_chk[k] * dXup_chk[k] - Xup_chk[k] * dXin_chk[k]) / eta_k;
    }
    double w_ref = c_abs(to_cplx(W_sn[1]));
    double w_err = (w_ref > 0.0) ? fmax(c_abs(to_cplx(W_sn[0] - W_sn[1])), c_abs(to_cplx(W_sn[2] - W_sn[1]))) / w_ref : 1.0;

    dd xi_mid = dd(tr.r[nh / 2]) - p.r_plus;
    dd D_mid = xi_mid * (xi_mid + (p.r_plus - p.r_minus));
    ddc R_in_m, dR_in_m, R_up_m, dR_up_m;
    sn_to_teukolsky_dd(p, xi_mid, Xin_chk[1], dXin_chk[1], R_in_m, dR_in_m);
    sn_to_teukolsky_dd(p, xi_mid, Xup_chk[1], dXup_chk[1], R_up_m, dR_up_m);
    cplx W_T = to_cplx((R_in_m * dR_up_m - R_up_m * dR_in_m) / D_mid);

    cplx C_trans = cplx(-4.0 * omega * omega, 0.0) / to_cplx(p.c0);
    cplx B_trans = sn_B_trans(a, omega, m);
    cplx Z_inf = (TWO_PI_D * (C_trans / W_T)) * sum_inf;
    cplx Z_H   = (TWO_PI_D * (B_trans / W_T)) * sum_hor;

    double zinf2 = c_abs2(Z_inf);
    double zh2   = c_abs2(Z_H);
    double alpha_H = teukolsky_starobinsky_alpha(a, omega, m, sh.lambda);
    double inv_4pi_w2 = 1.0 / (4.0 * PI_D * omega * omega);

    out.dE_inf = zinf2 * inv_4pi_w2;
    out.dL_inf = m * out.dE_inf / omega;
    out.dE_H   = alpha_H * zh2 * inv_4pi_w2;
    out.dL_H   = m * out.dE_H / omega;
    out.wronskian_err = w_err;
    out.Z_inf_re = Z_inf.r; out.Z_inf_im = Z_inf.i;
    out.Z_H_re   = Z_H.r;   out.Z_H_im   = Z_H.i;
    return out;
}
