#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define SERSIC_HD __host__ __device__ __forceinline__
#else
#define SERSIC_HD inline
#endif

namespace sersic_batch {

SERSIC_HD bool is_finite_d(double v) {
#ifdef __CUDA_ARCH__
    return isfinite(v);
#else
    return std::isfinite(v);
#endif
}

SERSIC_HD bool is_finite_f(float v) {
#ifdef __CUDA_ARCH__
    return isfinite(v);
#else
    return std::isfinite(v);
#endif
}

static constexpr double kEpsR2 = 1e-24;
static constexpr double kPi = 3.141592653589793238462643383279502884;
static constexpr int kNParams = 7;
static constexpr int kNHess = 28; // upper triangle of 7x7

// Parameter ordering:
//   0: x0    (pixel coordinate, 0-indexed)
//   1: y0    (pixel coordinate, 0-indexed)
//   2: I_e   (surface brightness at R_e)
//   3: R_e   (effective radius in pixels)
//   4: n     (Sersic index)
//   5: q     (axis ratio b/a)
//   6: theta (position angle in radians, major axis from +x toward +y)

SERSIC_HD double digamma_fp64(double x) {
    double res = 0.0;
    while (x < 12.0) {
        res -= 1.0 / x;
        x += 1.0;
    }
    double inv_x = 1.0 / x;
    double inv_x2 = inv_x * inv_x;
    res += log(x) - 0.5 * inv_x
        - inv_x2 * (1.0 / 12.0
        - inv_x2 * (1.0 / 120.0
        - inv_x2 * (1.0 / 252.0
        - inv_x2 * (1.0 / 240.0
        - inv_x2 * (1.0 / 132.0
        - inv_x2 * (691.0 / 32760.0
        - inv_x2 * (1.0 / 12.0)))))));
    return res;
}

SERSIC_HD void sersic_bn_and_deriv_fp64(double n, double &b_out, double &db_out) {
    const double a = 2.0 * n;
    const double inv_n = 1.0 / n;
    const double inv_n2 = inv_n * inv_n;
    double b = 2.0 * n - 1.0 / 3.0
        + (4.0 / 405.0) * inv_n
        + (46.0 / 25515.0) * inv_n2
        + (131.0 / 1148175.0) * inv_n2 * inv_n
        - (2194697.0 / 30690717750.0) * inv_n2 * inv_n2;
    if (b < 0.02) b = 0.02;

    const double lgamma_ap1 = lgamma(a + 1.0);

    // Halley refinement for P(a, b) = 0.5 to full FP64 machine precision
    for (int iter = 0; iter < 12; ++iter) {
        double term = 1.0;
        double S = 1.0;
        for (int k = 1; k < 200; ++k) {
            term *= b / (a + static_cast<double>(k));
            S += term;
            if (term <= 1e-17 * S) break;
        }
        double pref = exp(a * log(b) - b - lgamma_ap1);
        double P = pref * S;
        double dP_db = pref * (a / b);
        double f = P - 0.5;
        double dN = f / dP_db;
        double ratio_dd = (a - 1.0) / b - 1.0;
        double denom = 1.0 - 0.5 * dN * ratio_dd;
        double step = (fabs(denom) > 0.1) ? (dN / denom) : dN;
        double b_new = b - step;
        if (b_new <= 1e-12) b_new = 0.5 * b;
        b = b_new;
        if (fabs(step) <= 1e-16 * fabs(b)) break;
    }

    // Exact analytic derivative db/dn via implicit differentiation of P(2n, b) = 0.5
    double term = 1.0;
    double S = 1.0;
    double H = 0.0;
    double dS_da = 0.0;
    for (int k = 1; k < 200; ++k) {
        double dk = a + static_cast<double>(k);
        term *= b / dk;
        H += 1.0 / dk;
        S += term;
        dS_da -= term * H;
        if (term <= 1e-17 * S) break;
    }
    double psi_ap1 = digamma_fp64(a + 1.0);
    b_out = b;
    db_out = -(2.0 * b / a) * ((log(b) - psi_ap1) * S + dS_da);
}

struct SersicPrecompFP64 {
    double x0, y0, Ie, Re, n, q, theta;
    double c, s, inv_q2, inv_q, inv_Re, inv_n, bn, dbn;
};

SERSIC_HD SersicPrecompFP64 make_precomp_fp64(const double p[7]) {
    SersicPrecompFP64 pr;
    pr.x0 = p[0];
    pr.y0 = p[1];
    pr.Ie = p[2];
    pr.Re = p[3];
    pr.n = p[4];
    pr.q = p[5];
    pr.theta = p[6];
    pr.c = cos(pr.theta);
    pr.s = sin(pr.theta);
    pr.inv_q = 1.0 / pr.q;
    pr.inv_q2 = pr.inv_q * pr.inv_q;
    pr.inv_Re = 1.0 / pr.Re;
    pr.inv_n = 1.0 / pr.n;
    sersic_bn_and_deriv_fp64(pr.n, pr.bn, pr.dbn);
    return pr;
}

SERSIC_HD double eval_point_model_fp64(double px, double py, const SersicPrecompFP64 &pr) {
    const double dx = px - pr.x0;
    const double dy = py - pr.y0;
    const double u = pr.c * dx + pr.s * dy;
    const double v = -pr.s * dx + pr.c * dy;
    const double w = v * pr.inv_q2;
    const double r2 = u * u + v * w + kEpsR2;
    const double r = sqrt(r2);
    const double l = log(r * pr.inv_Re) * pr.inv_n;
    const double t = exp(l);
    const double arg = pr.bn * (1.0 - t);
    const double h = (arg < -700.0) ? 0.0 : exp(arg);
    return pr.Ie * h;
}

SERSIC_HD void eval_point_all_fp64(double px, double py, const SersicPrecompFP64 &pr, double out[8]) {
    const double dx = px - pr.x0;
    const double dy = py - pr.y0;
    const double u = pr.c * dx + pr.s * dy;
    const double v = -pr.s * dx + pr.c * dy;
    const double w = v * pr.inv_q2;
    const double r2 = u * u + v * w + kEpsR2;
    const double r = sqrt(r2);
    const double l = log(r * pr.inv_Re) * pr.inv_n;
    const double t = exp(l);
    const double arg = pr.bn * (1.0 - t);
    const double h = (arg < -700.0) ? 0.0 : exp(arg);
    const double f = pr.Ie * h;
    const double g = f * pr.bn * t * pr.inv_n;
    const double d = g / r2;
    out[0] = f;
    out[1] = d * (pr.c * u - pr.s * w);       // df/dx0
    out[2] = d * (pr.s * u + pr.c * w);       // df/dy0
    out[3] = h;                               // df/dIe
    out[4] = g * pr.inv_Re;                   // df/dRe
    out[5] = f * pr.dbn * (1.0 - t) + g * l;  // df/dn
    out[6] = d * (v * w * pr.inv_q);          // df/dq
    out[7] = d * u * (w - v);                 // df/dtheta
}

SERSIC_HD void eval_point_derivs_fp64(double px, double py, const SersicPrecompFP64 &pr, double out[7]) {
    const double dx = px - pr.x0;
    const double dy = py - pr.y0;
    const double u = pr.c * dx + pr.s * dy;
    const double v = -pr.s * dx + pr.c * dy;
    const double w = v * pr.inv_q2;
    const double r2 = u * u + v * w + kEpsR2;
    const double r = sqrt(r2);
    const double l = log(r * pr.inv_Re) * pr.inv_n;
    const double t = exp(l);
    const double arg = pr.bn * (1.0 - t);
    const double h = (arg < -700.0) ? 0.0 : exp(arg);
    const double f = pr.Ie * h;
    const double g = f * pr.bn * t * pr.inv_n;
    const double d = g / r2;
    out[0] = d * (pr.c * u - pr.s * w);
    out[1] = d * (pr.s * u + pr.c * w);
    out[2] = h;
    out[3] = g * pr.inv_Re;
    out[4] = f * pr.dbn * (1.0 - t) + g * l;
    out[5] = d * (v * w * pr.inv_q);
    out[6] = d * u * (w - v);
}

SERSIC_HD int oversample_factor_for_dist(int d_cheb) {
    if (d_cheb <= 1) return 16;
    if (d_cheb == 2) return 8;
    if (d_cheb <= 4) return 4;
    return 1;
}

SERSIC_HD void set_bounds_fp64(const double p_init[7], int H, int W, double lo[7], double hi[7]) {
    lo[0] = fmax(1.0, p_init[0] - 10.0);
    hi[0] = fmin(static_cast<double>(W - 2), p_init[0] + 10.0);
    lo[1] = fmax(1.0, p_init[1] - 10.0);
    hi[1] = fmin(static_cast<double>(H - 2), p_init[1] + 10.0);
    lo[2] = 1e-8;   hi[2] = 1e10;
    lo[3] = 0.2;    hi[3] = 60.0;
    lo[4] = 0.3;    hi[4] = 10.0;
    lo[5] = 0.1;    hi[5] = 0.9999;
    lo[6] = -1e9;   hi[6] = 1e9;
}

SERSIC_HD double wrap_pi_fp64(double th) {
    double r = fmod(th, kPi);
    if (r < 0.0) r += kPi;
    if (r >= kPi) r -= kPi;
    return r;
}

// Exact 7x7 Cholesky solve for symmetric positive definite A x = b
SERSIC_HD bool cholesky_solve_7x7_fp64(const double A[7][7], const double b[7], double x[7]) {
    double L[7][7];
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i][j];
            for (int k = 0; k < j; ++k) sum -= L[i][k] * L[j][k];
            if (i == j) {
                if (!(sum > 0.0) || !is_finite_d(sum)) return false;
                L[i][j] = sqrt(sum);
            } else {
                L[i][j] = sum / L[j][j];
            }
        }
    }
    double y[7];
    for (int i = 0; i < 7; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) sum -= L[i][k] * y[k];
        y[i] = sum / L[i][i];
    }
    for (int i = 6; i >= 0; --i) {
        double sum = y[i];
        for (int k = i + 1; k < 7; ++k) sum -= L[k][i] * x[k];
        x[i] = sum / L[i][i];
    }
    return true;
}

// Compute active-set scaled damped LM step and check projected gradient norm
SERSIC_HD bool lm_compute_step_fp64(
    const double H_flat[28],
    const double g[7],
    const double p[7],
    const double lo[7],
    const double hi[7],
    double lambda,
    double dp[7],
    double &g_norm_out
) {
    double H[7][7];
    int idx = 0;
    for (int a = 0; a < 7; ++a) {
        for (int b = a; b < 7; ++b) {
            H[a][b] = H_flat[idx];
            H[b][a] = H_flat[idx];
            ++idx;
        }
    }

    double scale[7];
    bool fixed[7];
    double g_norm = 0.0;
    for (int i = 0; i < 7; ++i) {
        double hii = H[i][i];
        scale[i] = (hii > 1e-30) ? sqrt(hii) : 1.0;
        bool at_lo = (p[i] <= lo[i] + 1e-14) && (g[i] > 0.0);
        bool at_hi = (p[i] >= hi[i] - 1e-14) && (g[i] < 0.0);
        fixed[i] = at_lo || at_hi || (hii <= 1e-30);
        if (!fixed[i]) {
            double gn = fabs(g[i]) / scale[i];
            if (gn > g_norm) g_norm = gn;
        }
    }
    g_norm_out = g_norm;

    double Hs[7][7];
    double rhs[7];
    for (int i = 0; i < 7; ++i) {
        if (fixed[i]) {
            for (int j = 0; j < 7; ++j) Hs[i][j] = (i == j) ? 1.0 : 0.0;
            rhs[i] = 0.0;
        } else {
            for (int j = 0; j < 7; ++j) {
                if (fixed[j]) {
                    Hs[i][j] = 0.0;
                } else if (i == j) {
                    Hs[i][j] = 1.0 + lambda;
                } else {
                    Hs[i][j] = H[i][j] / (scale[i] * scale[j]);
                }
            }
            rhs[i] = -g[i] / scale[i];
        }
    }

    double ds[7];
    if (!cholesky_solve_7x7_fp64(Hs, rhs, ds)) return false;
    for (int i = 0; i < 7; ++i) {
        dp[i] = fixed[i] ? 0.0 : (ds[i] / scale[i]);
    }
    return true;
}

// Host-only exact Jacobi SVD decomposition of an arbitrary odd KH x KW flipped PSF
// K_flip = sum_{m=0}^{rank-1} u_m * v_m^T (retains all singular values > 1e-14 * sigma_max).
// Returns rank > 0 iff exact reconstruction max err <= 1e-14 * max|K| AND separable saves FLOPs; else 0 (use direct 2D).
inline int psf_exact_svd_host(
    const double *k_flip, int KH, int KW,
    double *u_out, // [max_r, KH]
    double *v_out, // [max_r, KW]
    int max_r = 6
) {
    if (KH <= 0 || KW <= 0 || KH > 21 || KW > 21) return 0;
    double G[21][21];
    double V[21][21];
    for (int i = 0; i < KW; ++i) {
        for (int j = 0; j < KW; ++j) {
            double s = 0.0;
            for (int r = 0; r < KH; ++r) s += k_flip[r * KW + i] * k_flip[r * KW + j];
            G[i][j] = s;
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    // Cyclic Jacobi eigendecomposition of symmetric PSD G = K^T K
    for (int sweep = 0; sweep < 50; ++sweep) {
        double off_max = 0.0;
        for (int p = 0; p < KW; ++p) {
            for (int q = p + 1; q < KW; ++q) {
                double apq = G[p][q];
                double a_abs = fabs(apq);
                if (a_abs > off_max) off_max = a_abs;
                if (a_abs <= 1e-30) continue;
                double tau = (G[q][q] - G[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                double app = G[p][p], aqq = G[q][q];
                G[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                G[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                G[p][q] = G[q][p] = 0.0;
                for (int r = 0; r < KW; ++r) {
                    if (r != p && r != q) {
                        double arp = G[r][p], arq = G[r][q];
                        G[r][p] = G[p][r] = c * arp - s * arq;
                        G[r][q] = G[q][r] = s * arp + c * arq;
                    }
                    double vrp = V[r][p], vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
        if (off_max <= 1e-28) break;
    }

    int order[21];
    for (int i = 0; i < KW; ++i) order[i] = i;
    for (int i = 0; i < KW; ++i) {
        int best = i;
        for (int j = i + 1; j < KW; ++j) {
            if (G[order[j]][order[j]] > G[order[best]][order[best]]) best = j;
        }
        int tmp = order[i]; order[i] = order[best]; order[best] = tmp;
    }

    double k_max = 0.0;
    for (int i = 0; i < KH * KW; ++i) {
        double ak = fabs(k_flip[i]);
        if (ak > k_max) k_max = ak;
    }
    if (!(k_max > 0.0)) return 0;

    double recon[21 * 21];
    for (int i = 0; i < KH * KW; ++i) recon[i] = 0.0;

    int rank = 0;
    for (int m = 0; m < KW && m < max_r; ++m) {
        double lam = G[order[m]][order[m]];
        if (!(lam > 0.0)) break;
        int col = order[m];
        for (int x = 0; x < KW; ++x) v_out[rank * KW + x] = V[x][col];
        for (int y = 0; y < KH; ++y) {
            double uy = 0.0;
            for (int x = 0; x < KW; ++x) uy += k_flip[y * KW + x] * V[x][col];
            u_out[rank * KH + y] = uy;
        }
        double err_max = 0.0;
        for (int y = 0; y < KH; ++y) {
            for (int x = 0; x < KW; ++x) {
                recon[y * KW + x] += u_out[rank * KH + y] * v_out[rank * KW + x];
                double e = fabs(k_flip[y * KW + x] - recon[y * KW + x]);
                if (e > err_max) err_max = e;
            }
        }
        ++rank;
        if (err_max <= 1e-14 * k_max) {
            return (rank * (KH + KW) < KH * KW) ? rank : 0;
        }
    }
    return 0;
}

} // namespace sersic_batch
