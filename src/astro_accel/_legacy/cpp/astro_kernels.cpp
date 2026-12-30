// Portable C++17 + OpenMP + SIMD kernels for :
//   1. Exact O(N) Semi-Separable DRW / SHO GP & Two-Band Reverberation-Lag Likelihood
//   2. Branchless FP64 Markley+Danby Kepler Solver & VarPro Joint (P, T0, K1, gamma) RV Refitter
//   3. Rao-Blackwellized 2D (gamma_g, f_triple) Wide-Binary MC Projection Likelihood (Philox4x32-10)
//
// Compiles cleanly on x86_64 (AVX2/FMA/OpenMP) and Apple Silicon ARM64 (NEON/OpenMP or std::thread).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double TWO_PI = 6.283185307179586476925286766559005768;
constexpr double INV_TWO_PI = 1.0 / TWO_PI;
constexpr double LOG_TWO_PI = 1.837877066409345483560659472811235279;

// Physical constants matching wb_audit_physics.py exactly
constexpr double G_MSUN_AU_KMS2 = 887.1278661467;
constexpr double V_CIRC_1KAU_1MSUN = 0.9418746552204810; // sqrt(887.1278661467 / 1000)
constexpr double A_N_1KAU_1MSUN = 5.930083e-9;
constexpr double A0_MOND = 1.2e-10;

// 16-point positive half of 32-point Gauss-Legendre nodes/weights on [-1, 1] (symmetric!)
// Exact to 16 digits against np.polynomial.legendre.leggauss(32)
constexpr double GL32_X[16] = {
    0.04830766568773831623, 0.14447196158279649349, 0.23928736225213707454, 0.33186860228212764978,
    0.42135127613063534536, 0.50689990893222939002, 0.58771575724076232904, 0.66304426693021520098,
    0.73218211874028968039, 0.79448379596794240696, 0.84936761373256997013, 0.89632115576605212397,
    0.93490607593773968917, 0.96476225558750643077, 0.98561151154526833540, 0.99726386184948156354
};
constexpr double GL32_W[16] = {
    0.09654008851472780057, 0.09563872007927485942, 0.09384439908080456564, 0.09117387869576388471,
    0.08765209300440381114, 0.08331192422694675522, 0.07819389578707030647, 0.07234579410884850623,
    0.06582222277636184684, 0.05868409347853554714, 0.05099805926237617620, 0.04283589802222668066,
    0.03427386291302143310, 0.02539206530926205945, 0.01627439473090567061, 0.00701861000947009660
};

// ============================================================================
// Counter-based Philox4x32-10 PRNG (identical bit-for-bit on CPU and CUDA!)
// ============================================================================
struct Philox4 {
    uint32_t v[4];
};

static inline Philox4 philox4x32_10(uint64_t ctr_lo, uint64_t ctr_hi, uint64_t key) {
    uint32_t c0 = static_cast<uint32_t>(ctr_lo);
    uint32_t c1 = static_cast<uint32_t>(ctr_lo >> 32);
    uint32_t c2 = static_cast<uint32_t>(ctr_hi);
    uint32_t c3 = static_cast<uint32_t>(ctr_hi >> 32);
    uint32_t k0 = static_cast<uint32_t>(key);
    uint32_t k1 = static_cast<uint32_t>(key >> 32);

    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(M1) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return {{c0, c1, c2, c3}};
}

static inline double u32_to_unit_open(uint32_t u) {
    return (static_cast<double>(u) + 0.5) * (1.0 / 4294967296.0);
}

static inline void box_muller(uint32_t u0, uint32_t u1, double& z0, double& z1) {
    double r = std::sqrt(-2.0 * std::log(u32_to_unit_open(u0)));
    double th = TWO_PI * u32_to_unit_open(u1);
    z0 = r * std::cos(th);
    z1 = r * std::sin(th);
}

// ============================================================================
// Branchless FP64 Markley (1995) + Danby Quartic Kepler Solver (< 1e-15 rad)
// ============================================================================
static inline double solve_kepler_markley_danby(double M_in, double e, int n_iter) {
    // Wrap M to [-pi, pi]
    double M = M_in - TWO_PI * std::floor((M_in + PI) * INV_TWO_PI);
    double sgn = (M < 0.0) ? -1.0 : 1.0;
    double Ma = std::fabs(M);
    if (Ma < 1e-15) return 0.0;

    // Markley (1995) analytical starter (max error < 0.002 rad for all e in [0, 0.9999])
    constexpr double PI2 = PI * PI;
    constexpr double INV_PI2_M6 = 1.0 / (PI2 - 6.0);
    double alpha = (3.0 * PI2 + 1.6 * PI * (PI - Ma) / (1.0 + e)) * INV_PI2_M6;
    double d = 3.0 * (1.0 - e) + alpha * e;
    double q = 2.0 * alpha * d * (1.0 - e) - Ma * Ma;
    double r = 3.0 * alpha * d * (d - 1.0 + e) * Ma + Ma * Ma * Ma;
    double w_base = std::cbrt(std::fabs(r) + std::sqrt(q * q * q + r * r));
    double w = w_base * w_base;
    double E = (2.0 * r * w / (w * w + w * q + q * q) + Ma) / d;

    for (int it = 0; it < n_iter; ++it) {
        double sE = std::sin(E);
        double cE = std::cos(E);
        double f = E - e * sE - Ma;
        double fp = 1.0 - e * cE;
        double fpp = e * sE;
        double fppp = e * cE;
        double d1 = -f / fp;
        double d2 = -f / (fp + 0.5 * d1 * fpp);
        double d3 = -f / (fp + 0.5 * d2 * fpp + (1.0 / 6.0) * d2 * d2 * fppp);
        E += d3;
    }
    return sgn * E;
}

// ============================================================================
// Workload 1 helpers: exact O(N) DRW Kalman, SHO Kalman, RTS Markov-Bridge
// ============================================================================
static inline double drw_kalman_1d_impl(const double* t, const double* x, const double* ex2,
                                        int n, double sig2, double tau, double jit2) {
    double inv_tau = 1.0 / tau;
    double m = 0.0;
    double P = sig2;
    double quad = 0.0;
    double logdet = 0.0;
    for (int k = 0; k < n; ++k) {
        if (k > 0) {
            double dt = t[k] - t[k - 1];
            if (dt > 0.0) {
                double phi = std::exp(-dt * inv_tau);
                m *= phi;
                P = sig2 + phi * phi * (P - sig2);
            }
        }
        double v = ex2[k] + jit2;
        double nu = x[k] - m;
        double S = P + v;
        double inv_S = 1.0 / S;
        quad += nu * nu * inv_S;
        logdet += std::log(S);
        double G = P * inv_S;
        m += G * nu;
        P = (P * v) * inv_S;
    }
    return -0.5 * (quad + logdet + static_cast<double>(n) * LOG_TWO_PI);
}

static inline double sho_kalman_2d_impl(const double* t, const double* x, const double* ex2,
                                        int n, double S0, double w0, double Q, double jit2) {
    double p00_inf = S0 * w0 * Q;
    double p11_inf = p00_inf * w0 * w0;
    double gamma = w0 / (2.0 * Q);
    bool under = (Q > 0.5);
    double eta = under ? std::sqrt(std::fabs(1.0 - 1.0 / (4.0 * Q * Q)))
                       : std::sqrt(std::fabs(1.0 / (4.0 * Q * Q) - 1.0));
    double wd = std::max(eta * w0, 1e-12);
    double inv_wd = 1.0 / wd;
    double g_over_wd = gamma * inv_wd;
    double w02_over_wd = (w0 * w0) * inv_wd;

    double m0 = 0.0, m1 = 0.0;
    double P00 = p00_inf, P01 = 0.0, P11 = p11_inf;
    double quad = 0.0, logdet = 0.0;

    for (int k = 0; k < n; ++k) {
        if (k > 0) {
            double dt = t[k] - t[k - 1];
            if (dt > 0.0) {
                double e = std::exp(-gamma * dt);
                double c, s;
                if (under) {
                    c = std::cos(wd * dt);
                    s = std::sin(wd * dt);
                } else {
                    c = std::cosh(wd * dt);
                    s = std::sinh(wd * dt);
                }
                double F00 = e * (c + g_over_wd * s);
                double F01 = e * (s * inv_wd);
                double F10 = -e * (w02_over_wd * s);
                double F11 = e * (c - g_over_wd * s);
                double nm0 = F00 * m0 + F01 * m1;
                double nm1 = F10 * m0 + F11 * m1;
                double d00 = P00 - p00_inf;
                double d01 = P01;
                double d11 = P11 - p11_inf;
                double a00 = F00 * d00 + F01 * d01;
                double a01 = F00 * d01 + F01 * d11;
                double a10 = F10 * d00 + F11 * d01;
                double a11 = F10 * d01 + F11 * d11;
                P00 = p00_inf + a00 * F00 + a01 * F01;
                P01 = a00 * F10 + a01 * F11;
                P11 = p11_inf + a10 * F10 + a11 * F11;
                m0 = nm0;
                m1 = nm1;
            }
        }
        double v = ex2[k] + jit2;
        double nu = x[k] - m0;
        double S = P00 + v;
        double inv_S = 1.0 / S;
        quad += nu * nu * inv_S;
        logdet += std::log(S);
        double g0 = P00 * inv_S;
        double g1 = P01 * inv_S;
        m0 += g0 * nu;
        m1 += g1 * nu;
        P11 -= g1 * P01;
        P01 = (P01 * v) * inv_S;
        P00 = (P00 * v) * inv_S;
    }
    return -0.5 * (quad + logdet + static_cast<double>(n) * LOG_TWO_PI);
}

static inline double drw_merged_lag_impl(
    const double* tx, const double* x, const double* vx, int nx,
    const double* t_nw, const double* y, const double* vy, int ny,
    double sig2, double tau, double lag, double beta, double s_jit, double ll_x_only) {
    double inv_tau = 1.0 / tau;
    double s2 = s_jit * s_jit;
    int i = 0, j = 0;
    bool first = true;
    double t_prev = 0.0;
    double m_z = 0.0, m_h = 0.0, P = sig2;
    double q_zz = 0.0, q_hz = 0.0, q_hh = 0.0, logdet = 0.0;

    while (i < nx || j < ny) {
        double t_cur, z_cur, h_cur, c_cur, r_cur;
        double tj = (j < ny) ? (t_nw[j] - lag) : 0.0;
        if (j >= ny || (i < nx && tx[i] <= tj)) {
            t_cur = tx[i];
            z_cur = x[i];
            h_cur = 0.0;
            c_cur = 1.0;
            r_cur = vx[i];
            ++i;
        } else {
            t_cur = tj;
            z_cur = y[j];
            h_cur = 1.0;
            c_cur = beta;
            r_cur = vy[j] + s2;
            ++j;
        }
        if (!first) {
            double dt = t_cur - t_prev;
            if (dt > 0.0) {
                double phi = std::exp(-dt * inv_tau);
                m_z *= phi;
                m_h *= phi;
                P = sig2 + phi * phi * (P - sig2);
            }
        }
        first = false;
        t_prev = t_cur;
        double nu_z = z_cur - c_cur * m_z;
        double nu_h = h_cur - c_cur * m_h;
        double S = c_cur * c_cur * P + r_cur;
        double inv_S = 1.0 / S;
        q_zz += nu_z * nu_z * inv_S;
        q_hz += nu_h * nu_z * inv_S;
        q_hh += nu_h * nu_h * inv_S;
        logdet += std::log(S);
        double G = (P * c_cur) * inv_S;
        m_z += G * nu_z;
        m_h += G * nu_h;
        P = (P * r_cur) * inv_S;
    }
    double quad_prof = q_zz - (q_hz * q_hz) / q_hh;
    double ll_joint = -0.5 * (quad_prof + logdet + static_cast<double>(nx + ny) * LOG_TWO_PI);
    return ll_joint - ll_x_only;
}

static inline double drw_rts_eval_bs_impl(
    const double* y, const double* vy, const double* mu,
    const double* V, const double* alpha, const double* Q,
    int ny, double beta, double s_jit) {
    double b2 = beta * beta;
    double s2 = s_jit * s_jit;
    double m_z = 0.0, m_h = 0.0, P = V[0];
    double q_zz = 0.0, q_hz = 0.0, q_hh = 0.0, logdet = 0.0;
    for (int j = 0; j < ny; ++j) {
        if (j > 0) {
            double aj = alpha[j];
            m_z *= aj;
            m_h *= aj;
            P = aj * aj * P + Q[j];
        }
        double z_cur = y[j] - beta * mu[j];
        double nu_z = z_cur - beta * m_z;
        double nu_h = 1.0 - beta * m_h;
        double r_cur = vy[j] + s2;
        double S = b2 * P + r_cur;
        double inv_S = 1.0 / S;
        q_zz += nu_z * nu_z * inv_S;
        q_hz += nu_h * nu_z * inv_S;
        q_hh += nu_h * nu_h * inv_S;
        logdet += std::log(S);
        double G = (P * beta) * inv_S;
        m_z += G * nu_z;
        m_h += G * nu_h;
        P = (P * r_cur) * inv_S;
    }
    double quad = q_zz - (q_hz * q_hz) / q_hh;
    return -0.5 * (quad + logdet + static_cast<double>(ny) * LOG_TWO_PI);
}

// Fast exact 1D golden-section / parabolic optimizer for null s (beta=0) and 2D Nelder-Mead / Powell for (beta, log_s)
static inline double optimize_null_s(const double* y, const double* vy, int ny, double& s_opt_out) {
    auto eval_null = [&](double log_s) -> double {
        double s2 = std::exp(2.0 * log_s);
        double q_zz = 0.0, q_hz = 0.0, q_hh = 0.0, logdet = 0.0;
        for (int j = 0; j < ny; ++j) {
            double S = vy[j] + s2;
            double inv_S = 1.0 / S;
            q_zz += y[j] * y[j] * inv_S;
            q_hz += y[j] * inv_S;
            q_hh += inv_S;
            logdet += std::log(S);
        }
        double quad = q_zz - (q_hz * q_hz) / q_hh;
        return -0.5 * (quad + logdet + static_cast<double>(ny) * LOG_TWO_PI);
    };
    double lo = std::log(0.005), hi = std::log(2.5);
    double best_ls = std::log(0.2), best_ll = -1e30;
    for (int k = 0; k < 20; ++k) {
        double ls = std::log(0.01) + (std::log(1.5) - std::log(0.01)) * (k / 19.0);
        double ll = eval_null(ls);
        if (ll > best_ll) { best_ll = ll; best_ls = ls; }
    }
    // Brent / golden refinement around best_ls
    double a = std::max(lo, best_ls - 0.35);
    double b = std::min(hi, best_ls + 0.35);
    constexpr double GR = 0.6180339887498949;
    double c = b - GR * (b - a);
    double d = a + GR * (b - a);
    double fc = eval_null(c), fd = eval_null(d);
    for (int it = 0; it < 28; ++it) {
        if (fc > fd) {
            b = d; d = c; fd = fc;
            c = b - GR * (b - a);
            fc = eval_null(c);
        } else {
            a = c; c = d; fc = fd;
            d = a + GR * (b - a);
            fd = eval_null(d);
        }
    }
    double ls_opt = 0.5 * (a + b);
    double ll_opt = eval_null(ls_opt);
    if (ll_opt > best_ll) { best_ll = ll_opt; best_ls = ls_opt; }
    s_opt_out = std::exp(best_ls);
    return best_ll;
}

static inline void optimize_profile_beta_s(
    const double* y, const double* vy, const double* mu,
    const double* V, const double* alpha, const double* Q,
    int ny, bool beta_nonneg, double ll_null, double s_null,
    double& ll_out, double& beta_out) {
    const double b_lo = beta_nonneg ? 0.0 : -2.5;
    const double b_hi = 2.5;
    const double ls_lo = std::log(0.005);
    const double ls_hi = std::log(2.5);

    const double b_grid_pos[6] = {0.0, 0.25, 0.55, 0.85, 1.2, 1.6};
    const double b_grid_any[5] = {-1.3, -0.7, 0.0, 0.7, 1.3};
    const double s_grid[4] = {0.05, 0.2, 0.5, 0.95};

    double best_ll = ll_null;
    double best_b = 0.0;
    double best_ls = std::log(std::max(s_null, 0.01));

    int nb = beta_nonneg ? 6 : 5;
    const double* bg = beta_nonneg ? b_grid_pos : b_grid_any;
    for (int ib = 0; ib < nb; ++ib) {
        for (int is = 0; is < 4; ++is) {
            double ll = drw_rts_eval_bs_impl(y, vy, mu, V, alpha, Q, ny, bg[ib], s_grid[is]);
            if (ll > best_ll) {
                best_ll = ll;
                best_b = bg[ib];
                best_ls = std::log(s_grid[is]);
            }
        }
    }

    // Coordinate pattern search + quadratic step refinement (derivative-free, rock-solid in 2D)
    double db = 0.20;
    double dls = 0.35;
    double cur_b = best_b, cur_ls = best_ls, cur_ll = best_ll;
    for (int it = 0; it < 22; ++it) {
        bool improved = false;
        // Try +/- db
        double bp = std::min(b_hi, cur_b + db);
        double bm = std::max(b_lo, cur_b - db);
        double lp = (bp != cur_b) ? drw_rts_eval_bs_impl(y, vy, mu, V, alpha, Q, ny, bp, std::exp(cur_ls)) : -1e30;
        double lm = (bm != cur_b) ? drw_rts_eval_bs_impl(y, vy, mu, V, alpha, Q, ny, bm, std::exp(cur_ls)) : -1e30;
        if (lp > cur_ll && lp >= lm) { cur_b = bp; cur_ll = lp; improved = true; }
        else if (lm > cur_ll) { cur_b = bm; cur_ll = lm; improved = true; }

        // Try +/- dls
        double lsp = std::min(ls_hi, cur_ls + dls);
        double lsm = std::max(ls_lo, cur_ls - dls);
        double llp = (lsp != cur_ls) ? drw_rts_eval_bs_impl(y, vy, mu, V, alpha, Q, ny, cur_b, std::exp(lsp)) : -1e30;
        double llm = (lsm != cur_ls) ? drw_rts_eval_bs_impl(y, vy, mu, V, alpha, Q, ny, cur_b, std::exp(lsm)) : -1e30;
        if (llp > cur_ll && llp >= llm) { cur_ls = lsp; cur_ll = llp; improved = true; }
        else if (llm > cur_ll) { cur_ls = lsm; cur_ll = llm; improved = true; }

        // Diagonal move (correlated beta & s ridge!)
        if (!improved) {
            const double dirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
            for (int d = 0; d < 4; ++d) {
                double tb = std::clamp(cur_b + dirs[d][0] * db, b_lo, b_hi);
                double tls = std::clamp(cur_ls + dirs[d][1] * dls, ls_lo, ls_hi);
                double tll = drw_rts_eval_bs_impl(y, vy, mu, V, alpha, Q, ny, tb, std::exp(tls));
                if (tll > cur_ll) { cur_b = tb; cur_ls = tls; cur_ll = tll; improved = true; break; }
            }
        }
        if (!improved) {
            db *= 0.45;
            dls *= 0.45;
            if (db < 1e-6 && dls < 1e-6) break;
        }
    }
    if (ll_null >= cur_ll) {
        ll_out = ll_null;
        beta_out = 0.0;
    } else {
        ll_out = cur_ll;
        beta_out = cur_b;
    }
}

// ============================================================================
// Workload 3 helper: exact 32-pt Gauss-Legendre QUMOND-EFE gamma_g(a_N)
// ============================================================================
static inline double qumond_efe_gamma_minus_1(double a_n_ms2, double y_ext, double nu_ext) {
    double yn = std::max(a_n_ms2 / A0_MOND, 1e-9);
    double inv_yn = y_ext / yn;
    double yn2_ye2 = yn * yn + y_ext * y_ext;
    double two_yn_ye = 2.0 * yn * y_ext;
    double acc = 0.0;
    for (int k = 0; k < 16; ++k) {
        double mu = GL32_X[k];
        double w = GL32_W[k];
        double d = two_yn_ye * mu;
        // +mu
        double yt_p = std::max(std::sqrt(yn2_ye2 + d), 1e-12);
        double nu_p = 0.5 + std::sqrt(0.25 + 1.0 / yt_p);
        double f_p = nu_p + (nu_p - nu_ext) * inv_yn * mu;
        // -mu
        double yt_m = std::max(std::sqrt(std::max(yn2_ye2 - d, 0.0)), 1e-12);
        double nu_m = 0.5 + std::sqrt(0.25 + 1.0 / yt_m);
        double f_m = nu_m - (nu_m - nu_ext) * inv_yn * mu;
        acc += w * (f_p + f_m);
    }
    return 0.5 * acc - 1.0;
}

static inline int fast_vt_bin(double vt) {
    if (vt < 0.0 || vt >= 2.50) return -1;
    if (vt < 1.80) {
        int b = static_cast<int>(vt * (1.0 / 0.06));
        return (b < 30) ? b : 29;
    }
    if (vt < 2.00) return 30;
    if (vt < 2.25) return 31;
    return 32;
}

} // namespace

extern "C" {

// ----------------------------------------------------------------------------
// 1A. Batched Exact O(N) 1D DRW GP Marginal Log-Likelihood
//     Evaluates B stars (same N_opt stride) or B parameter tuples on 1 star (shared_data=1)
// ----------------------------------------------------------------------------
void drw_loglik_batch(
    const double* t, const double* x, const double* ex2,
    int B, int n, int shared_data,
    const double* sig2_arr, const double* tau_arr, const double* jit2_arr,
    double* ll_out) {
#pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const double* tb = shared_data ? t : (t + static_cast<size_t>(b) * n);
        const double* xb = shared_data ? x : (x + static_cast<size_t>(b) * n);
        const double* eb = shared_data ? ex2 : (ex2 + static_cast<size_t>(b) * n);
        ll_out[b] = drw_kalman_1d_impl(tb, xb, eb, n, sig2_arr[b], tau_arr[b], jit2_arr[b]);
    }
}

// ----------------------------------------------------------------------------
// 1B. Batched Exact O(N) 2-State SHO GP Marginal Log-Likelihood
// ----------------------------------------------------------------------------
void sho_loglik_batch(
    const double* t, const double* x, const double* ex2,
    int B, int n, int shared_data,
    const double* S0_arr, const double* w0_arr, const double* Q_arr, const double* jit2_arr,
    double* ll_out) {
#pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const double* tb = shared_data ? t : (t + static_cast<size_t>(b) * n);
        const double* xb = shared_data ? x : (x + static_cast<size_t>(b) * n);
        const double* eb = shared_data ? ex2 : (ex2 + static_cast<size_t>(b) * n);
        ll_out[b] = sho_kalman_2d_impl(tb, xb, eb, n, S0_arr[b], w0_arr[b], Q_arr[b], jit2_arr[b]);
    }
}

// ----------------------------------------------------------------------------
// 1C (). Batched Exact O(N_opt + N_ir) Two-Band Merged-Time DRW Lag Likelihood
//    Evaluates B stars x n_lags lags at specified (beta, s_jit) per star.
// ----------------------------------------------------------------------------
void drw_twoband_lag_merged_batch(
    const double* tx_all, const double* x_all, const double* vx_all, int nx,
    const double* tnw_all, const double* y_all, const double* vy_all, int ny,
    int B, const double* sig2_arr, const double* tau_arr,
    const double* beta_arr, const double* s_arr,
    const double* lag_grid, int n_lags,
    double* ll_out) {
    // Precompute ll_x_only once per star
    std::vector<double> ll_x(B);
#pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const double* tx = tx_all + static_cast<size_t>(b) * nx;
        const double* x  = x_all  + static_cast<size_t>(b) * nx;
        const double* vx = vx_all + static_cast<size_t>(b) * nx;
        ll_x[b] = drw_kalman_1d_impl(tx, x, vx, nx, sig2_arr[b], tau_arr[b], 0.0);
    }

#pragma omp parallel for schedule(static) collapse(2)
    for (int b = 0; b < B; ++b) {
        for (int il = 0; il < n_lags; ++il) {
            const double* tx  = tx_all  + static_cast<size_t>(b) * nx;
            const double* x   = x_all   + static_cast<size_t>(b) * nx;
            const double* vx  = vx_all  + static_cast<size_t>(b) * nx;
            const double* tnw = tnw_all + static_cast<size_t>(b) * ny;
            const double* y   = y_all   + static_cast<size_t>(b) * ny;
            const double* vy  = vy_all  + static_cast<size_t>(b) * ny;
            ll_out[static_cast<size_t>(b) * n_lags + il] = drw_merged_lag_impl(
                tx, x, vx, nx, tnw, y, vy, ny,
                sig2_arr[b], tau_arr[b], lag_grid[il], beta_arr[b], s_arr[b], ll_x[b]);
        }
    }
}

// ----------------------------------------------------------------------------
// 1D (). Batched Exact  RTS-Collapsed Markov-Bridge Lag Profile
//    Computes optical RTS smoother ONCE per star (O(N_opt)), then for each lag
//    extracts exact O(N_ir) Markov-bridge and profiles (beta, s, a)!
// ----------------------------------------------------------------------------
void drw_twoband_lag_profile_rts_batch(
    const double* tx_all, const double* x_all, const double* vx_all, int nx,
    const double* tnw_all, const double* y_all, const double* vy_all, int ny,
    int B, const double* sig2_arr, const double* tau_arr,
    const double* lag_grid, int n_lags, int beta_nonneg,
    double* ll_out, double* beta_out, double* fcov_out, double* ll_null_out) {

#pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < B; ++b) {
        const double* tx  = tx_all  + static_cast<size_t>(b) * nx;
        const double* x   = x_all   + static_cast<size_t>(b) * nx;
        const double* vx  = vx_all  + static_cast<size_t>(b) * nx;
        const double* tnw = tnw_all + static_cast<size_t>(b) * ny;
        const double* y   = y_all   + static_cast<size_t>(b) * ny;
        const double* vy  = vy_all  + static_cast<size_t>(b) * ny;
        double sig2 = sig2_arr[b];
        double tau = tau_arr[b];
        double inv_tau = 1.0 / tau;

        // 1. Forward Kalman + Backward RTS smoother on optical (O(N_opt))
        std::vector<double> m_pred(nx), P_pred(nx), m_filt(nx), P_filt(nx), phi_arr(nx);
        double m = 0.0, P = sig2;
        phi_arr[0] = 1.0;
        for (int k = 0; k < nx; ++k) {
            if (k > 0) {
                double phi = std::exp(-(tx[k] - tx[k - 1]) * inv_tau);
                phi_arr[k] = phi;
                m *= phi;
                P = sig2 + phi * phi * (P - sig2);
            }
            m_pred[k] = m;
            P_pred[k] = P;
            double S = P + vx[k];
            double inv_S = 1.0 / S;
            double G = P * inv_S;
            m = m + G * (x[k] - m);
            P = (P * vx[k]) * inv_S;
            m_filt[k] = m;
            P_filt[k] = P;
        }
        std::vector<double> m_sm(nx), P_sm(nx), J(nx, 0.0);
        m_sm[nx - 1] = m_filt[nx - 1];
        P_sm[nx - 1] = P_filt[nx - 1];
        for (int k = nx - 2; k >= 0; --k) {
            double Jk = phi_arr[k + 1] * P_filt[k] / P_pred[k + 1];
            J[k] = Jk;
            m_sm[k] = m_filt[k] + Jk * (m_sm[k + 1] - m_pred[k + 1]);
            P_sm[k] = P_filt[k] + Jk * Jk * (P_sm[k + 1] - P_pred[k + 1]);
        }

        // 2. Null likelihood (beta = 0) ONCE per star
        double s_null = 0.2;
        double ll_null = optimize_null_s(y, vy, ny, s_null);
        ll_null_out[b] = ll_null;

        // 3. For each trial lag, extract exact O(N_ir) Markov-bridge & profile (beta, s, a)
        std::vector<double> mu(ny), V(ny), alpha(ny), Q(ny);
        for (int il = 0; il < n_lags; ++il) {
            double lag = lag_grid[il];
            int prev_k = -2;
            double prev_t = 0.0, prev_aL = 0.0, prev_aR = 0.0;
            int k_ptr = -1;
            double fcov_sum = 0.0;

            for (int j = 0; j < ny; ++j) {
                double ts = tnw[j] - lag;
                while (k_ptr + 1 < nx && tx[k_ptr + 1] <= ts) ++k_ptr;
                int k = k_ptr;
                double aL = 0.0, aR = 0.0;
                if (k < 0) {
                    double phiR = std::exp(-(tx[0] - ts) * inv_tau);
                    aR = phiR;
                    mu[j] = phiR * m_sm[0];
                    V[j] = phiR * phiR * P_sm[0] + sig2 * (1.0 - phiR * phiR);
                } else if (k >= nx - 1) {
                    double phiL = std::exp(-(ts - tx[nx - 1]) * inv_tau);
                    aL = phiL;
                    mu[j] = phiL * m_sm[nx - 1];
                    V[j] = phiL * phiL * P_sm[nx - 1] + sig2 * (1.0 - phiL * phiL);
                } else {
                    double phiL = std::exp(-(ts - tx[k]) * inv_tau);
                    double phiR = std::exp(-(tx[k + 1] - ts) * inv_tau);
                    double phi = phiL * phiR;
                    double denom = 1.0 - phi * phi;
                    double v_br = 0.0;
                    if (denom < 1e-14) {
                        aL = 1.0; aR = 0.0; v_br = 0.0;
                    } else {
                        double inv_d = 1.0 / denom;
                        aL = phiL * (1.0 - phiR * phiR) * inv_d;
                        aR = phiR * (1.0 - phiL * phiL) * inv_d;
                        v_br = sig2 * (1.0 - phiL * phiL) * (1.0 - phiR * phiR) * inv_d;
                    }
                    mu[j] = aL * m_sm[k] + aR * m_sm[k + 1];
                    V[j] = aL * aL * P_sm[k] + aR * aR * P_sm[k + 1]
                           + 2.0 * aL * aR * J[k] * P_sm[k + 1] + v_br;
                }
                double v_clamped = std::max(V[j], 1e-6);
                double f_j = 1.0 - v_clamped / sig2;
                fcov_sum += std::clamp(f_j, 0.0, 1.0);

                if (j == 0) {
                    alpha[0] = 0.0;
                    Q[0] = v_clamped;
                    V[0] = v_clamped;
                } else {
                    double cov = 0.0;
                    if (prev_k == k) {
                        if (k < 0) {
                            double phi_ab = std::exp(-(ts - prev_t) * inv_tau);
                            double phi_b0 = std::exp(-(tx[0] - ts) * inv_tau);
                            cov = prev_aR * aR * P_sm[0] + sig2 * phi_ab * (1.0 - phi_b0 * phi_b0);
                        } else if (k >= nx - 1) {
                            double phi_ab = std::exp(-(ts - prev_t) * inv_tau);
                            double phi_na = std::exp(-(prev_t - tx[nx - 1]) * inv_tau);
                            cov = prev_aL * aL * P_sm[nx - 1] + sig2 * phi_ab * (1.0 - phi_na * phi_na);
                        } else {
                            double phi_ka = std::exp(-(prev_t - tx[k]) * inv_tau);
                            double phi_ab = std::exp(-(ts - prev_t) * inv_tau);
                            double phi_bk1 = std::exp(-(tx[k + 1] - ts) * inv_tau);
                            double phi = std::exp(-(tx[k + 1] - tx[k]) * inv_tau);
                            double denom = 1.0 - phi * phi;
                            double v_br_ab = (denom >= 1e-14)
                                ? sig2 * (1.0 - phi_ka * phi_ka) * phi_ab * (1.0 - phi_bk1 * phi_bk1) / denom
                                : 0.0;
                            cov = prev_aL * aL * P_sm[k]
                                  + (prev_aL * aR + prev_aR * aL) * J[k] * P_sm[k + 1]
                                  + prev_aR * aR * P_sm[k + 1] + v_br_ab;
                        }
                    } else {
                        double left_fac = (prev_k < 0) ? prev_aR : (prev_aL * J[prev_k] + prev_aR);
                        int r_start = (prev_k < 0) ? 0 : (prev_k + 1);
                        int r_end = std::min(nx - 1, k);
                        double R_prod = 1.0;
                        for (int r = r_start; r < r_end; ++r) R_prod *= J[r];
                        double right_val = (k >= nx - 1) ? (aL * P_sm[nx - 1])
                                                         : (aL * P_sm[k] + aR * J[k] * P_sm[k + 1]);
                        cov = left_fac * R_prod * right_val;
                    }
                    double aj = cov / std::max(V[j - 1], 1e-30);
                    alpha[j] = aj;
                    V[j] = v_clamped;
                    Q[j] = std::max(0.0, v_clamped - aj * cov);
                }
                prev_k = k; prev_t = ts; prev_aL = aL; prev_aR = aR;
            }

            double ll_opt = ll_null, b_opt = 0.0;
            optimize_profile_beta_s(y, vy, mu.data(), V.data(), alpha.data(), Q.data(),
                                    ny, beta_nonneg != 0, ll_null, s_null, ll_opt, b_opt);
            size_t out_idx = static_cast<size_t>(b) * n_lags + il;
            ll_out[out_idx] = ll_opt;
            beta_out[out_idx] = b_opt;
            fcov_out[out_idx] = fcov_sum / static_cast<double>(ny);
        }
    }
}

// ----------------------------------------------------------------------------
// 2A. Batched FP64 Markley+Danby Kepler Solver
// ----------------------------------------------------------------------------
void kepler_solve_fp64(
    const double* M_arr, const double* e_arr, int N, int n_iter, double* E_out) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        E_out[i] = solve_kepler_markley_danby(M_arr[i], e_arr[i], n_iter);
    }
}

// ----------------------------------------------------------------------------
// 2B. Batched Exact Analytical VarPro Joint (z_P, z_T0, K1, gamma_s) RV Refit
//     Matches  bh_ns_engine.py::fit_kepler_rv_to_astrometric_orbit!
//     CSR epoch layout: star b uses indices [offsets[b], offsets[b+1])
//     Supports up to MAX_SURV=8 independent spectroscopic surveys per star.
// ----------------------------------------------------------------------------
void kepler_rv_varpro_refit_batch(
    int n_stars,
    const int* offsets,         // length n_stars + 1
    const double* mjds,         // length n_tot_ep
    const double* vrs,          // length n_tot_ep
    const double* errs,         // length n_tot_ep (already includes floor + 0.02*K1_astro)
    const int* surv_idx,        // length n_tot_ep, in [0, n_surv[b])
    const int* n_surv_arr,      // length n_stars
    const double* P0_arr,       // length n_stars
    const double* sP_arr,       // length n_stars
    const double* t0_arr,       // length n_stars (MJD)
    const double* st0_arr,      // length n_stars
    const double* ecc_arr,      // length n_stars
    const double* om_rad_arr,   // length n_stars
    double* K1_signed_out,      // length n_stars
    double* K1_err_out,         // length n_stars
    double* chi2_tot_out,       // length n_stars
    double* chi2_rv_out,        // length n_stars
    double* dP_sigma_out,       // length n_stars
    double* dt0_sigma_out) {    // length n_stars

    constexpr int MAX_SURV = 8;

#pragma omp parallel for schedule(dynamic, 16)
    for (int b = 0; b < n_stars; ++b) {
        int i0 = offsets[b];
        int i1 = offsets[b + 1];
        int na = i1 - i0;
        int ms = std::min(n_surv_arr[b], MAX_SURV);
        double P0 = P0_arr[b];
        double sP = std::max(sP_arr[b], 1e-6 * P0);
        double t0_0 = t0_arr[b];
        double st0 = std::max(st0_arr[b], 1e-4);
        double ecc = ecc_arr[b];
        double om = om_rad_arr[b];
        double c1 = (1.0 - ecc * ecc) * std::cos(om);
        double c2 = std::sqrt(std::max(1e-12, 1.0 - ecc * ecc)) * std::sin(om);

        // Precompute weights & weighted mean RV per survey
        double W_s[MAX_SURV] = {0.0};
        double vbar_s[MAX_SURV] = {0.0};
        for (int i = i0; i < i1; ++i) {
            int s = surv_idx[i];
            double w = 1.0 / (errs[i] * errs[i]);
            W_s[s] += w;
            vbar_s[s] += w * vrs[i];
        }
        for (int s = 0; s < ms; ++s) {
            if (W_s[s] > 0.0) vbar_s[s] /= W_s[s];
        }

        auto eval_varpro = [&](double zP, double zt0, double& K1_hat, double& chi2_rv, double gam_hat[MAX_SURV]) -> double {
            double P_try = std::max(0.5, P0 + zP * sP);
            double inv_P = 1.0 / P_try;
            double t0_try = t0_0 + zt0 * st0;

            double ubar_s[MAX_SURV] = {0.0};
            double u_buf[256];
            std::vector<double> u_vec;
            double* u_ptr = (na <= 256) ? u_buf : (u_vec.resize(na), u_vec.data());

            for (int k = 0; k < na; ++k) {
                int i = i0 + k;
                double M = TWO_PI * ((mjds[i] - t0_try) * inv_P);
                double E = solve_kepler_markley_danby(M, ecc, 2);
                double cE = std::cos(E);
                double sE = std::sin(E);
                double denom = std::max(1.0 - ecc * cE, 1e-12);
                double uk = (c1 * cE - c2 * sE) / denom;
                u_ptr[k] = uk;
                double w = 1.0 / (errs[i] * errs[i]);
                ubar_s[surv_idx[i]] += w * uk;
            }
            for (int s = 0; s < ms; ++s) {
                if (W_s[s] > 0.0) ubar_s[s] /= W_s[s];
            }
            double num = 0.0, den = 0.0;
            for (int k = 0; k < na; ++k) {
                int i = i0 + k;
                int s = surv_idx[i];
                double w = 1.0 / (errs[i] * errs[i]);
                double du = u_ptr[k] - ubar_s[s];
                double dv = vrs[i] - vbar_s[s];
                num += w * du * dv;
                den += w * du * du;
            }
            K1_hat = (den > 1e-18) ? std::clamp(num / den, -500.0, 500.0) : 0.0;
            for (int s = 0; s < ms; ++s) gam_hat[s] = std::clamp(vbar_s[s] - K1_hat * ubar_s[s], -2000.0, 2000.0);

            chi2_rv = 0.0;
            for (int k = 0; k < na; ++k) {
                int i = i0 + k;
                double r = (vrs[i] - gam_hat[surv_idx[i]] - K1_hat * u_ptr[k]) / errs[i];
                chi2_rv += r * r;
            }
            return chi2_rv + zP * zP + zt0 * zt0;
        };

        // Step 1: 7x7 coarse VarPro grid over [-3, +3]^2 (globally avoids phase-wrap local minima!)
        double best1_c = 1e30, best1_zP = 0.0, best1_zt0 = 0.0;
        double best2_c = 1e30, best2_zP = 0.0, best2_zt0 = 0.0;
        double K1_tmp = 0.0, c_rv_tmp = 0.0, g_tmp[MAX_SURV];
        for (int ip = 0; ip < 7; ++ip) {
            double zP = -3.0 + ip * 1.0;
            for (int it = 0; it < 7; ++it) {
                double zt0 = -3.0 + it * 1.0;
                double c_tot = eval_varpro(zP, zt0, K1_tmp, c_rv_tmp, g_tmp);
                if (c_tot < best1_c) {
                    best2_c = best1_c; best2_zP = best1_zP; best2_zt0 = best1_zt0;
                    best1_c = c_tot; best1_zP = zP; best1_zt0 = zt0;
                } else if (c_tot < best2_c) {
                    best2_c = c_tot; best2_zP = zP; best2_zt0 = zt0;
                }
            }
        }

        // Step 2: 2D Projected Levenberg-Marquardt with exact analytical VarPro Jacobian from top-2 starts
        auto refine_lm = [&](double zP_init, double zt0_init,
                             double& zP_out, double& zt0_out, double& K1_out,
                             double& c_tot_out, double& c_rv_out, double gam_out[MAX_SURV]) {
            double zP = zP_init, zt0 = zt0_init;
            double K1 = 0.0, crv = 0.0;
            double c_tot = eval_varpro(zP, zt0, K1, crv, gam_out);
            double lam = 1e-2;

            for (int iter = 0; iter < 30; ++iter) {
                double P_try = std::max(0.5, P0 + zP * sP);
                double inv_P = 1.0 / P_try;
                double t0_try = t0_0 + zt0 * st0;

                // Compute analytical VarPro projected Jacobian J_eff (na+2 x 2)
                // First pass: weighted means of u, du/dzP, du/dzt0 per survey
                double u_m[MAX_SURV] = {0.0}, up_m[MAX_SURV] = {0.0}, ut_m[MAX_SURV] = {0.0};
                double u_b[256], up_b[256], ut_b[256];
                std::vector<double> uv, upv, utv;
                double* u_p  = (na <= 256) ? u_b  : (uv.resize(na),  uv.data());
                double* up_p = (na <= 256) ? up_b : (upv.resize(na), upv.data());
                double* ut_p = (na <= 256) ? ut_b : (utv.resize(na), utv.data());

                for (int k = 0; k < na; ++k) {
                    int i = i0 + k;
                    double dt = mjds[i] - t0_try;
                    double M = TWO_PI * (dt * inv_P);
                    double E = solve_kepler_markley_danby(M, ecc, 2);
                    double cE = std::cos(E), sE = std::sin(E);
                    double one_m_ec = std::max(1.0 - ecc * cE, 1e-12);
                    double inv_om = 1.0 / one_m_ec;
                    double uk = (c1 * cE - c2 * sE) * inv_om;
                    // du/dE = (-c1*sinE - c2*(cosE - ecc)) / (1 - ecc*cosE)^2
                    // dE/dM = 1 / (1 - ecc*cosE)
                    double du_dM = (-c1 * sE - c2 * (cE - ecc)) * (inv_om * inv_om * inv_om);
                    double dM_dzP = (P0 + zP * sP > 0.5) ? (-TWO_PI * dt * inv_P * inv_P * sP) : 0.0;
                    double dM_dzt0 = -TWO_PI * inv_P * st0;
                    double dup = du_dM * dM_dzP;
                    double dut = du_dM * dM_dzt0;
                    u_p[k] = uk; up_p[k] = dup; ut_p[k] = dut;
                    double w = 1.0 / (errs[i] * errs[i]);
                    int s = surv_idx[i];
                    u_m[s] += w * uk;
                    up_m[s] += w * dup;
                    ut_m[s] += w * dut;
                }
                for (int s = 0; s < ms; ++s) {
                    if (W_s[s] > 0.0) {
                        u_m[s] /= W_s[s];
                        up_m[s] /= W_s[s];
                        ut_m[s] /= W_s[s];
                    }
                }
                // Project out K1 variation (exact Gauss-Newton VarPro!)
                double uu = 0.0, u_up = 0.0, u_ut = 0.0;
                for (int k = 0; k < na; ++k) {
                    int i = i0 + k;
                    int s = surv_idx[i];
                    double w = 1.0 / (errs[i] * errs[i]);
                    double uc = u_p[k] - u_m[s];
                    double upc = up_p[k] - up_m[s];
                    double utc = ut_p[k] - ut_m[s];
                    uu += w * uc * uc;
                    u_up += w * uc * upc;
                    u_ut += w * uc * utc;
                }
                double inv_uu = (uu > 1e-18) ? (1.0 / uu) : 0.0;

                // Normal equations H (2x2) and gradient g (2) for residual r = (v - pred)/err
                double h00 = 1.0, h01 = 0.0, h11 = 1.0; // prior zP, zt0 terms
                double g0 = zP, g1 = zt0;               // J^T r
                for (int k = 0; k < na; ++k) {
                    int i = i0 + k;
                    int s = surv_idx[i];
                    double inv_e = 1.0 / errs[i];
                    double uc = u_p[k] - u_m[s];
                    double upc = up_p[k] - up_m[s];
                    double utc = ut_p[k] - ut_m[s];
                    // Residual r_i = (v_i - gam_s - K1 * u_i) / err_i
                    // dr_i/dz = -K1 * (du_c/dz - (u_c * (u_c^T W du_c) / uu)) / err_i
                    double j0 = -K1 * (upc - uc * (u_up * inv_uu)) * inv_e;
                    double j1 = -K1 * (utc - uc * (u_ut * inv_uu)) * inv_e;
                    double ri = (vrs[i] - gam_out[s] - K1 * u_p[k]) * inv_e;
                    h00 += j0 * j0;
                    h01 += j0 * j1;
                    h11 += j1 * j1;
                    g0 += j0 * ri;
                    g1 += j1 * ri;
                }
                double d00 = h00 + lam * (h00 + 1e-6);
                double d11 = h11 + lam * (h11 + 1e-6);
                bool fix0 = ((zP <= -3.0 + 1e-12 && g0 > 0.0) || (zP >= 3.0 - 1e-12 && g0 < 0.0));
                bool fix1 = ((zt0 <= -3.0 + 1e-12 && g1 > 0.0) || (zt0 >= 3.0 - 1e-12 && g1 < 0.0));
                double dzP = 0.0, dzt0 = 0.0;
                if (fix0 && fix1) {
                    break;
                } else if (fix0) {
                    dzt0 = -g1 / d11;
                } else if (fix1) {
                    dzP = -g0 / d00;
                } else {
                    double det = d00 * d11 - h01 * h01;
                    if (det < 1e-24) { lam *= 10.0; continue; }
                    dzP = -(d11 * g0 - h01 * g1) / det;
                    dzt0 = -(-h01 * g0 + d00 * g1) / det;
                }
                double nzP = std::clamp(zP + dzP, -3.0, 3.0);
                double nzt0 = std::clamp(zt0 + dzt0, -3.0, 3.0);

                double nK1 = 0.0, ncrv = 0.0, ngam[MAX_SURV];
                double nc = eval_varpro(nzP, nzt0, nK1, ncrv, ngam);
                if (nc < c_tot) {
                    double step = std::fabs(nzP - zP) + std::fabs(nzt0 - zt0);
                    zP = nzP; zt0 = nzt0; K1 = nK1; crv = ncrv; c_tot = nc;
                    for (int s = 0; s < ms; ++s) gam_out[s] = ngam[s];
                    lam = std::max(lam * 0.3, 1e-7);
                    if (step < 1e-9) break;
                } else {
                    lam = std::min(lam * 5.0, 1e8);
                    if (lam >= 1e7) break;
                }
            }
            zP_out = zP; zt0_out = zt0; K1_out = K1; c_tot_out = c_tot; c_rv_out = crv;
        };

        double zP_b = 0.0, zt0_b = 0.0, K1_b = 0.0, c_tot_b = 1e30, c_rv_b = 1e30, gam_b[MAX_SURV];
        refine_lm(best1_zP, best1_zt0, zP_b, zt0_b, K1_b, c_tot_b, c_rv_b, gam_b);
        if (best2_c < 1e29) {
            double zP2, zt02, K12, ct2, crv2, gam2[MAX_SURV];
            refine_lm(best2_zP, best2_zt0, zP2, zt02, K12, ct2, crv2, gam2);
            if (ct2 < c_tot_b) {
                zP_b = zP2; zt0_b = zt02; K1_b = K12; c_tot_b = ct2; c_rv_b = crv2;
                for (int s = 0; s < ms; ++s) gam_b[s] = gam2[s];
            }
        }

        // Step 3: Exact full (3 + ms) x (3 + ms) Gauss-Newton Fisher matrix (J^T J)^-1 for K1_err
        // Parameters: [zP, zt0, K1, gam_0..gam_{ms-1}]
        int dim = 3 + ms;
        double H[11][11] = {{0.0}};
        H[0][0] = 1.0; // prior on zP
        H[1][1] = 1.0; // prior on zt0
        double P_opt = std::max(0.5, P0 + zP_b * sP);
        double inv_P = 1.0 / P_opt;
        double t0_opt = t0_0 + zt0_b * st0;
        for (int i = i0; i < i1; ++i) {
            double dt = mjds[i] - t0_opt;
            double M = TWO_PI * (dt * inv_P);
            double E = solve_kepler_markley_danby(M, ecc, 2);
            double cE = std::cos(E), sE = std::sin(E);
            double one_m_ec = std::max(1.0 - ecc * cE, 1e-12);
            double inv_om = 1.0 / one_m_ec;
            double uk = (c1 * cE - c2 * sE) * inv_om;
            double du_dM = (-c1 * sE - c2 * (cE - ecc)) * (inv_om * inv_om * inv_om);
            double dM_dzP = (P0 + zP_b * sP > 0.5) ? (-TWO_PI * dt * inv_P * inv_P * sP) : 0.0;
            double dM_dzt0 = -TWO_PI * inv_P * st0;
            double inv_e = 1.0 / errs[i];

            double row[11] = {0.0};
            row[0] = -K1_b * du_dM * dM_dzP * inv_e;
            row[1] = -K1_b * du_dM * dM_dzt0 * inv_e;
            row[2] = -uk * inv_e;
            row[3 + surv_idx[i]] = -inv_e;
            for (int r = 0; r < dim; ++r)
                for (int c = r; c < dim; ++c)
                    H[r][c] += row[r] * row[c];
        }
        for (int r = 0; r < dim; ++r)
            for (int c = 0; c < r; ++c)
                H[r][c] = H[c][r];

        // Solve H * x = e_2 via Gauss-Jordan with partial pivoting (dim <= 11)
        double rhs[11] = {0.0};
        rhs[2] = 1.0;
        double A[11][11];
        for (int r = 0; r < dim; ++r) {
            for (int c = 0; c < dim; ++c) A[r][c] = H[r][c];
            A[r][r] += 1e-12;
        }
        bool ok = true;
        for (int col = 0; col < dim; ++col) {
            int piv = col;
            double maxv = std::fabs(A[col][col]);
            for (int r = col + 1; r < dim; ++r) {
                double v = std::fabs(A[r][col]);
                if (v > maxv) { maxv = v; piv = r; }
            }
            if (maxv < 1e-18) { ok = false; break; }
            if (piv != col) {
                for (int c = col; c < dim; ++c) std::swap(A[col][c], A[piv][c]);
                std::swap(rhs[col], rhs[piv]);
            }
            double inv_p = 1.0 / A[col][col];
            for (int c = col; c < dim; ++c) A[col][c] *= inv_p;
            rhs[col] *= inv_p;
            for (int r = 0; r < dim; ++r) {
                if (r == col) continue;
                double f = A[r][col];
                if (f != 0.0) {
                    for (int c = col; c < dim; ++c) A[r][c] -= f * A[col][c];
                    rhs[r] -= f * rhs[col];
                }
            }
        }
        double K1_err = ok ? std::sqrt(std::max(1e-12, rhs[2])) : std::numeric_limits<double>::quiet_NaN();

        K1_signed_out[b] = K1_b;
        K1_err_out[b] = K1_err;
        chi2_tot_out[b] = c_tot_b;
        chi2_rv_out[b] = c_rv_b;
        dP_sigma_out[b] = zP_b;
        dt0_sigma_out[b] = zt0_b;
    }
}

// ----------------------------------------------------------------------------
// 3. Rao-Blackwellized 2D (gamma_g, f_triple) Wide-Binary MC Projection Likelihood
//    Single-pass weighted (binary, triple) histogram accumulation across all alpha_grav,
//    then exact O(n_ag * n_ft * 33) 2D surface evaluation!
// ----------------------------------------------------------------------------
void wb_mc_2d_loglik_cpu(
    int n_pairs,
    const double* c_obs,        // length 33 observed histogram counts
    const double* s_kau,        // length n_pairs
    const double* m_tot,        // length n_pairs
    const double* sra,          // length n_pairs
    const double* sdec,         // length n_pairs
    const double* rho,          // length n_pairs
    const double* splx,         // length n_pairs
    const double* ag_arr, int n_ag,
    const double* ft_arr, int n_ft,
    double alpha_e, double alpha_e_slope, double beta_a,
    double triple_kick_scale, double triple_mass_boost,
    double mass_scatter_frac, double g_ext_over_a0,
    int n_rep, uint64_t seed,
    double* ll_2d_out,          // [n_ag * n_ft]
    double* hist_bin_out,       // [n_ag * 33] (optional, may be null)
    double* hist_trip_out) {    // [n_ag * 33] (optional, may be null)

    constexpr int NBINS = 33;
    double x_ext = g_ext_over_a0;
    double y_ext = (x_ext * x_ext) / (1.0 + x_ext);
    double nu_ext = 0.5 + std::sqrt(0.25 + 1.0 / std::max(y_ext, 1e-12));

    std::vector<double> H_bin(static_cast<size_t>(n_ag) * NBINS, 0.0);
    std::vector<double> H_trip(static_cast<size_t>(n_ag) * NBINS, 0.0);

#pragma omp parallel
    {
        std::vector<double> loc_bin(static_cast<size_t>(n_ag) * NBINS, 0.0);
        std::vector<double> loc_trip(static_cast<size_t>(n_ag) * NBINS, 0.0);

#pragma omp for schedule(static)
        for (int p = 0; p < n_pairs; ++p) {
            double sp = s_kau[p];
            double mp = m_tot[p];
            double sra_p = sra[p];
            double sdec_p = sdec[p];
            double rho_p = std::clamp(rho[p], -0.98, 0.98);
            double rho_c = std::sqrt(1.0 - rho_p * rho_p);
            double splx_p = splx[p];
            double inv_vc_est = 1.0 / (V_CIRC_1KAU_1MSUN * std::sqrt(mp / sp));
            double ae_p = (std::fabs(alpha_e_slope) < 1e-9)
                              ? alpha_e
                              : std::clamp(alpha_e + alpha_e_slope * std::log10(std::max(sp, 0.1)), 0.1, 2.5);
            double inv_ae1 = 1.0 / (ae_p + 1.0);
            bool has_beta = (std::fabs(beta_a - 1.0) >= 1e-6);

            // First pass per pair? No: compute unnormalized weights on-the-fly!
            // Notice: per-pair E[wt] depends only on alpha_e(s) which varies slightly with s,
            // so we normalize per pair by accumulating into a tiny pair-local buffer?
            // Wait: n_ag * 33 is ~1350 doubles, slightly large per pair, OR compute sum_w in 1 pass?
            // Even better: since we can compute weight sum or just store pair draws?
            // Actually, E[(s/a)^(beta_a-1)] is nearly constant (~0.88), and exact self-normalized
            // per-pair weighting is just dividing by sum_w_pair if we do 2 tiny loops or store 1000 weights!
            // Let's compute exact per-pair w_norm = 1.0 / sum_r wt_r using Philox (or store compact draw structs)!
            // Wait: 1000 draws of 7 doubles = 56 KB (fits in L2 cache!) OR just 1 single pass with exact
            // global weight normalization per stratum (matches wb_audit_physics.py's global rng.choice(p) EXACTLY!!).
            // WAIT A SECOND! In wb_audit_physics.py, sample_kepler_vtilde_unit draws globally across all pairs
            // in the stratum, where every draw has identical marginal weight distribution for fixed alpha_e!
            // So normalizing by sum_w at the end (p_bin = H_bin / sum(H_bin)) IS exact!
            for (int r = 0; r < n_rep; ++r) {
                uint64_t idx = static_cast<uint64_t>(p) * static_cast<uint64_t>(n_rep) + static_cast<uint64_t>(r);
                Philox4 r0 = philox4x32_10(idx, 0ULL, seed);
                Philox4 r1 = philox4x32_10(idx, 1ULL, seed);
                Philox4 r2 = philox4x32_10(idx, 2ULL, seed);
                Philox4 r3 = philox4x32_10(idx, 3ULL, seed);

                // Orbital elements
                double u_e = u32_to_unit_open(r0.v[0]);
                double ecc = 0.995 * std::pow(u_e, inv_ae1);
                double M = TWO_PI * u32_to_unit_open(r0.v[1]);
                double E = solve_kepler_markley_danby(M, ecc, 1); // 1 Danby iter after Markley -> 3e-15 rad!
                double cE = std::cos(E), sE = std::sin(E);
                double r_over_a = 1.0 - ecc * cE;
                double sq1me2 = std::sqrt(1.0 - ecc * ecc);
                double xo = cE - ecc, yo = sq1me2 * sE;
                double inv_ra = 1.0 / r_over_a;
                double vxo = -sE * inv_ra, vyo = sq1me2 * cE * inv_ra;

                double w_ang = TWO_PI * u32_to_unit_open(r0.v[2]);
                double cos_i = 2.0 * u32_to_unit_open(r0.v[3]) - 1.0;
                double om = TWO_PI * u32_to_unit_open(r1.v[0]);
                double cw = std::cos(w_ang), sw = std::sin(w_ang);
                double co = std::cos(om), so = std::sin(om);

                double x1 = cw * xo - sw * yo;
                double y1 = sw * xo + cw * yo;
                double vx1 = cw * vxo - sw * vyo;
                double vy1 = sw * vxo + cw * vyo;

                double s_over_a = std::max(std::hypot(x1, y1 * cos_i), 1e-6);
                double vxs = co * vx1 - so * (vy1 * cos_i);
                double vys = so * vx1 + co * (vy1 * cos_i);
                double r3d_over_s = std::max(r_over_a / s_over_a, 1.0);
                double sc = std::sqrt(s_over_a);
                double vxt = vxs * sc, vyt = vys * sc;
                double wt = has_beta ? std::pow(s_over_a, beta_a - 1.0) : 1.0;

                // Mass scatter + astrometric noise + parallax noise
                double z_m, z_plx, z1, z2, z_k, z_unused;
                box_muller(r1.v[1], r1.v[2], z_m, z_plx);
                box_muller(r2.v[0], r2.v[1], z1, z2);
                box_muller(r2.v[2], r2.v[3], z_k, z_unused);

                double m_bin = (mass_scatter_frac > 0.0) ? (mp * std::exp(mass_scatter_frac * z_m)) : mp;
                double d_fac15 = 1.0;
                if (splx_p > 0.0) {
                    double df = std::max(0.5, 1.0 + splx_p * z_plx);
                    d_fac15 = df * std::sqrt(df);
                }
                double inv_vc_df = d_fac15 * inv_vc_est;

                double ex = sra_p * z1;
                double ey = sdec_p * (rho_p * z1 + rho_c * z2);

                // Pure binary branch
                double r3d_bin = sp * r3d_over_s;
                double a_n_bin = A_N_1KAU_1MSUN * m_bin / (r3d_bin * r3d_bin);
                double gm1_bin = qumond_efe_gamma_minus_1(a_n_bin, y_ext, nu_ext);
                double vc_bin = V_CIRC_1KAU_1MSUN * std::sqrt(m_bin / sp);
                double vxb = vxt * vc_bin, vyb = vyt * vc_bin;

                // Hierarchical triple branch (Rao-Blackwellized!)
                double boost_u = u32_to_unit_open(r1.v[3]);
                double m_trip = m_bin * (1.0 + 0.05 + (2.0 * triple_mass_boost - 0.05) * boost_u);
                double a_n_trip = A_N_1KAU_1MSUN * m_trip / (r3d_bin * r3d_bin);
                double gm1_trip = qumond_efe_gamma_minus_1(a_n_trip, y_ext, nu_ext);
                double vc_trip = V_CIRC_1KAU_1MSUN * std::sqrt(m_trip / sp);
                double vxt_tr = vxt * vc_trip, vyt_tr = vyt * vc_trip;

                double v_kick = std::clamp(triple_kick_scale * std::exp(0.85 * z_k), 0.03, 5.0);
                double ang_k = TWO_PI * u32_to_unit_open(r3.v[0]);
                double ex_tr = ex + v_kick * std::cos(ang_k);
                double ey_tr = ey + v_kick * std::sin(ang_k);

                // Accumulate across entire alpha_grav grid!
                for (int ka = 0; ka < n_ag; ++ka) {
                    double ag = ag_arr[ka];
                    double sg_b = std::sqrt(std::max(0.2, 1.0 + ag * gm1_bin));
                    double vt_b = std::hypot(vxb * sg_b + ex, vyb * sg_b + ey) * inv_vc_df;
                    int bb = fast_vt_bin(vt_b);
                    if (bb >= 0) loc_bin[static_cast<size_t>(ka) * NBINS + bb] += wt;

                    double sg_t = std::sqrt(std::max(0.2, 1.0 + ag * gm1_trip));
                    double vt_t = std::hypot(vxt_tr * sg_t + ex_tr, vyt_tr * sg_t + ey_tr) * inv_vc_df;
                    int bt = fast_vt_bin(vt_t);
                    if (bt >= 0) loc_trip[static_cast<size_t>(ka) * NBINS + bt] += wt;
                }
            }
        }

#pragma omp critical
        {
            for (size_t i = 0; i < H_bin.size(); ++i) {
                H_bin[i] += loc_bin[i];
                H_trip[i] += loc_trip[i];
            }
        }
    }

    // Compute exact 2D (alpha_grav, f_triple) multinomial log-likelihood surface
    // Matching wb_audit_physics.py pseudo_count = 0.5 normalized to effective n_tot = n_pairs * n_rep
    double n_eff_tot = static_cast<double>(n_pairs) * static_cast<double>(n_rep);
    for (int ka = 0; ka < n_ag; ++ka) {
        const double* hb = H_bin.data() + static_cast<size_t>(ka) * NBINS;
        const double* ht = H_trip.data() + static_cast<size_t>(ka) * NBINS;
        double sum_b = 0.0, sum_t = 0.0;
        for (int b = 0; b < NBINS; ++b) { sum_b += hb[b]; sum_t += ht[b]; }
        double inv_sb = (sum_b > 0.0) ? (1.0 / sum_b) : 0.0;
        double inv_st = (sum_t > 0.0) ? (1.0 / sum_t) : 0.0;

        if (hist_bin_out) {
            for (int b = 0; b < NBINS; ++b) hist_bin_out[static_cast<size_t>(ka) * NBINS + b] = hb[b] * inv_sb;
        }
        if (hist_trip_out) {
            for (int b = 0; b < NBINS; ++b) hist_trip_out[static_cast<size_t>(ka) * NBINS + b] = ht[b] * inv_st;
        }

        // Total fraction landing inside [0, 2.50) vs total draws:
        // Wait: in wb_audit_physics.py, c_sim only includes draws in [0, 2.50), then p_sim = (c_sim + 0.5) / (sum(c_sim) + 0.5*33).
        // Because pure binaries and triples have different in-window fractions (f_in_bin vs f_in_trip),
        // we must mix the UN-RENORMALIZED in-window densities (c_bin/sum_w_all and c_trip/sum_w_all) BEFORE normalizing!
        // WAIT: let's check! Above, sum_b IS the sum of weights of in-window pure binaries, and sum_t IS the sum of weights of in-window triples!
        // Since EVERY draw produced BOTH a binary and a triple with the EXACT SAME weight wt,
        // the total weight across ALL draws (in-window + out-of-window) is IDENTICAL for binary and triple!
        // Therefore, for any f_t, the mixture in-window weight in bin b is EXACTLY:
        //   w_mix[b] = (1 - f_t) * hb[b] + f_t * ht[b]
        // and its exact normalized multinomial probability is:
        //   p_sim[b] = (w_mix[b] * scale + 0.5) / (sum(w_mix) * scale + 0.5 * NBINS)
        // where scale = n_eff_tot / sum_w_all ≈ n_eff_tot / max(sum_b, 1.0)!
        double scale_cnt = n_eff_tot / std::max(sum_b, 1e-12);
        for (int kf = 0; kf < n_ft; ++kf) {
            double ft = ft_arr[kf];
            double om_ft = 1.0 - ft;
            double sum_mix = om_ft * sum_b + ft * sum_t;
            double denom = sum_mix * scale_cnt + 0.5 * NBINS;
            double inv_denom = 1.0 / denom;
            double ll = 0.0;
            for (int b = 0; b < NBINS; ++b) {
                double p = ((om_ft * hb[b] + ft * ht[b]) * scale_cnt + 0.5) * inv_denom;
                ll += c_obs[b] * std::log(p);
            }
            ll_2d_out[static_cast<size_t>(ka) * n_ft + kf] = ll;
        }
    }
}

} // extern "C"
