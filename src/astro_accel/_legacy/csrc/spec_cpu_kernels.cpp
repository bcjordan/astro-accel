// Unified C++17 OpenMP + SIMD Spectral Fitting & Template Matching Kernels
// Portable across x86_64 (AVX2/AVX-512) and Apple Silicon ARM64 (NEON).
// Zero external dependencies beyond standard C++17 + optional OpenMP.

#include <cmath>
#include <cstdint>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

// ============================================================================
// 1. Fused Register-Tiled SED Template Chi2 Matching + Exact FP64 Top-K Re-Score
// ============================================================================
extern "C" void cpu_fused_sed_chi2(
    const double* __restrict__ F_d,
    const double* __restrict__ W_d,
    const float*  __restrict__ WF_n,
    const float*  __restrict__ W_n,
    const float*  __restrict__ T_t,   // (B, M) transposed FP32 for contiguous SIMD across templates
    const float*  __restrict__ T2_t,  // (B, M) transposed FP32
    const double* __restrict__ T_d,   // (M, B) FP64 for exact Top-K rescore
    int N, int M, int B,
    int32_t* __restrict__ out_idx,
    double*  __restrict__ out_chi2,
    double*  __restrict__ out_scale
) {
    constexpr int TOPK = 16;
    constexpr int BLK = 256;

    #pragma omp parallel for schedule(static)
    for (int g = 0; g < N; ++g) {
        const float* wfg = WF_n + (size_t)g * B;
        const float* wg  = W_n  + (size_t)g * B;

        float top_gain[TOPK];
        int   top_idx[TOPK];
        for (int k = 0; k < TOPK; ++k) { top_gain[k] = -1.0f; top_idx[k] = 0; }
        float min_gain = -1.0f;
        int   min_pos  = 0;

        alignas(32) float num_buf[BLK];
        alignas(32) float den_buf[BLK];

        for (int t0 = 0; t0 < M; t0 += BLK) {
            int len = (t0 + BLK <= M) ? BLK : (M - t0);
            for (int j = 0; j < len; ++j) { num_buf[j] = 0.0f; den_buf[j] = 0.0f; }

            for (int b = 0; b < B; ++b) {
                const float wfb = wfg[b];
                const float wb  = wg[b];
                const float* tb  = T_t  + (size_t)b * M + t0;
                const float* t2b = T2_t + (size_t)b * M + t0;
                #pragma omp simd
                for (int j = 0; j < len; ++j) {
                    num_buf[j] += wfb * tb[j];
                    den_buf[j] += wb  * t2b[j];
                }
            }

            for (int j = 0; j < len; ++j) {
                float nu = num_buf[j];
                float de = den_buf[j];
                float gain = (nu > 0.0f && de > 1e-30f) ? (nu * nu / de) : 0.0f;
                if (gain > min_gain) {
                    top_gain[min_pos] = gain;
                    top_idx[min_pos]  = t0 + j;
                    float mg = top_gain[0];
                    int   mp = 0;
                    for (int k = 1; k < TOPK; ++k) {
                        if (top_gain[k] < mg) { mg = top_gain[k]; mp = k; }
                    }
                    min_gain = mg;
                    min_pos  = mp;
                }
            }
        }

        const double* fd = F_d + (size_t)g * B;
        const double* wd = W_d + (size_t)g * B;
        int    best_t = 0;
        double best_c = 1e300;
        double best_s = 0.0;
        for (int k = 0; k < TOPK; ++k) {
            int t = top_idx[k];
            const double* tr = T_d + (size_t)t * B;
            double num = 0.0, den = 0.0;
            for (int b = 0; b < B; ++b) {
                num += wd[b] * fd[b] * tr[b];
                den += wd[b] * tr[b] * tr[b];
            }
            double s = (num > 0.0) ? (num / std::max(den, 1e-30)) : 0.0;
            double chi2 = 0.0;
            for (int b = 0; b < B; ++b) {
                double r = fd[b] - s * tr[b];
                chi2 += wd[b] * r * r;
            }
            if (chi2 < best_c || (chi2 == best_c && t < best_t)) {
                best_c = chi2;
                best_t = t;
                best_s = s;
            }
        }
        out_idx[g]   = best_t;
        out_chi2[g]  = best_c;
        out_scale[g] = best_s;
    }
}

// ============================================================================
// 2. Batched 12-Parameter QSO Multi-Line Levenberg-Marquardt (FP64 Preconditioned)
// ============================================================================
static constexpr int NP12 = 12;
static constexpr double O3_RATIO_INV = 1.0 / 2.98;
static constexpr double C_LO12[NP12] = {
    -50.0, -50.0, 0.0, 0.0, -600.0, 45.0, 0.0, -900.0, 0.0, 0.0, -4500.0, 500.0
};
static constexpr double C_HI12[NP12] = {
    200.0, 50.0, 150.0, 200.0, 600.0, 260.0, 150.0, 350.0, 150.0, 200.0, 4500.0, 5500.0
};

template<int N>
static inline bool cholesky_solve_n(const double A[N][N], const double b[N], double x[N]) {
    double L[N][N];
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (s <= 1e-24 || !std::isfinite(s)) return false;
                L[i][j] = std::sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    double y[N];
    for (int i = 0; i < N; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = N - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < N; ++k) s -= L[k][i] * x[k];
        x[i] = s / L[i][i];
    }
    return true;
}

extern "C" void cpu_batched_lm_qso12(
    const double* __restrict__ flux_all,
    const double* __restrict__ ivar_all,
    const double* __restrict__ p_init_all,
    const double* __restrict__ x_arr,
    const double* __restrict__ fe_arr,
    const double* __restrict__ vhb_arr,
    const double* __restrict__ vo3a_arr,
    const double* __restrict__ vo3b_arr,
    int N_spec, int N_pix, int max_iter,
    double* __restrict__ p_out_all,
    double* __restrict__ chi2_out_all
) {
    #pragma omp parallel for schedule(dynamic, 32)
    for (int s = 0; s < N_spec; ++s) {
        const double* flux = flux_all + (size_t)s * N_pix;
        const double* ivar = ivar_all + (size_t)s * N_pix;
        double p[NP12];
        for (int j = 0; j < NP12; ++j) {
            p[j] = std::clamp(p_init_all[(size_t)s * NP12 + j], C_LO12[j], C_HI12[j]);
        }

        auto eval_chi2 = [&](const double pv[NP12]) -> double {
            double c0 = pv[0], c1 = pv[1], a_fe = pv[2];
            double a_o3c = pv[3], v_o3c = pv[4], s_o3c = pv[5];
            double a_o3w = pv[6], dv_o3w = pv[7];
            double a_hbn = pv[8], a_hbb = pv[9], v_hbb = pv[10], s_hbb = pv[11];
            double inv_sc = 1.0 / s_o3c;
            double inv_sw = 1.0 / (2.8 * s_o3c);
            double inv_sb = 1.0 / s_hbb;
            double v_o3w  = v_o3c + dv_o3w;
            double c2 = 0.0;
            for (int i = 0; i < N_pix; ++i) {
                double w = ivar[i];
                if (w <= 0.0) continue;
                double u5c = (vo3a_arr[i] - v_o3c) * inv_sc;
                double u4c = (vo3b_arr[i] - v_o3c) * inv_sc;
                double o3c = std::exp(-0.5 * u5c * u5c) + std::exp(-0.5 * u4c * u4c) * O3_RATIO_INV;
                double u5w = (vo3a_arr[i] - v_o3w) * inv_sw;
                double u4w = (vo3b_arr[i] - v_o3w) * inv_sw;
                double o3w = std::exp(-0.5 * u5w * u5w) + std::exp(-0.5 * u4w * u4w) * O3_RATIO_INV;
                double uhbn = (vhb_arr[i] - v_o3c) * inv_sc;
                double uhbb = (vhb_arr[i] - v_hbb) * inv_sb;
                double m = c0 + c1 * x_arr[i] + a_fe * fe_arr[i]
                         + a_o3c * o3c + a_o3w * o3w
                         + a_hbn * std::exp(-0.5 * uhbn * uhbn)
                         + a_hbb * std::exp(-0.5 * uhbb * uhbb);
                double r = flux[i] - m;
                c2 += w * r * r;
            }
            return c2;
        };

        double chi2 = eval_chi2(p);
        double lam = 1e-3, nu = 2.0;
        bool need_jac = true;
        double H[NP12][NP12], g[NP12];

        for (int iter = 0; iter < max_iter; ++iter) {
            if (need_jac) {
                for (int a = 0; a < NP12; ++a) {
                    g[a] = 0.0;
                    for (int b = 0; b < NP12; ++b) H[a][b] = 0.0;
                }
                double c0 = p[0], c1 = p[1], a_fe = p[2];
                double a_o3c = p[3], v_o3c = p[4], s_o3c = p[5];
                double a_o3w = p[6], dv_o3w = p[7];
                double a_hbn = p[8], a_hbb = p[9], v_hbb = p[10], s_hbb = p[11];
                double inv_sc = 1.0 / s_o3c;
                double inv_sw = 1.0 / (2.8 * s_o3c);
                double inv_sb = 1.0 / s_hbb;
                double v_o3w  = v_o3c + dv_o3w;

                for (int i = 0; i < N_pix; ++i) {
                    double w = ivar[i];
                    if (w <= 0.0) continue;
                    double xi = x_arr[i], fei = fe_arr[i];
                    double u5c = (vo3a_arr[i] - v_o3c) * inv_sc;
                    double u4c = (vo3b_arr[i] - v_o3c) * inv_sc;
                    double g5c = std::exp(-0.5 * u5c * u5c);
                    double g4c = std::exp(-0.5 * u4c * u4c) * O3_RATIO_INV;
                    double o3c = g5c + g4c;

                    double u5w = (vo3a_arr[i] - v_o3w) * inv_sw;
                    double u4w = (vo3b_arr[i] - v_o3w) * inv_sw;
                    double g5w = std::exp(-0.5 * u5w * u5w);
                    double g4w = std::exp(-0.5 * u4w * u4w) * O3_RATIO_INV;
                    double o3w = g5w + g4w;

                    double uhbn = (vhb_arr[i] - v_o3c) * inv_sc;
                    double ghbn = std::exp(-0.5 * uhbn * uhbn);
                    double uhbb = (vhb_arr[i] - v_hbb) * inv_sb;
                    double ghbb = std::exp(-0.5 * uhbb * uhbb);

                    double m = c0 + c1 * xi + a_fe * fei
                             + a_o3c * o3c + a_o3w * o3w + a_hbn * ghbn + a_hbb * ghbb;
                    double wr = w * (flux[i] - m);
                    double do3w_dv = (u5w * g5w + u4w * g4w) * inv_sw;

                    double J[NP12];
                    J[0] = 1.0; J[1] = xi; J[2] = fei; J[3] = o3c;
                    J[4] = a_o3c * (u5c * g5c + u4c * g4c) * inv_sc + a_o3w * do3w_dv + a_hbn * (uhbn * ghbn) * inv_sc;
                    J[5] = a_o3c * (u5c * u5c * g5c + u4c * u4c * g4c) * inv_sc
                         + a_o3w * (u5w * u5w * g5w + u4w * u4w * g4w) * inv_sc
                         + a_hbn * (uhbn * uhbn * ghbn) * inv_sc;
                    J[6] = o3w; J[7] = a_o3w * do3w_dv; J[8] = ghbn; J[9] = ghbb;
                    J[10] = a_hbb * (uhbb * ghbb) * inv_sb;
                    J[11] = a_hbb * (uhbb * uhbb * ghbb) * inv_sb;

                    for (int a = 0; a < NP12; ++a) {
                        g[a] += J[a] * wr;
                        double wja = w * J[a];
                        for (int b = a; b < NP12; ++b) H[a][b] += wja * J[b];
                    }
                }
                for (int a = 0; a < NP12; ++a)
                    for (int b = a + 1; b < NP12; ++b) H[b][a] = H[a][b];
                need_jac = false;
            }

            double A[NP12][NP12], rhs[NP12], inv_s[NP12], dp_s[NP12], dp[NP12];
            bool act[NP12];
            for (int a = 0; a < NP12; ++a) {
                act[a] = (p[a] <= C_LO12[a] + 1e-12 && g[a] < 0.0) ||
                         (p[a] >= C_HI12[a] - 1e-12 && g[a] > 0.0);
                inv_s[a] = 1.0 / std::sqrt(std::max(H[a][a], 1e-12));
            }
            for (int a = 0; a < NP12; ++a) {
                rhs[a] = act[a] ? 0.0 : (g[a] * inv_s[a]);
                for (int b = 0; b < NP12; ++b) {
                    A[a][b] = (act[a] || act[b]) ? ((a == b) ? 1.0 : 0.0) : (H[a][b] * inv_s[a] * inv_s[b]);
                }
                if (!act[a]) A[a][a] += lam;
            }
            if (!cholesky_solve_n<NP12>(A, rhs, dp_s)) {
                for (int a = 0; a < NP12; ++a)
                    if (!act[a]) A[a][a] += 10.0 * lam + 1e-4;
                if (!cholesky_solve_n<NP12>(A, rhs, dp_s)) break;
            }
            for (int a = 0; a < NP12; ++a) dp[a] = dp_s[a] * inv_s[a];
            double p_try[NP12], pred = 0.0, max_rel = 0.0;
            for (int a = 0; a < NP12; ++a) {
                p_try[a] = std::clamp(p[a] + dp[a], C_LO12[a], C_HI12[a]);
                double adp = p_try[a] - p[a];
                pred += adp * (lam * std::max(H[a][a], 1e-12) * adp + g[a]);
                max_rel = std::max(max_rel, std::abs(adp) / (std::abs(p[a]) + 1.0));
            }
            double c2_try = eval_chi2(p_try);
            double act_red = chi2 - c2_try;
            if (act_red > 0.0) {
                for (int a = 0; a < NP12; ++a) p[a] = p_try[a];
                chi2 = c2_try;
                double rho = act_red / std::max(pred, 1e-30);
                double t = 2.0 * rho - 1.0;
                lam = std::max(1e-12, lam * std::max(1.0 / 3.0, 1.0 - t * t * t));
                nu = 2.0;
                need_jac = true;
                if (max_rel < 1e-10 || act_red < 1e-12 * std::max(chi2, 1.0)) break;
            } else {
                lam = std::min(1e12, lam * nu);
                nu = std::min(1e6, nu * 2.0);
                if (lam >= 1e11 || max_rel < 1e-12) break;
            }
        }
        for (int j = 0; j < NP12; ++j) p_out_all[(size_t)s * NP12 + j] = p[j];
        chi2_out_all[s] = chi2;
    }
}

// ============================================================================
// 3. Fused van Groningen & Wanders (1992) [O III] Differential Rescaling
// ============================================================================
static constexpr int VNP = 5;
static constexpr int VHW = 10;
static constexpr int VKLEN = 21;
static constexpr double VLO[VNP] = {0.2, -2.5, 0.35, -30.0, -30.0};
static constexpr double VHI[VNP] = {5.0,  2.5, 5.0,   30.0,  30.0};

extern "C" void cpu_vgw92_lm(
    const double* __restrict__ flux_a_all,
    const double* __restrict__ ivar_a_all,
    const double* __restrict__ flux_b_all,
    const double* __restrict__ p_init_all,
    const double* __restrict__ x_arr,
    double dlam_pix, int N_pairs, int N_pix, int max_iter,
    double* __restrict__ p_out_all,
    double* __restrict__ chi2_out_all
) {
    #pragma omp parallel for schedule(dynamic, 32)
    for (int pid = 0; pid < N_pairs; ++pid) {
        const double* fa = flux_a_all + (size_t)pid * N_pix;
        const double* wa = ivar_a_all + (size_t)pid * N_pix;
        const double* fb = flux_b_all + (size_t)pid * N_pix;
        double p[VNP];
        for (int k = 0; k < VNP; ++k) p[k] = std::clamp(p_init_all[(size_t)pid * VNP + k], VLO[k], VHI[k]);

        double kw[VKLEN], kwd[VKLEN], kws[VKLEN];
        auto build_k = [&](double dlam, double sig_k) {
            double inv_s2 = 1.0 / (sig_k * sig_k);
            double inv_s3 = inv_s2 / sig_k;
            for (int k = 0; k < VKLEN; ++k) {
                double dl = (double)(k - VHW) * dlam_pix + dlam;
                double dl2 = dl * dl;
                double w = std::exp(-0.5 * dl2 * inv_s2);
                kw[k] = w; kwd[k] = -dl * inv_s2 * w; kws[k] = dl2 * inv_s3 * w;
            }
        };
        auto eval_c2 = [&](const double pv[VNP]) -> double {
            build_k(pv[1], pv[2]);
            double s_sc = pv[0], b0 = pv[3], b1 = pv[4], c2 = 0.0;
            for (int i = 0; i < N_pix; ++i) {
                double wi = wa[i]; if (wi <= 0.0) continue;
                int j0 = std::max(0, i - VHW), j1 = std::min(N_pix, i + VHW + 1);
                double sw = 0.0, sb = 0.0;
                for (int j = j0; j < j1; ++j) { double w = kw[j - i + VHW]; sw += w; sb += w * fb[j]; }
                double m = s_sc * (sb / std::max(sw, 1e-30)) + b0 + b1 * x_arr[i];
                double r = fa[i] - m;
                c2 += wi * r * r;
            }
            return c2;
        };

        double chi2 = eval_c2(p), lam = 1e-3, nu = 2.0;
        bool need_jac = true;
        double H[VNP][VNP], g[VNP];
        for (int iter = 0; iter < max_iter; ++iter) {
            if (need_jac) {
                build_k(p[1], p[2]);
                for (int a = 0; a < VNP; ++a) { g[a] = 0.0; for (int b = 0; b < VNP; ++b) H[a][b] = 0.0; }
                double s_sc = p[0], b0 = p[3], b1 = p[4];
                for (int i = 0; i < N_pix; ++i) {
                    double wi = wa[i]; if (wi <= 0.0) continue;
                    int j0 = std::max(0, i - VHW), j1 = std::min(N_pix, i + VHW + 1);
                    double sw = 0.0, sb = 0.0, sd = 0.0, sdb = 0.0, ss = 0.0, ssb = 0.0;
                    for (int j = j0; j < j1; ++j) {
                        int kj = j - i + VHW; double b = fb[j];
                        sw += kw[kj]; sb += kw[kj] * b;
                        sd += kwd[kj]; sdb += kwd[kj] * b;
                        ss += kws[kj]; ssb += kws[kj] * b;
                    }
                    double inv_sw = 1.0 / std::max(sw, 1e-30);
                    double c = sb * inv_sw;
                    double J[VNP] = {c, s_sc * (sdb - c * sd) * inv_sw, s_sc * (ssb - c * ss) * inv_sw, 1.0, x_arr[i]};
                    double wr = wi * (fa[i] - (s_sc * c + b0 + b1 * x_arr[i]));
                    for (int a = 0; a < VNP; ++a) {
                        g[a] += J[a] * wr;
                        double wja = wi * J[a];
                        for (int b = a; b < VNP; ++b) H[a][b] += wja * J[b];
                    }
                }
                for (int a = 0; a < VNP; ++a) for (int b = a + 1; b < VNP; ++b) H[b][a] = H[a][b];
                need_jac = false;
            }
            double A[VNP][VNP], rhs[VNP], dp[VNP];
            bool act[VNP];
            for (int a = 0; a < VNP; ++a) act[a] = (p[a] <= VLO[a] + 1e-12 && g[a] < 0.0) || (p[a] >= VHI[a] - 1e-12 && g[a] > 0.0);
            for (int a = 0; a < VNP; ++a) {
                rhs[a] = act[a] ? 0.0 : g[a];
                for (int b = 0; b < VNP; ++b) A[a][b] = (act[a] || act[b]) ? ((a == b) ? 1.0 : 0.0) : H[a][b];
                if (!act[a]) A[a][a] += lam * std::max(H[a][a], 1e-6);
            }
            if (!cholesky_solve_n<VNP>(A, rhs, dp)) {
                for (int a = 0; a < VNP; ++a) if (!act[a]) A[a][a] += 10.0 * lam * std::max(H[a][a], 1e-6) + 1e-4;
                if (!cholesky_solve_n<VNP>(A, rhs, dp)) break;
            }
            double ptry[VNP], pred = 0.0, max_rel = 0.0;
            for (int a = 0; a < VNP; ++a) {
                ptry[a] = std::clamp(p[a] + dp[a], VLO[a], VHI[a]);
                double adp = ptry[a] - p[a];
                pred += adp * (lam * std::max(H[a][a], 1e-6) * adp + g[a]);
                max_rel = std::max(max_rel, std::abs(adp) / (std::abs(p[a]) + 1.0));
            }
            double c2_try = eval_c2(ptry);
            double act_red = chi2 - c2_try;
            if (act_red > 0.0) {
                for (int a = 0; a < VNP; ++a) p[a] = ptry[a];
                chi2 = c2_try;
                double rho = act_red / std::max(pred, 1e-30), t = 2.0 * rho - 1.0;
                lam = std::max(1e-12, lam * std::max(1.0 / 3.0, 1.0 - t * t * t));
                nu = 2.0; need_jac = true;
                if (max_rel < 1e-10 || act_red < 1e-12 * std::max(chi2, 1.0)) break;
            } else {
                lam = std::min(1e12, lam * nu); nu = std::min(1e6, nu * 2.0);
                if (lam >= 1e11 || max_rel < 1e-12) break;
            }
        }
        for (int k = 0; k < VNP; ++k) p_out_all[(size_t)pid * VNP + k] = p[k];
        chi2_out_all[pid] = chi2;
    }
}

// ============================================================================
// 4. Parallel 1D Matched-Filter Emission-Line Scanner (L1-Cache Resident)
// ============================================================================
extern "C" void cpu_matched_filter_1d(
    const float* __restrict__ flux_all,
    const float* __restrict__ ivar_all,
    const float* __restrict__ T_all,
    const int32_t* __restrict__ c_idx,
    const float* __restrict__ x_win,
    int N_spec, int N_pix, int N_z, int N_w, int win_len,
    float* __restrict__ out_best_snr,
    int32_t* __restrict__ out_best_iz,
    int32_t* __restrict__ out_best_iw
) {
    const int half_win = win_len / 2;
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < N_spec; ++s) {
        const float* F = flux_all + (size_t)s * N_pix;
        const float* I = ivar_all + (size_t)s * N_pix;
        float best_snr = -1e30f;
        int best_iz = 0, best_iw = 0;

        for (int iz = 0; iz < N_z; ++iz) {
            const int c0p = c_idx[iz] - half_win;
            const float* fwin = F + c0p;
            const float* iwin = I + c0p;

            float w0 = 0.0f, wx = 0.0f;
            int n_val = 0;
            for (int m = 0; m < win_len; ++m) {
                float wt = iwin[m];
                n_val += (wt > 0.0f);
                w0 += wt;
                wx += wt * x_win[m];
            }
            if (n_val < 10 || w0 <= 1e-10f) continue;
            float inv_w0 = 1.0f / w0;
            float mx = wx * inv_w0;

            float w1 = 0.0f, wy = 0.0f, wxy = 0.0f;
            #pragma omp simd reduction(+:w1,wy,wxy)
            for (int m = 0; m < win_len; ++m) {
                float wt = iwin[m];
                float x0 = x_win[m] - mx;
                float y  = fwin[m];
                w1  += wt * x0 * x0;
                wy  += wt * y;
                wxy += wt * x0 * y;
            }
            if (w1 <= 1e-10f) continue;
            float inv_w1 = 1.0f / w1;

            for (int iw = 0; iw < N_w; ++iw) {
                const float* Tr = T_all + ((size_t)iz * N_w + iw) * win_len;
                float wt_s = 0.0f, wxt_s = 0.0f, wtt_s = 0.0f, wty_s = 0.0f;
                #pragma omp simd reduction(+:wt_s,wxt_s,wtt_s,wty_s)
                for (int m = 0; m < win_len; ++m) {
                    float wtm = iwin[m] * Tr[m];
                    wt_s  += wtm;
                    wxt_s += wtm * (x_win[m] - mx);
                    wtt_s += wtm * Tr[m];
                    wty_s += wtm * fwin[m];
                }
                float c0 = wt_s * inv_w0;
                float c1 = wxt_s * inv_w1;
                float I_l = wtt_s - c0 * wt_s - c1 * wxt_s;
                if (I_l > 1e-10f) {
                    float S_l = wty_s - c0 * wy - c1 * wxy;
                    float snr = S_l / std::sqrt(I_l);
                    if (snr > best_snr) {
                        best_snr = snr; best_iz = iz; best_iw = iw;
                    }
                }
            }
        }
        out_best_snr[s] = best_snr;
        out_best_iz[s]  = best_iz;
        out_best_iw[s]  = best_iw;
    }
}
