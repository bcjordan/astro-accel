#include "opacity_voigt_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __AVX2__
#include <immintrin.h>
#endif

using namespace opacity_xsec;

namespace {

struct ChebDCT {
    double mat[Q_CHEB][Q_CHEB];
    ChebDCT() {
        for (int m = 0; m < Q_CHEB; ++m) {
            double scale = (m == 0) ? (1.0 / Q_CHEB) : (2.0 / Q_CHEB);
            for (int k = 0; k < Q_CHEB; ++k) {
                double theta = (2.0 * k + 1.0) * PI / (2.0 * Q_CHEB);
                mat[m][k] = scale * std::cos(m * theta);
            }
        }
    }
};

static const ChebDCT g_cheb_dct;

// AVX2 4-wide exact 3-term asymptotic Voigt wing (r^2 >= 90000)
static inline void add_wing_poly3(
    const double* __restrict nu,
    double* __restrict acc,
    int j_start,
    int j_end,
    double nu_i,
    double amp_i,
    double invD,
    double y,
    double y2)
{
    const double pref = amp_i * INV_SQRT_PI * y;
    int j = j_start;
#ifdef __AVX2__
    const __m256d v_nui  = _mm256_set1_pd(nu_i);
    const __m256d v_invD = _mm256_set1_pd(invD);
    const __m256d v_y2   = _mm256_set1_pd(y2);
    const __m256d v_y4   = _mm256_set1_pd(y2 * y2);
    const __m256d v_pref = _mm256_set1_pd(pref);
    const __m256d v_one  = _mm256_set1_pd(1.0);
    const __m256d v_half = _mm256_set1_pd(0.5);
    const __m256d v_075  = _mm256_set1_pd(0.75);
    const __m256d v_3    = _mm256_set1_pd(3.0);
    const __m256d v_5    = _mm256_set1_pd(5.0);
    const __m256d v_10   = _mm256_set1_pd(10.0);

    for (; j + 4 <= j_end; j += 4) {
        __m256d v_nu = _mm256_loadu_pd(nu + j);
        __m256d v_x  = _mm256_mul_pd(_mm256_sub_pd(v_nu, v_nui), v_invD);
        __m256d v_x2 = _mm256_mul_pd(v_x, v_x);
        __m256d v_r2 = _mm256_add_pd(v_x2, v_y2);
        __m256d v_u  = _mm256_div_pd(v_one, v_r2);
        __m256d v_u2 = _mm256_mul_pd(v_u, v_u);
        __m256d v_u4 = _mm256_mul_pd(v_u2, v_u2);

        __m256d v_t1 = _mm256_mul_pd(
            _mm256_mul_pd(v_half, _mm256_sub_pd(_mm256_mul_pd(v_3, v_x2), v_y2)),
            v_u2);
        __m256d v_x4 = _mm256_mul_pd(v_x2, v_x2);
        __m256d v_poly2 = _mm256_add_pd(
            _mm256_sub_pd(_mm256_mul_pd(v_5, v_x4),
                          _mm256_mul_pd(_mm256_mul_pd(v_10, v_x2), v_y2)),
            v_y4);
        __m256d v_t2 = _mm256_mul_pd(_mm256_mul_pd(v_075, v_poly2), v_u4);

        __m256d v_val = _mm256_mul_pd(
            _mm256_mul_pd(v_pref, v_u),
            _mm256_add_pd(v_one, _mm256_add_pd(v_t1, v_t2)));
        __m256d v_acc = _mm256_loadu_pd(acc + j);
        _mm256_storeu_pd(acc + j, _mm256_add_pd(v_acc, v_val));
    }
#endif
    for (; j < j_end; ++j) {
        double x = (nu[j] - nu_i) * invD;
        double x2 = x * x;
        double r2 = x2 + y2;
        acc[j] += amp_i * voigt_re_poly3(x2, y, y2, r2);
    }
}

// AVX2 4-wide exact 4-term Gauss-Hermite Voigt wing (r^2 >= 225)
static inline void add_wing_gh8(
    const double* __restrict nu,
    double* __restrict acc,
    int j_start,
    int j_end,
    double nu_i,
    double amp_i,
    double invD,
    double y,
    double y2)
{
    const double pref = amp_i * y;
    int j = j_start;
#ifdef __AVX2__
    const __m256d v_nui  = _mm256_set1_pd(nu_i);
    const __m256d v_invD = _mm256_set1_pd(invD);
    const __m256d v_y2   = _mm256_set1_pd(y2);
    const __m256d v_4y2  = _mm256_set1_pd(4.0 * y2);
    const __m256d v_pref = _mm256_set1_pd(pref);

    const __m256d t0 = _mm256_set1_pd(GH8_T2[0]);
    const __m256d t1 = _mm256_set1_pd(GH8_T2[1]);
    const __m256d t2 = _mm256_set1_pd(GH8_T2[2]);
    const __m256d t3 = _mm256_set1_pd(GH8_T2[3]);
    const __m256d w0 = _mm256_set1_pd(GH8_W[0]);
    const __m256d w1 = _mm256_set1_pd(GH8_W[1]);
    const __m256d w2 = _mm256_set1_pd(GH8_W[2]);
    const __m256d w3 = _mm256_set1_pd(GH8_W[3]);

    for (; j + 4 <= j_end; j += 4) {
        __m256d v_nu = _mm256_loadu_pd(nu + j);
        __m256d v_x  = _mm256_mul_pd(_mm256_sub_pd(v_nu, v_nui), v_invD);
        __m256d v_x2 = _mm256_mul_pd(v_x, v_x);
        __m256d v_r2 = _mm256_add_pd(v_x2, v_y2);
        __m256d v_a  = _mm256_sub_pd(v_x2, v_y2);
        __m256d v_b2 = _mm256_mul_pd(v_x2, v_4y2);

        __m256d d0 = _mm256_sub_pd(v_a, t0);
        __m256d s0 = _mm256_div_pd(_mm256_mul_pd(w0, _mm256_add_pd(v_r2, t0)),
                                   _mm256_add_pd(_mm256_mul_pd(d0, d0), v_b2));
        __m256d d1 = _mm256_sub_pd(v_a, t1);
        __m256d s1 = _mm256_div_pd(_mm256_mul_pd(w1, _mm256_add_pd(v_r2, t1)),
                                   _mm256_add_pd(_mm256_mul_pd(d1, d1), v_b2));
        __m256d d2 = _mm256_sub_pd(v_a, t2);
        __m256d s2 = _mm256_div_pd(_mm256_mul_pd(w2, _mm256_add_pd(v_r2, t2)),
                                   _mm256_add_pd(_mm256_mul_pd(d2, d2), v_b2));
        __m256d d3 = _mm256_sub_pd(v_a, t3);
        __m256d s3 = _mm256_div_pd(_mm256_mul_pd(w3, _mm256_add_pd(v_r2, t3)),
                                   _mm256_add_pd(_mm256_mul_pd(d3, d3), v_b2));

        __m256d v_sum = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
        __m256d v_val = _mm256_mul_pd(v_pref, v_sum);
        __m256d v_acc = _mm256_loadu_pd(acc + j);
        _mm256_storeu_pd(acc + j, _mm256_add_pd(v_acc, v_val));
    }
#endif
    for (; j < j_end; ++j) {
        double x = (nu[j] - nu_i) * invD;
        double x2 = x * x;
        double r2 = x2 + y2;
        acc[j] += amp_i * voigt_re_gh8(x2, y, y2, r2);
    }
}

static inline void add_wing_segment(
    const double* __restrict nu,
    double* __restrict acc,
    int j_start,
    int j_end,
    double nu_i,
    double amp_i,
    double invD,
    double y,
    double y2)
{
    if (j_start >= j_end) return;
    // Check closest distance to nu_i (0 if nu_i lies inside [nu[j_start], nu[j_end-1]])
    double x_min;
    if (nu_i >= nu[j_start] && nu_i <= nu[j_end - 1]) {
        x_min = 0.0;
    } else {
        double d_lo = std::fabs(nu[j_start] - nu_i) * invD;
        double d_hi = std::fabs(nu[j_end - 1] - nu_i) * invD;
        x_min = (d_lo < d_hi) ? d_lo : d_hi;
    }
    if (x_min * x_min + y2 >= 90000.0) {
        add_wing_poly3(nu, acc, j_start, j_end, nu_i, amp_i, invD, y, y2);
    } else {
        add_wing_gh8(nu, acc, j_start, j_end, nu_i, amp_i, invD, y, y2);
    }
}

static int choose_tile_size(
    int64_t n_nu,
    const double* nu,
    int64_t n_lines,
    const double* dnu_D,
    const double* gamma_L)
{
    if (n_nu <= 64) return static_cast<int>(n_nu);
    // Estimate representative grid spacing near minimum
    double dnu_min = nu[1] - nu[0];
    if (n_nu > 10) {
        double d_end = nu[n_nu - 1] - nu[n_nu - 2];
        if (d_end < dnu_min) dnu_min = d_end;
    }
    if (dnu_min <= 0.0) dnu_min = 1e-6;

    // Sample up to 4096 lines to estimate 99th-percentile gamma_L and max dnu_D
    int64_t step = (n_lines > 4096) ? (n_lines / 4096) : 1;
    std::vector<double> g_samp;
    g_samp.reserve(4096);
    double max_d = 0.0;
    for (int64_t i = 0; i < n_lines; i += step) {
        g_samp.push_back(gamma_L[i]);
        if (dnu_D[i] > max_d) max_d = dnu_D[i];
    }
    double g99 = 0.0;
    if (!g_samp.empty()) {
        size_t idx = static_cast<size_t>(0.99 * static_cast<double>(g_samp.size() - 1));
        std::nth_element(g_samp.begin(), g_samp.begin() + idx, g_samp.end());
        g99 = g_samp[idx];
    }
    double g_ref = std::max(g99, 4.0 * max_d);

    int Ts = (n_nu >= 100000) ? 128 : 64;
    while (0.5 * static_cast<double>(Ts) * dnu_min < 3.0 * g_ref && Ts < 512) {
        Ts *= 2;
    }
    if (Ts > n_nu) Ts = static_cast<int>(n_nu);
    return Ts;
}

}  // namespace

extern "C" {

void voigt_re_wofz_batch_cpu(
    int64_t n,
    const double* x,
    const double* y,
    double* out,
    int n_threads)
{
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int64_t i = 0; i < n; ++i) {
        out[i] = voigt_re_wofz_exact(x[i], y[i]);
    }
}

void compute_line_params_exomol_cpu(
    int64_t n_lines,
    const double* nu0,
    const double* E_low,
    const double* gA,
    const double* gamma_broad,
    const double* n_broad,
    const double* delta_shift,
    const double* gamma_nat,
    double mass_amu,
    double Q_T,
    double T,
    double P,
    double* nu_s_out,
    double* S_T_out,
    double* dnu_D_out,
    double* gamma_L_out,
    int n_threads)
{
    const double inv_8picQ = 1.0 / (8.0 * PI * C_LIGHT_CGS * Q_T);
    const double c2_over_T = C2_CM_K / T;
    const double doppler_pref = std::sqrt(2.0 * K_B_CGS * T / (mass_amu * AMU_CGS)) / C_LIGHT_CGS;
    const double t_ratio = T_REF_K / T;
    const double p_ratio = P / P_REF_BAR;

#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int64_t i = 0; i < n_lines; ++i) {
        double nu_s = nu0[i] + delta_shift[i] * P;
        nu_s_out[i] = nu_s;
        double e_low_boltz = std::exp(-c2_over_T * E_low[i]);
        double stim = -std::expm1(-c2_over_T * nu_s);
        double S_T = gA[i] * inv_8picQ / (nu_s * nu_s) * e_low_boltz * stim;
        S_T_out[i] = (S_T > 0.0) ? S_T : 0.0;
        dnu_D_out[i] = nu_s * doppler_pref;
        gamma_L_out[i] = gamma_broad[i] * std::pow(t_ratio, n_broad[i]) * p_ratio + gamma_nat[i];
    }
}

int opacity_xsec_direct_cpu(
    int64_t n_nu,
    const double* nu,
    int64_t n_lines,
    const double* nu_s,
    const double* S_T,
    const double* dnu_D,
    const double* gamma_L,
    double* k_out,
    int n_threads)
{
    if (n_nu <= 0 || n_lines < 0) return -1;
    std::vector<double> amp(n_lines), invD(n_lines), y_arr(n_lines);
    for (int64_t i = 0; i < n_lines; ++i) {
        invD[i] = 1.0 / dnu_D[i];
        amp[i] = S_T[i] * INV_SQRT_PI * invD[i];
        y_arr[i] = gamma_L[i] * invD[i];
    }

#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int64_t j = 0; j < n_nu; ++j) {
        double nu_j = nu[j];
        double acc = 0.0;
        for (int64_t i = 0; i < n_lines; ++i) {
            double x = (nu_j - nu_s[i]) * invD[i];
            acc += amp[i] * voigt_re_wofz_exact(x, y_arr[i]);
        }
        k_out[j] = acc;
    }
    return 0;
}

int opacity_xsec_cpu(
    int64_t n_nu,
    const double* nu,
    int64_t n_lines,
    const double* nu_s,
    const double* S_T,
    const double* dnu_D,
    const double* gamma_L,
    double* k_out,
    int n_threads)
{
    if (n_nu <= 0 || n_lines < 0) return -1;
    if (n_lines == 0) {
        std::memset(k_out, 0, static_cast<size_t>(n_nu) * sizeof(double));
        return 0;
    }
    if (n_nu < 256) {
        return opacity_xsec_direct_cpu(n_nu, nu, n_lines, nu_s, S_T, dnu_D, gamma_L, k_out, n_threads);
    }

#ifdef _OPENMP
    const int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
#else
    const int nt = 1;
#endif

    const int Ts = choose_tile_size(n_nu, nu, n_lines, dnu_D, gamma_L);
    const int N_B = static_cast<int>((n_nu + Ts - 1) / Ts);
    if (N_B < 4) {
        return opacity_xsec_direct_cpu(n_nu, nu, n_lines, nu_s, S_T, dnu_D, gamma_L, k_out, nt);
    }

    std::vector<int64_t> t0(N_B), t1(N_B);
    std::vector<double> nu_lo(N_B), nu_hi(N_B), c_tile(N_B), h_tile(N_B);
    std::vector<uint8_t> tile_ok(N_B, 1);

    for (int b = 0; b < N_B; ++b) {
        t0[b] = static_cast<int64_t>(b) * Ts;
        t1[b] = std::min(t0[b] + Ts, n_nu);
        nu_lo[b] = nu[t0[b]];
        nu_hi[b] = nu[t1[b] - 1];
        c_tile[b] = 0.5 * (nu_lo[b] + nu_hi[b]);
        h_tile[b] = (t1[b] - t0[b] > 1) ? (0.5 * (nu_hi[b] - nu_lo[b])) : 0.0;
        if (h_tile[b] <= 0.0) tile_ok[b] = 0;
    }
    // Verify well-separation admissibility for every tile a against |b - a| >= 2
    for (int a = 0; a < N_B; ++a) {
        if (!tile_ok[a]) continue;
        if (a >= 2 && (c_tile[a] - nu_hi[a - 2]) < 2.8 * h_tile[a]) tile_ok[a] = 0;
        if (a + 2 < N_B && (nu_lo[a + 2] - c_tile[a]) < 2.8 * h_tile[a]) tile_ok[a] = 0;
    }

    // 1. Classify lines into tiles or direct list
    std::vector<int32_t> line_tid(n_lines);
    const double nu_min_g = nu[0];
    const double nu_max_g = nu[n_nu - 1];

    #pragma omp parallel for schedule(static) num_threads(nt)
    for (int64_t i = 0; i < n_lines; ++i) {
        if (S_T[i] <= 0.0) {
            line_tid[i] = -2;
            continue;
        }
        double ns = nu_s[i];
        if (ns < nu_min_g || ns > nu_max_g) {
            line_tid[i] = -1;
            continue;
        }
        // Binary search tile in nu_hi
        auto it = std::lower_bound(nu_hi.begin(), nu_hi.end(), ns);
        int a = static_cast<int>(it - nu_hi.begin());
        if (a >= N_B) a = N_B - 1;
        if (!tile_ok[a] || gamma_L[i] > 0.35 * h_tile[a] || dnu_D[i] > 0.08 * h_tile[a]) {
            line_tid[i] = -1;
        } else {
            line_tid[i] = a;
        }
    }

    // Counting sort offsets
    std::vector<int64_t> tile_off(N_B + 1, 0);
    int64_t n_direct = 0;
    for (int64_t i = 0; i < n_lines; ++i) {
        int32_t a = line_tid[i];
        if (a >= 0) tile_off[a + 1]++;
        else if (a == -1) n_direct++;
    }
    for (int a = 0; a < N_B; ++a) tile_off[a + 1] += tile_off[a];
    const int64_t n_tiled = tile_off[N_B];

    std::vector<double> s_nu(n_tiled), s_amp(n_tiled), s_invD(n_tiled), s_y(n_tiled);
    std::vector<double> s_S(n_tiled), s_dnuD(n_tiled), s_gammaL(n_tiled);
    std::vector<double> d_nu(n_direct), d_amp(n_direct), d_invD(n_direct), d_y(n_direct);

    std::vector<int64_t> cursor(tile_off.begin(), tile_off.begin() + N_B);
    int64_t d_cur = 0;
    for (int64_t i = 0; i < n_lines; ++i) {
        int32_t a = line_tid[i];
        if (a == -2) continue;
        double invD = 1.0 / dnu_D[i];
        double amp = S_T[i] * INV_SQRT_PI * invD;
        double yv = gamma_L[i] * invD;
        if (a >= 0) {
            int64_t pos = cursor[a]++;
            s_nu[pos]     = nu_s[i];
            s_amp[pos]    = amp;
            s_invD[pos]   = invD;
            s_y[pos]      = yv;
            s_S[pos]      = S_T[i];
            s_dnuD[pos]   = dnu_D[i];
            s_gammaL[pos] = gamma_L[i];
        } else {
            int64_t pos = d_cur++;
            d_nu[pos]   = nu_s[i];
            d_amp[pos]  = amp;
            d_invD[pos] = invD;
            d_y[pos]    = yv;
        }
    }

    // 2. Tile Multipole Moments M[a * P_ORD + p]
    std::vector<double> M(static_cast<size_t>(N_B) * P_ORD, 0.0);
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
    for (int a = 0; a < N_B; ++a) {
        int64_t l0 = tile_off[a], l1 = tile_off[a + 1];
        if (l0 == l1) continue;
        double ca = c_tile[a];
        double ha = h_tile[a];
        double inv_ha = 1.0 / ha;
        double inv_pi_h = -INV_PI * inv_ha;
        double loc_M[P_ORD];
        for (int p = 0; p < P_ORD; ++p) loc_M[p] = 0.0;

        for (int64_t i = l0; i < l1; ++i) {
            double ur = (s_nu[i] - ca) * inv_ha;
            double ui = -s_gammaL[i] * inv_ha;
            double dh = s_dnuD[i] * inv_ha;
            double d2h = 0.5 * dh * dh;
            double scale = s_S[i] * inv_pi_h;

            double mr0 = 1.0, mi0 = 0.0;
            double mr1 = ur,  mi1 = ui;
            loc_M[0] += scale * mi1;
            for (int p = 2; p <= P_ORD; ++p) {
                double cp = static_cast<double>(p - 1) * d2h;
                double mr2 = ur * mr1 - ui * mi1 + cp * mr0;
                double mi2 = ur * mi1 + ui * mr1 + cp * mi0;
                loc_M[p - 1] += scale * mi2;
                mr0 = mr1; mi0 = mi1;
                mr1 = mr2; mi1 = mi2;
            }
        }
        std::memcpy(M.data() + static_cast<size_t>(a) * P_ORD, loc_M, P_ORD * sizeof(double));
    }

    // Compact list of non-empty source tiles for far-field M2L
    std::vector<int> active_tiles;
    active_tiles.reserve(N_B);
    for (int a = 0; a < N_B; ++a) {
        if (tile_off[a] < tile_off[a + 1]) active_tiles.push_back(a);
    }

    // 3. Far-field M2L + Chebyshev Clenshaw + Near-field AVX2 Voigt fused per target tile b
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
    for (int b = 0; b < N_B; ++b) {
        const int64_t j0 = t0[b];
        const int64_t j1 = t1[b];
        const int len = static_cast<int>(j1 - j0);
        const double cb = c_tile[b];
        const double hb = h_tile[b];

        alignas(64) double acc[512];
        double f_nodes[Q_CHEB];
        double nu_nodes[Q_CHEB];
        for (int k = 0; k < Q_CHEB; ++k) {
            nu_nodes[k] = cb + hb * CHEB_XI[k];
            f_nodes[k] = 0.0;
        }

        // Far-field multipole evaluation at Q_CHEB nodes
        for (int a : active_tiles) {
            int dist = std::abs(b - a);
            if (dist < 2) continue;
            int p_use = (dist < 4) ? P_ORD : (dist < 8 ? 16 : (dist < 20 ? 10 : 8));
            const double ca = c_tile[a];
            const double ha = h_tile[a];
            const double* Ma = M.data() + static_cast<size_t>(a) * P_ORD;

            for (int k = 0; k < Q_CHEB; ++k) {
                double inv_r = ha / (nu_nodes[k] - ca);
                double val = Ma[p_use - 1];
                for (int p = p_use - 2; p >= 0; --p) {
                    val = val * inv_r + Ma[p];
                }
                f_nodes[k] += val * (inv_r * inv_r);
            }
        }

        // DCT to Chebyshev coefficients
        double cheb_c[Q_CHEB];
        for (int m = 0; m < Q_CHEB; ++m) {
            double s = 0.0;
            for (int k = 0; k < Q_CHEB; ++k) {
                s += g_cheb_dct.mat[m][k] * f_nodes[k];
            }
            cheb_c[m] = s;
        }

        // Clenshaw evaluation onto tile pixels
        const double* nu_b = nu + j0;
        if (hb > 0.0) {
            double inv_hb = 1.0 / hb;
            for (int j = 0; j < len; ++j) {
                double t = (nu_b[j] - cb) * inv_hb;
                double t2 = 2.0 * t;
                double bk1 = 0.0, bk2 = 0.0;
                for (int m = Q_CHEB - 1; m >= 1; --m) {
                    double bk = t2 * bk1 - bk2 + cheb_c[m];
                    bk2 = bk1;
                    bk1 = bk;
                }
                acc[j] = t * bk1 - bk2 + cheb_c[0];
            }
        } else {
            for (int j = 0; j < len; ++j) acc[j] = f_nodes[0];
        }

        // Near-field exact Voigt over tiles {max(0, b-1) .. min(N_B-1, b+1)}
        const int64_t l0 = tile_off[std::max(0, b - 1)];
        const int64_t l1 = tile_off[std::min(N_B, b + 2)];
        const double nu_b_lo = nu_b[0];
        const double nu_b_hi = nu_b[len - 1];

        for (int64_t i = l0; i < l1; ++i) {
            const double nu_i = s_nu[i];
            const double amp_i = s_amp[i];
            const double invD = s_invD[i];
            const double y = s_y[i];
            const double y2 = y * y;

            if (y >= 15.0) {
                add_wing_segment(nu_b, acc, 0, len, nu_i, amp_i, invD, y, y2);
                continue;
            }
            const double core_half = 15.0 * s_dnuD[i];
            const double c_lo = nu_i - core_half;
            const double c_hi = nu_i + core_half;

            if (c_hi <= nu_b_lo || c_lo >= nu_b_hi) {
                add_wing_segment(nu_b, acc, 0, len, nu_i, amp_i, invD, y, y2);
                continue;
            }

            int jc0 = 0;
            if (c_lo > nu_b_lo) {
                jc0 = static_cast<int>(std::lower_bound(nu_b, nu_b + len, c_lo) - nu_b);
            }
            int jc1 = len;
            if (c_hi < nu_b_hi) {
                jc1 = static_cast<int>(std::upper_bound(nu_b + jc0, nu_b + len, c_hi) - nu_b);
            }

            add_wing_segment(nu_b, acc, 0, jc0, nu_i, amp_i, invD, y, y2);
            for (int j = jc0; j < jc1; ++j) {
                double x = (nu_b[j] - nu_i) * invD;
                acc[j] += amp_i * voigt_re_wofz_exact(x, y);
            }
            add_wing_segment(nu_b, acc, jc1, len, nu_i, amp_i, invD, y, y2);
        }

        // Direct fallback lines (typically 0)
        for (int64_t i = 0; i < n_direct; ++i) {
            const double nu_i = d_nu[i];
            const double amp_i = d_amp[i];
            const double invD = d_invD[i];
            const double y = d_y[i];
            const double y2 = y * y;
            double d_lo = std::fabs(nu_b_lo - nu_i) * invD;
            double d_hi = std::fabs(nu_b_hi - nu_i) * invD;
            bool straddles = (nu_i >= nu_b_lo && nu_i <= nu_b_hi);
            double x_min = straddles ? 0.0 : std::min(d_lo, d_hi);
            if (x_min * x_min + y2 >= 225.0) {
                add_wing_segment(nu_b, acc, 0, len, nu_i, amp_i, invD, y, y2);
            } else {
                for (int j = 0; j < len; ++j) {
                    double x = (nu_b[j] - nu_i) * invD;
                    acc[j] += amp_i * voigt_re_wofz_exact(x, y);
                }
            }
        }

        std::memcpy(k_out + j0, acc, static_cast<size_t>(len) * sizeof(double));
    }

    return 0;
}

int opacity_xsec_pt_grid_cpu(
    int64_t n_nu,
    const double* nu,
    int64_t n_lines,
    const double* nu0,
    const double* E_low,
    const double* gA,
    const double* gamma_broad,
    const double* n_broad,
    const double* delta_shift,
    const double* gamma_nat,
    double mass_amu,
    int n_pt,
    const double* P_arr,
    const double* T_arr,
    const double* Q_arr,
    double* k_grid_out,
    int n_threads)
{
    std::vector<double> nu_s(n_lines), S_T(n_lines), dnu_D(n_lines), gamma_L(n_lines);
    for (int k = 0; k < n_pt; ++k) {
        compute_line_params_exomol_cpu(
            n_lines, nu0, E_low, gA, gamma_broad, n_broad, delta_shift, gamma_nat,
            mass_amu, Q_arr[k], T_arr[k], P_arr[k],
            nu_s.data(), S_T.data(), dnu_D.data(), gamma_L.data(), n_threads);
        int rc = opacity_xsec_cpu(
            n_nu, nu, n_lines, nu_s.data(), S_T.data(), dnu_D.data(), gamma_L.data(),
            k_grid_out + static_cast<size_t>(k) * static_cast<size_t>(n_nu), n_threads);
        if (rc != 0) return rc;
    }
    return 0;
}

}  // extern "C"
