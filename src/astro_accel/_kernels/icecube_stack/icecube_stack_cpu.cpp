// neutrino.icecube_stack — Exact FP64 C++17 / AVX2 / OpenMP Engine
// Spherical vMF with a ten-sigma search radius and compensated accumulation.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double TWO_PI = 6.283185307179586476925286766559005768;
constexpr int N_PERIODS = 5;
constexpr double EXPO_CUT = 50.0;
constexpr double SIGMA_CUT_MULT = 10.0;
constexpr double DALPHA_PAD = 1e-9;

struct NeumaierSum {
    double sum = 0.0;
    double comp = 0.0;
    inline void add(double x) {
        double t = sum + x;
        if (std::fabs(sum) >= std::fabs(x)) {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    inline double value() const { return sum + comp; }
};

static inline double splitmix64_ra(uint64_t seed, uint64_t trial, uint64_t ev_idx) {
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL * (trial + 1ULL) +
                 0xbf58476d1ce4e5b9ULL * (ev_idx + 1ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
    return u * TWO_PI;
}

static inline double compute_dalpha_max(double sin_di, double cos_di, double sin_dj,
                                        double cos_dj, double kappa_i) {
    double denom = cos_di * cos_dj;
    if (denom <= 1e-15) return PI + 1.0;
    double c = (1.0 - EXPO_CUT / kappa_i - sin_di * sin_dj) / denom;
    if (c <= -1.0) return PI + 1.0;
    if (c > 1.0) return -1.0;
    return std::acos(c) + DALPHA_PAD;
}

// Exact safeguarded concave Newton-Raphson solver for a single gamma over compact matched events.
// Evaluates TS(n_s; gamma) = 2 * [ sum_k n_miss[k] * log1p(d_k * ns) + sum_m log1p(c_m * ns) ]
static inline void solve_newton_exact(
    int n_match,
    const double* __restrict__ c_arr,
    const double* __restrict__ n_miss,
    const double* __restrict__ d_k,
    double ns_max,
    double& out_ts,
    double& out_ns
) {
    // 1. Exact g'(0) check using Neumaier summation
    NeumaierSum g0_sum;
    double gpp0 = 0.0;
    for (int k = 0; k < N_PERIODS; ++k) {
        g0_sum.add(n_miss[k] * d_k[k]);
        gpp0 += n_miss[k] * d_k[k] * d_k[k];
    }
    // AVX2 vectorized sum for g'(0) and g''(0) check
    __m256d v_sum = _mm256_setzero_pd();
    __m256d v_sq = _mm256_setzero_pd();
    int m = 0;
    for (; m + 4 <= n_match; m += 4) {
        __m256d vc = _mm256_loadu_pd(c_arr + m);
        v_sum = _mm256_add_pd(v_sum, vc);
        v_sq = _mm256_add_pd(v_sq, _mm256_mul_pd(vc, vc));
    }
    alignas(32) double tmp_s[4], tmp_q[4];
    _mm256_store_pd(tmp_s, v_sum);
    _mm256_store_pd(tmp_q, v_sq);
    for (int lane = 0; lane < 4; ++lane) {
        g0_sum.add(tmp_s[lane]);
        gpp0 += tmp_q[lane];
    }
    for (; m < n_match; ++m) {
        double cv = c_arr[m];
        g0_sum.add(cv);
        gpp0 += cv * cv;
    }

    double g0 = g0_sum.value();
    if (g0 <= 0.0) {
        out_ts = 0.0;
        out_ns = 0.0;
        return;
    }

    double lo = 0.0;
    double hi = ns_max;
    double ns = g0 / (gpp0 + 1e-30);
    if (ns < 1e-6) ns = 1e-6;
    if (ns > 0.5 * ns_max) ns = 0.5 * ns_max;

    const __m256d v_one = _mm256_set1_pd(1.0);
    for (int it = 0; it < 60; ++it) {
        double gp = 0.0;
        double gpp = 0.0;
        for (int k = 0; k < N_PERIODS; ++k) {
            double r = d_k[k] / (1.0 + d_k[k] * ns);
            gp += n_miss[k] * r;
            gpp -= n_miss[k] * r * r;
        }
        __m256d v_ns = _mm256_set1_pd(ns);
        __m256d v_gp = _mm256_setzero_pd();
        __m256d v_gpp = _mm256_setzero_pd();
        int i = 0;
        for (; i + 4 <= n_match; i += 4) {
            __m256d vc = _mm256_loadu_pd(c_arr + i);
            __m256d denom = _mm256_add_pd(v_one, _mm256_mul_pd(vc, v_ns));
            __m256d r = _mm256_div_pd(vc, denom);
            v_gp = _mm256_add_pd(v_gp, r);
            v_gpp = _mm256_sub_pd(v_gpp, _mm256_mul_pd(r, r));
        }
        alignas(32) double agp[4], agpp[4];
        _mm256_store_pd(agp, v_gp);
        _mm256_store_pd(agpp, v_gpp);
        gp += (agp[0] + agp[1]) + (agp[2] + agp[3]);
        gpp += (agpp[0] + agpp[1]) + (agpp[2] + agpp[3]);
        for (; i < n_match; ++i) {
            double cv = c_arr[i];
            double r = cv / (1.0 + cv * ns);
            gp += r;
            gpp -= r * r;
        }

        if (gp > 0.0) {
            lo = ns;
        } else {
            hi = ns;
        }
        if (std::fabs(gp) <= 1e-12 || (hi - lo) <= 1e-12) {
            break;
        }
        double cand = ns - gp / gpp;
        if (!(cand > lo && cand < hi)) {
            cand = 0.5 * (lo + hi);
        }
        ns = cand;
    }

    // Final exact Neumaier-compensated TS evaluation
    NeumaierSum ll;
    for (int k = 0; k < N_PERIODS; ++k) {
        ll.add(n_miss[k] * std::log1p(d_k[k] * ns));
    }
    for (int i = 0; i < n_match; ++i) {
        ll.add(std::log1p(c_arr[i] * ns));
    }
    double ts = 2.0 * ll.value();
    if (ts < 0.0) {
        out_ts = 0.0;
        out_ns = 0.0;
    } else {
        out_ts = ts;
        out_ns = ns;
    }
}

struct CpuCatalog {
    int n_events = 0;
    int n_gamma = 0;
    int64_t period_counts[N_PERIODS] = {};
    // Contiguous SoA arrays for full catalog (1.134M events)
    std::vector<double> ra;
    std::vector<double> dec;
    std::vector<double> cos_dec;
    std::vector<double> sin_dec;
    std::vector<double> ux;
    std::vector<double> uy;
    std::vector<double> uz;
    std::vector<double> sigma;
    std::vector<double> kappa;
    std::vector<double> r_cut;
    std::vector<double> vmf_over_b;
    std::vector<int32_t> period;
    // Transposed e_ratio_T[g * n_events + i] AND row-major e_ratio[i * n_gamma + g]
    std::vector<double> e_ratio;
    std::vector<double> e_ratio_T;
};

} // namespace

extern "C" {

void* ic_cpu_create_catalog(
    int n_events,
    int n_gamma,
    const double* ra_rad,
    const double* dec_rad,
    const double* sigma_rad,
    const int32_t* period,
    const double* b_spat,
    const double* e_ratio,
    const int64_t* period_counts
) {
    auto* cat = new CpuCatalog();
    cat->n_events = n_events;
    cat->n_gamma = n_gamma;
    for (int k = 0; k < N_PERIODS; ++k) cat->period_counts[k] = period_counts[k];

    cat->ra.assign(ra_rad, ra_rad + n_events);
    cat->dec.assign(dec_rad, dec_rad + n_events);
    cat->sigma.assign(sigma_rad, sigma_rad + n_events);
    cat->period.assign(period, period + n_events);
    cat->e_ratio.assign(e_ratio, e_ratio + static_cast<size_t>(n_events) * n_gamma);
    cat->e_ratio_T.resize(static_cast<size_t>(n_events) * n_gamma);

    cat->cos_dec.resize(n_events);
    cat->sin_dec.resize(n_events);
    cat->ux.resize(n_events);
    cat->uy.resize(n_events);
    cat->uz.resize(n_events);
    cat->kappa.resize(n_events);
    cat->r_cut.resize(n_events);
    cat->vmf_over_b.resize(n_events);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_events; ++i) {
        double cd = std::cos(dec_rad[i]);
        double sd = std::sin(dec_rad[i]);
        double ca = std::cos(ra_rad[i]);
        double sa = std::sin(ra_rad[i]);
        double sig = sigma_rad[i];
        double kap = 1.0 / (sig * sig);
        cat->cos_dec[i] = cd;
        cat->sin_dec[i] = sd;
        cat->ux[i] = cd * ca;
        cat->uy[i] = cd * sa;
        cat->uz[i] = sd;
        cat->kappa[i] = kap;
        double rc = SIGMA_CUT_MULT * sig;
        cat->r_cut[i] = (rc < PI) ? rc : PI;
        double norm = kap / (TWO_PI * (-std::expm1(-2.0 * kap)));
        cat->vmf_over_b[i] = norm / b_spat[i];
        for (int g = 0; g < n_gamma; ++g) {
            cat->e_ratio_T[static_cast<size_t>(g) * n_events + i] =
                e_ratio[static_cast<size_t>(i) * n_gamma + g];
        }
    }
    return static_cast<void*>(cat);
}

void ic_cpu_destroy_catalog(void* handle) {
    delete static_cast<CpuCatalog*>(handle);
}

// Evaluate multi-source stacking 2D (gamma, n_s) profile grid AND exact profile optimum.
// src_ra, src_dec: length n_src
// f_k: [N_PERIODS, n_gamma] row-major
// w_tilde: [N_PERIODS, n_src, n_gamma] row-major
// ns_grid: length n_ns (can be 0 if only exact optimum requested)
// out_ts_grid: [n_gamma, n_ns] row-major (ignored if n_ns == 0)
// out_opt_ts_per_g, out_opt_ns_per_g: length n_gamma
// out_best: [3] -> {best_ts, best_ns, best_gamma_idx}
void ic_cpu_eval_stack_profile(
    void* handle,
    int n_src,
    const double* src_ra,
    const double* src_dec,
    const double* f_k,
    const double* w_tilde,
    int n_ns,
    const double* ns_grid,
    double* out_ts_grid,
    double* out_opt_ts_per_g,
    double* out_opt_ns_per_g,
    double* out_best,
    int* out_n_matched
) {
    const auto* cat = static_cast<const CpuCatalog*>(handle);
    const int N = cat->n_events;
    const int G = cat->n_gamma;

    // Sort source indices by declination for O(log M) exact declination band lookup per event
    std::vector<int> src_ord(n_src);
    for (int j = 0; j < n_src; ++j) src_ord[j] = j;
    std::sort(src_ord.begin(), src_ord.end(), [&](int a, int b) {
        return src_dec[a] < src_dec[b];
    });

    std::vector<double> s_dec(n_src), s_x(n_src), s_y(n_src), s_z(n_src);
    for (int u = 0; u < n_src; ++u) {
        int j = src_ord[u];
        double cd = std::cos(src_dec[j]);
        s_dec[u] = src_dec[j];
        s_x[u] = cd * std::cos(src_ra[j]);
        s_y[u] = cd * std::sin(src_ra[j]);
        s_z[u] = std::sin(src_dec[j]);
    }

    // Reorder w_tilde into [period, sorted_u, g] for fast inner accumulation
    std::vector<double> wt_ord(static_cast<size_t>(N_PERIODS) * n_src * G);
    for (int p = 0; p < N_PERIODS; ++p) {
        for (int u = 0; u < n_src; ++u) {
            int j = src_ord[u];
            std::memcpy(
                wt_ord.data() + (static_cast<size_t>(p) * n_src + u) * G,
                w_tilde + (static_cast<size_t>(p) * n_src + j) * G,
                static_cast<size_t>(G) * sizeof(double)
            );
        }
    }

    // Parallel spatial matching & compaction across threads
    int n_threads = omp_get_max_threads();
    std::vector<std::vector<int>> th_ev(n_threads);
    std::vector<std::vector<double>> th_R(n_threads); // packed [local_m, G]
    std::vector<int64_t> th_m_counts(static_cast<size_t>(n_threads) * N_PERIODS, 0);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& loc_ev = th_ev[tid];
        auto& loc_R = th_R[tid];
        int64_t loc_cnt[N_PERIODS] = {};
        std::vector<double> acc_g(G);

        #pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            double di = cat->dec[i];
            double rc = cat->r_cut[i];
            double d_lo = di - rc;
            double d_hi = di + rc;

            // Binary search declination-sorted sources
            int lo = 0, hi = n_src;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (s_dec[mid] < d_lo) lo = mid + 1;
                else hi = mid;
            }
            if (lo >= n_src || s_dec[lo] > d_hi) continue;

            double uxi = cat->ux[i];
            double uyi = cat->uy[i];
            double uzi = cat->uz[i];
            double kap = cat->kappa[i];
            double vob = cat->vmf_over_b[i];
            int p = cat->period[i];
            bool any_hit = false;

            if (n_src == 1) {
                double dx = uxi - s_x[0];
                double dy = uyi - s_y[0];
                double dz = uzi - s_z[0];
                double expo = 0.5 * kap * (dx * dx + dy * dy + dz * dz);
                if (expo <= EXPO_CUT) {
                    double x_spat = vob * std::exp(-expo);
                    const double* er = cat->e_ratio.data() + static_cast<size_t>(i) * G;
                    size_t base = loc_R.size();
                    loc_R.resize(base + G);
                    double* dst = loc_R.data() + base;
                    __m256d vx = _mm256_set1_pd(x_spat);
                    int g = 0;
                    for (; g + 4 <= G; g += 4) {
                        _mm256_storeu_pd(dst + g, _mm256_mul_pd(vx, _mm256_loadu_pd(er + g)));
                    }
                    for (; g < G; ++g) dst[g] = x_spat * er[g];
                    loc_ev.push_back(i);
                    loc_cnt[p]++;
                }
            } else {
                for (int u = lo; u < n_src && s_dec[u] <= d_hi; ++u) {
                    double dx = uxi - s_x[u];
                    double dy = uyi - s_y[u];
                    double dz = uzi - s_z[u];
                    double expo = 0.5 * kap * (dx * dx + dy * dy + dz * dz);
                    if (expo <= EXPO_CUT) {
                        double x_spat = vob * std::exp(-expo);
                        const double* wptr = wt_ord.data() + (static_cast<size_t>(p) * n_src + u) * G;
                        if (!any_hit) {
                            any_hit = true;
                            __m256d vx = _mm256_set1_pd(x_spat);
                            int g = 0;
                            for (; g + 4 <= G; g += 4) {
                                _mm256_storeu_pd(acc_g.data() + g, _mm256_mul_pd(vx, _mm256_loadu_pd(wptr + g)));
                            }
                            for (; g < G; ++g) acc_g[g] = x_spat * wptr[g];
                        } else {
                            __m256d vx = _mm256_set1_pd(x_spat);
                            int g = 0;
                            for (; g + 4 <= G; g += 4) {
                                __m256d cur = _mm256_loadu_pd(acc_g.data() + g);
                                __m256d prod = _mm256_mul_pd(vx, _mm256_loadu_pd(wptr + g));
                                _mm256_storeu_pd(acc_g.data() + g, _mm256_add_pd(cur, prod));
                            }
                            for (; g < G; ++g) acc_g[g] += x_spat * wptr[g];
                        }
                    }
                }
                if (any_hit) {
                    const double* er = cat->e_ratio.data() + static_cast<size_t>(i) * G;
                    size_t base = loc_R.size();
                    loc_R.resize(base + G);
                    double* dst = loc_R.data() + base;
                    int g = 0;
                    for (; g + 4 <= G; g += 4) {
                        __m256d va = _mm256_loadu_pd(acc_g.data() + g);
                        __m256d ve = _mm256_loadu_pd(er + g);
                        _mm256_storeu_pd(dst + g, _mm256_mul_pd(va, ve));
                    }
                    for (; g < G; ++g) dst[g] = acc_g[g] * er[g];
                    loc_ev.push_back(i);
                    loc_cnt[p]++;
                }
            }
        }
        for (int p = 0; p < N_PERIODS; ++p) {
            th_m_counts[static_cast<size_t>(tid) * N_PERIODS + p] = loc_cnt[p];
        }
    }

    // Merge thread-local matched arrays into compact transposed R_T[g, m] and m_period[m]
    std::vector<int> offsets(n_threads + 1, 0);
    int64_t total_m_counts[N_PERIODS] = {};
    for (int t = 0; t < n_threads; ++t) {
        offsets[t + 1] = offsets[t] + static_cast<int>(th_ev[t].size());
        for (int p = 0; p < N_PERIODS; ++p) {
            total_m_counts[p] += th_m_counts[static_cast<size_t>(t) * N_PERIODS + p];
        }
    }
    int n_match = offsets[n_threads];
    if (out_n_matched) *out_n_matched = n_match;

    double n_miss[N_PERIODS];
    for (int p = 0; p < N_PERIODS; ++p) {
        n_miss[p] = static_cast<double>(cat->period_counts[p] - total_m_counts[p]);
    }

    std::vector<int32_t> m_period(n_match);
    std::vector<double> R_T(static_cast<size_t>(G) * n_match);

    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n_threads; ++t) {
        int base = offsets[t];
        int cnt = static_cast<int>(th_ev[t].size());
        for (int k = 0; k < cnt; ++k) {
            int idx = base + k;
            m_period[idx] = cat->period[th_ev[t][k]];
            const double* src = th_R[t].data() + static_cast<size_t>(k) * G;
            for (int g = 0; g < G; ++g) {
                R_T[static_cast<size_t>(g) * n_match + idx] = src[g];
            }
        }
    }

    // Precompute c_T[g, m], solve exact Newton optimum per gamma, and evaluate 2D grid with perfect 16-thread balance
    std::vector<double> c_T(static_cast<size_t>(G) * n_match);
    double a_k_all[64][N_PERIODS], d_k_all[64][N_PERIODS], ns_max_all[64];
    for (int g = 0; g < G; ++g) {
        double ns_max = 500.0;
        for (int p = 0; p < N_PERIODS; ++p) {
            double fk = f_k[p * G + g];
            double nk = static_cast<double>(cat->period_counts[p]);
            a_k_all[g][p] = fk / nk;
            d_k_all[g][p] = -a_k_all[g][p];
            double lim = 0.5 * nk / std::max(fk, 1e-12);
            if (lim < ns_max) ns_max = lim;
        }
        ns_max_all[g] = ns_max;
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (int g = 0; g < G; ++g) {
        const double* rg = R_T.data() + static_cast<size_t>(g) * n_match;
        double* cg = c_T.data() + static_cast<size_t>(g) * n_match;
        const double* ak = a_k_all[g];
        for (int m = 0; m < n_match; ++m) {
            cg[m] = ak[m_period[m]] * (rg[m] - 1.0);
        }
        double opt_ts = 0.0, opt_ns = 0.0;
        solve_newton_exact(n_match, cg, n_miss, d_k_all[g], ns_max_all[g], opt_ts, opt_ns);
        out_opt_ts_per_g[g] = opt_ts;
        out_opt_ns_per_g[g] = opt_ns;
    }

    if (n_ns > 0 && out_ts_grid != nullptr) {
        const int total_cells = G * n_ns;
        #pragma omp parallel for schedule(static)
        for (int cell = 0; cell < total_cells; ++cell) {
            int g = cell / n_ns;
            int si = cell % n_ns;
            double ns = ns_grid[si];
            const double* cg = c_T.data() + static_cast<size_t>(g) * n_match;
            const double* dk = d_k_all[g];
            NeumaierSum ll;
            for (int p = 0; p < N_PERIODS; ++p) {
                ll.add(n_miss[p] * std::log1p(dk[p] * ns));
            }
            for (int m = 0; m < n_match; ++m) {
                ll.add(std::log1p(cg[m] * ns));
            }
            out_ts_grid[cell] = 2.0 * ll.value();
        }
    }

    double best_ts = -1.0, best_ns = 0.0;
    int best_g = 0;
    for (int g = 0; g < G; ++g) {
        if (out_opt_ts_per_g[g] > best_ts) {
            best_ts = out_opt_ts_per_g[g];
            best_ns = out_opt_ns_per_g[g];
            best_g = g;
        }
    }
    if (best_ts < 0.0) { best_ts = 0.0; best_ns = 0.0; best_g = 0; }
    out_best[0] = best_ts;
    out_best[1] = best_ns;
    out_best[2] = static_cast<double>(best_g);
}

// Exact batched RA-scrambled background trials for a single point source (e.g. NGC 1068, 10,000 trials).
void ic_cpu_scramble_trials_single(
    void* handle,
    double src_ra,
    double src_dec,
    const double* f_k, // [N_PERIODS, n_gamma]
    int n_trials,
    uint64_t seed,
    double* out_ts,
    double* out_ns,
    int32_t* out_best_g
) {
    const auto* cat = static_cast<const CpuCatalog*>(handle);
    const int N = cat->n_events;
    const int G = cat->n_gamma;

    const double s_cd = std::cos(src_dec);
    const double s_sd = std::sin(src_dec);
    const double sx = s_cd * std::cos(src_ra);
    const double sy = s_cd * std::sin(src_ra);
    const double sz = s_sd;

    // Step 1: Build exact declination-band candidate list (invariant across all RA scrambles!)
    std::vector<int> cand_ev;
    std::vector<double> c_cd, c_sd, c_kap, c_vob, c_dalpha_max;
    std::vector<int32_t> c_per;
    cand_ev.reserve(N / 4);

    for (int i = 0; i < N; ++i) {
        if (std::fabs(cat->dec[i] - src_dec) <= cat->r_cut[i]) {
            double dam = compute_dalpha_max(cat->sin_dec[i], cat->cos_dec[i], s_sd, s_cd, cat->kappa[i]);
            if (dam >= 0.0) {
                cand_ev.push_back(i);
                c_cd.push_back(cat->cos_dec[i]);
                c_sd.push_back(cat->sin_dec[i]);
                c_kap.push_back(cat->kappa[i]);
                c_vob.push_back(cat->vmf_over_b[i]);
                c_dalpha_max.push_back(dam);
                c_per.push_back(cat->period[i]);
            }
        }
    }
    const int n_cand = static_cast<int>(cand_ev.size());

    // Compact transposed e_ratio_cand[g, c] (contiguous per gamma -> fits in L2/L3 cache!)
    std::vector<double> er_cand_T(static_cast<size_t>(G) * n_cand);
    #pragma omp parallel for schedule(static)
    for (int g = 0; g < G; ++g) {
        const double* src_row = cat->e_ratio_T.data() + static_cast<size_t>(g) * N;
        double* dst_row = er_cand_T.data() + static_cast<size_t>(g) * n_cand;
        for (int c = 0; c < n_cand; ++c) {
            dst_row[c] = src_row[cand_ev[c]];
        }
    }

    // Precompute a_k[g, p], d_k[g, p], ns_max[g]
    double a_k[64][N_PERIODS], d_k[64][N_PERIODS], ns_max_g[64];
    for (int g = 0; g < G; ++g) {
        double nsm = 500.0;
        for (int p = 0; p < N_PERIODS; ++p) {
            double fk = f_k[p * G + g];
            double nk = static_cast<double>(cat->period_counts[p]);
            a_k[g][p] = fk / nk;
            d_k[g][p] = -a_k[g][p];
            double lim = 0.5 * nk / std::max(fk, 1e-12);
            if (lim < nsm) nsm = lim;
        }
        ns_max_g[g] = nsm;
    }

    // Parallel over trials: each thread processes complete trials with zero contention
    #pragma omp parallel
    {
        std::vector<int> m_cand;
        std::vector<double> m_x;
        std::vector<int32_t> m_per;
        std::vector<double> c_arr;
        m_cand.reserve(24000);
        m_x.reserve(24000);
        m_per.reserve(24000);
        c_arr.reserve(24000);

        #pragma omp for schedule(dynamic, 16)
        for (int t = 0; t < n_trials; ++t) {
            m_cand.clear();
            m_x.clear();
            m_per.clear();
            int64_t m_cnt[N_PERIODS] = {};

            for (int c = 0; c < n_cand; ++c) {
                double alpha = splitmix64_ra(seed, static_cast<uint64_t>(t), static_cast<uint64_t>(cand_ev[c]));
                double da = std::fabs(alpha - src_ra);
                if (da > PI) da = TWO_PI - da;
                if (da > c_dalpha_max[c]) continue;

                double cd = c_cd[c];
                double ux = cd * std::cos(alpha);
                double uy = cd * std::sin(alpha);
                double uz = c_sd[c];
                double dx = ux - sx;
                double dy = uy - sy;
                double dz = uz - sz;
                double expo = 0.5 * c_kap[c] * (dx * dx + dy * dy + dz * dz);
                if (expo <= EXPO_CUT) {
                    double x_spat = c_vob[c] * std::exp(-expo);
                    m_cand.push_back(c);
                    m_x.push_back(x_spat);
                    int p = c_per[c];
                    m_per.push_back(p);
                    m_cnt[p]++;
                }
            }

            const int nm = static_cast<int>(m_cand.size());
            double n_miss[N_PERIODS];
            for (int p = 0; p < N_PERIODS; ++p) {
                n_miss[p] = static_cast<double>(cat->period_counts[p] - m_cnt[p]);
            }

            c_arr.resize(nm);
            double best_ts = 0.0, best_ns = 0.0;
            int best_g = 0;

            for (int g = 0; g < G; ++g) {
                const double* er_row = er_cand_T.data() + static_cast<size_t>(g) * n_cand;
                const double* ak = a_k[g];
                for (int m = 0; m < nm; ++m) {
                    int p = m_per[m];
                    c_arr[m] = ak[p] * (m_x[m] * er_row[m_cand[m]] - 1.0);
                }
                double ts_g = 0.0, ns_g = 0.0;
                solve_newton_exact(nm, c_arr.data(), n_miss, d_k[g], ns_max_g[g], ts_g, ns_g);
                if (ts_g > best_ts) {
                    best_ts = ts_g;
                    best_ns = ns_g;
                    best_g = g;
                }
            }
            out_ts[t] = best_ts;
            out_ns[t] = best_ns;
            out_best_g[t] = best_g;
        }
    }
}

// Exact batched RA-scrambled background trials for multi-source stacking (e.g. 100 blazars, 1,000 trials).
void ic_cpu_scramble_trials_stack(
    void* handle,
    int n_src,
    const double* src_ra,
    const double* src_dec,
    const double* f_k,     // [N_PERIODS, n_gamma]
    const double* w_tilde, // [N_PERIODS, n_src, n_gamma]
    int n_trials,
    uint64_t seed,
    double* out_ts,
    double* out_ns,
    int32_t* out_best_g
) {
    const auto* cat = static_cast<const CpuCatalog*>(handle);
    const int N = cat->n_events;
    const int G = cat->n_gamma;

    std::vector<double> sx(n_src), sy(n_src), sz(n_src), s_cd(n_src), s_sd(n_src);
    for (int j = 0; j < n_src; ++j) {
        s_cd[j] = std::cos(src_dec[j]);
        s_sd[j] = std::sin(src_dec[j]);
        sx[j] = s_cd[j] * std::cos(src_ra[j]);
        sy[j] = s_cd[j] * std::sin(src_ra[j]);
        sz[j] = s_sd[j];
    }

    // Build CSR declination-band candidate edges (invariant across all RA scrambles!)
    std::vector<int> cand_ev;
    std::vector<int> edge_off;
    std::vector<int32_t> edge_src;
    std::vector<double> edge_dalpha;
    cand_ev.reserve(N);
    edge_off.reserve(N + 1);
    edge_off.push_back(0);
    edge_src.reserve(static_cast<size_t>(N) * 12);
    edge_dalpha.reserve(static_cast<size_t>(N) * 12);

    for (int i = 0; i < N; ++i) {
        double di = cat->dec[i];
        double rc = cat->r_cut[i];
        double sdi = cat->sin_dec[i];
        double cdi = cat->cos_dec[i];
        double kapi = cat->kappa[i];
        int start = static_cast<int>(edge_src.size());
        for (int j = 0; j < n_src; ++j) {
            if (std::fabs(di - src_dec[j]) <= rc) {
                double dam = compute_dalpha_max(sdi, cdi, s_sd[j], s_cd[j], kapi);
                if (dam >= 0.0) {
                    edge_src.push_back(j);
                    edge_dalpha.push_back(dam);
                }
            }
        }
        if (static_cast<int>(edge_src.size()) > start) {
            cand_ev.push_back(i);
            edge_off.push_back(static_cast<int>(edge_src.size()));
        }
    }
    const int n_cand = static_cast<int>(cand_ev.size());

    // Precompute transposed wt_T[g, p, j] so fixed-gamma lookup is contiguous
    std::vector<double> wt_T(static_cast<size_t>(G) * N_PERIODS * n_src);
    for (int g = 0; g < G; ++g) {
        for (int p = 0; p < N_PERIODS; ++p) {
            for (int j = 0; j < n_src; ++j) {
                wt_T[(static_cast<size_t>(g) * N_PERIODS + p) * n_src + j] =
                    w_tilde[(static_cast<size_t>(p) * n_src + j) * G + g];
            }
        }
    }

    double a_k[64][N_PERIODS], d_k[64][N_PERIODS], ns_max_g[64];
    for (int g = 0; g < G; ++g) {
        double nsm = 500.0;
        for (int p = 0; p < N_PERIODS; ++p) {
            double fk = f_k[p * G + g];
            double nk = static_cast<double>(cat->period_counts[p]);
            a_k[g][p] = fk / nk;
            d_k[g][p] = -a_k[g][p];
            double lim = 0.5 * nk / std::max(fk, 1e-12);
            if (lim < nsm) nsm = lim;
        }
        ns_max_g[g] = nsm;
    }

    // Parallel over trials
    #pragma omp parallel
    {
        std::vector<int> h_ev;
        std::vector<int> h_off;
        std::vector<int32_t> h_src;
        std::vector<double> h_x;
        std::vector<int32_t> h_per;
        std::vector<double> c_arr;
        h_ev.reserve(600000);
        h_off.reserve(600001);
        h_src.reserve(1500000);
        h_x.reserve(1500000);
        h_per.reserve(600000);
        c_arr.reserve(600000);

        #pragma omp for schedule(dynamic, 2)
        for (int t = 0; t < n_trials; ++t) {
            h_ev.clear();
            h_off.clear();
            h_off.push_back(0);
            h_src.clear();
            h_x.clear();
            h_per.clear();
            int64_t m_cnt[N_PERIODS] = {};

            for (int c = 0; c < n_cand; ++c) {
                int ev = cand_ev[c];
                double alpha = splitmix64_ra(seed, static_cast<uint64_t>(t), static_cast<uint64_t>(ev));
                int e0 = edge_off[c];
                int e1 = edge_off[c + 1];
                bool trig_done = false;
                double ux = 0.0, uy = 0.0, uz = 0.0;
                double kap = 0.0, vob = 0.0;
                int start_h = static_cast<int>(h_src.size());

                for (int e = e0; e < e1; ++e) {
                    int j = edge_src[e];
                    double da = std::fabs(alpha - src_ra[j]);
                    if (da > PI) da = TWO_PI - da;
                    if (da > edge_dalpha[e]) continue;

                    if (!trig_done) {
                        double cd = cat->cos_dec[ev];
                        ux = cd * std::cos(alpha);
                        uy = cd * std::sin(alpha);
                        uz = cat->sin_dec[ev];
                        kap = cat->kappa[ev];
                        vob = cat->vmf_over_b[ev];
                        trig_done = true;
                    }
                    double dx = ux - sx[j];
                    double dy = uy - sy[j];
                    double dz = uz - sz[j];
                    double expo = 0.5 * kap * (dx * dx + dy * dy + dz * dz);
                    if (expo <= EXPO_CUT) {
                        h_src.push_back(j);
                        h_x.push_back(vob * std::exp(-expo));
                    }
                }
                if (static_cast<int>(h_src.size()) > start_h) {
                    h_ev.push_back(ev);
                    h_off.push_back(static_cast<int>(h_src.size()));
                    int p = cat->period[ev];
                    h_per.push_back(p);
                    m_cnt[p]++;
                }
            }

            const int nm = static_cast<int>(h_ev.size());
            double n_miss[N_PERIODS];
            for (int p = 0; p < N_PERIODS; ++p) {
                n_miss[p] = static_cast<double>(cat->period_counts[p] - m_cnt[p]);
            }

            c_arr.resize(nm);
            double best_ts = 0.0, best_ns = 0.0;
            int best_g = 0;

            for (int g = 0; g < G; ++g) {
                const double* er_row = cat->e_ratio_T.data() + static_cast<size_t>(g) * N;
                const double* wt_g = wt_T.data() + static_cast<size_t>(g) * N_PERIODS * n_src;
                const double* ak = a_k[g];
                for (int m = 0; m < nm; ++m) {
                    int p = h_per[m];
                    const double* wtp = wt_g + static_cast<size_t>(p) * n_src;
                    double s_val = 0.0;
                    int k0 = h_off[m];
                    int k1 = h_off[m + 1];
                    for (int k = k0; k < k1; ++k) {
                        s_val += h_x[k] * wtp[h_src[k]];
                    }
                    c_arr[m] = ak[p] * (s_val * er_row[h_ev[m]] - 1.0);
                }
                double ts_g = 0.0, ns_g = 0.0;
                solve_newton_exact(nm, c_arr.data(), n_miss, d_k[g], ns_max_g[g], ts_g, ns_g);
                if (ts_g > best_ts) {
                    best_ts = ts_g;
                    best_ns = ns_g;
                    best_g = g;
                }
            }
            out_ts[t] = best_ts;
            out_ns[t] = best_ns;
            out_best_g[t] = best_g;
        }
    }
}

} // extern "C"
