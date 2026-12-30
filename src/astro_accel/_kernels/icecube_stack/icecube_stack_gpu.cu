// FP64 profile likelihood with a five-moment expansion for small terms.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double TWO_PI = 6.283185307179586476925286766559005768;
constexpr int N_PERIODS = 5;
constexpr int MAX_GAMMA = 32;
constexpr double EXPO_CUT = 50.0;
constexpr double SIGMA_CUT_MULT = 10.0;
constexpr double DALPHA_PAD = 1e-9;
constexpr double TAIL_X_THRESH = 1e-3; // (1e-3)^6 / 6 = 1.67e-19/ev -> < 7e-14 total over 400k events!
constexpr int SINGLE_SMEM_CORE = 2048;    // 16 KB shared mem per block for single-source core events

#define CUDA_CHECK(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,    \
                cudaGetErrorString(err));                                \
        return;                                                          \
    }                                                                    \
} while (0)

struct NeumaierPair {
    double s;
    double c;
    __device__ __forceinline__ void add(double x) {
        double t = s + x;
        if (fabs(s) >= fabs(x)) {
            c += (s - t) + x;
        } else {
            c += (x - t) + s;
        }
        s = t;
    }
    __device__ __forceinline__ void merge(const NeumaierPair& o) {
        add(o.s);
        add(o.c);
    }
    __device__ __forceinline__ double val() const { return s + c; }
};

__device__ __forceinline__ double splitmix64_ra_dev(uint64_t seed, uint64_t trial, uint64_t ev_idx) {
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL * (trial + 1ULL) +
                 0xbf58476d1ce4e5b9ULL * (ev_idx + 1ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
    return u * TWO_PI;
}

static inline double compute_dalpha_max_host(double sin_di, double cos_di, double sin_dj,
                                             double cos_dj, double kappa_i) {
    double denom = cos_di * cos_dj;
    if (denom <= 1e-15) return PI + 1.0;
    double c = (1.0 - EXPO_CUT / kappa_i - sin_di * sin_dj) / denom;
    if (c <= -1.0) return PI + 1.0;
    if (c > 1.0) return -1.0;
    return std::acos(c) + DALPHA_PAD;
}

__device__ __forceinline__ double block_neumaier_sum(NeumaierPair local, double* smem_s, double* smem_c) {
    int tid = threadIdx.x;
    smem_s[tid] = local.s;
    smem_c[tid] = local.c;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            NeumaierPair a{smem_s[tid], smem_c[tid]};
            NeumaierPair b{smem_s[tid + stride], smem_c[tid + stride]};
            a.merge(b);
            smem_s[tid] = a.s;
            smem_c[tid] = a.c;
        }
        __syncthreads();
    }
    return smem_s[0] + smem_c[0];
}

__device__ __forceinline__ double block_sum_d(double val, double* smem) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    return smem[0];
}

__device__ __forceinline__ double tail_ll(const double S[5], double ns) {
    return ns * (S[0] + ns * (-0.5 * S[1] + ns * ((1.0 / 3.0) * S[2] +
           ns * (-0.25 * S[3] + ns * 0.2 * S[4]))));
}

__device__ __forceinline__ double tail_gp(const double S[5], double ns) {
    return S[0] + ns * (-S[1] + ns * (S[2] + ns * (-S[3] + ns * S[4])));
}

__device__ __forceinline__ double tail_gpp(const double S[5], double ns) {
    return -S[1] + ns * (2.0 * S[2] + ns * (-3.0 * S[3] + ns * 4.0 * S[4]));
}

// Single-barrier block reduction of 4 doubles simultaneously (4x fewer __syncthreads!)
__device__ __forceinline__ void block_sum_4d(
    double v0, double v1, double v2, double v3,
    double* smem, double& o0, double& o1, double& o2, double& o3
) {
    int tid = threadIdx.x;
    smem[tid] = v0;
    smem[256 + tid] = v1;
    smem[512 + tid] = v2;
    smem[768 + tid] = v3;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
            smem[256 + tid] += smem[256 + tid + stride];
            smem[512 + tid] += smem[512 + tid + stride];
            smem[768 + tid] += smem[768 + tid + stride];
        }
        __syncthreads();
    }
    o0 = smem[0]; o1 = smem[256]; o2 = smem[512]; o3 = smem[768];
}

// =========================================================================
// Unscrambled multi-source stacking + 5-Moment Core Split + 2D Grid
// =========================================================================

__global__ void k_w1_match_stack(
    int N,
    int G,
    int n_src,
    const double* __restrict__ ev_dec,
    const double* __restrict__ ev_ux,
    const double* __restrict__ ev_uy,
    const double* __restrict__ ev_uz,
    const double* __restrict__ ev_kappa,
    const double* __restrict__ ev_rcut,
    const double* __restrict__ ev_vob,
    const int32_t* __restrict__ ev_period,
    const double* __restrict__ ev_eratio, // [N, G] row-major
    const double* __restrict__ s_dec,
    const double* __restrict__ s_x,
    const double* __restrict__ s_y,
    const double* __restrict__ s_z,
    const double* __restrict__ wt_ord,    // [N_PERIODS, n_src, G]
    int* __restrict__ d_match_cnt,
    int* __restrict__ d_period_match_cnt,
    int32_t* __restrict__ d_m_period,
    double* __restrict__ d_R_T,           // [G, R_stride]
    int R_stride
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    double di = ev_dec[i];
    double rc = ev_rcut[i];
    double d_lo = di - rc;
    double d_hi = di + rc;

    int lo = 0, hi = n_src;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (s_dec[mid] < d_lo) lo = mid + 1;
        else hi = mid;
    }
    if (lo >= n_src || s_dec[lo] > d_hi) return;

    double uxi = ev_ux[i];
    double uyi = ev_uy[i];
    double uzi = ev_uz[i];
    double kap = ev_kappa[i];
    double vob = ev_vob[i];
    int p = ev_period[i];

    double acc[MAX_GAMMA];
    bool any_hit = false;

    for (int u = lo; u < n_src && s_dec[u] <= d_hi; ++u) {
        double dx = uxi - s_x[u];
        double dy = uyi - s_y[u];
        double dz = uzi - s_z[u];
        double expo = 0.5 * kap * (dx * dx + dy * dy + dz * dz);
        if (expo <= EXPO_CUT) {
            double x_spat = vob * exp(-expo);
            const double* wptr = wt_ord + (static_cast<size_t>(p) * n_src + u) * G;
            if (!any_hit) {
                any_hit = true;
                for (int g = 0; g < G; ++g) acc[g] = x_spat * wptr[g];
            } else {
                for (int g = 0; g < G; ++g) acc[g] += x_spat * wptr[g];
            }
        }
    }

    if (any_hit) {
        int slot = atomicAdd(d_match_cnt, 1);
        atomicAdd(d_period_match_cnt + p, 1);
        d_m_period[slot] = p;
        const double* er = ev_eratio + static_cast<size_t>(i) * G;
        for (int g = 0; g < G; ++g) {
            d_R_T[static_cast<size_t>(g) * R_stride + slot] = acc[g] * er[g];
        }
    }
}

// Stage 2a: Exact 7-moment split + compact core events + safeguarded Newton (1 block per gamma).
// Stores d_tail_S[g, 0..6], d_core_cnt[g], and compact d_core_T[g, 0..n_core-1] for ultra-fast 2D grid!
__global__ void k_w1_split_and_newton(
    int G,
    int R_stride,
    const int* __restrict__ d_match_cnt,
    const int* __restrict__ d_period_match_cnt,
    const int64_t* __restrict__ d_period_counts,
    const double* __restrict__ d_f_k,
    const int32_t* __restrict__ d_m_period,
    const double* __restrict__ d_R_T,
    double* __restrict__ d_core_T,   // [G, R_stride] compact core c_m
    int* __restrict__ d_core_cnt,    // [G]
    double* __restrict__ d_tail_S,   // [G, 7]
    double* __restrict__ out_opt_ts,
    double* __restrict__ out_opt_ns
) {
    int g = blockIdx.x;
    if (g >= G) return;
    int tid = threadIdx.x;
    int nm = *d_match_cnt;

    __shared__ double smem_s[256];
    __shared__ double smem_c[256];
    __shared__ double smem_q[1024];
    __shared__ double s_S[5];
    __shared__ int s_ncore;
    __shared__ double s_ns;
    __shared__ int s_done;

    if (tid == 0) s_ncore = 0;
    __syncthreads();

    double a_k[N_PERIODS], d_k[N_PERIODS], n_miss[N_PERIODS];
    double ns_max = 500.0;
    for (int p = 0; p < N_PERIODS; ++p) {
        double fk = d_f_k[p * G + g];
        double nk = static_cast<double>(d_period_counts[p]);
        a_k[p] = fk / nk;
        d_k[p] = -a_k[p];
        n_miss[p] = nk - static_cast<double>(d_period_match_cnt[p]);
        double lim = 0.5 * nk / fmax(fk, 1e-12);
        if (lim < ns_max) ns_max = lim;
    }
    const double c_thresh = TAIL_X_THRESH / ns_max;

    const double* rg = d_R_T + static_cast<size_t>(g) * R_stride;
    double* core_g = d_core_T + static_cast<size_t>(g) * R_stride;

    NeumaierPair t1{0.0, 0.0};
    double t2 = 0.0, t3 = 0.0, t4 = 0.0, t5 = 0.0;
    NeumaierPair c1{0.0, 0.0};
    double c2 = 0.0;

    for (int m = tid; m < nm; m += blockDim.x) {
        int p = d_m_period[m];
        double cv = a_k[p] * (rg[m] - 1.0);
        if (fabs(cv) < c_thresh) {
            t1.add(cv);
            double p2 = cv * cv;
            double p3 = p2 * cv;
            double p4 = p2 * p2;
            t2 += p2; t3 += p3; t4 += p4; t5 += p4 * cv;
        } else {
            int slot = atomicAdd(&s_ncore, 1);
            core_g[slot] = cv;
            c1.add(cv);
            c2 += cv * cv;
        }
    }

    double S1 = block_neumaier_sum(t1, smem_s, smem_c);
    double S2, S3, S4, S5;
    block_sum_4d(t2, t3, t4, t5, smem_q, S2, S3, S4, S5);
    double core_g0 = block_neumaier_sum(c1, smem_s, smem_c);
    double core_gpp0 = block_sum_d(c2, smem_q);

    double lo = 0.0, hi = ns_max;
    if (tid == 0) {
        s_S[0] = S1; s_S[1] = S2; s_S[2] = S3; s_S[3] = S4; s_S[4] = S5;
        d_core_cnt[g] = s_ncore;
        for (int k = 0; k < 5; ++k) d_tail_S[g * 7 + k] = s_S[k];

        NeumaierPair g0_tot{S1, 0.0};
        g0_tot.add(core_g0);
        double gpp0_tot = S2 + core_gpp0;
        for (int p = 0; p < N_PERIODS; ++p) {
            g0_tot.add(n_miss[p] * d_k[p]);
            gpp0_tot += n_miss[p] * d_k[p] * d_k[p];
        }
        double g0_final = g0_tot.val();
        if (g0_final <= 0.0) {
            s_done = 1;
            s_ns = 0.0;
            out_opt_ts[g] = 0.0;
            out_opt_ns[g] = 0.0;
        } else {
            s_done = 0;
            double ns0 = g0_final / (gpp0_tot + 1e-30);
            if (ns0 < 1e-6) ns0 = 1e-6;
            if (ns0 > 0.5 * ns_max) ns0 = 0.5 * ns_max;
            s_ns = ns0;
        }
    }
    __syncthreads();
    if (s_done) return;

    int ncore = s_ncore;
    for (int it = 0; it < 60; ++it) {
        double ns = s_ns;
        double gp_loc = 0.0, gpp_loc = 0.0;
        for (int m = tid; m < ncore; m += blockDim.x) {
            double cv = core_g[m];
            double r = cv / (1.0 + cv * ns);
            gp_loc += r;
            gpp_loc -= r * r;
        }
        double gp = block_sum_d(gp_loc, smem_s);
        double gpp = block_sum_d(gpp_loc, smem_q);
        if (tid == 0) {
            gp += tail_gp(s_S, ns);
            gpp += tail_gpp(s_S, ns);
            for (int p = 0; p < N_PERIODS; ++p) {
                double r = d_k[p] / (1.0 + d_k[p] * ns);
                gp += n_miss[p] * r;
                gpp -= n_miss[p] * r * r;
            }
            if (gp > 0.0) lo = ns;
            else hi = ns;
            if (fabs(gp) <= 1e-12 || (hi - lo) <= 1e-12) {
                s_done = 1;
            } else {
                double cand = ns - gp / gpp;
                if (!(cand > lo && cand < hi)) cand = 0.5 * (lo + hi);
                s_ns = cand;
            }
        }
        __syncthreads();
        if (s_done) break;
    }

    double ns = s_ns;
    NeumaierPair ll_loc{0.0, 0.0};
    for (int m = tid; m < ncore; m += blockDim.x) {
        ll_loc.add(log1p(core_g[m] * ns));
    }
    double ll_core = block_neumaier_sum(ll_loc, smem_s, smem_c);
    if (tid == 0) {
        NeumaierPair ll_tot{ll_core, 0.0};
        ll_tot.add(tail_ll(s_S, ns));
        for (int p = 0; p < N_PERIODS; ++p) {
            ll_tot.add(n_miss[p] * log1p(d_k[p] * ns));
        }
        double ts = 2.0 * ll_tot.val();
        if (ts < 0.0) {
            out_opt_ts[g] = 0.0;
            out_opt_ns[g] = 0.0;
        } else {
            out_opt_ts[g] = ts;
            out_opt_ns[g] = ns;
        }
    }
}

// Stage 2b: Ultra-fast 2D (G x n_ns) profile grid evaluating ONLY compact core events + 7 scalar moments!
__global__ void k_w1_profile_grid(
    int G,
    int n_ns,
    int R_stride,
    const int* __restrict__ d_period_match_cnt,
    const int64_t* __restrict__ d_period_counts,
    const double* __restrict__ d_f_k,
    const double* __restrict__ d_core_T,
    const int* __restrict__ d_core_cnt,
    const double* __restrict__ d_tail_S,
    const double* __restrict__ d_ns_grid,
    double* __restrict__ out_ts_grid
) {
    int bid = blockIdx.x;
    int g = bid / n_ns;
    int si = bid % n_ns;
    if (g >= G) return;

    int tid = threadIdx.x;
    int ncore = d_core_cnt[g];
    double ns = d_ns_grid[si];

    __shared__ double smem_s[256];
    __shared__ double smem_c[256];

    const double* core_g = d_core_T + static_cast<size_t>(g) * R_stride;
    NeumaierPair ll_loc{0.0, 0.0};
    for (int m = tid; m < ncore; m += blockDim.x) {
        ll_loc.add(log1p(core_g[m] * ns));
    }
    double ll_core = block_neumaier_sum(ll_loc, smem_s, smem_c);
    if (tid == 0) {
        double S[5];
        for (int k = 0; k < 5; ++k) S[k] = d_tail_S[g * 7 + k];
        NeumaierPair ll_tot{ll_core, 0.0};
        ll_tot.add(tail_ll(S, ns));
        for (int p = 0; p < N_PERIODS; ++p) {
            double fk = d_f_k[p * G + g];
            double nk = static_cast<double>(d_period_counts[p]);
            double n_miss = nk - static_cast<double>(d_period_match_cnt[p]);
            ll_tot.add(n_miss * log1p((-fk / nk) * ns));
        }
        out_ts_grid[static_cast<size_t>(g) * n_ns + si] = 2.0 * ll_tot.val();
    }
}

// =========================================================================
// Batched Single-Source RA-Scrambled Trials (10,000 trials!)
// Shared-memory 5-Moment Core Newton -> ZERO DRAM traffic during Newton!
// =========================================================================

__global__ void k_w2a_match_batch(
    int batch_start,
    int batch_size,
    int n_cand,
    int max_match,
    uint64_t seed,
    double src_ra,
    double sx, double sy, double sz,
    const int32_t* __restrict__ cand_ev,
    const double* __restrict__ c_cd,
    const double* __restrict__ c_sd,
    const double* __restrict__ c_kap,
    const double* __restrict__ c_vob,
    const double* __restrict__ c_dalpha_max,
    const int32_t* __restrict__ c_per,
    int* __restrict__ b_match_cnt,
    int* __restrict__ b_per_cnt,
    int32_t* __restrict__ b_m_cand,
    double* __restrict__ b_m_x,
    int8_t* __restrict__ b_m_per
) {
    int b = blockIdx.x;
    if (b >= batch_size) return;
    int trial = batch_start + b;
    int tid = threadIdx.x;

    __shared__ int s_cnt;
    __shared__ int s_pcnt[N_PERIODS];
    if (tid == 0) s_cnt = 0;
    if (tid < N_PERIODS) s_pcnt[tid] = 0;
    __syncthreads();

    int32_t* dst_cand = b_m_cand + static_cast<size_t>(b) * max_match;
    double* dst_x = b_m_x + static_cast<size_t>(b) * max_match;
    int8_t* dst_per = b_m_per + static_cast<size_t>(b) * max_match;

    for (int c = tid; c < n_cand; c += blockDim.x) {
        double alpha = splitmix64_ra_dev(seed, static_cast<uint64_t>(trial), static_cast<uint64_t>(cand_ev[c]));
        double da = fabs(alpha - src_ra);
        if (da > PI) da = TWO_PI - da;
        if (da <= c_dalpha_max[c]) {
            double sa, ca;
            sincos(alpha, &sa, &ca);
            double cd = c_cd[c];
            double dx = cd * ca - sx;
            double dy = cd * sa - sy;
            double dz = c_sd[c] - sz;
            double expo = 0.5 * c_kap[c] * (dx * dx + dy * dy + dz * dz);
            if (expo <= EXPO_CUT) {
                double x_spat = c_vob[c] * exp(-expo);
                int slot = atomicAdd(&s_cnt, 1);
                int p = c_per[c];
                atomicAdd(&s_pcnt[p], 1);
                if (slot < max_match) {
                    dst_cand[slot] = c;
                    dst_x[slot] = x_spat;
                    dst_per[slot] = static_cast<int8_t>(p);
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) b_match_cnt[b] = (s_cnt < max_match) ? s_cnt : max_match;
    if (tid < N_PERIODS) b_per_cnt[b * N_PERIODS + tid] = s_pcnt[tid];
}

__global__ void k_w2a_newton_batch(
    int batch_size,
    int G,
    int n_cand,
    int max_match,
    const int64_t* __restrict__ d_period_counts,
    const double* __restrict__ d_f_k,
    const double* __restrict__ er_cand_T,
    const int* __restrict__ b_match_cnt,
    const int* __restrict__ b_per_cnt,
    const int32_t* __restrict__ b_m_cand,
    const double* __restrict__ b_m_x,
    const int8_t* __restrict__ b_m_per,
    double* __restrict__ b_ts_bg,
    double* __restrict__ b_ns_bg
) {
    int bid = blockIdx.x;
    int b = bid / G;
    int g = bid % G;
    if (b >= batch_size) return;

    int tid = threadIdx.x;
    int nm = b_match_cnt[b];

    __shared__ double smem_s[256];
    __shared__ double smem_c[256];
    __shared__ double smem_q[1024];
    __shared__ double s_core[SINGLE_SMEM_CORE]; // 16 KB shared mem for exact core events!
    __shared__ double s_S[5];
    __shared__ int s_ncore;
    __shared__ double s_ns;
    __shared__ int s_done;

    if (tid == 0) s_ncore = 0;
    __syncthreads();

    double a_k[N_PERIODS], d_k[N_PERIODS], n_miss[N_PERIODS];
    double ns_max = 500.0;
    for (int p = 0; p < N_PERIODS; ++p) {
        double fk = d_f_k[p * G + g];
        double nk = static_cast<double>(d_period_counts[p]);
        a_k[p] = fk / nk;
        d_k[p] = -a_k[p];
        n_miss[p] = nk - static_cast<double>(b_per_cnt[b * N_PERIODS + p]);
        double lim = 0.5 * nk / fmax(fk, 1e-12);
        if (lim < ns_max) ns_max = lim;
    }
    const double c_thresh = TAIL_X_THRESH / ns_max;

    const int32_t* m_cand = b_m_cand + static_cast<size_t>(b) * max_match;
    const double* m_x = b_m_x + static_cast<size_t>(b) * max_match;
    const int8_t* m_per = b_m_per + static_cast<size_t>(b) * max_match;
    const double* er_row = er_cand_T + static_cast<size_t>(g) * n_cand;

    // Single pass: exact 5-moment split + compact core events straight into shared memory!
    NeumaierPair t1{0.0, 0.0};
    double t2 = 0.0, t3 = 0.0, t4 = 0.0, t5 = 0.0;
    NeumaierPair c1{0.0, 0.0};
    double c2 = 0.0;

    for (int m = tid; m < nm; m += blockDim.x) {
        int p = static_cast<int>(m_per[m]);
        double cv = a_k[p] * (m_x[m] * er_row[m_cand[m]] - 1.0);
        if (fabs(cv) < c_thresh) {
            t1.add(cv);
            double p2 = cv * cv;
            double p3 = p2 * cv;
            double p4 = p2 * p2;
            t2 += p2; t3 += p3; t4 += p4; t5 += p4 * cv;
        } else {
            int slot = atomicAdd(&s_ncore, 1);
            if (slot < SINGLE_SMEM_CORE) s_core[slot] = cv;
            c1.add(cv);
            c2 += cv * cv;
        }
    }

    double S1 = block_neumaier_sum(t1, smem_s, smem_c);
    double S2, S3, S4, S5;
    block_sum_4d(t2, t3, t4, t5, smem_q, S2, S3, S4, S5);
    double core_g0 = block_neumaier_sum(c1, smem_s, smem_c);
    double core_gpp0 = block_sum_d(c2, smem_q);

    double lo = 0.0, hi = ns_max;
    if (tid == 0) {
        s_S[0] = S1; s_S[1] = S2; s_S[2] = S3; s_S[3] = S4; s_S[4] = S5;
        NeumaierPair g0_tot{S1, 0.0};
        g0_tot.add(core_g0);
        double gpp0_tot = S2 + core_gpp0;
        for (int p = 0; p < N_PERIODS; ++p) {
            g0_tot.add(n_miss[p] * d_k[p]);
            gpp0_tot += n_miss[p] * d_k[p] * d_k[p];
        }
        double g0_final = g0_tot.val();
        if (g0_final <= 0.0) {
            s_done = 1;
            b_ts_bg[b * G + g] = 0.0;
            b_ns_bg[b * G + g] = 0.0;
        } else {
            s_done = 0;
            double ns0 = g0_final / (gpp0_tot + 1e-30);
            if (ns0 < 1e-6) ns0 = 1e-6;
            if (ns0 > 0.5 * ns_max) ns0 = 0.5 * ns_max;
            s_ns = ns0;
        }
    }
    __syncthreads();
    if (s_done) return;

    const int ncore = s_ncore;
    const bool use_smem = (ncore <= SINGLE_SMEM_CORE);

    for (int it = 0; it < 60; ++it) {
        double ns = s_ns;
        double gp_loc = 0.0, gpp_loc = 0.0;
        if (use_smem) {
            for (int m = tid; m < ncore; m += blockDim.x) {
                double cv = s_core[m];
                double r = cv / (1.0 + cv * ns);
                gp_loc += r;
                gpp_loc -= r * r;
            }
        } else {
            // Exact fallback if rare block exceeds 2048 core events
            for (int m = tid; m < nm; m += blockDim.x) {
                int p = static_cast<int>(m_per[m]);
                double cv = a_k[p] * (m_x[m] * er_row[m_cand[m]] - 1.0);
                if (fabs(cv) >= c_thresh) {
                    double r = cv / (1.0 + cv * ns);
                    gp_loc += r;
                    gpp_loc -= r * r;
                }
            }
        }
        double gp = block_sum_d(gp_loc, smem_s);
        double gpp = block_sum_d(gpp_loc, smem_q);
        if (tid == 0) {
            gp += tail_gp(s_S, ns);
            gpp += tail_gpp(s_S, ns);
            for (int p = 0; p < N_PERIODS; ++p) {
                double r = d_k[p] / (1.0 + d_k[p] * ns);
                gp += n_miss[p] * r;
                gpp -= n_miss[p] * r * r;
            }
            if (gp > 0.0) lo = ns;
            else hi = ns;
            if (fabs(gp) <= 1e-12 || (hi - lo) <= 1e-12) {
                s_done = 1;
            } else {
                double cand = ns - gp / gpp;
                if (!(cand > lo && cand < hi)) cand = 0.5 * (lo + hi);
                s_ns = cand;
            }
        }
        __syncthreads();
        if (s_done) break;
    }

    double ns = s_ns;
    NeumaierPair ll_loc{0.0, 0.0};
    if (use_smem) {
        for (int m = tid; m < ncore; m += blockDim.x) {
            ll_loc.add(log1p(s_core[m] * ns));
        }
    } else {
        for (int m = tid; m < nm; m += blockDim.x) {
            int p = static_cast<int>(m_per[m]);
            double cv = a_k[p] * (m_x[m] * er_row[m_cand[m]] - 1.0);
            if (fabs(cv) >= c_thresh) ll_loc.add(log1p(cv * ns));
        }
    }
    double ll_core = block_neumaier_sum(ll_loc, smem_s, smem_c);
    if (tid == 0) {
        NeumaierPair ll_tot{ll_core, 0.0};
        ll_tot.add(tail_ll(s_S, ns));
        for (int p = 0; p < N_PERIODS; ++p) {
            ll_tot.add(n_miss[p] * log1p(d_k[p] * ns));
        }
        double ts = 2.0 * ll_tot.val();
        if (ts < 0.0) {
            b_ts_bg[b * G + g] = 0.0;
            b_ns_bg[b * G + g] = 0.0;
        } else {
            b_ts_bg[b * G + g] = ts;
            b_ns_bg[b * G + g] = ns;
        }
    }
}

__global__ void k_reduce_best_gamma(
    int batch_size,
    int G,
    const double* __restrict__ b_ts_bg,
    const double* __restrict__ b_ns_bg,
    double* __restrict__ out_ts,
    double* __restrict__ out_ns,
    int32_t* __restrict__ out_g
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;
    double best_ts = 0.0, best_ns = 0.0;
    int best_g = 0;
    for (int g = 0; g < G; ++g) {
        double ts = b_ts_bg[b * G + g];
        if (ts > best_ts) {
            best_ts = ts;
            best_ns = b_ns_bg[b * G + g];
            best_g = g;
        }
    }
    out_ts[b] = best_ts;
    out_ns[b] = best_ns;
    out_g[b] = best_g;
}

// =========================================================================
// Batched 100-Source Stacking RA-Scrambled Trials (1,000 trials!)
// Single-pass 5-Moment Core Split -> coalesced L2 core Newton (20x less traffic!)
// =========================================================================

__global__ void k_w2b_match_trial(
    int trial,
    int n_cand,
    uint64_t seed,
    const int32_t* __restrict__ cand_ev,
    const int32_t* __restrict__ edge_off,
    const int32_t* __restrict__ edge_src,
    const double* __restrict__ edge_dalpha,
    const double* __restrict__ ev_cd,
    const double* __restrict__ ev_sd,
    const double* __restrict__ ev_kap,
    const double* __restrict__ ev_vob,
    const int32_t* __restrict__ ev_per,
    const double* __restrict__ s_ra,
    const double* __restrict__ s_x,
    const double* __restrict__ s_y,
    const double* __restrict__ s_z,
    int* __restrict__ d_ev_cnt,
    int* __restrict__ d_hit_cnt,
    int* __restrict__ d_per_cnt,
    int32_t* __restrict__ h_ev,
    int8_t* __restrict__ h_per,
    int32_t* __restrict__ h_start,
    int16_t* __restrict__ h_len,
    int16_t* __restrict__ h_src,
    double* __restrict__ h_x,
    int max_ev,
    int max_hits
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cand) return;

    int ev = cand_ev[c];
    double alpha = splitmix64_ra_dev(seed, static_cast<uint64_t>(trial), static_cast<uint64_t>(ev));
    int e0 = edge_off[c];
    int e1 = edge_off[c + 1];

    bool trig_done = false;
    double ux = 0.0, uy = 0.0, uz = 0.0;
    double kap = 0.0, vob = 0.0;

    int16_t loc_src[16];
    double loc_x[16];
    int nh = 0;

    for (int e = e0; e < e1; ++e) {
        int j = edge_src[e];
        double da = fabs(alpha - s_ra[j]);
        if (da > PI) da = TWO_PI - da;
        if (da <= edge_dalpha[e]) {
            if (!trig_done) {
                double sa, ca;
                sincos(alpha, &sa, &ca);
                double cd = ev_cd[ev];
                ux = cd * ca;
                uy = cd * sa;
                uz = ev_sd[ev];
                kap = ev_kap[ev];
                vob = ev_vob[ev];
                trig_done = true;
            }
            double dx = ux - s_x[j];
            double dy = uy - s_y[j];
            double dz = uz - s_z[j];
            double expo = 0.5 * kap * (dx * dx + dy * dy + dz * dz);
            if (expo <= EXPO_CUT) {
                if (nh < 16) {
                    loc_src[nh] = static_cast<int16_t>(j);
                    loc_x[nh] = vob * exp(-expo);
                }
                nh++;
            }
        }
    }

    if (nh > 0) {
        int m_slot = atomicAdd(d_ev_cnt, 1);
        int h_slot = atomicAdd(d_hit_cnt, nh);
        int p = ev_per[ev];
        atomicAdd(d_per_cnt + p, 1);
        if (m_slot < max_ev && h_slot + nh <= max_hits) {
            h_ev[m_slot] = ev;
            h_per[m_slot] = static_cast<int8_t>(p);
            h_start[m_slot] = h_slot;
            h_len[m_slot] = static_cast<int16_t>(nh);
            if (nh <= 16) {
                for (int k = 0; k < nh; ++k) {
                    h_src[h_slot + k] = loc_src[k];
                    h_x[h_slot + k] = loc_x[k];
                }
            } else {
                int k = 0;
                for (int e = e0; e < e1; ++e) {
                    int j = edge_src[e];
                    double da = fabs(alpha - s_ra[j]);
                    if (da > PI) da = TWO_PI - da;
                    if (da <= edge_dalpha[e]) {
                        double dx = ux - s_x[j];
                        double dy = uy - s_y[j];
                        double dz = uz - s_z[j];
                        double expo = 0.5 * kap * (dx * dx + dy * dy + dz * dz);
                        if (expo <= EXPO_CUT) {
                            h_src[h_slot + k] = static_cast<int16_t>(j);
                            h_x[h_slot + k] = vob * exp(-expo);
                            k++;
                        }
                    }
                }
            }
        }
    }
}

__global__ void k_w2b_newton_batch(
    int batch_size,
    int G,
    int N,
    int n_src,
    int max_ev,
    int max_hits,
    int max_core,
    const int64_t* __restrict__ d_period_counts,
    const double* __restrict__ d_f_k,
    const double* __restrict__ d_wt_T,
    const double* __restrict__ ev_er_T,
    const int* __restrict__ b_ev_cnt,
    const int* __restrict__ b_per_cnt,
    const int32_t* __restrict__ b_h_ev,
    const int8_t* __restrict__ b_h_per,
    const int32_t* __restrict__ b_h_start,
    const int16_t* __restrict__ b_h_len,
    const int16_t* __restrict__ b_h_src,
    const double* __restrict__ b_h_x,
    double* __restrict__ b_core_buf, // [batch_size * G, max_core]
    double* __restrict__ b_ts_bg,
    double* __restrict__ b_ns_bg
) {
    int bid = blockIdx.x;
    int b = bid / G;
    int g = bid % G;
    if (b >= batch_size) return;

    int tid = threadIdx.x;
    int nm = b_ev_cnt[b];
    if (nm > max_ev) nm = max_ev;

    __shared__ double smem_s[256];
    __shared__ double smem_c[256];
    __shared__ double smem_q[1024];
    __shared__ double s_wt[N_PERIODS * 128];
    __shared__ double s_S[5];
    __shared__ int s_ncore;
    __shared__ double s_ns;
    __shared__ int s_done;

    if (tid == 0) s_ncore = 0;
    const double* wt_g = d_wt_T + static_cast<size_t>(g) * N_PERIODS * n_src;
    int tot_wt = N_PERIODS * n_src;
    for (int idx = tid; idx < tot_wt; idx += blockDim.x) s_wt[idx] = wt_g[idx];
    __syncthreads();

    double a_k[N_PERIODS], d_k[N_PERIODS], n_miss[N_PERIODS];
    double ns_max = 500.0;
    for (int p = 0; p < N_PERIODS; ++p) {
        double fk = d_f_k[p * G + g];
        double nk = static_cast<double>(d_period_counts[p]);
        a_k[p] = fk / nk;
        d_k[p] = -a_k[p];
        n_miss[p] = nk - static_cast<double>(b_per_cnt[b * N_PERIODS + p]);
        double lim = 0.5 * nk / fmax(fk, 1e-12);
        if (lim < ns_max) ns_max = lim;
    }
    const double c_thresh = TAIL_X_THRESH / ns_max;

    const int32_t* h_ev = b_h_ev + static_cast<size_t>(b) * max_ev;
    const int8_t* h_per = b_h_per + static_cast<size_t>(b) * max_ev;
    const int32_t* h_start = b_h_start + static_cast<size_t>(b) * max_ev;
    const int16_t* h_len = b_h_len + static_cast<size_t>(b) * max_ev;
    const int16_t* h_src = b_h_src + static_cast<size_t>(b) * max_hits;
    const double* h_x = b_h_x + static_cast<size_t>(b) * max_hits;
    const double* er_row = ev_er_T + static_cast<size_t>(g) * N;
    double* core_dst = b_core_buf + static_cast<size_t>(bid) * max_core;

    // Single pass: exact 5-moment split + compact core events into contiguous L2 buffer!
    NeumaierPair t1{0.0, 0.0};
    double t2 = 0.0, t3 = 0.0, t4 = 0.0, t5 = 0.0;
    NeumaierPair c1{0.0, 0.0};
    double c2 = 0.0;

    for (int m = tid; m < nm; m += blockDim.x) {
        int p = static_cast<int>(h_per[m]);
        int st = h_start[m];
        int ln = static_cast<int>(h_len[m]);
        const double* wtp = s_wt + p * n_src;
        double sval = 0.0;
        for (int k = 0; k < ln; ++k) sval += h_x[st + k] * wtp[h_src[st + k]];
        double cv = a_k[p] * (sval * er_row[h_ev[m]] - 1.0);
        if (fabs(cv) < c_thresh) {
            t1.add(cv);
            double p2 = cv * cv;
            double p3 = p2 * cv;
            double p4 = p2 * p2;
            t2 += p2; t3 += p3; t4 += p4; t5 += p4 * cv;
        } else {
            int slot = atomicAdd(&s_ncore, 1);
            if (slot < max_core) core_dst[slot] = cv;
            c1.add(cv);
            c2 += cv * cv;
        }
    }

    double S1 = block_neumaier_sum(t1, smem_s, smem_c);
    double S2, S3, S4, S5;
    block_sum_4d(t2, t3, t4, t5, smem_q, S2, S3, S4, S5);
    double core_g0 = block_neumaier_sum(c1, smem_s, smem_c);
    double core_gpp0 = block_sum_d(c2, smem_q);

    double lo = 0.0, hi = ns_max;
    if (tid == 0) {
        s_S[0] = S1; s_S[1] = S2; s_S[2] = S3; s_S[3] = S4; s_S[4] = S5;
        NeumaierPair g0_tot{S1, 0.0};
        g0_tot.add(core_g0);
        double gpp0_tot = S2 + core_gpp0;
        for (int p = 0; p < N_PERIODS; ++p) {
            g0_tot.add(n_miss[p] * d_k[p]);
            gpp0_tot += n_miss[p] * d_k[p] * d_k[p];
        }
        double g0_final = g0_tot.val();
        if (g0_final <= 0.0) {
            s_done = 1;
            b_ts_bg[b * G + g] = 0.0;
            b_ns_bg[b * G + g] = 0.0;
        } else {
            s_done = 0;
            double ns0 = g0_final / (gpp0_tot + 1e-30);
            if (ns0 < 1e-6) ns0 = 1e-6;
            if (ns0 > 0.5 * ns_max) ns0 = 0.5 * ns_max;
            s_ns = ns0;
        }
    }
    __syncthreads();
    if (s_done) return;

    const int ncore = s_ncore;
    const bool use_buf = (ncore <= max_core);

    for (int it = 0; it < 60; ++it) {
        double ns = s_ns;
        double gp_loc = 0.0, gpp_loc = 0.0;
        if (use_buf) {
            for (int m = tid; m < ncore; m += blockDim.x) {
                double cv = core_dst[m];
                double r = cv / (1.0 + cv * ns);
                gp_loc += r;
                gpp_loc -= r * r;
            }
        } else {
            for (int m = tid; m < nm; m += blockDim.x) {
                int p = static_cast<int>(h_per[m]);
                int st = h_start[m];
                int ln = static_cast<int>(h_len[m]);
                const double* wtp = s_wt + p * n_src;
                double sval = 0.0;
                for (int k = 0; k < ln; ++k) sval += h_x[st + k] * wtp[h_src[st + k]];
                double cv = a_k[p] * (sval * er_row[h_ev[m]] - 1.0);
                if (fabs(cv) >= c_thresh) {
                    double r = cv / (1.0 + cv * ns);
                    gp_loc += r;
                    gpp_loc -= r * r;
                }
            }
        }
        double gp = block_sum_d(gp_loc, smem_s);
        double gpp = block_sum_d(gpp_loc, smem_q);
        if (tid == 0) {
            gp += tail_gp(s_S, ns);
            gpp += tail_gpp(s_S, ns);
            for (int p = 0; p < N_PERIODS; ++p) {
                double r = d_k[p] / (1.0 + d_k[p] * ns);
                gp += n_miss[p] * r;
                gpp -= n_miss[p] * r * r;
            }
            if (gp > 0.0) lo = ns;
            else hi = ns;
            if (fabs(gp) <= 1e-12 || (hi - lo) <= 1e-12) {
                s_done = 1;
            } else {
                double cand = ns - gp / gpp;
                if (!(cand > lo && cand < hi)) cand = 0.5 * (lo + hi);
                s_ns = cand;
            }
        }
        __syncthreads();
        if (s_done) break;
    }

    double ns = s_ns;
    NeumaierPair ll_loc{0.0, 0.0};
    if (use_buf) {
        for (int m = tid; m < ncore; m += blockDim.x) {
            ll_loc.add(log1p(core_dst[m] * ns));
        }
    } else {
        for (int m = tid; m < nm; m += blockDim.x) {
            int p = static_cast<int>(h_per[m]);
            int st = h_start[m];
            int ln = static_cast<int>(h_len[m]);
            const double* wtp = s_wt + p * n_src;
            double sval = 0.0;
            for (int k = 0; k < ln; ++k) sval += h_x[st + k] * wtp[h_src[st + k]];
            double cv = a_k[p] * (sval * er_row[h_ev[m]] - 1.0);
            if (fabs(cv) >= c_thresh) ll_loc.add(log1p(cv * ns));
        }
    }
    double ll_core = block_neumaier_sum(ll_loc, smem_s, smem_c);
    if (tid == 0) {
        NeumaierPair ll_tot{ll_core, 0.0};
        ll_tot.add(tail_ll(s_S, ns));
        for (int p = 0; p < N_PERIODS; ++p) {
            ll_tot.add(n_miss[p] * log1p(d_k[p] * ns));
        }
        double ts = 2.0 * ll_tot.val();
        if (ts < 0.0) {
            b_ts_bg[b * G + g] = 0.0;
            b_ns_bg[b * G + g] = 0.0;
        } else {
            b_ts_bg[b * G + g] = ts;
            b_ns_bg[b * G + g] = ns;
        }
    }
}

struct GpuCatalog {
    int n_events = 0;
    int n_gamma = 0;
    int64_t period_counts[N_PERIODS] = {};
    std::vector<double> h_dec, h_cd, h_sd, h_kap, h_rcut, h_vob;
    std::vector<int32_t> h_per;
    std::vector<double> h_er_T;
    double *d_dec = nullptr, *d_cd = nullptr, *d_sd = nullptr;
    double *d_ux = nullptr, *d_uy = nullptr, *d_uz = nullptr;
    double *d_kap = nullptr, *d_rcut = nullptr, *d_vob = nullptr;
    int32_t *d_per = nullptr;
    double *d_er = nullptr, *d_er_T = nullptr;
    int64_t *d_period_counts = nullptr;
    // Reusable profile scratch buffers
    double *d_R_T = nullptr, *d_core_T = nullptr, *d_tail_S = nullptr;
    int *d_match_cnt = nullptr, *d_period_match_cnt = nullptr, *d_core_cnt = nullptr;
    int32_t *d_m_period = nullptr;
    double *d_opt_ts = nullptr, *d_opt_ns = nullptr;
};

} // namespace

extern "C" {

void* ic_gpu_create_catalog(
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
    auto* cat = new GpuCatalog();
    cat->n_events = n_events;
    cat->n_gamma = n_gamma;
    for (int k = 0; k < N_PERIODS; ++k) cat->period_counts[k] = period_counts[k];

    cat->h_dec.assign(dec_rad, dec_rad + n_events);
    cat->h_per.assign(period, period + n_events);
    cat->h_cd.resize(n_events);
    cat->h_sd.resize(n_events);
    cat->h_kap.resize(n_events);
    cat->h_rcut.resize(n_events);
    cat->h_vob.resize(n_events);
    std::vector<double> h_ux(n_events), h_uy(n_events), h_uz(n_events);
    cat->h_er_T.resize(static_cast<size_t>(n_gamma) * n_events);

    for (int i = 0; i < n_events; ++i) {
        double cd = std::cos(dec_rad[i]);
        double sd = std::sin(dec_rad[i]);
        double ca = std::cos(ra_rad[i]);
        double sa = std::sin(ra_rad[i]);
        double sig = sigma_rad[i];
        double kap = 1.0 / (sig * sig);
        cat->h_cd[i] = cd;
        cat->h_sd[i] = sd;
        h_ux[i] = cd * ca;
        h_uy[i] = cd * sa;
        h_uz[i] = sd;
        cat->h_kap[i] = kap;
        double rc = SIGMA_CUT_MULT * sig;
        cat->h_rcut[i] = (rc < PI) ? rc : PI;
        double norm = kap / (TWO_PI * (-std::expm1(-2.0 * kap)));
        cat->h_vob[i] = norm / b_spat[i];
        for (int g = 0; g < n_gamma; ++g) {
            cat->h_er_T[static_cast<size_t>(g) * n_events + i] =
                e_ratio[static_cast<size_t>(i) * n_gamma + g];
        }
    }

    auto alloc_copy = [](void** ptr, const void* src, size_t bytes) {
        cudaMalloc(ptr, bytes);
        cudaMemcpy(*ptr, src, bytes, cudaMemcpyHostToDevice);
    };
    size_t nd = static_cast<size_t>(n_events) * sizeof(double);
    alloc_copy((void**)&cat->d_dec, dec_rad, nd);
    alloc_copy((void**)&cat->d_cd, cat->h_cd.data(), nd);
    alloc_copy((void**)&cat->d_sd, cat->h_sd.data(), nd);
    alloc_copy((void**)&cat->d_ux, h_ux.data(), nd);
    alloc_copy((void**)&cat->d_uy, h_uy.data(), nd);
    alloc_copy((void**)&cat->d_uz, h_uz.data(), nd);
    alloc_copy((void**)&cat->d_kap, cat->h_kap.data(), nd);
    alloc_copy((void**)&cat->d_rcut, cat->h_rcut.data(), nd);
    alloc_copy((void**)&cat->d_vob, cat->h_vob.data(), nd);
    alloc_copy((void**)&cat->d_per, period, static_cast<size_t>(n_events) * sizeof(int32_t));
    alloc_copy((void**)&cat->d_er, e_ratio, static_cast<size_t>(n_events) * n_gamma * sizeof(double));
    alloc_copy((void**)&cat->d_er_T, cat->h_er_T.data(), static_cast<size_t>(n_events) * n_gamma * sizeof(double));
    alloc_copy((void**)&cat->d_period_counts, period_counts, N_PERIODS * sizeof(int64_t));

    cudaMalloc((void**)&cat->d_R_T, static_cast<size_t>(n_gamma) * n_events * sizeof(double));
    cudaMalloc((void**)&cat->d_core_T, static_cast<size_t>(n_gamma) * n_events * sizeof(double));
    cudaMalloc((void**)&cat->d_tail_S, static_cast<size_t>(n_gamma) * 7 * sizeof(double));
    cudaMalloc((void**)&cat->d_match_cnt, sizeof(int));
    cudaMalloc((void**)&cat->d_period_match_cnt, N_PERIODS * sizeof(int));
    cudaMalloc((void**)&cat->d_core_cnt, static_cast<size_t>(n_gamma) * sizeof(int));
    cudaMalloc((void**)&cat->d_m_period, static_cast<size_t>(n_events) * sizeof(int32_t));
    cudaMalloc((void**)&cat->d_opt_ts, static_cast<size_t>(n_gamma) * sizeof(double));
    cudaMalloc((void**)&cat->d_opt_ns, static_cast<size_t>(n_gamma) * sizeof(double));
    cudaDeviceSynchronize();
    return static_cast<void*>(cat);
}

void ic_gpu_destroy_catalog(void* handle) {
    auto* cat = static_cast<GpuCatalog*>(handle);
    if (!cat) return;
    cudaFree(cat->d_dec); cudaFree(cat->d_cd); cudaFree(cat->d_sd);
    cudaFree(cat->d_ux); cudaFree(cat->d_uy); cudaFree(cat->d_uz);
    cudaFree(cat->d_kap); cudaFree(cat->d_rcut); cudaFree(cat->d_vob);
    cudaFree(cat->d_per); cudaFree(cat->d_er); cudaFree(cat->d_er_T);
    cudaFree(cat->d_period_counts);
    cudaFree(cat->d_R_T); cudaFree(cat->d_core_T); cudaFree(cat->d_tail_S);
    cudaFree(cat->d_match_cnt); cudaFree(cat->d_period_match_cnt); cudaFree(cat->d_core_cnt);
    cudaFree(cat->d_m_period); cudaFree(cat->d_opt_ts); cudaFree(cat->d_opt_ns);
    delete cat;
}

void ic_gpu_eval_stack_profile(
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
    auto* cat = static_cast<GpuCatalog*>(handle);
    const int N = cat->n_events;
    const int G = cat->n_gamma;

    std::vector<int> src_ord(n_src);
    for (int j = 0; j < n_src; ++j) src_ord[j] = j;
    std::sort(src_ord.begin(), src_ord.end(), [&](int a, int b) { return src_dec[a] < src_dec[b]; });

    std::vector<double> s_dec(n_src), s_x(n_src), s_y(n_src), s_z(n_src);
    std::vector<double> wt_ord(static_cast<size_t>(N_PERIODS) * n_src * G);
    for (int u = 0; u < n_src; ++u) {
        int j = src_ord[u];
        double cd = std::cos(src_dec[j]);
        s_dec[u] = src_dec[j];
        s_x[u] = cd * std::cos(src_ra[j]);
        s_y[u] = cd * std::sin(src_ra[j]);
        s_z[u] = std::sin(src_dec[j]);
        for (int p = 0; p < N_PERIODS; ++p) {
            std::memcpy(
                wt_ord.data() + (static_cast<size_t>(p) * n_src + u) * G,
                w_tilde + (static_cast<size_t>(p) * n_src + j) * G,
                static_cast<size_t>(G) * sizeof(double)
            );
        }
    }

    double *d_s_dec, *d_s_x, *d_s_y, *d_s_z, *d_fk, *d_wt, *d_ns_grid = nullptr, *d_ts_grid = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s_dec, n_src * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s_x, n_src * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s_y, n_src * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s_z, n_src * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_fk, N_PERIODS * G * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_wt, wt_ord.size() * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_s_dec, s_dec.data(), n_src * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_x, s_x.data(), n_src * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_y, s_y.data(), n_src * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_z, s_z.data(), n_src * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fk, f_k, N_PERIODS * G * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wt, wt_ord.data(), wt_ord.size() * sizeof(double), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(cat->d_match_cnt, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(cat->d_period_match_cnt, 0, N_PERIODS * sizeof(int)));

    int grid_ev = (N + 255) / 256;
    k_w1_match_stack<<<grid_ev, 256>>>(
        N, G, n_src,
        cat->d_dec, cat->d_ux, cat->d_uy, cat->d_uz,
        cat->d_kap, cat->d_rcut, cat->d_vob, cat->d_per, cat->d_er,
        d_s_dec, d_s_x, d_s_y, d_s_z, d_wt,
        cat->d_match_cnt, cat->d_period_match_cnt, cat->d_m_period,
        cat->d_R_T, N
    );

    k_w1_split_and_newton<<<G, 256>>>(
        G, N,
        cat->d_match_cnt, cat->d_period_match_cnt, cat->d_period_counts,
        d_fk, cat->d_m_period, cat->d_R_T,
        cat->d_core_T, cat->d_core_cnt, cat->d_tail_S,
        cat->d_opt_ts, cat->d_opt_ns
    );

    if (n_ns > 0 && out_ts_grid != nullptr) {
        CUDA_CHECK(cudaMalloc(&d_ns_grid, n_ns * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_ts_grid, static_cast<size_t>(G) * n_ns * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_ns_grid, ns_grid, n_ns * sizeof(double), cudaMemcpyHostToDevice));
        k_w1_profile_grid<<<G * n_ns, 256>>>(
            G, n_ns, N,
            cat->d_period_match_cnt, cat->d_period_counts,
            d_fk, cat->d_core_T, cat->d_core_cnt, cat->d_tail_S,
            d_ns_grid, d_ts_grid
        );
        CUDA_CHECK(cudaMemcpy(out_ts_grid, d_ts_grid, static_cast<size_t>(G) * n_ns * sizeof(double), cudaMemcpyDeviceToHost));
        cudaFree(d_ns_grid);
        cudaFree(d_ts_grid);
    }

    int h_nm = 0;
    CUDA_CHECK(cudaMemcpy(&h_nm, cat->d_match_cnt, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_opt_ts_per_g, cat->d_opt_ts, G * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_opt_ns_per_g, cat->d_opt_ns, G * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(d_s_dec); cudaFree(d_s_x); cudaFree(d_s_y); cudaFree(d_s_z);
    cudaFree(d_fk); cudaFree(d_wt);

    if (out_n_matched) *out_n_matched = h_nm;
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

void ic_gpu_scramble_trials_single(
    void* handle,
    double src_ra,
    double src_dec,
    const double* f_k,
    int n_trials,
    uint64_t seed,
    double* out_ts,
    double* out_ns,
    int32_t* out_best_g
) {
    auto* cat = static_cast<GpuCatalog*>(handle);
    const int N = cat->n_events;
    const int G = cat->n_gamma;

    const double s_cd = std::cos(src_dec);
    const double s_sd = std::sin(src_dec);
    const double sx = s_cd * std::cos(src_ra);
    const double sy = s_cd * std::sin(src_ra);
    const double sz = s_sd;

    std::vector<int32_t> cand_ev, c_per;
    std::vector<double> c_cd, c_sd, c_kap, c_vob, c_dalpha_max;
    cand_ev.reserve(N / 4);

    for (int i = 0; i < N; ++i) {
        if (std::fabs(cat->h_dec[i] - src_dec) <= cat->h_rcut[i]) {
            double dam = compute_dalpha_max_host(cat->h_sd[i], cat->h_cd[i], s_sd, s_cd, cat->h_kap[i]);
            if (dam >= 0.0) {
                cand_ev.push_back(i);
                c_cd.push_back(cat->h_cd[i]);
                c_sd.push_back(cat->h_sd[i]);
                c_kap.push_back(cat->h_kap[i]);
                c_vob.push_back(cat->h_vob[i]);
                c_dalpha_max.push_back(dam);
                c_per.push_back(cat->h_per[i]);
            }
        }
    }
    const int n_cand = static_cast<int>(cand_ev.size());
    if (!n_cand) {
        std::fill_n(out_ts, n_trials, 0.);
        std::fill_n(out_ns, n_trials, 0.);
        std::fill_n(out_best_g, n_trials, 0);
        return;
    }
    std::vector<double> er_cand_T(static_cast<size_t>(G) * n_cand);
    for (int g = 0; g < G; ++g) {
        const double* src_row = cat->h_er_T.data() + static_cast<size_t>(g) * N;
        double* dst_row = er_cand_T.data() + static_cast<size_t>(g) * n_cand;
        for (int c = 0; c < n_cand; ++c) dst_row[c] = src_row[cand_ev[c]];
    }

    int32_t *d_cand_ev, *d_c_per;
    double *d_c_cd, *d_c_sd, *d_c_kap, *d_c_vob, *d_c_dam, *d_er_cand_T, *d_fk;
    CUDA_CHECK(cudaMalloc(&d_cand_ev, n_cand * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_c_per, n_cand * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_c_cd, n_cand * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_c_sd, n_cand * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_c_kap, n_cand * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_c_vob, n_cand * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_c_dam, n_cand * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_er_cand_T, er_cand_T.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_fk, N_PERIODS * G * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_cand_ev, cand_ev.data(), n_cand * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c_per, c_per.data(), n_cand * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c_cd, c_cd.data(), n_cand * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c_sd, c_sd.data(), n_cand * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c_kap, c_kap.data(), n_cand * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c_vob, c_vob.data(), n_cand * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c_dam, c_dalpha_max.data(), n_cand * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_er_cand_T, er_cand_T.data(), er_cand_T.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fk, f_k, N_PERIODS * G * sizeof(double), cudaMemcpyHostToDevice));

    const int max_match = n_cand;
    const int BATCH = std::min({n_trials, 512, std::max(1, 20971520 / n_cand)});

    int *d_b_mcnt, *d_b_pcnt;
    int32_t *d_b_mcand, *d_out_g;
    double *d_b_mx, *d_b_ts_bg, *d_b_ns_bg, *d_out_ts, *d_out_ns;
    int8_t *d_b_mper;

    CUDA_CHECK(cudaMalloc(&d_b_mcnt, BATCH * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_b_pcnt, BATCH * N_PERIODS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_b_mcand, static_cast<size_t>(BATCH) * max_match * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_b_mx, static_cast<size_t>(BATCH) * max_match * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_b_mper, static_cast<size_t>(BATCH) * max_match * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_b_ts_bg, static_cast<size_t>(BATCH) * G * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_b_ns_bg, static_cast<size_t>(BATCH) * G * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out_ts, n_trials * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out_ns, n_trials * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out_g, n_trials * sizeof(int32_t)));

    for (int start = 0; start < n_trials; start += BATCH) {
        int bsz = std::min(BATCH, n_trials - start);
        k_w2a_match_batch<<<bsz, 256>>>(
            start, bsz, n_cand, max_match, seed,
            src_ra, sx, sy, sz,
            d_cand_ev, d_c_cd, d_c_sd, d_c_kap, d_c_vob, d_c_dam, d_c_per,
            d_b_mcnt, d_b_pcnt, d_b_mcand, d_b_mx, d_b_mper
        );
        k_w2a_newton_batch<<<bsz * G, 256>>>(
            bsz, G, n_cand, max_match,
            cat->d_period_counts, d_fk, d_er_cand_T,
            d_b_mcnt, d_b_pcnt, d_b_mcand, d_b_mx, d_b_mper,
            d_b_ts_bg, d_b_ns_bg
        );
        k_reduce_best_gamma<<<(bsz + 255) / 256, 256>>>(
            bsz, G, d_b_ts_bg, d_b_ns_bg,
            d_out_ts + start, d_out_ns + start, d_out_g + start
        );
    }

    CUDA_CHECK(cudaMemcpy(out_ts, d_out_ts, n_trials * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_ns, d_out_ns, n_trials * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_best_g, d_out_g, n_trials * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(d_cand_ev); cudaFree(d_c_per); cudaFree(d_c_cd); cudaFree(d_c_sd);
    cudaFree(d_c_kap); cudaFree(d_c_vob); cudaFree(d_c_dam); cudaFree(d_er_cand_T); cudaFree(d_fk);
    cudaFree(d_b_mcnt); cudaFree(d_b_pcnt); cudaFree(d_b_mcand); cudaFree(d_b_mx); cudaFree(d_b_mper);
    cudaFree(d_b_ts_bg); cudaFree(d_b_ns_bg); cudaFree(d_out_ts); cudaFree(d_out_ns); cudaFree(d_out_g);
}

void ic_gpu_scramble_trials_stack(
    void* handle,
    int n_src,
    const double* src_ra,
    const double* src_dec,
    const double* f_k,
    const double* w_tilde,
    int n_trials,
    uint64_t seed,
    double* out_ts,
    double* out_ns,
    int32_t* out_best_g
) {
    auto* cat = static_cast<GpuCatalog*>(handle);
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

    std::vector<int32_t> cand_ev, edge_off, edge_src;
    std::vector<double> edge_dalpha;
    cand_ev.reserve(N);
    edge_off.reserve(N + 1);
    edge_off.push_back(0);
    edge_src.reserve(static_cast<size_t>(N) * 12);
    edge_dalpha.reserve(static_cast<size_t>(N) * 12);

    for (int i = 0; i < N; ++i) {
        double di = cat->h_dec[i];
        double rc = cat->h_rcut[i];
        double sdi = cat->h_sd[i];
        double cdi = cat->h_cd[i];
        double kapi = cat->h_kap[i];
        int start = static_cast<int>(edge_src.size());
        for (int j = 0; j < n_src; ++j) {
            if (std::fabs(di - src_dec[j]) <= rc) {
                double dam = compute_dalpha_max_host(sdi, cdi, s_sd[j], s_cd[j], kapi);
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
    if (!n_cand) {
        std::fill_n(out_ts, n_trials, 0.);
        std::fill_n(out_ns, n_trials, 0.);
        std::fill_n(out_best_g, n_trials, 0);
        return;
    }

    std::vector<double> wt_T(static_cast<size_t>(G) * N_PERIODS * n_src);
    for (int g = 0; g < G; ++g) {
        for (int p = 0; p < N_PERIODS; ++p) {
            for (int j = 0; j < n_src; ++j) {
                wt_T[(static_cast<size_t>(g) * N_PERIODS + p) * n_src + j] =
                    w_tilde[(static_cast<size_t>(p) * n_src + j) * G + g];
            }
        }
    }

    int32_t *d_cand_ev, *d_edge_off, *d_edge_src;
    double *d_edge_da, *d_s_ra, *d_s_x, *d_s_y, *d_s_z, *d_fk, *d_wt_T;
    CUDA_CHECK(cudaMalloc(&d_cand_ev, n_cand * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_edge_off, (n_cand + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_edge_src, edge_src.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_edge_da, edge_dalpha.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s_ra, n_src * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s_x, n_src * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s_y, n_src * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_s_z, n_src * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_fk, N_PERIODS * G * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_wt_T, wt_T.size() * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_cand_ev, cand_ev.data(), n_cand * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_edge_off, edge_off.data(), (n_cand + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_edge_src, edge_src.data(), edge_src.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_edge_da, edge_dalpha.data(), edge_dalpha.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_ra, src_ra, n_src * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_x, sx.data(), n_src * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_y, sy.data(), n_src * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_z, sz.data(), n_src * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fk, f_k, N_PERIODS * G * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wt_T, wt_T.data(), wt_T.size() * sizeof(double), cudaMemcpyHostToDevice));

    const int max_ev = n_cand;
    const int max_hits = static_cast<int>(edge_src.size());
    const int max_core = std::min(n_cand, 65536);
    const int BATCH = std::min({n_trials, 8, std::max(1, 28000000 / max_hits)});

    int *d_b_evcnt, *d_b_hcnt, *d_b_pcnt;
    int32_t *d_b_hev, *d_b_hstart, *d_out_g;
    int8_t *d_b_hper;
    int16_t *d_b_hlen, *d_b_hsrc;
    double *d_b_hx, *d_b_core, *d_b_ts_bg, *d_b_ns_bg, *d_out_ts, *d_out_ns;

    CUDA_CHECK(cudaMalloc(&d_b_evcnt, BATCH * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_b_hcnt, BATCH * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_b_pcnt, BATCH * N_PERIODS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_b_hev, static_cast<size_t>(BATCH) * max_ev * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_b_hper, static_cast<size_t>(BATCH) * max_ev * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_b_hstart, static_cast<size_t>(BATCH) * max_ev * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_b_hlen, static_cast<size_t>(BATCH) * max_ev * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&d_b_hsrc, static_cast<size_t>(BATCH) * max_hits * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&d_b_hx, static_cast<size_t>(BATCH) * max_hits * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_b_core, static_cast<size_t>(BATCH) * G * max_core * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_b_ts_bg, static_cast<size_t>(BATCH) * G * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_b_ns_bg, static_cast<size_t>(BATCH) * G * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out_ts, n_trials * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out_ns, n_trials * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out_g, n_trials * sizeof(int32_t)));

    int grid_c = (n_cand + 255) / 256;
    for (int start = 0; start < n_trials; start += BATCH) {
        int bsz = std::min(BATCH, n_trials - start);
        CUDA_CHECK(cudaMemset(d_b_evcnt, 0, bsz * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_b_hcnt, 0, bsz * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_b_pcnt, 0, bsz * N_PERIODS * sizeof(int)));

        for (int b = 0; b < bsz; ++b) {
            k_w2b_match_trial<<<grid_c, 256>>>(
                start + b, n_cand, seed,
                d_cand_ev, d_edge_off, d_edge_src, d_edge_da,
                cat->d_cd, cat->d_sd, cat->d_kap, cat->d_vob, cat->d_per,
                d_s_ra, d_s_x, d_s_y, d_s_z,
                d_b_evcnt + b, d_b_hcnt + b, d_b_pcnt + b * N_PERIODS,
                d_b_hev + static_cast<size_t>(b) * max_ev,
                d_b_hper + static_cast<size_t>(b) * max_ev,
                d_b_hstart + static_cast<size_t>(b) * max_ev,
                d_b_hlen + static_cast<size_t>(b) * max_ev,
                d_b_hsrc + static_cast<size_t>(b) * max_hits,
                d_b_hx + static_cast<size_t>(b) * max_hits,
                max_ev, max_hits
            );
        }

        k_w2b_newton_batch<<<bsz * G, 256>>>(
            bsz, G, N, n_src, max_ev, max_hits, max_core,
            cat->d_period_counts, d_fk, d_wt_T, cat->d_er_T,
            d_b_evcnt, d_b_pcnt, d_b_hev, d_b_hper, d_b_hstart, d_b_hlen, d_b_hsrc, d_b_hx,
            d_b_core, d_b_ts_bg, d_b_ns_bg
        );
        k_reduce_best_gamma<<<(bsz + 255) / 256, 256>>>(
            bsz, G, d_b_ts_bg, d_b_ns_bg,
            d_out_ts + start, d_out_ns + start, d_out_g + start
        );
    }

    CUDA_CHECK(cudaMemcpy(out_ts, d_out_ts, n_trials * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_ns, d_out_ns, n_trials * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_best_g, d_out_g, n_trials * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(d_cand_ev); cudaFree(d_edge_off); cudaFree(d_edge_src); cudaFree(d_edge_da);
    cudaFree(d_s_ra); cudaFree(d_s_x); cudaFree(d_s_y); cudaFree(d_s_z);
    cudaFree(d_fk); cudaFree(d_wt_T);
    cudaFree(d_b_evcnt); cudaFree(d_b_hcnt); cudaFree(d_b_pcnt);
    cudaFree(d_b_hev); cudaFree(d_b_hper); cudaFree(d_b_hstart); cudaFree(d_b_hlen);
    cudaFree(d_b_hsrc); cudaFree(d_b_hx); cudaFree(d_b_core);
    cudaFree(d_b_ts_bg); cudaFree(d_b_ns_bg);
    cudaFree(d_out_ts); cudaFree(d_out_ns); cudaFree(d_out_g);
}

} // extern "C"
