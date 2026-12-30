#include "opacity_voigt_common.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace opacity_xsec;

#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        cudaError_t err__ = (expr);                                          \
        if (err__ != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                 \
                         cudaGetErrorString(err__), __FILE__, __LINE__);     \
            return -1;                                                       \
        }                                                                    \
    } while (0)

namespace {

__constant__ double c_cheb_dct[Q_CHEB][Q_CHEB];
static bool g_dct_initialized = false;

static int ensure_dct_constant() {
    if (g_dct_initialized) return 0;
    double h_dct[Q_CHEB][Q_CHEB];
    for (int m = 0; m < Q_CHEB; ++m) {
        double scale = (m == 0) ? (1.0 / Q_CHEB) : (2.0 / Q_CHEB);
        for (int k = 0; k < Q_CHEB; ++k) {
            double theta = (2.0 * k + 1.0) * PI / (2.0 * Q_CHEB);
            h_dct[m][k] = scale * std::cos(m * theta);
        }
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_cheb_dct, h_dct, sizeof(h_dct)));
    g_dct_initialized = true;
    return 0;
}

__global__ void voigt_re_wofz_batch_kernel(
    int64_t n,
    const double* __restrict__ x,
    const double* __restrict__ y,
    double* __restrict__ out)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = voigt_re_wofz_exact(x[idx], y[idx]);
    }
}

__global__ void compute_line_params_kernel(
    int64_t n_lines,
    const double* __restrict__ nu0,
    const double* __restrict__ E_low,
    const double* __restrict__ gA,
    const double* __restrict__ gamma_broad,
    const double* __restrict__ n_broad,
    const double* __restrict__ delta_shift,
    const double* __restrict__ gamma_nat,
    double inv_8picQ,
    double c2_over_T,
    double doppler_pref,
    double t_ratio,
    double p_ratio,
    double P,
    double* __restrict__ nu_s_out,
    double* __restrict__ S_T_out,
    double* __restrict__ dnu_D_out,
    double* __restrict__ gamma_L_out)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_lines) return;
    double ns = nu0[i] + delta_shift[i] * P;
    nu_s_out[i] = ns;
    double e_boltz = exp(-c2_over_T * E_low[i]);
    double stim = -expm1(-c2_over_T * ns);
    double s_val = gA[i] * inv_8picQ / (ns * ns) * e_boltz * stim;
    S_T_out[i] = (s_val > 0.0) ? s_val : 0.0;
    dnu_D_out[i] = ns * doppler_pref;
    gamma_L_out[i] = gamma_broad[i] * pow(t_ratio, n_broad[i]) * p_ratio + gamma_nat[i];
}

__global__ void classify_and_count_kernel(
    int64_t n_lines,
    const double* __restrict__ nu_s,
    const double* __restrict__ S_T,
    const double* __restrict__ dnu_D,
    const double* __restrict__ gamma_L,
    int N_B,
    double nu_min_g,
    double nu_max_g,
    const double* __restrict__ nu_hi,
    const double* __restrict__ h_tile,
    const uint8_t* __restrict__ tile_ok,
    int32_t* __restrict__ line_tid,
    int32_t* __restrict__ tile_counts,
    int32_t* __restrict__ direct_count)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_lines) return;
    if (S_T[i] <= 0.0) {
        line_tid[i] = -2;
        return;
    }
    double ns = nu_s[i];
    if (ns < nu_min_g || ns > nu_max_g) {
        line_tid[i] = -1;
        atomicAdd(direct_count, 1);
        return;
    }
    // Binary search in nu_hi[0..N_B-1]
    int lo = 0, hi = N_B - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (nu_hi[mid] < ns) lo = mid + 1;
        else hi = mid;
    }
    int a = lo;
    if (!tile_ok[a] || gamma_L[i] > 0.35 * h_tile[a] || dnu_D[i] > 0.08 * h_tile[a]) {
        line_tid[i] = -1;
        atomicAdd(direct_count, 1);
    } else {
        line_tid[i] = a;
        atomicAdd(&tile_counts[a], 1);
    }
}

__global__ void build_offsets_and_chunks_kernel(
    int N_B,
    int chunk_lines,
    const int32_t* __restrict__ tile_counts,
    int32_t* __restrict__ tile_off,
    int32_t* __restrict__ tile_cursor,
    int32_t* __restrict__ direct_cursor,
    int32_t* __restrict__ chunk_tile,
    int32_t* __restrict__ chunk_l0,
    int32_t* __restrict__ chunk_l1,
    uint8_t* __restrict__ chunk_use_atomic,
    int32_t* __restrict__ num_chunks_out,
    int32_t* __restrict__ active_tiles,
    int32_t* __restrict__ num_active_out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int32_t sum = 0;
    int32_t n_act = 0;
    tile_off[0] = 0;
    for (int a = 0; a < N_B; ++a) {
        tile_cursor[a] = sum;
        int32_t cnt = tile_counts[a];
        if (cnt > 0) active_tiles[n_act++] = a;
        sum += cnt;
        tile_off[a + 1] = sum;
    }
    *direct_cursor = 0;
    *num_active_out = n_act;

    int32_t nc = 0;
    for (int b = 0; b < N_B; ++b) {
        int a0 = (b > 0) ? (b - 1) : 0;
        int a1 = (b + 2 <= N_B) ? (b + 2) : N_B;
        int32_t l0 = tile_off[a0];
        int32_t l1 = tile_off[a1];
        int32_t total = l1 - l0;
        if (total <= 0) continue;
        int32_t n_ch = (total + chunk_lines - 1) / chunk_lines;
        uint8_t use_at = (n_ch > 1) ? 1 : 0;
        for (int32_t c = 0; c < n_ch; ++c) {
            int32_t cl0 = l0 + c * chunk_lines;
            int32_t cl1 = cl0 + chunk_lines;
            if (cl1 > l1) cl1 = l1;
            chunk_tile[nc] = b;
            chunk_l0[nc] = cl0;
            chunk_l1[nc] = cl1;
            chunk_use_atomic[nc] = use_at;
            nc++;
        }
    }
    *num_chunks_out = nc;
}

__global__ void scatter_lines_kernel(
    int64_t n_lines,
    const int32_t* __restrict__ line_tid,
    const double* __restrict__ nu_s,
    const double* __restrict__ S_T,
    const double* __restrict__ dnu_D,
    const double* __restrict__ gamma_L,
    int32_t* __restrict__ tile_cursor,
    int32_t* __restrict__ direct_cursor,
    double* __restrict__ s_nu,
    double* __restrict__ s_amp,
    double* __restrict__ s_invD,
    double* __restrict__ s_y,
    double* __restrict__ s_S,
    double* __restrict__ s_dnuD,
    double* __restrict__ s_gammaL,
    double* __restrict__ d_nu,
    double* __restrict__ d_amp,
    double* __restrict__ d_invD,
    double* __restrict__ d_y)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_lines) return;
    int32_t a = line_tid[i];
    if (a == -2) return;
    double invD = 1.0 / dnu_D[i];
    double amp = S_T[i] * INV_SQRT_PI * invD;
    double yv = gamma_L[i] * invD;
    if (a >= 0) {
        int32_t pos = atomicAdd(&tile_cursor[a], 1);
        s_nu[pos] = nu_s[i];
        s_amp[pos] = amp;
        s_invD[pos] = invD;
        s_y[pos] = yv;
        s_S[pos] = S_T[i];
        s_dnuD[pos] = dnu_D[i];
        s_gammaL[pos] = gamma_L[i];
    } else {
        int32_t pos = atomicAdd(direct_cursor, 1);
        d_nu[pos] = nu_s[i];
        d_amp[pos] = amp;
        d_invD[pos] = invD;
        d_y[pos] = yv;
    }
}

__global__ void multipole_moments_kernel(
    int N_B,
    const int32_t* __restrict__ tile_off,
    const double* __restrict__ c_tile,
    const double* __restrict__ h_tile,
    const double* __restrict__ s_nu,
    const double* __restrict__ s_S,
    const double* __restrict__ s_dnuD,
    const double* __restrict__ s_gammaL,
    double* __restrict__ M_out)
{
    int a = blockIdx.x;
    if (a >= N_B) return;
    int32_t l0 = tile_off[a];
    int32_t l1 = tile_off[a + 1];

    double loc_M[P_ORD];
    #pragma unroll
    for (int p = 0; p < P_ORD; ++p) loc_M[p] = 0.0;

    if (l0 < l1) {
        double ca = c_tile[a];
        double ha = h_tile[a];
        double inv_ha = 1.0 / ha;
        double inv_pi_h = -INV_PI * inv_ha;
        for (int32_t i = l0 + threadIdx.x; i < l1; i += blockDim.x) {
            double ur = (s_nu[i] - ca) * inv_ha;
            double ui = -s_gammaL[i] * inv_ha;
            double dh = s_dnuD[i] * inv_ha;
            double d2h = 0.5 * dh * dh;
            double scale = s_S[i] * inv_pi_h;

            double mr0 = 1.0, mi0 = 0.0;
            double mr1 = ur,  mi1 = ui;
            loc_M[0] += scale * mi1;
            #pragma unroll
            for (int p = 2; p <= P_ORD; ++p) {
                double cp = static_cast<double>(p - 1) * d2h;
                double mr2 = ur * mr1 - ui * mi1 + cp * mr0;
                double mi2 = ur * mi1 + ui * mr1 + cp * mi0;
                loc_M[p - 1] += scale * mi2;
                mr0 = mr1; mi0 = mi1;
                mr1 = mr2; mi1 = mi2;
            }
        }
    }

    // Block reduction into M_out[a * P_ORD + p]
    __shared__ double smem[128];
    for (int p = 0; p < P_ORD; ++p) {
        smem[threadIdx.x] = loc_M[p];
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                smem[threadIdx.x] += smem[threadIdx.x + s];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            M_out[static_cast<size_t>(a) * P_ORD + p] = smem[0];
        }
        __syncthreads();
    }
}

__global__ void far_field_cheb_kernel(
    int N_B,
    int Ts,
    int64_t n_nu,
    const double* __restrict__ nu,
    const double* __restrict__ c_tile,
    const double* __restrict__ h_tile,
    const int32_t* __restrict__ active_tiles,
    const int32_t* __restrict__ num_active_ptr,
    const double* __restrict__ M,
    double* __restrict__ k_out)
{
    int b = blockIdx.x;
    if (b >= N_B) return;
    int tid = threadIdx.x;  // blockDim.x == 32

    const double cb = c_tile[b];
    const double hb = h_tile[b];
    const int32_t n_act = *num_active_ptr;

    __shared__ double s_M[P_ORD];
    __shared__ double s_f[Q_CHEB];
    __shared__ double s_c[Q_CHEB];

    double nu_node = (tid < Q_CHEB) ? (cb + hb * CHEB_XI[tid]) : 0.0;
    double f_acc = 0.0;

    for (int idx = 0; idx < n_act; ++idx) {
        int a = active_tiles[idx];
        int dist = abs(b - a);
        if (dist < 2) continue;
        int p_use = (dist < 4) ? P_ORD : (dist < 8 ? 16 : (dist < 20 ? 10 : 8));
        if (tid < p_use) {
            s_M[tid] = M[static_cast<size_t>(a) * P_ORD + tid];
        }
        __syncwarp();
        if (tid < Q_CHEB) {
            double inv_r = h_tile[a] / (nu_node - c_tile[a]);
            double val = s_M[p_use - 1];
            for (int p = p_use - 2; p >= 0; --p) {
                val = val * inv_r + s_M[p];
            }
            f_acc += val * (inv_r * inv_r);
        }
        __syncwarp();
    }

    if (tid < Q_CHEB) s_f[tid] = f_acc;
    __syncwarp();

    if (tid < Q_CHEB) {
        double cs = 0.0;
        #pragma unroll
        for (int k = 0; k < Q_CHEB; ++k) {
            cs += c_cheb_dct[tid][k] * s_f[k];
        }
        s_c[tid] = cs;
    }
    __syncwarp();

    int64_t j0 = static_cast<int64_t>(b) * Ts;
    int64_t j1 = j0 + Ts;
    if (j1 > n_nu) j1 = n_nu;
    if (hb > 0.0) {
        double inv_hb = 1.0 / hb;
        for (int64_t j = j0 + tid; j < j1; j += 32) {
            double t = (nu[j] - cb) * inv_hb;
            double t2 = 2.0 * t;
            double bk1 = 0.0, bk2 = 0.0;
            #pragma unroll
            for (int m = Q_CHEB - 1; m >= 1; --m) {
                double bk = t2 * bk1 - bk2 + s_c[m];
                bk2 = bk1;
                bk1 = bk;
            }
            k_out[j] = t * bk1 - bk2 + s_c[0];
        }
    } else {
        for (int64_t j = j0 + tid; j < j1; j += 32) {
            k_out[j] = s_f[0];
        }
    }
}

// Kernel 6A: Pure rational wing kernel (r^2 >= 225.0 only; ZERO exp/sin/erfc -> low register count, high SM occupancy)
template <int PIX_PER_THREAD>
__global__ void near_field_wing_kernel(
    int num_chunks,
    int Ts,
    int64_t n_nu,
    const double* __restrict__ nu,
    const int32_t* __restrict__ chunk_tile,
    const int32_t* __restrict__ chunk_l0,
    const int32_t* __restrict__ chunk_l1,
    const uint8_t* __restrict__ chunk_use_atomic,
    const double* __restrict__ s_nu,
    const double* __restrict__ s_amp,
    const double* __restrict__ s_invD,
    const double* __restrict__ s_y,
    double* __restrict__ k_out)
{
    int cid = blockIdx.x;
    if (cid >= num_chunks) return;

    const int b = chunk_tile[cid];
    const int32_t l0 = chunk_l0[cid];
    const int32_t l1 = chunk_l1[cid];
    const uint8_t use_at = chunk_use_atomic[cid];

    const int64_t j_base = static_cast<int64_t>(b) * Ts;
    const int64_t j_end  = (j_base + Ts < n_nu) ? (j_base + Ts) : n_nu;

    int64_t j_idx[PIX_PER_THREAD];
    double nu_pix[PIX_PER_THREAD];
    double acc[PIX_PER_THREAD];
    bool valid[PIX_PER_THREAD];

    #pragma unroll
    for (int p = 0; p < PIX_PER_THREAD; ++p) {
        int64_t j = j_base + threadIdx.x + p * blockDim.x;
        j_idx[p] = j;
        valid[p] = (j < j_end);
        nu_pix[p] = valid[p] ? nu[j] : nu[j_end - 1];
        acc[p] = 0.0;
    }

    constexpr int BATCH = 64;
    __shared__ double sh_nu[BATCH];
    __shared__ double sh_amp[BATCH];
    __shared__ double sh_invD[BATCH];
    __shared__ double sh_y[BATCH];

    for (int32_t base = l0; base < l1; base += BATCH) {
        int count = (l1 - base < BATCH) ? (l1 - base) : BATCH;
        for (int k = threadIdx.x; k < count; k += blockDim.x) {
            int32_t idx = base + k;
            sh_nu[k]   = s_nu[idx];
            sh_amp[k]  = s_amp[idx];
            sh_invD[k] = s_invD[idx];
            sh_y[k]    = s_y[idx];
        }
        __syncthreads();

        for (int k = 0; k < count; ++k) {
            double nui  = sh_nu[k];
            double ampi = sh_amp[k];
            double invD = sh_invD[k];
            double y    = sh_y[k];
            double y2   = y * y;

            #pragma unroll
            for (int p = 0; p < PIX_PER_THREAD; ++p) {
                double x = (nu_pix[p] - nui) * invD;
                double x2 = x * x;
                double r2 = x2 + y2;
                double r2_chk = valid[p] ? r2 : 1.0e20;
                if (__all_sync(0xffffffffu, r2_chk >= 90000.0)) {
                    double v = voigt_re_poly3(x2, y, y2, r2);
                    if (valid[p]) acc[p] += ampi * v;
                } else if (valid[p] && r2 >= 225.0) {
                    double v = (r2 >= 90000.0) ? voigt_re_poly3(x2, y, y2, r2)
                                               : voigt_re_gh8(x2, y, y2, r2);
                    acc[p] += ampi * v;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int p = 0; p < PIX_PER_THREAD; ++p) {
        if (valid[p]) {
            if (use_at) {
                atomicAdd(&k_out[j_idx[p]], acc[p]);
            } else {
                k_out[j_idx[p]] += acc[p];
            }
        }
    }
}

// Kernel 6B: Sparse exact core kernel (1 thread per tiled line; evaluates ONLY r^2 < 225.0 inside near tiles)
__global__ void near_field_core_kernel(
    int32_t n_tiled,
    int N_B,
    int Ts,
    int64_t n_nu,
    const double* __restrict__ nu,
    const int32_t* __restrict__ tile_off,
    const double* __restrict__ s_nu,
    const double* __restrict__ s_amp,
    const double* __restrict__ s_invD,
    const double* __restrict__ s_y,
    const double* __restrict__ s_dnuD,
    double* __restrict__ k_out)
{
    int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_tiled) return;
    double y = s_y[i];
    if (y >= 15.0) return;  // r^2 >= y^2 >= 225 everywhere -> handled by Kernel 6A

    double nui = s_nu[i];
    double ampi = s_amp[i];
    double invD = s_invD[i];
    double y2 = y * y;
    double x_lim = sqrt(225.0 - y2);
    double half_w = x_lim * s_dnuD[i];

    // Binary search source tile a in tile_off[0..N_B]
    int lo = 0, hi = N_B - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (tile_off[mid + 1] <= i) lo = mid + 1;
        else hi = mid;
    }
    int a = lo;
    int64_t j_min = static_cast<int64_t>(a > 0 ? (a - 1) : 0) * Ts;
    int64_t j_max = static_cast<int64_t>(a + 2 < N_B ? (a + 2) : N_B) * Ts;
    if (j_max > n_nu) j_max = n_nu;

    // Binary search first pixel j >= j_min with nu[j] >= nui - half_w
    double target_lo = nui - half_w;
    double target_hi = nui + half_w;
    int64_t jl = j_min, jr = j_max;
    while (jl < jr) {
        int64_t mid = (jl + jr) >> 1;
        if (nu[mid] < target_lo) jl = mid + 1;
        else jr = mid;
    }
    for (int64_t j = jl; j < j_max && nu[j] <= target_hi; ++j) {
        double x = (nu[j] - nui) * invD;
        if (x * x + y2 < 225.0) {
            atomicAdd(&k_out[j], ampi * voigt_re_wofz_exact(x, y));
        }
    }
}

__global__ void direct_lines_kernel(
    int64_t n_nu,
    const double* __restrict__ nu,
    int32_t n_direct,
    const double* __restrict__ d_nu,
    const double* __restrict__ d_amp,
    const double* __restrict__ d_invD,
    const double* __restrict__ d_y,
    double* __restrict__ k_out)
{
    int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= n_nu) return;
    double nuj = nu[j];
    double acc = 0.0;
    for (int32_t i = 0; i < n_direct; ++i) {
        double x = (nuj - d_nu[i]) * d_invD[i];
        acc += d_amp[i] * voigt_re_wofz_exact(x, d_y[i]);
    }
    k_out[j] += acc;
}

__global__ void direct_all_kernel(
    int64_t n_nu,
    const double* __restrict__ nu,
    int64_t n_lines,
    const double* __restrict__ nu_s,
    const double* __restrict__ S_T,
    const double* __restrict__ dnu_D,
    const double* __restrict__ gamma_L,
    double* __restrict__ k_out)
{
    int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= n_nu) return;
    double nuj = nu[j];
    double acc = 0.0;
    for (int64_t i = 0; i < n_lines; ++i) {
        double invD = 1.0 / dnu_D[i];
        double x = (nuj - nu_s[i]) * invD;
        double y = gamma_L[i] * invD;
        acc += (S_T[i] * INV_SQRT_PI * invD) * voigt_re_wofz_exact(x, y);
    }
    k_out[j] = acc;
}

struct GPUWorkspace {
    int64_t cap_nu = 0;
    int64_t cap_lines = 0;
    int cap_tiles = 0;
    int cap_chunks = 0;

    double *d_nu = nullptr, *d_k_out = nullptr;
    double *d_nu_s = nullptr, *d_S_T = nullptr, *d_dnu_D = nullptr, *d_gamma_L = nullptr;
    double *d_s_nu = nullptr, *d_s_amp = nullptr, *d_s_invD = nullptr, *d_s_y = nullptr;
    double *d_s_S = nullptr, *d_s_dnuD = nullptr, *d_s_gammaL = nullptr;
    double *d_dir_nu = nullptr, *d_dir_amp = nullptr, *d_dir_invD = nullptr, *d_dir_y = nullptr;
    int32_t *d_line_tid = nullptr;

    double *d_nu_hi = nullptr, *d_c_tile = nullptr, *d_h_tile = nullptr, *d_M = nullptr;
    uint8_t *d_tile_ok = nullptr;
    int32_t *d_tile_counts = nullptr, *d_tile_off = nullptr, *d_tile_cursor = nullptr;
    int32_t *d_active_tiles = nullptr;
    int32_t *d_scalars = nullptr;  // [0]=direct_count, [1]=direct_cursor, [2]=num_chunks, [3]=num_active

    int32_t *d_chunk_tile = nullptr, *d_chunk_l0 = nullptr, *d_chunk_l1 = nullptr;
    uint8_t *d_chunk_atomic = nullptr;

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_nu); cf(d_k_out);
        cf(d_nu_s); cf(d_S_T); cf(d_dnu_D); cf(d_gamma_L);
        cf(d_s_nu); cf(d_s_amp); cf(d_s_invD); cf(d_s_y);
        cf(d_s_S); cf(d_s_dnuD); cf(d_s_gammaL);
        cf(d_dir_nu); cf(d_dir_amp); cf(d_dir_invD); cf(d_dir_y);
        cf(d_line_tid);
        cf(d_nu_hi); cf(d_c_tile); cf(d_h_tile); cf(d_M);
        cf(d_tile_ok);
        cf(d_tile_counts); cf(d_tile_off); cf(d_tile_cursor); cf(d_active_tiles);
        cf(d_scalars);
        cf(d_chunk_tile); cf(d_chunk_l0); cf(d_chunk_l1); cf(d_chunk_atomic);
        cap_nu = cap_lines = 0; cap_tiles = cap_chunks = 0;
    }

    int ensure(int64_t n_nu, int64_t n_lines, int N_B, int max_chunks) {
        if (!d_scalars) {
            CUDA_CHECK(cudaMalloc(&d_scalars, 4 * sizeof(int32_t)));
        }
        if (n_nu > cap_nu) {
            if (d_nu) cudaFree(d_nu);
            if (d_k_out) cudaFree(d_k_out);
            CUDA_CHECK(cudaMalloc(&d_nu, n_nu * sizeof(double)));
            CUDA_CHECK(cudaMalloc(&d_k_out, n_nu * sizeof(double)));
            cap_nu = n_nu;
        }
        if (n_lines > cap_lines) {
            auto realloc_d = [](double*& p, int64_t n) -> cudaError_t {
                if (p) cudaFree(p);
                return cudaMalloc(&p, n * sizeof(double));
            };
            CUDA_CHECK(realloc_d(d_nu_s, n_lines));
            CUDA_CHECK(realloc_d(d_S_T, n_lines));
            CUDA_CHECK(realloc_d(d_dnu_D, n_lines));
            CUDA_CHECK(realloc_d(d_gamma_L, n_lines));
            CUDA_CHECK(realloc_d(d_s_nu, n_lines));
            CUDA_CHECK(realloc_d(d_s_amp, n_lines));
            CUDA_CHECK(realloc_d(d_s_invD, n_lines));
            CUDA_CHECK(realloc_d(d_s_y, n_lines));
            CUDA_CHECK(realloc_d(d_s_S, n_lines));
            CUDA_CHECK(realloc_d(d_s_dnuD, n_lines));
            CUDA_CHECK(realloc_d(d_s_gammaL, n_lines));
            CUDA_CHECK(realloc_d(d_dir_nu, n_lines));
            CUDA_CHECK(realloc_d(d_dir_amp, n_lines));
            CUDA_CHECK(realloc_d(d_dir_invD, n_lines));
            CUDA_CHECK(realloc_d(d_dir_y, n_lines));
            if (d_line_tid) cudaFree(d_line_tid);
            CUDA_CHECK(cudaMalloc(&d_line_tid, n_lines * sizeof(int32_t)));
            cap_lines = n_lines;
        }
        if (N_B > cap_tiles) {
            auto realloc_d = [](double*& p, size_t n) -> cudaError_t {
                if (p) cudaFree(p);
                return cudaMalloc(&p, n * sizeof(double));
            };
            auto realloc_i = [](int32_t*& p, size_t n) -> cudaError_t {
                if (p) cudaFree(p);
                return cudaMalloc(&p, n * sizeof(int32_t));
            };
            CUDA_CHECK(realloc_d(d_nu_hi, N_B));
            CUDA_CHECK(realloc_d(d_c_tile, N_B));
            CUDA_CHECK(realloc_d(d_h_tile, N_B));
            CUDA_CHECK(realloc_d(d_M, static_cast<size_t>(N_B) * P_ORD));
            if (d_tile_ok) cudaFree(d_tile_ok);
            CUDA_CHECK(cudaMalloc(&d_tile_ok, N_B * sizeof(uint8_t)));
            CUDA_CHECK(realloc_i(d_tile_counts, N_B));
            CUDA_CHECK(realloc_i(d_tile_off, N_B + 1));
            CUDA_CHECK(realloc_i(d_tile_cursor, N_B));
            CUDA_CHECK(realloc_i(d_active_tiles, N_B));
            cap_tiles = N_B;
        }
        if (max_chunks > cap_chunks) {
            if (d_chunk_tile) cudaFree(d_chunk_tile);
            if (d_chunk_l0) cudaFree(d_chunk_l0);
            if (d_chunk_l1) cudaFree(d_chunk_l1);
            if (d_chunk_atomic) cudaFree(d_chunk_atomic);
            CUDA_CHECK(cudaMalloc(&d_chunk_tile, max_chunks * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_chunk_l0, max_chunks * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_chunk_l1, max_chunks * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_chunk_atomic, max_chunks * sizeof(uint8_t)));
            cap_chunks = max_chunks;
        }
        return 0;
    }

    ~GPUWorkspace() { free_all(); }
};

static GPUWorkspace g_ws;

static int choose_tile_size_gpu(
    int64_t n_nu,
    const double* h_nu,
    double g_ref)
{
    if (n_nu <= 64) return static_cast<int>(n_nu);
    double dnu_min = h_nu[1] - h_nu[0];
    if (n_nu > 10) {
        double d_end = h_nu[n_nu - 1] - h_nu[n_nu - 2];
        if (d_end < dnu_min) dnu_min = d_end;
    }
    if (dnu_min <= 0.0) dnu_min = 1e-6;
    int Ts = (n_nu >= 100000) ? 128 : 64;
    while (0.5 * static_cast<double>(Ts) * dnu_min < 3.0 * g_ref && Ts < 512) {
        Ts *= 2;
    }
    if (Ts > n_nu) Ts = static_cast<int>(n_nu);
    return Ts;
}

static int run_opacity_on_device(
    int64_t n_nu,
    const double* h_nu,
    int64_t n_lines,
    double g_ref,
    double* d_nu_s,
    double* d_S_T,
    double* d_dnu_D,
    double* d_gamma_L,
    double* d_k_out)
{
    CUDA_CHECK(ensure_dct_constant() == 0 ? cudaSuccess : cudaErrorUnknown);
    if (n_lines == 0) {
        CUDA_CHECK(cudaMemset(d_k_out, 0, n_nu * sizeof(double)));
        return 0;
    }
    const int Ts = choose_tile_size_gpu(n_nu, h_nu, g_ref);
    const int N_B = static_cast<int>((n_nu + Ts - 1) / Ts);
    if (n_nu < 256 || N_B < 4) {
        int threads = 256;
        int blocks = static_cast<int>((n_nu + threads - 1) / threads);
        direct_all_kernel<<<blocks, threads>>>(n_nu, g_ws.d_nu, n_lines, d_nu_s, d_S_T, d_dnu_D, d_gamma_L, d_k_out);
        CUDA_CHECK(cudaGetLastError());
        return 0;
    }

    constexpr int CHUNK_LINES = 512;
    // Upper bound on chunks: N_B + 3 * n_lines / CHUNK_LINES + N_B
    const int max_chunks = N_B * 2 + static_cast<int>((3 * n_lines) / CHUNK_LINES) + 16;
    if (g_ws.ensure(n_nu, n_lines, N_B, max_chunks) != 0) return -1;

    // Build tile geometry on host (tiny: N_B <= 3200 doubles -> < 0.02 ms)
    std::vector<double> nu_lo(N_B), nu_hi(N_B), c_tile(N_B), h_tile(N_B);
    std::vector<uint8_t> tile_ok(N_B, 1);
    for (int b = 0; b < N_B; ++b) {
        int64_t j0 = static_cast<int64_t>(b) * Ts;
        int64_t j1 = std::min(j0 + Ts, n_nu);
        nu_lo[b] = h_nu[j0];
        nu_hi[b] = h_nu[j1 - 1];
        c_tile[b] = 0.5 * (nu_lo[b] + nu_hi[b]);
        h_tile[b] = (j1 - j0 > 1) ? (0.5 * (nu_hi[b] - nu_lo[b])) : 0.0;
        if (h_tile[b] <= 0.0) tile_ok[b] = 0;
    }
    for (int a = 0; a < N_B; ++a) {
        if (!tile_ok[a]) continue;
        if (a >= 2 && (c_tile[a] - nu_hi[a - 2]) < 2.8 * h_tile[a]) tile_ok[a] = 0;
        if (a + 2 < N_B && (nu_lo[a + 2] - c_tile[a]) < 2.8 * h_tile[a]) tile_ok[a] = 0;
    }

    CUDA_CHECK(cudaMemcpy(g_ws.d_nu_hi, nu_hi.data(), N_B * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ws.d_c_tile, c_tile.data(), N_B * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ws.d_h_tile, h_tile.data(), N_B * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ws.d_tile_ok, tile_ok.data(), N_B * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(g_ws.d_tile_counts, 0, N_B * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(g_ws.d_scalars, 0, 4 * sizeof(int32_t)));

    // 1. Classify & count
    int l_blocks = static_cast<int>((n_lines + 255) / 256);
    classify_and_count_kernel<<<l_blocks, 256>>>(
        n_lines, d_nu_s, d_S_T, d_dnu_D, d_gamma_L,
        N_B, h_nu[0], h_nu[n_nu - 1],
        g_ws.d_nu_hi, g_ws.d_h_tile, g_ws.d_tile_ok,
        g_ws.d_line_tid, g_ws.d_tile_counts, &g_ws.d_scalars[0]);
    CUDA_CHECK(cudaGetLastError());

    // 2. Prefix sum & build chunk worklist
    build_offsets_and_chunks_kernel<<<1, 1>>>(
        N_B, CHUNK_LINES, g_ws.d_tile_counts,
        g_ws.d_tile_off, g_ws.d_tile_cursor, &g_ws.d_scalars[1],
        g_ws.d_chunk_tile, g_ws.d_chunk_l0, g_ws.d_chunk_l1, g_ws.d_chunk_atomic,
        &g_ws.d_scalars[2], g_ws.d_active_tiles, &g_ws.d_scalars[3]);
    CUDA_CHECK(cudaGetLastError());

    // 3. Scatter lines into SoA tile-sorted arrays
    scatter_lines_kernel<<<l_blocks, 256>>>(
        n_lines, g_ws.d_line_tid, d_nu_s, d_S_T, d_dnu_D, d_gamma_L,
        g_ws.d_tile_cursor, &g_ws.d_scalars[1],
        g_ws.d_s_nu, g_ws.d_s_amp, g_ws.d_s_invD, g_ws.d_s_y,
        g_ws.d_s_S, g_ws.d_s_dnuD, g_ws.d_s_gammaL,
        g_ws.d_dir_nu, g_ws.d_dir_amp, g_ws.d_dir_invD, g_ws.d_dir_y);
    CUDA_CHECK(cudaGetLastError());

    // 4. Tile multipole moments
    multipole_moments_kernel<<<N_B, 128>>>(
        N_B, g_ws.d_tile_off, g_ws.d_c_tile, g_ws.d_h_tile,
        g_ws.d_s_nu, g_ws.d_s_S, g_ws.d_s_dnuD, g_ws.d_s_gammaL,
        g_ws.d_M);
    CUDA_CHECK(cudaGetLastError());

    // 5. Fused far-field M2L + Chebyshev DCT + Clenshaw
    far_field_cheb_kernel<<<N_B, 32>>>(
        N_B, Ts, n_nu, g_ws.d_nu, g_ws.d_c_tile, g_ws.d_h_tile,
        g_ws.d_active_tiles, &g_ws.d_scalars[3], g_ws.d_M, d_k_out);
    CUDA_CHECK(cudaGetLastError());

    // Read 4 tiny scalars (n_direct, num_chunks) + n_tiled (= tile_off[N_B])
    int32_t h_scalars[4];
    int32_t n_tiled = 0;
    CUDA_CHECK(cudaMemcpy(h_scalars, g_ws.d_scalars, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&n_tiled, &g_ws.d_tile_off[N_B], sizeof(int32_t), cudaMemcpyDeviceToHost));
    int32_t n_direct = h_scalars[0];
    int32_t num_chunks = h_scalars[2];

    // 6A. Load-balanced tiled near-field wing kernel (r^2 >= 225.0, zero transcendentals, high occupancy)
    if (num_chunks > 0) {
        if (Ts <= 256) {
            int bdim = ((Ts + 31) / 32) * 32;
            near_field_wing_kernel<1><<<num_chunks, bdim>>>(
                num_chunks, Ts, n_nu, g_ws.d_nu,
                g_ws.d_chunk_tile, g_ws.d_chunk_l0, g_ws.d_chunk_l1, g_ws.d_chunk_atomic,
                g_ws.d_s_nu, g_ws.d_s_amp, g_ws.d_s_invD, g_ws.d_s_y, d_k_out);
        } else {
            near_field_wing_kernel<2><<<num_chunks, 256>>>(
                num_chunks, Ts, n_nu, g_ws.d_nu,
                g_ws.d_chunk_tile, g_ws.d_chunk_l0, g_ws.d_chunk_l1, g_ws.d_chunk_atomic,
                g_ws.d_s_nu, g_ws.d_s_amp, g_ws.d_s_invD, g_ws.d_s_y, d_k_out);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // 6B. Sparse exact core kernel (1 thread per line; evaluates only r^2 < 225.0)
    if (n_tiled > 0) {
        int c_blocks = (n_tiled + 255) / 256;
        near_field_core_kernel<<<c_blocks, 256>>>(
            n_tiled, N_B, Ts, n_nu, g_ws.d_nu, g_ws.d_tile_off,
            g_ws.d_s_nu, g_ws.d_s_amp, g_ws.d_s_invD, g_ws.d_s_y, g_ws.d_s_dnuD, d_k_out);
        CUDA_CHECK(cudaGetLastError());
    }

    // 7. Direct lines (if any)
    if (n_direct > 0) {
        int p_blocks = static_cast<int>((n_nu + 255) / 256);
        direct_lines_kernel<<<p_blocks, 256>>>(
            n_nu, g_ws.d_nu, n_direct,
            g_ws.d_dir_nu, g_ws.d_dir_amp, g_ws.d_dir_invD, g_ws.d_dir_y, d_k_out);
        CUDA_CHECK(cudaGetLastError());
    }
    return 0;
}

}  // namespace

extern "C" {

int voigt_re_wofz_batch_cuda(
    int64_t n,
    const double* h_x,
    const double* h_y,
    double* h_out)
{
    if (n <= 0) return 0;
    double *d_x = nullptr, *d_y = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y, n * sizeof(double), cudaMemcpyHostToDevice));
    int blocks = static_cast<int>((n + 255) / 256);
    voigt_re_wofz_batch_kernel<<<blocks, 256>>>(n, d_x, d_y, d_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_out);
    return 0;
}

int opacity_xsec_cuda(
    int64_t n_nu,
    const double* h_nu,
    int64_t n_lines,
    const double* h_nu_s,
    const double* h_S_T,
    const double* h_dnu_D,
    const double* h_gamma_L,
    double* h_k_out,
    double* h2d_ms_out,
    double* kernel_ms_out,
    double* d2h_ms_out)
{
    if (n_nu <= 0 || n_lines < 0) return -1;
    // Estimate g_ref from quick sampled scan on host (< 0.05 ms)
    int64_t step = (n_lines > 4096) ? (n_lines / 4096) : 1;
    std::vector<double> g_samp;
    g_samp.reserve(4096);
    double max_d = 0.0;
    for (int64_t i = 0; i < n_lines; i += step) {
        g_samp.push_back(h_gamma_L[i]);
        if (h_dnu_D[i] > max_d) max_d = h_dnu_D[i];
    }
    double g99 = 0.0;
    if (!g_samp.empty()) {
        size_t idx = static_cast<size_t>(0.99 * static_cast<double>(g_samp.size() - 1));
        std::nth_element(g_samp.begin(), g_samp.begin() + idx, g_samp.end());
        g99 = g_samp[idx];
    }
    double g_ref = std::max(g99, 4.0 * max_d);

    const int Ts = choose_tile_size_gpu(n_nu, h_nu, g_ref);
    const int N_B = static_cast<int>((n_nu + Ts - 1) / Ts);
    const int max_chunks = N_B * 2 + static_cast<int>((3 * n_lines) / 512) + 16;
    if (g_ws.ensure(n_nu, std::max<int64_t>(n_lines, 1), std::max(N_B, 4), std::max(max_chunks, 16)) != 0) {
        return -1;
    }

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);

    cudaEventRecord(e0);
    CUDA_CHECK(cudaMemcpy(g_ws.d_nu, h_nu, n_nu * sizeof(double), cudaMemcpyHostToDevice));
    if (n_lines > 0) {
        CUDA_CHECK(cudaMemcpy(g_ws.d_nu_s, h_nu_s, n_lines * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(g_ws.d_S_T, h_S_T, n_lines * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(g_ws.d_dnu_D, h_dnu_D, n_lines * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(g_ws.d_gamma_L, h_gamma_L, n_lines * sizeof(double), cudaMemcpyHostToDevice));
    }
    cudaEventRecord(e1);

    int rc = run_opacity_on_device(
        n_nu, h_nu, n_lines, g_ref,
        g_ws.d_nu_s, g_ws.d_S_T, g_ws.d_dnu_D, g_ws.d_gamma_L, g_ws.d_k_out);
    if (rc != 0) return rc;
    cudaEventRecord(e2);

    CUDA_CHECK(cudaMemcpy(h_k_out, g_ws.d_k_out, n_nu * sizeof(double), cudaMemcpyDeviceToHost));
    cudaEventRecord(e3);
    CUDA_CHECK(cudaEventSynchronize(e3));

    float t_h2d = 0.0f, t_kern = 0.0f, t_d2h = 0.0f;
    cudaEventElapsedTime(&t_h2d, e0, e1);
    cudaEventElapsedTime(&t_kern, e1, e2);
    cudaEventElapsedTime(&t_d2h, e2, e3);
    if (h2d_ms_out) *h2d_ms_out = t_h2d;
    if (kernel_ms_out) *kernel_ms_out = t_kern;
    if (d2h_ms_out) *d2h_ms_out = t_d2h;

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    return 0;
}

int opacity_xsec_pt_grid_cuda(
    int64_t n_nu,
    const double* h_nu,
    int64_t n_lines,
    const double* h_nu0,
    const double* h_E_low,
    const double* h_gA,
    const double* h_gamma_broad,
    const double* h_n_broad,
    const double* h_delta_shift,
    const double* h_gamma_nat,
    double mass_amu,
    int n_pt,
    const double* h_P,
    const double* h_T,
    const double* h_Q,
    double* h_k_grid_out,
    double* h2d_ms_out,
    double* kernel_ms_out,
    double* d2h_ms_out)
{
    if (n_nu <= 0 || n_lines <= 0 || n_pt <= 0) return -1;
    // Estimate upper-bound gamma_broad & max nu0 on host for tile sizing
    double max_gb = 0.0, max_nu0 = 0.0, max_nb = 0.0;
    int64_t step = (n_lines > 4096) ? (n_lines / 4096) : 1;
    for (int64_t i = 0; i < n_lines; i += step) {
        if (h_gamma_broad[i] > max_gb) max_gb = h_gamma_broad[i];
        if (h_nu0[i] > max_nu0) max_nu0 = h_nu0[i];
        if (h_n_broad[i] > max_nb) max_nb = h_n_broad[i];
    }

    // Allocate device raw line arrays once for the entire (P, T) grid!
    double *d_nu0 = nullptr, *d_E = nullptr, *d_gA = nullptr;
    double *d_gb = nullptr, *d_nb = nullptr, *d_ds = nullptr, *d_gn = nullptr;
    double *d_k_grid = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nu0, n_lines * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_E, n_lines * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_gA, n_lines * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_gb, n_lines * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_nb, n_lines * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_ds, n_lines * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_gn, n_lines * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_k_grid, static_cast<size_t>(n_pt) * static_cast<size_t>(n_nu) * sizeof(double)));

    // Pre-size workspace for worst-case N_B
    const int max_N_B = static_cast<int>((n_nu + 63) / 64);
    const int max_chunks = max_N_B * 2 + static_cast<int>((3 * n_lines) / 512) + 16;
    if (g_ws.ensure(n_nu, n_lines, std::max(max_N_B, 4), std::max(max_chunks, 16)) != 0) return -1;

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);

    cudaEventRecord(e0);
    CUDA_CHECK(cudaMemcpy(g_ws.d_nu, h_nu, n_nu * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nu0, h_nu0, n_lines * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_E, h_E_low, n_lines * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gA, h_gA, n_lines * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gb, h_gamma_broad, n_lines * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nb, h_n_broad, n_lines * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ds, h_delta_shift, n_lines * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gn, h_gamma_nat, n_lines * sizeof(double), cudaMemcpyHostToDevice));
    cudaEventRecord(e1);

    int l_blocks = static_cast<int>((n_lines + 255) / 256);
    for (int k = 0; k < n_pt; ++k) {
        double P = h_P[k], T = h_T[k], Q_T = h_Q[k];
        double inv_8picQ = 1.0 / (8.0 * PI * C_LIGHT_CGS * Q_T);
        double c2_over_T = C2_CM_K / T;
        double doppler_pref = std::sqrt(2.0 * K_B_CGS * T / (mass_amu * AMU_CGS)) / C_LIGHT_CGS;
        double t_ratio = T_REF_K / T;
        double p_ratio = P / P_REF_BAR;

        compute_line_params_kernel<<<l_blocks, 256>>>(
            n_lines, d_nu0, d_E, d_gA, d_gb, d_nb, d_ds, d_gn,
            inv_8picQ, c2_over_T, doppler_pref, t_ratio, p_ratio, P,
            g_ws.d_nu_s, g_ws.d_S_T, g_ws.d_dnu_D, g_ws.d_gamma_L);
        CUDA_CHECK(cudaGetLastError());

        double est_g = max_gb * std::pow(std::max(t_ratio, 1.0), max_nb) * p_ratio;
        double est_d = max_nu0 * doppler_pref;
        double g_ref = std::max(est_g, 4.0 * est_d);

        double* d_k_slice = d_k_grid + static_cast<size_t>(k) * static_cast<size_t>(n_nu);
        int rc = run_opacity_on_device(
            n_nu, h_nu, n_lines, g_ref,
            g_ws.d_nu_s, g_ws.d_S_T, g_ws.d_dnu_D, g_ws.d_gamma_L, d_k_slice);
        if (rc != 0) return rc;
    }
    cudaEventRecord(e2);

    CUDA_CHECK(cudaMemcpy(
        h_k_grid_out, d_k_grid,
        static_cast<size_t>(n_pt) * static_cast<size_t>(n_nu) * sizeof(double),
        cudaMemcpyDeviceToHost));
    cudaEventRecord(e3);
    CUDA_CHECK(cudaEventSynchronize(e3));

    float t_h2d = 0.0f, t_kern = 0.0f, t_d2h = 0.0f;
    cudaEventElapsedTime(&t_h2d, e0, e1);
    cudaEventElapsedTime(&t_kern, e1, e2);
    cudaEventElapsedTime(&t_d2h, e2, e3);
    if (h2d_ms_out) *h2d_ms_out = t_h2d;
    if (kernel_ms_out) *kernel_ms_out = t_kern;
    if (d2h_ms_out) *d2h_ms_out = t_d2h;

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(d_nu0); cudaFree(d_E); cudaFree(d_gA);
    cudaFree(d_gb); cudaFree(d_nb); cudaFree(d_ds); cudaFree(d_gn);
    cudaFree(d_k_grid);
    return 0;
}

}  // extern "C"
