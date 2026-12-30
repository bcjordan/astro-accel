// Unified NVIDIA CUDA C++ Spectral Fitting & Template Matching Kernels
// Targets SM 8.0+ (Ampere/Ada/Hopper) with warp-cooperative reductions & shared-memory tiling.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ double warp_reduce_sum_d(double val) {
    unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(mask, val, offset);
    }
    return val;
}

template<int N>
__device__ bool cholesky_solve_n(const double A[N][N], const double b[N], double x[N]) {
    double L[N][N];
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (s <= 1e-24 || !isfinite(s)) return false;
                L[i][j] = sqrt(s);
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

// ============================================================================
// 1. Fused Register-Tiled Broadcast-SMEM SED Template Chi2 + Exact FP64 Top-16
// ============================================================================
#define TILE_T 64
#define TOPK 16

template<int MAX_B>
__global__ void fused_sed_chi2_kernel(
    const double* __restrict__ F_d,
    const double* __restrict__ W_d,
    const float*  __restrict__ WF_n,
    const float*  __restrict__ W_n,
    const float*  __restrict__ T_f,
    const float*  __restrict__ T2_f,
    const double* __restrict__ T_d,
    int N, int M, int B,
    int32_t* __restrict__ out_idx,
    double*  __restrict__ out_chi2,
    double*  __restrict__ out_scale
) {
    extern __shared__ float smem[];
    float* sT  = smem;
    float* sT2 = smem + TILE_T * B;

    int g = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (g < N);

    float wf_reg[MAX_B];
    float w_reg[MAX_B];
    if (active) {
        const int base = g * B;
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                wf_reg[b] = WF_n[base + b];
                w_reg[b]  = W_n[base + b];
            }
        }
    }

    float top_gain[TOPK];
    int   top_idx[TOPK];
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) { top_gain[k] = -1.0f; top_idx[k] = 0; }
    float min_gain = -1.0f;
    int   min_pos  = 0;

    for (int t0 = 0; t0 < M; t0 += TILE_T) {
        int tile_len = min(TILE_T, M - t0);
        int total_elems = tile_len * B;
        for (int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
            int g_off = t0 * B + idx;
            sT[idx]  = T_f[g_off];
            sT2[idx] = T2_f[g_off];
        }
        __syncthreads();

        if (active) {
            for (int lt = 0; lt < tile_len; ++lt) {
                const float* t_row  = sT  + lt * B;
                const float* t2_row = sT2 + lt * B;
                float num = 0.0f, den = 0.0f;
                #pragma unroll
                for (int b = 0; b < MAX_B; ++b) {
                    if (b < B) {
                        num = fmaf(wf_reg[b], t_row[b], num);
                        den = fmaf(w_reg[b],  t2_row[b], den);
                    }
                }
                float gain = (num > 0.0f && den > 1e-30f) ? (num * num / den) : 0.0f;
                if (gain > min_gain) {
                    top_gain[min_pos] = gain;
                    top_idx[min_pos]  = t0 + lt;
                    float mg = top_gain[0];
                    int   mp = 0;
                    #pragma unroll
                    for (int k = 1; k < TOPK; ++k) {
                        if (top_gain[k] < mg) { mg = top_gain[k]; mp = k; }
                    }
                    min_gain = mg;
                    min_pos  = mp;
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;

    double f_d[MAX_B], w_d[MAX_B];
    const int base = g * B;
    for (int b = 0; b < B; ++b) { f_d[b] = F_d[base + b]; w_d[b] = W_d[base + b]; }

    int    best_t = 0;
    double best_c = 1e300;
    double best_s = 0.0;
    for (int k = 0; k < TOPK; ++k) {
        int t = top_idx[k];
        const double* tr = T_d + (size_t)t * B;
        double num = 0.0, den = 0.0;
        for (int b = 0; b < B; ++b) {
            double tb = tr[b], wb = w_d[b];
            num += wb * f_d[b] * tb;
            den += wb * tb * tb;
        }
        double s = (num > 0.0) ? (num / fmax(den, 1e-30)) : 0.0;
        double chi2 = 0.0;
        for (int b = 0; b < B; ++b) {
            double r = f_d[b] - s * tr[b];
            chi2 += w_d[b] * r * r;
        }
        if (chi2 < best_c || (chi2 == best_c && t < best_t)) {
            best_c = chi2; best_t = t; best_s = s;
        }
    }
    out_idx[g] = best_t; out_chi2[g] = best_c; out_scale[g] = best_s;
}

extern "C" void launch_fused_sed_chi2(
    const double* F_d, const double* W_d,
    const float* WF_n, const float* W_n,
    const float* T_f,  const float* T2_f,
    const double* T_d,
    int N, int M, int B,
    int32_t* out_idx, double* out_chi2, double* out_scale
) {
    int threads = 128;
    int blocks = (N + threads - 1) / threads;
    size_t smem_bytes = (size_t)(2 * TILE_T * B) * sizeof(float);
    if (B <= 10)
        fused_sed_chi2_kernel<10><<<blocks, threads, smem_bytes>>>(F_d, W_d, WF_n, W_n, T_f, T2_f, T_d, N, M, B, out_idx, out_chi2, out_scale);
    else if (B <= 16)
        fused_sed_chi2_kernel<16><<<blocks, threads, smem_bytes>>>(F_d, W_d, WF_n, W_n, T_f, T2_f, T_d, N, M, B, out_idx, out_chi2, out_scale);
    else if (B <= 32)
        fused_sed_chi2_kernel<32><<<blocks, threads, smem_bytes>>>(F_d, W_d, WF_n, W_n, T_f, T2_f, T_d, N, M, B, out_idx, out_chi2, out_scale);
    else
        fused_sed_chi2_kernel<128><<<blocks, threads, smem_bytes>>>(F_d, W_d, WF_n, W_n, T_f, T2_f, T_d, N, M, B, out_idx, out_chi2, out_scale);
}

// ============================================================================
// 2. Warp-Cooperative Fused 12-Param QSO Multi-Line LM (FP64 Preconditioned)
// ============================================================================
#define NP 12
#define NH 78
#define O3_RATIO_INV 0.33557046979865773

__constant__ double c_lo12[NP] = {
    -50.0, -50.0, 0.0, 0.0, -600.0, 45.0, 0.0, -900.0, 0.0, 0.0, -4500.0, 500.0
};
__constant__ double c_hi12[NP] = {
    200.0, 50.0, 150.0, 200.0, 600.0, 260.0, 150.0, 350.0, 150.0, 200.0, 4500.0, 5500.0
};

__global__ void batched_lm_qso12_kernel(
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
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int spec_id     = blockIdx.x * 4 + warp_in_blk;
    if (spec_id >= N_spec) return;

    __shared__ double smem_p[4][NP];
    __shared__ double smem_p_try[4][NP];
    __shared__ double smem_state[4][4];

    const double* flux = flux_all + (size_t)spec_id * N_pix;
    const double* ivar = ivar_all + (size_t)spec_id * N_pix;

    if (lane < NP) {
        double v = p_init_all[(size_t)spec_id * NP + lane];
        smem_p[warp_in_blk][lane] = fmin(fmax(v, c_lo12[lane]), c_hi12[lane]);
    }
    if (lane == 0) {
        smem_state[warp_in_blk][0] = 1e300;
        smem_state[warp_in_blk][1] = 1e-3;
        smem_state[warp_in_blk][2] = 2.0;
        smem_state[warp_in_blk][3] = 0.0;
    }
    __syncwarp();

    auto eval_chi2 = [&](const double p[NP]) -> double {
        double c0 = p[0], c1 = p[1], a_fe = p[2];
        double a_o3c = p[3], v_o3c = p[4], s_o3c = p[5];
        double a_o3w = p[6], dv_o3w = p[7];
        double a_hbn = p[8], a_hbb = p[9], v_hbb = p[10], s_hbb = p[11];
        double inv_sc = 1.0 / s_o3c, inv_sw = 1.0 / (2.8 * s_o3c), inv_sb = 1.0 / s_hbb;
        double v_o3w = v_o3c + dv_o3w;
        double local_chi2 = 0.0;
        for (int i = lane; i < N_pix; i += 32) {
            double w = ivar[i];
            if (w <= 0.0) continue;
            double u5c = (vo3a_arr[i] - v_o3c) * inv_sc;
            double u4c = (vo3b_arr[i] - v_o3c) * inv_sc;
            double o3c = exp(-0.5 * u5c * u5c) + exp(-0.5 * u4c * u4c) * O3_RATIO_INV;
            double u5w = (vo3a_arr[i] - v_o3w) * inv_sw;
            double u4w = (vo3b_arr[i] - v_o3w) * inv_sw;
            double o3w = exp(-0.5 * u5w * u5w) + exp(-0.5 * u4w * u4w) * O3_RATIO_INV;
            double uhbn = (vhb_arr[i] - v_o3c) * inv_sc;
            double uhbb = (vhb_arr[i] - v_hbb) * inv_sb;
            double m = c0 + c1 * x_arr[i] + a_fe * fe_arr[i]
                     + a_o3c * o3c + a_o3w * o3w
                     + a_hbn * exp(-0.5 * uhbn * uhbn)
                     + a_hbb * exp(-0.5 * uhbb * uhbb);
            double r = flux[i] - m;
            local_chi2 += w * r * r;
        }
        return warp_reduce_sum_d(local_chi2);
    };

    double p_reg[NP];
    #pragma unroll
    for (int j = 0; j < NP; ++j) p_reg[j] = smem_p[warp_in_blk][j];
    double c2_init = eval_chi2(p_reg);
    if (lane == 0) smem_state[warp_in_blk][0] = c2_init;
    __syncwarp();

    bool need_jac = true;
    double H_full[NP][NP], g_full[NP];

    for (int iter = 0; iter < max_iter; ++iter) {
        if (smem_state[warp_in_blk][3] > 0.5) break;
        if (need_jac) {
            #pragma unroll
            for (int j = 0; j < NP; ++j) p_reg[j] = smem_p[warp_in_blk][j];
            double c0 = p_reg[0], c1 = p_reg[1], a_fe = p_reg[2];
            double a_o3c = p_reg[3], v_o3c = p_reg[4], s_o3c = p_reg[5];
            double a_o3w = p_reg[6], dv_o3w = p_reg[7];
            double a_hbn = p_reg[8], a_hbb = p_reg[9], v_hbb = p_reg[10], s_hbb = p_reg[11];
            double inv_sc = 1.0 / s_o3c, inv_sw = 1.0 / (2.8 * s_o3c), inv_sb = 1.0 / s_hbb;
            double v_o3w = v_o3c + dv_o3w;

            double H_loc[NH], g_loc[NP];
            #pragma unroll
            for (int k = 0; k < NH; ++k) H_loc[k] = 0.0;
            #pragma unroll
            for (int j = 0; j < NP; ++j) g_loc[j] = 0.0;

            for (int i = lane; i < N_pix; i += 32) {
                double w = ivar[i];
                if (w <= 0.0) continue;
                double xi = x_arr[i], fei = fe_arr[i];
                double u5c = (vo3a_arr[i] - v_o3c) * inv_sc;
                double u4c = (vo3b_arr[i] - v_o3c) * inv_sc;
                double g5c = exp(-0.5 * u5c * u5c);
                double g4c = exp(-0.5 * u4c * u4c) * O3_RATIO_INV;
                double o3c = g5c + g4c;
                double u5w = (vo3a_arr[i] - v_o3w) * inv_sw;
                double u4w = (vo3b_arr[i] - v_o3w) * inv_sw;
                double g5w = exp(-0.5 * u5w * u5w);
                double g4w = exp(-0.5 * u4w * u4w) * O3_RATIO_INV;
                double o3w = g5w + g4w;
                double uhbn = (vhb_arr[i] - v_o3c) * inv_sc;
                double ghbn = exp(-0.5 * uhbn * uhbn);
                double uhbb = (vhb_arr[i] - v_hbb) * inv_sb;
                double ghbb = exp(-0.5 * uhbb * uhbb);
                double m = c0 + c1 * xi + a_fe * fei + a_o3c * o3c + a_o3w * o3w + a_hbn * ghbn + a_hbb * ghbb;
                double wr = w * (flux[i] - m);
                double do3w_dv = (u5w * g5w + u4w * g4w) * inv_sw;

                double J[NP];
                J[0] = 1.0; J[1] = xi; J[2] = fei; J[3] = o3c;
                J[4] = a_o3c * (u5c * g5c + u4c * g4c) * inv_sc + a_o3w * do3w_dv + a_hbn * (uhbn * ghbn) * inv_sc;
                J[5] = a_o3c * (u5c * u5c * g5c + u4c * u4c * g4c) * inv_sc
                     + a_o3w * (u5w * u5w * g5w + u4w * u4w * g4w) * inv_sc
                     + a_hbn * (uhbn * uhbn * ghbn) * inv_sc;
                J[6] = o3w; J[7] = a_o3w * do3w_dv; J[8] = ghbn; J[9] = ghbb;
                J[10] = a_hbb * (uhbb * ghbb) * inv_sb;
                J[11] = a_hbb * (uhbb * uhbb * ghbb) * inv_sb;

                #pragma unroll
                for (int a = 0; a < NP; ++a) g_loc[a] += J[a] * wr;
                int idx = 0;
                #pragma unroll
                for (int a = 0; a < NP; ++a) {
                    double wja = w * J[a];
                    #pragma unroll
                    for (int b = a; b < NP; ++b) { H_loc[idx] += wja * J[b]; ++idx; }
                }
            }
            #pragma unroll
            for (int a = 0; a < NP; ++a) {
                double gs = warp_reduce_sum_d(g_loc[a]);
                if (lane == 0) g_full[a] = gs;
            }
            int idx = 0;
            #pragma unroll
            for (int a = 0; a < NP; ++a) {
                #pragma unroll
                for (int b = a; b < NP; ++b) {
                    double hs = warp_reduce_sum_d(H_loc[idx]);
                    if (lane == 0) { H_full[a][b] = hs; H_full[b][a] = hs; }
                    ++idx;
                }
            }
            need_jac = false;
        }

        double pred_red = 0.0, max_rel_dp = 0.0;
        if (lane == 0) {
            double lam = smem_state[warp_in_blk][1];
            double A[NP][NP], rhs[NP], inv_s[NP], dp_s[NP], dp[NP];
            bool act[NP];
            for (int a = 0; a < NP; ++a) {
                double pj = smem_p[warp_in_blk][a];
                act[a] = (pj <= c_lo12[a] + 1e-12 && g_full[a] < 0.0) || (pj >= c_hi12[a] - 1e-12 && g_full[a] > 0.0);
                inv_s[a] = 1.0 / sqrt(fmax(H_full[a][a], 1e-12));
            }
            for (int a = 0; a < NP; ++a) {
                rhs[a] = act[a] ? 0.0 : (g_full[a] * inv_s[a]);
                for (int b = 0; b < NP; ++b)
                    A[a][b] = (act[a] || act[b]) ? ((a == b) ? 1.0 : 0.0) : (H_full[a][b] * inv_s[a] * inv_s[b]);
                if (!act[a]) A[a][a] += lam;
            }
            bool ok = cholesky_solve_n<NP>(A, rhs, dp_s);
            if (!ok) {
                for (int a = 0; a < NP; ++a) if (!act[a]) A[a][a] += 10.0 * lam + 1e-4;
                ok = cholesky_solve_n<NP>(A, rhs, dp_s);
            }
            for (int a = 0; a < NP; ++a) dp[a] = ok ? (dp_s[a] * inv_s[a]) : 0.0;
            for (int a = 0; a < NP; ++a) {
                double po = smem_p[warp_in_blk][a];
                double pn = fmin(fmax(po + dp[a], c_lo12[a]), c_hi12[a]);
                double adp = pn - po;
                smem_p_try[warp_in_blk][a] = pn;
                pred_red += adp * (lam * fmax(H_full[a][a], 1e-12) * adp + g_full[a]);
                max_rel_dp = fmax(max_rel_dp, fabs(adp) / (fabs(po) + 1.0));
            }
        }
        __syncwarp();

        #pragma unroll
        for (int j = 0; j < NP; ++j) p_reg[j] = smem_p_try[warp_in_blk][j];
        double c2_try = eval_chi2(p_reg);

        int acc_flag = 0;
        if (lane == 0) {
            double c2_old = smem_state[warp_in_blk][0];
            double lam = smem_state[warp_in_blk][1];
            double nu = smem_state[warp_in_blk][2];
            double act_red = c2_old - c2_try;
            if (act_red > 0.0) {
                for (int a = 0; a < NP; ++a) smem_p[warp_in_blk][a] = smem_p_try[warp_in_blk][a];
                smem_state[warp_in_blk][0] = c2_try;
                double rho = act_red / fmax(pred_red, 1e-30);
                double t = 2.0 * rho - 1.0;
                smem_state[warp_in_blk][1] = fmax(1e-12, lam * fmax(1.0 / 3.0, 1.0 - t * t * t));
                smem_state[warp_in_blk][2] = 2.0;
                acc_flag = 1;
                if (max_rel_dp < 1e-10 || act_red < 1e-12 * fmax(c2_old, 1.0)) smem_state[warp_in_blk][3] = 1.0;
            } else {
                smem_state[warp_in_blk][1] = fmin(1e12, lam * nu);
                smem_state[warp_in_blk][2] = fmin(1e6, nu * 2.0);
                if (smem_state[warp_in_blk][1] >= 1e11 || max_rel_dp < 1e-12) smem_state[warp_in_blk][3] = 1.0;
            }
        }
        if (__shfl_sync(0xffffffffu, acc_flag, 0)) need_jac = true;
        __syncwarp();
    }

    if (lane < NP) p_out_all[(size_t)spec_id * NP + lane] = smem_p[warp_in_blk][lane];
    if (lane == 0) chi2_out_all[spec_id] = smem_state[warp_in_blk][0];
}

extern "C" void launch_batched_lm_qso12(
    const double* flux_all, const double* ivar_all, const double* p_init_all,
    const double* x_arr, const double* fe_arr, const double* vhb_arr,
    const double* vo3a_arr, const double* vo3b_arr,
    int N_spec, int N_pix, int max_iter,
    double* p_out_all, double* chi2_out_all
) {
    int blocks = (N_spec + 3) / 4;
    batched_lm_qso12_kernel<<<blocks, 128>>>(
        flux_all, ivar_all, p_init_all, x_arr, fe_arr, vhb_arr, vo3a_arr, vo3b_arr,
        N_spec, N_pix, max_iter, p_out_all, chi2_out_all
    );
}

// ============================================================================
// 3. Fused van Groningen & Wanders (1992) [O III] Differential Rescaling
// ============================================================================
#define VNP 5
#define VHW 10
#define VKLEN 21

__constant__ double c_vgw_lo[VNP] = {0.2, -2.5, 0.35, -30.0, -30.0};
__constant__ double c_vgw_hi[VNP] = {5.0,  2.5, 5.0,   30.0,  30.0};

__global__ void vgw92_warp_lm_kernel(
    const double* __restrict__ flux_a_all,
    const double* __restrict__ ivar_a_all,
    const double* __restrict__ flux_b_all,
    const double* __restrict__ p_init_all,
    const double* __restrict__ x_arr,
    double dlam_pix, int N_pairs, int N_pix, int max_iter,
    double* __restrict__ p_out_all,
    double* __restrict__ chi2_out_all
) {
    const int wblk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pid  = blockIdx.x * 4 + wblk;
    if (pid >= N_pairs) return;

    __shared__ double s_fa[4][128], s_wa[4][128], s_fb[4][128];
    __shared__ double s_ker[4][3][VKLEN];
    __shared__ double s_p[4][VNP], s_ptry[4][VNP], s_st[4][4];

    const size_t off = (size_t)pid * N_pix;
    for (int i = lane; i < N_pix; i += 32) {
        s_fa[wblk][i] = flux_a_all[off + i];
        s_wa[wblk][i] = ivar_a_all[off + i];
        s_fb[wblk][i] = flux_b_all[off + i];
    }
    if (lane < VNP) s_p[wblk][lane] = fmin(fmax(p_init_all[(size_t)pid * VNP + lane], c_vgw_lo[lane]), c_vgw_hi[lane]);
    if (lane == 0) { s_st[wblk][0] = 1e300; s_st[wblk][1] = 1e-3; s_st[wblk][2] = 2.0; s_st[wblk][3] = 0.0; }
    __syncwarp();

    auto build_kernel = [&](double dlam, double sig_k) {
        if (lane < VKLEN) {
            double dl = (double)(lane - VHW) * dlam_pix + dlam;
            double inv_s2 = 1.0 / (sig_k * sig_k), inv_s3 = inv_s2 / sig_k, dl2 = dl * dl;
            double w = exp(-0.5 * dl2 * inv_s2);
            s_ker[wblk][0][lane] = w;
            s_ker[wblk][1][lane] = -dl * inv_s2 * w;
            s_ker[wblk][2][lane] = dl2 * inv_s3 * w;
        }
        __syncwarp();
    };

    auto eval_chi2 = [&](const double p[VNP]) -> double {
        build_kernel(p[1], p[2]);
        double s_sc = p[0], b0 = p[3], b1 = p[4], lc2 = 0.0;
        for (int i = lane; i < N_pix; i += 32) {
            double w_i = s_wa[wblk][i];
            if (w_i <= 0.0) continue;
            int j0 = max(0, i - VHW), j1 = min(N_pix, i + VHW + 1);
            double sw = 0.0, sb = 0.0;
            for (int j = j0; j < j1; ++j) { double kw = s_ker[wblk][0][j - i + VHW]; sw += kw; sb += kw * s_fb[wblk][j]; }
            double r = s_fa[wblk][i] - (s_sc * (sb / fmax(sw, 1e-30)) + b0 + b1 * x_arr[i]);
            lc2 += w_i * r * r;
        }
        return warp_reduce_sum_d(lc2);
    };

    double p_reg[VNP];
    #pragma unroll
    for (int k = 0; k < VNP; ++k) p_reg[k] = s_p[wblk][k];
    double c2_0 = eval_chi2(p_reg);
    if (lane == 0) s_st[wblk][0] = c2_0;
    __syncwarp();

    bool need_jac = true;
    double H_full[VNP][VNP], g_full[VNP];

    for (int iter = 0; iter < max_iter; ++iter) {
        if (s_st[wblk][3] > 0.5) break;
        if (need_jac) {
            #pragma unroll
            for (int k = 0; k < VNP; ++k) p_reg[k] = s_p[wblk][k];
            build_kernel(p_reg[1], p_reg[2]);
            double s_sc = p_reg[0], b0 = p_reg[3], b1 = p_reg[4];
            double H_loc[15], g_loc[VNP];
            #pragma unroll
            for (int k = 0; k < 15; ++k) H_loc[k] = 0.0;
            #pragma unroll
            for (int k = 0; k < VNP; ++k) g_loc[k] = 0.0;

            for (int i = lane; i < N_pix; i += 32) {
                double w_i = s_wa[wblk][i];
                if (w_i <= 0.0) continue;
                int j0 = max(0, i - VHW), j1 = min(N_pix, i + VHW + 1);
                double sw = 0.0, sb = 0.0, sd = 0.0, sdb = 0.0, ss = 0.0, ssb = 0.0;
                for (int j = j0; j < j1; ++j) {
                    int kj = j - i + VHW; double fb = s_fb[wblk][j];
                    sw += s_ker[wblk][0][kj]; sb += s_ker[wblk][0][kj] * fb;
                    sd += s_ker[wblk][1][kj]; sdb += s_ker[wblk][1][kj] * fb;
                    ss += s_ker[wblk][2][kj]; ssb += s_ker[wblk][2][kj] * fb;
                }
                double inv_sw = 1.0 / fmax(sw, 1e-30);
                double c = sb * inv_sw;
                double J[VNP] = {c, s_sc * (sdb - c * sd) * inv_sw, s_sc * (ssb - c * ss) * inv_sw, 1.0, x_arr[i]};
                double wr = w_i * (s_fa[wblk][i] - (s_sc * c + b0 + b1 * x_arr[i]));
                #pragma unroll
                for (int a = 0; a < VNP; ++a) g_loc[a] += J[a] * wr;
                int idx = 0;
                #pragma unroll
                for (int a = 0; a < VNP; ++a) {
                    double wja = w_i * J[a];
                    #pragma unroll
                    for (int b = a; b < VNP; ++b) { H_loc[idx] += wja * J[b]; ++idx; }
                }
            }
            #pragma unroll
            for (int a = 0; a < VNP; ++a) { double gs = warp_reduce_sum_d(g_loc[a]); if (lane == 0) g_full[a] = gs; }
            int idx = 0;
            #pragma unroll
            for (int a = 0; a < VNP; ++a)
                #pragma unroll
                for (int b = a; b < VNP; ++b) { double hs = warp_reduce_sum_d(H_loc[idx]); if (lane == 0) { H_full[a][b] = hs; H_full[b][a] = hs; } ++idx; }
            need_jac = false;
        }
        double pred_red = 0.0, max_rel = 0.0;
        if (lane == 0) {
            double lam = s_st[wblk][1], A[VNP][VNP], rhs[VNP], dp[VNP];
            bool act[VNP];
            for (int a = 0; a < VNP; ++a) act[a] = (s_p[wblk][a] <= c_vgw_lo[a] + 1e-12 && g_full[a] < 0.0) || (s_p[wblk][a] >= c_vgw_hi[a] - 1e-12 && g_full[a] > 0.0);
            for (int a = 0; a < VNP; ++a) {
                rhs[a] = act[a] ? 0.0 : g_full[a];
                for (int b = 0; b < VNP; ++b) A[a][b] = (act[a] || act[b]) ? ((a == b) ? 1.0 : 0.0) : H_full[a][b];
                if (!act[a]) A[a][a] += lam * fmax(H_full[a][a], 1e-6);
            }
            bool ok = cholesky_solve_n<VNP>(A, rhs, dp);
            if (!ok) { for (int a = 0; a < VNP; ++a) if (!act[a]) A[a][a] += 10.0 * lam * fmax(H_full[a][a], 1e-6) + 1e-4; ok = cholesky_solve_n<VNP>(A, rhs, dp); }
            if (!ok) for (int a = 0; a < VNP; ++a) dp[a] = 0.0;
            for (int a = 0; a < VNP; ++a) {
                double po = s_p[wblk][a], pn = fmin(fmax(po + dp[a], c_vgw_lo[a]), c_vgw_hi[a]), adp = pn - po;
                s_ptry[wblk][a] = pn;
                pred_red += adp * (lam * fmax(H_full[a][a], 1e-6) * adp + g_full[a]);
                max_rel = fmax(max_rel, fabs(adp) / (fabs(po) + 1.0));
            }
        }
        __syncwarp();
        #pragma unroll
        for (int k = 0; k < VNP; ++k) p_reg[k] = s_ptry[wblk][k];
        double c2_try = eval_chi2(p_reg);
        int acc_flag = 0;
        if (lane == 0) {
            double c2_old = s_st[wblk][0], lam = s_st[wblk][1], nu = s_st[wblk][2], act_red = c2_old - c2_try;
            if (act_red > 0.0) {
                for (int a = 0; a < VNP; ++a) s_p[wblk][a] = s_ptry[wblk][a];
                s_st[wblk][0] = c2_try;
                double rho = act_red / fmax(pred_red, 1e-30), t = 2.0 * rho - 1.0;
                s_st[wblk][1] = fmax(1e-12, lam * fmax(1.0 / 3.0, 1.0 - t * t * t));
                s_st[wblk][2] = 2.0; acc_flag = 1;
                if (max_rel < 1e-10 || act_red < 1e-12 * fmax(c2_old, 1.0)) s_st[wblk][3] = 1.0;
            } else {
                s_st[wblk][1] = fmin(1e12, lam * nu); s_st[wblk][2] = fmin(1e6, nu * 2.0);
                if (s_st[wblk][1] >= 1e11 || max_rel < 1e-12) s_st[wblk][3] = 1.0;
            }
        }
        if (__shfl_sync(0xffffffffu, acc_flag, 0)) need_jac = true;
        __syncwarp();
    }
    if (lane < VNP) p_out_all[(size_t)pid * VNP + lane] = s_p[wblk][lane];
    if (lane == 0)  chi2_out_all[pid] = s_st[wblk][0];
}

extern "C" void launch_vgw92_cuda(
    const double* fa, const double* wa, const double* fb, const double* p0,
    const double* x_arr, double dlam_pix, int N_pairs, int N_pix, int max_iter,
    double* p_out, double* c_out
) {
    int blocks = (N_pairs + 3) / 4;
    vgw92_warp_lm_kernel<<<blocks, 128>>>(fa, wa, fb, p0, x_arr, dlam_pix, N_pairs, N_pix, max_iter, p_out, c_out);
}

// ============================================================================
// 4. Fused Shared-Memory Parallel 1D Matched-Filter Scanner
// ============================================================================
__global__ void matched_filter_1d_smem_kernel(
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
    const int spec = blockIdx.x;
    if (spec >= N_spec) return;
    const int half_win = win_len / 2;

    extern __shared__ float smem[];
    float* sF = smem;
    float* sI = smem + N_pix;
    float* sX = smem + 2 * N_pix;

    const size_t base = (size_t)spec * N_pix;
    for (int i = threadIdx.x; i < N_pix; i += blockDim.x) {
        sF[i] = flux_all[base + i];
        sI[i] = ivar_all[base + i];
    }
    if (threadIdx.x < win_len) sX[threadIdx.x] = x_win[threadIdx.x];
    __syncthreads();

    float best_snr = -1e30f;
    int best_iz = 0, best_iw = 0;

    for (int iz = threadIdx.x; iz < N_z; iz += blockDim.x) {
        int c0_pix = c_idx[iz] - half_win;
        float w0 = 0.0f, wx = 0.0f;
        int n_val = 0;
        for (int m = 0; m < win_len; ++m) {
            float wt = sI[c0_pix + m];
            if (wt > 0.0f) { ++n_val; w0 += wt; wx = fmaf(wt, sX[m], wx); }
        }
        if (n_val < 10 || w0 <= 1e-10f) continue;
        float inv_w0 = 1.0f / w0, mx = wx * inv_w0;

        float w1 = 0.0f, wy = 0.0f, wxy = 0.0f;
        for (int m = 0; m < win_len; ++m) {
            float wt = sI[c0_pix + m], x0 = sX[m] - mx, y = sF[c0_pix + m];
            w1  = fmaf(wt * x0, x0, w1);
            wy  = fmaf(wt, y, wy);
            wxy = fmaf(wt * x0, y, wxy);
        }
        if (w1 <= 1e-10f) continue;
        float inv_w1 = 1.0f / w1;

        for (int iw = 0; iw < N_w; ++iw) {
            const float* Tr = T_all + ((size_t)iz * N_w + iw) * win_len;
            float wt_sum = 0.0f, wxt_sum = 0.0f, wtt_sum = 0.0f, wty_sum = 0.0f;
            for (int m = 0; m < win_len; ++m) {
                float wtm = sI[c0_pix + m] * Tr[m];
                wt_sum  += wtm;
                wxt_sum  = fmaf(wtm, sX[m] - mx, wxt_sum);
                wtt_sum  = fmaf(wtm, Tr[m], wtt_sum);
                wty_sum  = fmaf(wtm, sF[c0_pix + m], wty_sum);
            }
            float c0 = wt_sum * inv_w0, c1 = wxt_sum * inv_w1;
            float I_l = wtt_sum - c0 * wt_sum - c1 * wxt_sum;
            if (I_l > 1e-10f) {
                float snr = (wty_sum - c0 * wy - c1 * wxy) * rsqrtf(I_l);
                if (snr > best_snr) { best_snr = snr; best_iz = iz; best_iw = iw; }
            }
        }
    }

    __shared__ float r_snr[256];
    __shared__ int   r_iz[256], r_iw[256];
    r_snr[threadIdx.x] = best_snr; r_iz[threadIdx.x] = best_iz; r_iw[threadIdx.x] = best_iw;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && r_snr[threadIdx.x + stride] > r_snr[threadIdx.x]) {
            r_snr[threadIdx.x] = r_snr[threadIdx.x + stride];
            r_iz[threadIdx.x]  = r_iz[threadIdx.x + stride];
            r_iw[threadIdx.x]  = r_iw[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_best_snr[spec] = r_snr[0]; out_best_iz[spec] = r_iz[0]; out_best_iw[spec] = r_iw[0];
    }
}

extern "C" void launch_matched_filter_cuda(
    const float* flux, const float* ivar, const float* T, const int32_t* c_idx,
    const float* x_win, int N_spec, int N_pix, int N_z, int N_w, int win_len,
    float* out_snr, int32_t* out_iz, int32_t* out_iw
) {
    size_t smem = (size_t)(2 * N_pix + win_len) * sizeof(float);
    matched_filter_1d_smem_kernel<<<N_spec, 256, smem>>>(
        flux, ivar, T, c_idx, x_win, N_spec, N_pix, N_z, N_w, win_len, out_snr, out_iz, out_iw
    );
}
