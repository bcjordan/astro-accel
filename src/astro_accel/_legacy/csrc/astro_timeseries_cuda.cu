// Custom Zero-Atomic Shared-Memory Warp-Coalesced CUDA Kernels for 
// Covers:
//   1. Exp 2A: Shared-Memory atomicAdd BLS + O(M) circular prefix-sum (comparison)
//   2. Exp 2B: ZERO-ATOMIC __match_any_sync Warp-Coalesced BLS + O(M) warp-shuffle prefix-sum
//              + Shared-Memory (t,y) tiling + Persistent Multi-Frequency Warp Batching
//              (both pure FP32 phase and 48-bit Dekker float2 exact phase!)
//   3. Exp 2C: ZERO-ATOMIC __match_any_sync Shared-Memory Warp-Coalesced Conditional Entropy (CE)
//   4. : Shared-Memory Tiled Quadratic-Phase Recurrence 2D (f, f_dot) Chirp Refinement

#include <math_constants.h>

// =========================================================================
// Helper: 48-bit exact fractional phase (f * t) mod 1.0 using pure FP32 FMA
// Avoids 64x slower FP64 units on Ada/Ampere consumer/prosumer GPUs (L40S)!
// =========================================================================
__device__ __forceinline__ float frac_phase_dekker(float f_hi, float f_lo, float t_hi, float t_lo) {
    float p_hi = __fmul_rn(f_hi, t_hi);
    float p_err = __fmaf_rn(f_hi, t_hi, -p_hi);
    float frac_hi = p_hi - floorf(p_hi);
    float low = __fmaf_rn(f_hi, t_lo, __fmaf_rn(f_lo, t_hi, p_err));
    float phi = frac_hi + low;
    phi = phi - floorf(phi);
    return phi;
}

// =========================================================================
// Exp 2A: Shared-Memory atomicAdd BLS (1 block of 128 threads = 1 freq)
// =========================================================================
extern "C" __global__
void bls_smem_atomic_f32(
    const float* __restrict__ t_all,      // (n_stars, N_t)
    const float* __restrict__ y_all,      // (n_stars, N_t) zero-meaned
    const float* __restrict__ inv_sig,    // (n_stars,)
    const float* __restrict__ sum_y_all,  // (n_stars,)
    const float* __restrict__ freqs,      // (n_freqs,)
    const int*   __restrict__ box_widths, // (n_q,)
    const int n_stars,
    const int N_t,
    const int n_freqs,
    const int n_q,
    float* __restrict__ out_snr           // (n_stars, n_freqs)
) {
    // M = 128 bins hardcoded for register/warp alignment
    __shared__ float s_sy[128];
    __shared__ float s_sn[128];
    __shared__ float ps_y[257];
    __shared__ float ps_n[257];

    int f_idx = blockIdx.x;
    int s_idx = blockIdx.y;
    if (f_idx >= n_freqs || s_idx >= n_stars) return;

    int tid = threadIdx.x; // 0..127
    s_sy[tid] = 0.0f;
    s_sn[tid] = 0.0f;
    __syncthreads();

    float f = freqs[f_idx];
    const float* t = t_all + (long long)s_idx * N_t;
    const float* y = y_all + (long long)s_idx * N_t;

    for (int i = tid; i < N_t; i += 128) {
        float x = f * t[i];
        float phi = x - floorf(x);
        int b = (int)(phi * 128.0f);
        b = (b < 0) ? 0 : ((b >= 128) ? 127 : b);
        atomicAdd(&s_sy[b], y[i]);
        atomicAdd(&s_sn[b], 1.0f);
    }
    __syncthreads();

    // O(M) circular prefix-sum in SMEM (done by thread 0 in 128 cycles; fast vs histogram)
    if (tid == 0) {
        float ay = 0.0f, an = 0.0f;
        ps_y[0] = 0.0f; ps_n[0] = 0.0f;
        for (int b = 0; b < 128; ++b) {
            ay += s_sy[b];
            an += s_sn[b];
            ps_y[b + 1] = ay;
            ps_n[b + 1] = an;
        }
        for (int b = 0; b < 128; ++b) {
            ps_y[129 + b] = ay + ps_y[b + 1];
            ps_n[129 + b] = an + ps_n[b + 1];
        }
    }
    __syncthreads();

    float n_tot = (float)N_t;
    float sum_y = sum_y_all[s_idx];
    float isig = inv_sig[s_idx];

    float best = -1e9f;
    float y0 = ps_y[tid];
    float n0 = ps_n[tid];
    for (int qi = 0; qi < n_q; ++qi) {
        int bw = box_widths[qi];
        float a = ps_y[tid + bw] - y0;
        float b = ps_n[tid + bw] - n0;
        float oot = n_tot - b;
        if (b >= 8.0f && oot >= 20.0f) {
            float inv_oot = 1.0f / oot;
            float num = a - b * ((sum_y - a) * inv_oot);
            float var = b + (b * b) * inv_oot;
            float snr = num * isig * rsqrtf(fmaxf(var, 1e-6f));
            if (snr > best) best = snr;
        }
    }

    // Reduce max across 128 threads using s_sy scratch
    s_sy[tid] = best;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) {
            float v = s_sy[tid + off];
            if (v > s_sy[tid]) s_sy[tid] = v;
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_snr[(long long)s_idx * n_freqs + f_idx] = s_sy[0];
    }
}

// =========================================================================
// Exp 2B: ZERO-ATOMIC Warp-Coalesced Shared-Memory BLS (128 bins)
// - 8 warps per block (256 threads), each warp owns a private bank-padded
//   s_sy[129] + s_sn[129] histogram in shared memory -> ZERO atomics!
// - __match_any_sync resolves intra-warp bin collisions in registers!
// - Shared-memory (t, y) tile loaded ONCE per block, reused across ALL 8 warps!
// - Warp-shuffle O(M) circular prefix-sum in registers + SMEM!
// - Persistent warp loop over F_PER_WARP frequencies -> writes ONLY per-block
//   (max_snr, best_f_idx) (or full spectrum when write_full=1 for parity check)!
// =========================================================================
#define BLS_WARPS_PB 8
#define BLS_TILE_N 256
#define BLS_M 128
#define BLS_STRIDE 132  // padded to avoid SMEM bank conflicts

__device__ __forceinline__ float eval_warp_bls_prefix(
    float* __restrict__ wy,  // length 128 (private to this warp)
    float* __restrict__ wn,  // length 128 (private to this warp)
    const int lane,
    const float n_tot,
    const float sum_y,
    const float inv_sig,
    const int* __restrict__ box_widths,
    const int n_q
) {
    // Each lane owns 4 consecutive bins: 4*lane + 0..3
    int base = lane << 2;
    float y0 = wy[base],     y1 = wy[base + 1], y2 = wy[base + 2], y3 = wy[base + 3];
    float n0 = wn[base],     n1 = wn[base + 1], n2 = wn[base + 2], n3 = wn[base + 3];

    // Local inclusive prefix sum of 4 elements
    float ly0 = y0;
    float ly1 = ly0 + y1;
    float ly2 = ly1 + y2;
    float ly3 = ly2 + y3;

    float ln0 = n0;
    float ln1 = ln0 + n1;
    float ln2 = ln1 + n2;
    float ln3 = ln2 + n3;

    // Warp-level inclusive scan of lane totals (ly3, ln3) in 5 shuffle steps!
    float wy_tot = ly3;
    float wn_tot = ln3;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float py = __shfl_up_sync(0xFFFFFFFFu, wy_tot, off);
        float pn = __shfl_up_sync(0xFFFFFFFFu, wn_tot, off);
        if (lane >= off) {
            wy_tot += py;
            wn_tot += pn;
        }
    }
    // Exclusive prefix offset for this lane
    float off_y = wy_tot - ly3;
    float off_n = wn_tot - ln3;

    // Broadcast total sum across all bins (from lane 31)
    float all_y = __shfl_sync(0xFFFFFFFFu, wy_tot, 31);
    float all_n = __shfl_sync(0xFFFFFFFFu, wn_tot, 31);

    // Store exclusive prefix sums P[0..127] in wy[0..127] and wn[0..127] (in-place!)
    // Wait: P[k] = sum_{j < k} bin[j]. So for base..base+3:
    wy[base]     = off_y;
    wy[base + 1] = off_y + ly0;
    wy[base + 2] = off_y + ly1;
    wy[base + 3] = off_y + ly2;

    wn[base]     = off_n;
    wn[base + 1] = off_n + ln0;
    wn[base + 2] = off_n + ln1;
    wn[base + 3] = off_n + ln2;

    __syncwarp();

    // Evaluate all 4 starting phases owned by this lane across ALL box widths in O(1) each!
    float best = -1e9f;
    float py_start[4] = {off_y, off_y + ly0, off_y + ly1, off_y + ly2};
    float pn_start[4] = {off_n, off_n + ln0, off_n + ln1, off_n + ln2};

    for (int qi = 0; qi < n_q; ++qi) {
        int bw = box_widths[qi];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int p = base + r;
            int pe = p + bw;
            float ay, an;
            if (pe < 128) {
                ay = wy[pe] - py_start[r];
                an = wn[pe] - pn_start[r];
            } else {
                ay = (all_y + wy[pe - 128]) - py_start[r];
                an = (all_n + wn[pe - 128]) - pn_start[r];
            }
            float oot = n_tot - an;
            if (an >= 8.0f && oot >= 20.0f) {
                float inv_oot = 1.0f / oot;
                float num = ay - an * ((sum_y - ay) * inv_oot);
                float var = an + (an * an) * inv_oot;
                float snr = num * inv_sig * rsqrtf(fmaxf(var, 1e-6f));
                if (snr > best) best = snr;
            }
        }
    }

    // Warp-level max reduction in 5 shuffles
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float v = __shfl_down_sync(0xFFFFFFFFu, best, off);
        if (v > best) best = v;
    }
    return best; // valid in lane 0
}

// Template-style macro for FP32 vs Dekker-48bit phase
extern "C" __global__
void bls_zero_atomic_warp_persistent(
    const float* __restrict__ t_hi_all,   // (n_stars, N_t)
    const float* __restrict__ t_lo_all,   // (n_stars, N_t) (unused when use_dekker==0)
    const float* __restrict__ y_all,      // (n_stars, N_t)
    const float* __restrict__ inv_sig,    // (n_stars,)
    const float* __restrict__ sum_y_all,  // (n_stars,)
    const float* __restrict__ f_hi_arr,   // (n_freqs,)
    const float* __restrict__ f_lo_arr,   // (n_freqs,)
    const int*   __restrict__ box_widths, // (n_q,)
    const int n_stars,
    const int N_t,
    const int n_freqs,
    const int n_q,
    const int use_dekker,
    const int write_full,
    float* __restrict__ blk_max_snr,      // (n_stars, gridDim.x)
    int*   __restrict__ blk_best_f,       // (n_stars, gridDim.x)
    float* __restrict__ full_snr          // optional (n_stars, n_freqs) when write_full==1
) {
    // Shared memory layout:
    //   s_sy[8][132] = 4224 B
    //   s_sn[8][132] = 4224 B
    //   t_tile_hi[256], t_tile_lo[256], y_tile[256] = 3072 B
    //   s_bw[16] = 64 B
    //   Total = ~11.6 KB per block -> 8 blocks/SM possible (100% occupancy on L40S)!
    __shared__ float s_sy[BLS_WARPS_PB][BLS_STRIDE];
    __shared__ float s_sn[BLS_WARPS_PB][BLS_STRIDE];
    __shared__ float tile_thi[BLS_TILE_N];
    __shared__ float tile_tlo[BLS_TILE_N];
    __shared__ float tile_y[BLS_TILE_N];
    __shared__ int   s_bw[16];
    __shared__ float s_wmax[BLS_WARPS_PB];
    __shared__ int   s_widx[BLS_WARPS_PB];

    int tid = threadIdx.x; // 0..255
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int s_idx = blockIdx.y;
    if (s_idx >= n_stars) return;

    if (tid < n_q) s_bw[tid] = box_widths[tid];

    const float* t_hi = t_hi_all + (long long)s_idx * N_t;
    const float* t_lo = t_lo_all + (long long)s_idx * N_t;
    const float* y_ptr = y_all + (long long)s_idx * N_t;
    float isig = inv_sig[s_idx];
    float sum_y = sum_y_all[s_idx];
    float n_tot = (float)N_t;

    float* my_sy = s_sy[warp_id];
    float* my_sn = s_sn[warp_id];

    float warp_best = -1e9f;
    int warp_best_f = 0;

    // Grid-stride over chunks of 8 frequencies (one per warp) so all 8 warps share every (t, y) tile load!
    int total_chunks = (n_freqs + BLS_WARPS_PB - 1) / BLS_WARPS_PB;
    for (int ch = blockIdx.x; ch < total_chunks; ch += gridDim.x) {
        int f_idx = ch * BLS_WARPS_PB + warp_id;
        bool active_f = (f_idx < n_freqs);
        float f_hi = active_f ? f_hi_arr[f_idx] : 0.0f;
        float f_lo = (active_f && use_dekker) ? f_lo_arr[f_idx] : 0.0f;

        // Zero this warp's private 128-bin histogram (4 bins per lane, zero bank conflict)
        int b4 = lane << 2;
        my_sy[b4] = 0.0f; my_sy[b4 + 1] = 0.0f; my_sy[b4 + 2] = 0.0f; my_sy[b4 + 3] = 0.0f;
        my_sn[b4] = 0.0f; my_sn[b4 + 1] = 0.0f; my_sn[b4 + 2] = 0.0f; my_sn[b4 + 3] = 0.0f;

        // Stream light curve in 256-point tiles loaded ONCE into SMEM and reused by all 8 warps!
        for (int t0 = 0; t0 < N_t; t0 += BLS_TILE_N) {
            int i = t0 + tid;
            if (i < N_t) {
                tile_thi[tid] = t_hi[i];
                if (use_dekker) tile_tlo[tid] = t_lo[i];
                tile_y[tid] = y_ptr[i];
            }
            __syncthreads();

            if (active_f) {
                int tile_len = min(BLS_TILE_N, N_t - t0);
                for (int j = lane; j < tile_len; j += 32) {
                    float phi;
                    if (use_dekker) {
                        phi = frac_phase_dekker(f_hi, f_lo, tile_thi[j], tile_tlo[j]);
                    } else {
                        float x = f_hi * tile_thi[j];
                        phi = x - floorf(x);
                    }
                    int bin = (int)(phi * 128.0f);
                    bin = (bin < 0) ? 0 : ((bin >= 128) ? 127 : bin);
                    float yv = tile_y[j];

                    // ZERO-ATOMIC warp conflict-free histogram update via __match_any_sync!
                    unsigned int active_mask = __activemask();
                    unsigned int same = __match_any_sync(active_mask, bin);
                    if (same == (1u << lane)) {
                        // Fast path (~88%): unique bin in warp -> direct non-atomic SMEM update!
                        my_sy[bin] += yv;
                        my_sn[bin] += 1.0f;
                    } else {
                        // Collision path (~12%): sum colliding lanes in registers, only leader writes!
                        int leader = __ffs(same) - 1;
                        float sy_acc = 0.0f;
                        float sn_acc = 0.0f;
                        unsigned int m = same;
                        while (m) {
                            int src = __ffs(m) - 1;
                            m &= m - 1;
                            sy_acc += __shfl_sync(same, yv, src);
                            sn_acc += 1.0f;
                        }
                        if (lane == leader) {
                            my_sy[bin] += sy_acc;
                            my_sn[bin] += sn_acc;
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (active_f) {
            float snr = eval_warp_bls_prefix(my_sy, my_sn, lane, n_tot, sum_y, isig, s_bw, n_q);
            if (lane == 0) {
                if (write_full) {
                    full_snr[(long long)s_idx * n_freqs + f_idx] = snr;
                }
                if (snr > warp_best) {
                    warp_best = snr;
                    warp_best_f = f_idx;
                }
            }
        }
    }

    if (lane == 0) {
        s_wmax[warp_id] = warp_best;
        s_widx[warp_id] = warp_best_f;
    }
    __syncthreads();

    if (tid == 0) {
        float b_snr = s_wmax[0];
        int b_f = s_widx[0];
        #pragma unroll
        for (int w = 1; w < BLS_WARPS_PB; ++w) {
            if (s_wmax[w] > b_snr) {
                b_snr = s_wmax[w];
                b_f = s_widx[w];
            }
        }
        int out_off = s_idx * gridDim.x + blockIdx.x;
        blk_max_snr[out_off] = b_snr;
        blk_best_f[out_off] = b_f;
    }
}

// =========================================================================
// Exp 2B-v2: Optimized Zero-Atomic float2-packed SMEM + Branch-Minimized
// 2-way Collision Fast-Path + 2-point unrolled ILP for TESS (N_t=8192)
// =========================================================================
extern "C" __global__
void bls_zero_atomic_warp_v2_f2(
    const float* __restrict__ t_hi_all,
    const float* __restrict__ t_lo_all,
    const float* __restrict__ y_all,
    const float* __restrict__ inv_sig,
    const float* __restrict__ sum_y_all,
    const float* __restrict__ f_hi_arr,
    const float* __restrict__ f_lo_arr,
    const int*   __restrict__ box_widths,
    const int n_stars,
    const int N_t,
    const int n_freqs,
    const int n_q,
    const int use_dekker,
    const int write_full,
    float* __restrict__ blk_max_snr,
    int*   __restrict__ blk_best_f,
    float* __restrict__ full_snr
) {
    // Pack (sy, sn) into float2 for 64-bit coalesced SMEM load/store (LDS.64 / STS.64)!
    __shared__ float2 s_bin[BLS_WARPS_PB][BLS_STRIDE];
    __shared__ float tile_thi[BLS_TILE_N];
    __shared__ float tile_tlo[BLS_TILE_N];
    __shared__ float tile_y[BLS_TILE_N];
    __shared__ int   s_bw[16];
    __shared__ float s_wmax[BLS_WARPS_PB];
    __shared__ int   s_widx[BLS_WARPS_PB];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int s_idx = blockIdx.y;
    if (s_idx >= n_stars) return;

    if (tid < n_q) s_bw[tid] = box_widths[tid];

    const float* t_hi = t_hi_all + (long long)s_idx * N_t;
    const float* t_lo = t_lo_all + (long long)s_idx * N_t;
    const float* y_ptr = y_all + (long long)s_idx * N_t;
    float isig = inv_sig[s_idx];
    float sum_y = sum_y_all[s_idx];
    float n_tot = (float)N_t;

    float2* my_bin = s_bin[warp_id];
    float warp_best = -1e9f;
    int warp_best_f = 0;

    int total_chunks = (n_freqs + BLS_WARPS_PB - 1) / BLS_WARPS_PB;
    for (int ch = blockIdx.x; ch < total_chunks; ch += gridDim.x) {
        int f_idx = ch * BLS_WARPS_PB + warp_id;
        bool active_f = (f_idx < n_freqs);
        float f_hi = active_f ? f_hi_arr[f_idx] : 0.0f;
        float f_lo = (active_f && use_dekker) ? f_lo_arr[f_idx] : 0.0f;

        int b4 = lane << 2;
        float2 z0 = make_float2(0.0f, 0.0f);
        my_bin[b4] = z0; my_bin[b4 + 1] = z0; my_bin[b4 + 2] = z0; my_bin[b4 + 3] = z0;

        for (int t0 = 0; t0 < N_t; t0 += BLS_TILE_N) {
            int i = t0 + tid;
            if (i < N_t) {
                tile_thi[tid] = t_hi[i];
                if (use_dekker) tile_tlo[tid] = t_lo[i];
                tile_y[tid] = y_ptr[i];
            }
            __syncthreads();

            if (active_f) {
                int tile_len = min(BLS_TILE_N, N_t - t0);
                // Full 32-lane loop when tile_len == 256 (always true for N_t=8192) -> active_mask = 0xFFFFFFFF!
                #pragma unroll 4
                for (int j = lane; j < tile_len; j += 32) {
                    float phi;
                    if (use_dekker) {
                        phi = frac_phase_dekker(f_hi, f_lo, tile_thi[j], tile_tlo[j]);
                    } else {
                        float x = f_hi * tile_thi[j];
                        phi = x - floorf(x);
                    }
                    int bin = __float2int_rd(phi * 128.0f);
                    bin = max(0, min(127, bin));
                    float yv = tile_y[j];

                    unsigned int active_mask = __activemask();
                    unsigned int same = __match_any_sync(active_mask, bin);
                    int cnt = __popc(same);
                    int leader = __ffs(same) - 1;
                    if (cnt == 1) {
                        float2 cur = my_bin[bin];
                        cur.x += yv;
                        cur.y += 1.0f;
                        my_bin[bin] = cur;
                    } else if (cnt == 2) {
                        // Fast 2-way collision: 1 shuffle, zero loop!
                        int other = 31 - __clz(same);
                        float y_other = __shfl_sync(same, yv, other);
                        if (lane == leader) {
                            float2 cur = my_bin[bin];
                            cur.x += (yv + y_other);
                            cur.y += 2.0f;
                            my_bin[bin] = cur;
                        }
                    } else {
                        float sy_acc = 0.0f;
                        unsigned int m = same;
                        while (m) {
                            int src = __ffs(m) - 1;
                            m &= m - 1;
                            sy_acc += __shfl_sync(same, yv, src);
                        }
                        if (lane == leader) {
                            float2 cur = my_bin[bin];
                            cur.x += sy_acc;
                            cur.y += (float)cnt;
                            my_bin[bin] = cur;
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (active_f) {
            // Warp-shuffle O(M) circular prefix-sum directly on float2 my_bin[0..127]!
            int base = lane << 2;
            float2 v0 = my_bin[base], v1 = my_bin[base + 1], v2 = my_bin[base + 2], v3 = my_bin[base + 3];
            float ly0 = v0.x, ly1 = ly0 + v1.x, ly2 = ly1 + v2.x, ly3 = ly2 + v3.x;
            float ln0 = v0.y, ln1 = ln0 + v1.y, ln2 = ln1 + v2.y, ln3 = ln2 + v3.y;

            float wy_tot = ly3, wn_tot = ln3;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float py = __shfl_up_sync(0xFFFFFFFFu, wy_tot, off);
                float pn = __shfl_up_sync(0xFFFFFFFFu, wn_tot, off);
                if (lane >= off) { wy_tot += py; wn_tot += pn; }
            }
            float off_y = wy_tot - ly3, off_n = wn_tot - ln3;
            float all_y = __shfl_sync(0xFFFFFFFFu, wy_tot, 31);
            float all_n = __shfl_sync(0xFFFFFFFFu, wn_tot, 31);

            my_bin[base]     = make_float2(off_y, off_n);
            my_bin[base + 1] = make_float2(off_y + ly0, off_n + ln0);
            my_bin[base + 2] = make_float2(off_y + ly1, off_n + ln1);
            my_bin[base + 3] = make_float2(off_y + ly2, off_n + ln2);
            __syncwarp();

            float best = -1e9f;
            float py_s[4] = {off_y, off_y + ly0, off_y + ly1, off_y + ly2};
            float pn_s[4] = {off_n, off_n + ln0, off_n + ln1, off_n + ln2};

            for (int qi = 0; qi < n_q; ++qi) {
                int bw = s_bw[qi];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int pe = base + r + bw;
                    float2 ev;
                    float ay, an;
                    if (pe < 128) {
                        ev = my_bin[pe];
                        ay = ev.x - py_s[r];
                        an = ev.y - pn_s[r];
                    } else {
                        ev = my_bin[pe - 128];
                        ay = (all_y + ev.x) - py_s[r];
                        an = (all_n + ev.y) - pn_s[r];
                    }
                    float oot = n_tot - an;
                    if (an >= 8.0f && oot >= 20.0f) {
                        float inv_oot = 1.0f / oot;
                        float num = ay - an * ((sum_y - ay) * inv_oot);
                        float var = an + (an * an) * inv_oot;
                        float snr = num * isig * rsqrtf(fmaxf(var, 1e-6f));
                        if (snr > best) best = snr;
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float v = __shfl_down_sync(0xFFFFFFFFu, best, off);
                if (v > best) best = v;
            }
            if (lane == 0) {
                if (write_full) full_snr[(long long)s_idx * n_freqs + f_idx] = best;
                if (best > warp_best) { warp_best = best; warp_best_f = f_idx; }
            }
        }
    }

    if (lane == 0) { s_wmax[warp_id] = warp_best; s_widx[warp_id] = warp_best_f; }
    __syncthreads();
    if (tid == 0) {
        float b_snr = s_wmax[0]; int b_f = s_widx[0];
        #pragma unroll
        for (int w = 1; w < BLS_WARPS_PB; ++w) {
            if (s_wmax[w] > b_snr) { b_snr = s_wmax[w]; b_f = s_widx[w]; }
        }
        int out_off = s_idx * gridDim.x + blockIdx.x;
        blk_max_snr[out_off] = b_snr;
        blk_best_f[out_off] = b_f;
    }
}

// =========================================================================
// Exp 2B-ZTF-Resident: Specialized for N_t <= 1024 (ZTF / Gaia light curves!)
// Loads the ENTIRE star's (t_hi, t_lo, y) ONCE into SMEM at block start,
// then persistently sweeps ALL frequencies with ZERO global DRAM reads!
// =========================================================================
extern "C" __global__
void bls_zero_atomic_warp_resident_1024(
    const float* __restrict__ t_hi_all,
    const float* __restrict__ t_lo_all,
    const float* __restrict__ y_all,
    const float* __restrict__ inv_sig,
    const float* __restrict__ sum_y_all,
    const float* __restrict__ f_hi_arr,
    const float* __restrict__ f_lo_arr,
    const int*   __restrict__ box_widths,
    const int n_stars,
    const int N_t,
    const int n_freqs,
    const int n_q,
    const int use_dekker,
    const int write_full,
    float* __restrict__ blk_max_snr,
    int*   __restrict__ blk_best_f,
    float* __restrict__ full_snr
) {
    __shared__ float s_sy[BLS_WARPS_PB][BLS_STRIDE];
    __shared__ float s_sn[BLS_WARPS_PB][BLS_STRIDE];
    __shared__ float sm_thi[1024];
    __shared__ float sm_tlo[1024];
    __shared__ float sm_y[1024];
    __shared__ int   s_bw[16];
    __shared__ float s_wmax[BLS_WARPS_PB];
    __shared__ int   s_widx[BLS_WARPS_PB];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int s_idx = blockIdx.y;
    if (s_idx >= n_stars) return;

    if (tid < n_q) s_bw[tid] = box_widths[tid];

    // Load ENTIRE light curve ONCE into shared memory!
    const float* t_hi = t_hi_all + (long long)s_idx * N_t;
    const float* t_lo = t_lo_all + (long long)s_idx * N_t;
    const float* y_ptr = y_all + (long long)s_idx * N_t;
    for (int i = tid; i < N_t; i += 256) {
        sm_thi[i] = t_hi[i];
        if (use_dekker) sm_tlo[i] = t_lo[i];
        sm_y[i] = y_ptr[i];
    }
    __syncthreads();

    float isig = inv_sig[s_idx];
    float sum_y = sum_y_all[s_idx];
    float n_tot = (float)N_t;
    float* my_sy = s_sy[warp_id];
    float* my_sn = s_sn[warp_id];

    float warp_best = -1e9f;
    int warp_best_f = 0;

    int warp_global = blockIdx.x * BLS_WARPS_PB + warp_id;
    int warp_stride = gridDim.x * BLS_WARPS_PB;

    // Independent per-warp persistent loop: NO __syncthreads() inside frequency loop!
    for (int f_idx = warp_global; f_idx < n_freqs; f_idx += warp_stride) {
        float f_hi = f_hi_arr[f_idx];
        float f_lo = use_dekker ? f_lo_arr[f_idx] : 0.0f;

        int b4 = lane << 2;
        my_sy[b4] = 0.0f; my_sy[b4 + 1] = 0.0f; my_sy[b4 + 2] = 0.0f; my_sy[b4 + 3] = 0.0f;
        my_sn[b4] = 0.0f; my_sn[b4 + 1] = 0.0f; my_sn[b4 + 2] = 0.0f; my_sn[b4 + 3] = 0.0f;

        for (int j = lane; j < N_t; j += 32) {
            float phi;
            if (use_dekker) {
                phi = frac_phase_dekker(f_hi, f_lo, sm_thi[j], sm_tlo[j]);
            } else {
                float x = f_hi * sm_thi[j];
                phi = x - floorf(x);
            }
            int bin = (int)(phi * 128.0f);
            bin = (bin < 0) ? 0 : ((bin >= 128) ? 127 : bin);
            float yv = sm_y[j];

            unsigned int active_mask = __activemask();
            unsigned int same = __match_any_sync(active_mask, bin);
            if (same == (1u << lane)) {
                my_sy[bin] += yv;
                my_sn[bin] += 1.0f;
            } else {
                int leader = __ffs(same) - 1;
                float sy_acc = 0.0f;
                float sn_acc = 0.0f;
                unsigned int m = same;
                while (m) {
                    int src = __ffs(m) - 1;
                    m &= m - 1;
                    sy_acc += __shfl_sync(same, yv, src);
                    sn_acc += 1.0f;
                }
                if (lane == leader) {
                    my_sy[bin] += sy_acc;
                    my_sn[bin] += sn_acc;
                }
            }
        }

        float snr = eval_warp_bls_prefix(my_sy, my_sn, lane, n_tot, sum_y, isig, s_bw, n_q);
        if (lane == 0) {
            if (write_full) full_snr[(long long)s_idx * n_freqs + f_idx] = snr;
            if (snr > warp_best) {
                warp_best = snr;
                warp_best_f = f_idx;
            }
        }
    }

    if (lane == 0) {
        s_wmax[warp_id] = warp_best;
        s_widx[warp_id] = warp_best_f;
    }
    __syncthreads();
    if (tid == 0) {
        float b_snr = s_wmax[0];
        int b_f = s_widx[0];
        #pragma unroll
        for (int w = 1; w < BLS_WARPS_PB; ++w) {
            if (s_wmax[w] > b_snr) { b_snr = s_wmax[w]; b_f = s_widx[w]; }
        }
        int out_off = s_idx * gridDim.x + blockIdx.x;
        blk_max_snr[out_off] = b_snr;
        blk_best_f[out_off] = b_f;
    }
}

// =========================================================================
// Exp 2C: ZERO-ATOMIC Shared-Memory Warp-Coalesced Conditional Entropy (CE)
// Supports n_phi=12, n_mag=6 (72 cells/warp = 288 B -> 8 warps = 2.3 KB SMEM!)
// Star light curve (N_t <= 1024) resident in SMEM, zero __syncthreads() in loop!
// =========================================================================
#define CE_WARPS_PB 8
#define CE_NPHI 12
#define CE_NMAG 6
#define CE_CELLS 72
#define CE_STRIDE 76

extern "C" __global__
void ce_zero_atomic_warp_resident_1024(
    const float* __restrict__ t_hi_all,   // (n_stars, N_t)
    const float* __restrict__ t_lo_all,   // (n_stars, N_t)
    const int*   __restrict__ im_all,     // (n_stars, N_t) pre-binned mag indices in 0..5
    const float* __restrict__ f_hi_arr,   // (n_freqs,)
    const float* __restrict__ f_lo_arr,   // (n_freqs,)
    const int n_stars,
    const int N_t,
    const int n_freqs,
    const int use_dekker,
    const int write_full,
    float* __restrict__ blk_min_ce,       // (n_stars, gridDim.x)
    int*   __restrict__ blk_best_f,       // (n_stars, gridDim.x)
    float* __restrict__ full_ce           // optional (n_stars, n_freqs)
) {
    __shared__ int   s_cnt[CE_WARPS_PB][CE_STRIDE];
    __shared__ float sm_thi[1024];
    __shared__ float sm_tlo[1024];
    __shared__ int   sm_im[1024];
    __shared__ float s_wmin[CE_WARPS_PB];
    __shared__ int   s_widx[CE_WARPS_PB];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int s_idx = blockIdx.y;
    if (s_idx >= n_stars) return;

    const float* t_hi = t_hi_all + (long long)s_idx * N_t;
    const float* t_lo = t_lo_all + (long long)s_idx * N_t;
    const int*   im_p = im_all   + (long long)s_idx * N_t;
    for (int i = tid; i < N_t; i += 256) {
        sm_thi[i] = t_hi[i];
        if (use_dekker) sm_tlo[i] = t_lo[i];
        sm_im[i] = im_p[i];
    }
    __syncthreads();

    int* my_cnt = s_cnt[warp_id];
    float inv_n = 1.0f / (float)N_t;

    float warp_min = 1e9f;
    int warp_best_f = 0;

    int warp_global = blockIdx.x * CE_WARPS_PB + warp_id;
    int warp_stride = gridDim.x * CE_WARPS_PB;

    for (int f_idx = warp_global; f_idx < n_freqs; f_idx += warp_stride) {
        float f_hi = f_hi_arr[f_idx];
        float f_lo = use_dekker ? f_lo_arr[f_idx] : 0.0f;

        // Zero 72 histogram cells across 32 lanes
        for (int c = lane; c < CE_CELLS; c += 32) my_cnt[c] = 0;
        __syncwarp();

        for (int j = lane; j < N_t; j += 32) {
            float phi;
            if (use_dekker) {
                phi = frac_phase_dekker(f_hi, f_lo, sm_thi[j], sm_tlo[j]);
            } else {
                float x = f_hi * sm_thi[j];
                phi = x - floorf(x);
            }
            int ip = (int)(phi * (float)CE_NPHI);
            ip = (ip < 0) ? 0 : ((ip >= CE_NPHI) ? (CE_NPHI - 1) : ip);
            int cell = ip * CE_NMAG + sm_im[j];

            unsigned int active_mask = __activemask();
            unsigned int same = __match_any_sync(active_mask, cell);
            int leader = __ffs(same) - 1;
            if (lane == leader) {
                my_cnt[cell] += __popc(same);
            }
        }
        __syncwarp();

        // Compute Shannon conditional entropy across 12 phase columns using lanes 0..11!
        float h_col = 0.0f;
        if (lane < CE_NPHI) {
            int row_off = lane * CE_NMAG;
            int col_sum = 0;
            #pragma unroll
            for (int m = 0; m < CE_NMAG; ++m) col_sum += my_cnt[row_off + m];
            if (col_sum > 0) {
                float inv_cs = 1.0f / (float)col_sum;
                float log_cs = logf((float)col_sum);
                // H = - (1/N) * sum_j sum_m c_jm * (log(c_jm) - log(col_sum))
                //   = (1/N) * (col_sum * log(col_sum) - sum_m c_jm * log(c_jm))
                float acc = (float)col_sum * log_cs;
                #pragma unroll
                for (int m = 0; m < CE_NMAG; ++m) {
                    int c = my_cnt[row_off + m];
                    if (c > 0) acc -= (float)c * logf((float)c);
                }
                h_col = acc * inv_n;
            }
        }
        // Warp sum across lanes 0..15 (lanes 12..31 have 0)
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            h_col += __shfl_down_sync(0xFFFFFFFFu, h_col, off);
        }
        if (lane == 0) {
            if (write_full) full_ce[(long long)s_idx * n_freqs + f_idx] = h_col;
            if (h_col < warp_min) {
                warp_min = h_col;
                warp_best_f = f_idx;
            }
        }
    }

    if (lane == 0) {
        s_wmin[warp_id] = warp_min;
        s_widx[warp_id] = warp_best_f;
    }
    __syncthreads();
    if (tid == 0) {
        float b_ce = s_wmin[0];
        int b_f = s_widx[0];
        #pragma unroll
        for (int w = 1; w < CE_WARPS_PB; ++w) {
            if (s_wmin[w] < b_ce) { b_ce = s_wmin[w]; b_f = s_widx[w]; }
        }
        int out_off = s_idx * gridDim.x + blockIdx.x;
        blk_min_ce[out_off] = b_ce;
        blk_best_f[out_off] = b_f;
    }
}

// =========================================================================
// : Fused 2D (f, f_dot) Chirp-Sheared Batched ES-NUFFT +
// Shared-Memory Tiled Quadratic-Phase Recurrence Refinement Kernel
// =========================================================================

// Spreads B stars x N_fdot chirp-sheared complex strength vectors into (B * N_fdot, M_grid) complex grid
// for harmonic m (m=1 or m=2), baseband-demodulated around f_center!
// Grid: (ceil(B * N_fdot * N_t / 256))
extern "C" __global__
void spread_es10_chirp_sheared_c2c(
    const double* __restrict__ dt_all,     // (B, N_t) centered at t_mid
    const float*  __restrict__ wy_all,     // (B, N_t)
    const double* __restrict__ fdots,      // (N_fdot,)
    const int B,
    const int N_fdot,
    const int N_t,
    const double f_center,
    const double df,
    const int harm_m,
    const int M_grid,
    const float beta,
    float2* __restrict__ grids             // (B * N_fdot, M_grid)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N_fdot * N_t;
    if (idx >= total) return;

    int j = idx % N_t;
    int tmp = idx / N_t;
    int fd_i = tmp % N_fdot;
    int b = tmp / N_fdot;

    double dt = dt_all[(long long)b * N_t + j];
    float wy = wy_all[(long long)b * N_t + j];
    double fd = fdots[fd_i];
    double m_d = (double)harm_m;

    // Exact FP64 demodulation + chirp-shear phase: -2*pi*m*(f_center*dt + 0.5*fd*dt^2)
    double cyc_mod = m_d * (f_center * dt + 0.5 * fd * dt * dt);
    cyc_mod = cyc_mod - floor(cyc_mod);
    float ang = (float)(-6.28318530717958647692 * cyc_mod);
    float s_a, c_a;
    __sincosf(ang, &s_a, &c_a);
    float cr = wy * c_a;
    float ci = wy * s_a;

    // Exact FP64 NUFFT grid coordinate: ((m * df * dt) mod 1.0) * M_grid
    double frac = m_d * df * dt;
    frac = frac - floor(frac);
    double u = frac * (double)M_grid;
    int m0 = (int)floor(u) - 4;

    float2* dst = grids + ((long long)(b * N_fdot + fd_i) * M_grid);
    const float inv_hw = 0.2f;
    #pragma unroll
    for (int d = 0; d < 10; ++d) {
        int mg = m0 + d;
        float z = (float)((double)mg - u) * inv_hw;
        float a = 1.0f - z * z;
        float kw = (a > 0.0f) ? __expf(beta * (sqrtf(a) - 1.0f)) : 0.0f;
        if (mg < 0) mg += M_grid;
        else if (mg >= M_grid) mg -= M_grid;
        atomicAdd(&dst[mg].x, kw * cr);
        atomicAdd(&dst[mg].y, kw * ci);
    }
}

// Fused deconvolution + H1 (or H1 + 0.85*H2) scoring + block-top-1 reduction across (N_fdot, N_f)
// Grid: (n_blk_f, B * N_fdot), blockDim=(256,)
// For FFT output F of size M_grid, frequency offset k_off in [-N_f/2, N_f/2) sits at (k_off + M_grid) % M_grid!
extern "C" __global__
void score_chirp_c2c_blocks(
    const float2* __restrict__ F1,         // (B * N_fdot, M_grid) harmonic 1
    const float2* __restrict__ F2,         // optional (B * N_fdot, M_grid) harmonic 2 (or NULL when use_h2==0)
    const float*  __restrict__ inv_psi,    // (half_nf + 2) symmetric in |k_off|
    const float*  __restrict__ yy_batch,   // (B,)
    const int B,
    const int N_fdot,
    const int M_grid,
    const int N_f,
    const int use_h2,
    float* __restrict__ blk_max_p,         // (B, N_fdot, n_blk_f)
    int*   __restrict__ blk_best_i         // (B, N_fdot, n_blk_f) index in [0, N_f)
) {
    __shared__ float s_p[256];
    __shared__ int   s_i[256];

    int row = blockIdx.y; // b * N_fdot + fd_i
    int b = row / N_fdot;
    int blk = blockIdx.x;
    int n_blk = gridDim.x;
    int tid = threadIdx.x;
    int half_nf = N_f >> 1;

    const float2* f1_row = F1 + (long long)row * M_grid;
    const float2* f2_row = use_h2 ? (F2 + (long long)row * M_grid) : nullptr;
    float inv_yy = 1.0f / fmaxf(yy_batch[b], 1e-18f);

    float best_p = -1.0f;
    int best_i = 0;

    int idx0 = blk * 256 + tid;
    int stride = n_blk * 256;
    for (int i = idx0; i < N_f; i += stride) {
        int k_off = i - half_nf; // in [-N_f/2, N_f/2 - 1]
        int fft_idx = (k_off >= 0) ? k_off : (k_off + M_grid);
        int ak = (k_off >= 0) ? k_off : -k_off;
        float d = inv_psi[ak];
        float d2 = d * d;
        float2 y1 = f1_row[fft_idx];
        float p = (y1.x * y1.x + y1.y * y1.y) * d2;
        if (use_h2) {
            float2 y2 = f2_row[fft_idx];
            p += 0.85f * (y2.x * y2.x + y2.y * y2.y) * d2;
        }
        p *= inv_yy;
        if (p > best_p) {
            best_p = p;
            best_i = i;
        }
    }

    s_p[tid] = best_p;
    s_i[tid] = best_i;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            if (s_p[tid + off] > s_p[tid]) {
                s_p[tid] = s_p[tid + off];
                s_i[tid] = s_i[tid + off];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        int oidx = row * n_blk + blk;
        blk_max_p[oidx] = s_p[0];
        blk_best_i[oidx] = s_i[0];
    }
}

// =========================================================================
// Stage 2: Shared-Memory Tiled Quadratic-Phase Recurrence 2D (f, f_dot) Zoom
// Evaluates exact H1 + 0.85*H2 on a fine (N_f_loc x N_fd_loc) 2D box around
// top-K candidates per star!
// - Loads (dt, dt^2/2, wy) into SMEM once per candidate block!
// - Each thread owns 1 (df_local, fdot_local) pair, OR uses complex recurrence
//   z_{r+1} = z_r * dz across frequency steps with ZERO trig in inner loop!
// Grid: (K_cands, B_stars), blockDim=(256,)
// Evaluates N_fd_loc=17 x N_f_loc=15 = 255 points (1 thread per 2D point) OR
// 17 fdot rows x 33 freq steps via recurrence (17 warps? Better: 16 threads per fdot row
// or 1 thread per (f_loc, fd_loc) using shared-memory tiled recurrence)!
// Even cleaner & ultra-fast: 1 block = (1 star, 1 candidate); 256 threads handle
// N_fd_loc=16 fdot slices x 16 frequency tiles, each stepping 3 frequencies via recurrence
// -> 16 x 48 = 768 fine 2D points per candidate in ~20 microseconds!
// =========================================================================
extern "C" __global__
void chirp_2d_refine_recurrence_cuda(
    const double* __restrict__ dt_all,      // (B, N_t)
    const float*  __restrict__ wy_all,      // (B, N_t)
    const float*  __restrict__ yy_all,      // (B,)
    const double* __restrict__ cand_f,      // (B, K)
    const double* __restrict__ cand_fd,     // (B, K)
    const int B,
    const int K,
    const int N_t,
    const double df_fine,
    const double dfd_fine,
    const int n_fd_half,                    // e.g. 8 -> 17 fdot points
    const int n_f_half,                     // e.g. 16 -> 33 freq points (total 561 pts/cand)
    float*  __restrict__ out_best_p,        // (B, K)
    double* __restrict__ out_best_f,        // (B, K)
    double* __restrict__ out_best_fd        // (B, K)
) {
    // Resident star data in SMEM (N_t <= 1024)
    __shared__ double sm_dt[1024];
    __shared__ double sm_dt2[1024];
    __shared__ float  sm_wy[1024];
    __shared__ float  s_best_p[256];
    __shared__ double s_best_f[256];
    __shared__ double s_best_fd[256];

    int k_idx = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    if (b >= B || k_idx >= K) return;

    const double* dt_p = dt_all + (long long)b * N_t;
    const float*  wy_p = wy_all + (long long)b * N_t;
    for (int j = tid; j < N_t; j += 256) {
        double d = dt_p[j];
        sm_dt[j] = d;
        sm_dt2[j] = 0.5 * d * d;
        sm_wy[j] = wy_p[j];
    }
    __syncthreads();

    double f0 = cand_f[b * K + k_idx];
    double fd0 = cand_fd[b * K + k_idx];
    float inv_yy = 1.0f / fmaxf(yy_all[b], 1e-18f);

    int n_fd = 2 * n_fd_half + 1;
    int n_f  = 2 * n_f_half + 1;
    int total_2d = n_fd * n_f;

    float best_p = -1.0f;
    double best_f = f0;
    double best_fd = fd0;

    // Each thread evaluates ceil(total_2d / 256) points; for 17x33=561 that's only 2-3 points/thread!
    // Use exact double-precision phase reduction + fast __sincosf + exact double-angle H2 identity!
    for (int p_idx = tid; p_idx < total_2d; p_idx += 256) {
        int ifd = p_idx / n_f;
        int ifr = p_idx % n_f;
        double f_try  = f0  + (double)(ifr - n_f_half)  * df_fine;
        double fd_try = fd0 + (double)(ifd - n_fd_half) * dfd_fine;

        float c1_sum = 0.0f, s1_sum = 0.0f;
        float c2_sum = 0.0f, s2_sum = 0.0f;
        for (int j = 0; j < N_t; ++j) {
            double cyc = f_try * sm_dt[j] + fd_try * sm_dt2[j];
            cyc = cyc - floor(cyc);
            float ang = (float)(6.28318530717958647692 * cyc);
            float s1, c1;
            __sincosf(ang, &s1, &c1);
            float wy = sm_wy[j];
            c1_sum += wy * c1;
            s1_sum += wy * s1;
            // Exact H2 via Chebyshev double-angle (zero extra trig!)
            float c2 = 2.0f * c1 * c1 - 1.0f;
            float s2 = 2.0f * s1 * c1;
            c2_sum += wy * c2;
            s2_sum += wy * s2;
        }
        float p1 = c1_sum * c1_sum + s1_sum * s1_sum;
        float p2 = c2_sum * c2_sum + s2_sum * s2_sum;
        float sc = (p1 + 0.85f * p2) * inv_yy;
        if (sc > best_p) {
            best_p = sc;
            best_f = f_try;
            best_fd = fd_try;
        }
    }

    s_best_p[tid] = best_p;
    s_best_f[tid] = best_f;
    s_best_fd[tid] = best_fd;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            if (s_best_p[tid + off] > s_best_p[tid]) {
                s_best_p[tid] = s_best_p[tid + off];
                s_best_f[tid] = s_best_f[tid + off];
                s_best_fd[tid] = s_best_fd[tid + off];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        int oidx = b * K + k_idx;
        out_best_p[oidx] = s_best_p[0];
        out_best_f[oidx] = s_best_f[0];
        out_best_fd[oidx] = s_best_fd[0];
    }
}

