// Exact FP64 CUDA Batched 2D PSF-Convolved Sersic Fitter (1 block per galaxy, zero host round-trips)
// Compile with:
//   nvcc -O3 -arch=sm_89 --fmad=false --shared -Xcompiler -fPIC sersic_gpu.cu -o libsersic_gpu.so

#include "sersic_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>

using namespace sersic_batch;

namespace {

static constexpr int kBlockSize = 256;
static constexpr int kMaxPsfK = 21;
static constexpr int kMaxSvdRank = 6;

__device__ __forceinline__ int clamp_dev(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ __forceinline__ double warp_reduce_sum_fp64(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ double halfwarp_reduce_sum_fp64(double val) {
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);
    return val;
}

struct CoreLists {
    int n3, n2, n1;
    int t3_x[9], t3_y[9];
    int t2_x[16], t2_y[16];
    int t1_x[56], t1_y[56];
};

__device__ void build_core_lists(int cx, int cy, int H, int W, CoreLists &cl) {
    int n3 = 0, n2 = 0, n1 = 0;
    for (int dy = -4; dy <= 4; ++dy) {
        int y = cy + dy;
        if (y < 0 || y >= H) continue;
        int ady = (dy < 0) ? -dy : dy;
        for (int dx = -4; dx <= 4; ++dx) {
            int x = cx + dx;
            if (x < 0 || x >= W) continue;
            int adx = (dx < 0) ? -dx : dx;
            int d = (adx > ady) ? adx : ady;
            if (d <= 1) {
                cl.t3_x[n3] = x; cl.t3_y[n3] = y; ++n3;
            } else if (d == 2) {
                cl.t2_x[n2] = x; cl.t2_y[n2] = y; ++n2;
            } else {
                cl.t1_x[n1] = x; cl.t1_y[n1] = y; ++n1;
            }
        }
    }
    cl.n3 = n3;
    cl.n2 = n2;
    cl.n1 = n1;
}

__device__ void fill_unconv_model_block_fp64(
    const SersicPrecompFP64 &pr,
    int H, int W, int cx, int cy,
    const CoreLists &cl,
    double *plane0,
    double *s_red // size >= 8
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int HW = H * W;

    // 1. Outer pixels (d_cheb >= 5)
    for (int idx = tid; idx < HW; idx += kBlockSize) {
        int y = idx / W;
        int x = idx - y * W;
        int ady = (y >= cy) ? (y - cy) : (cy - y);
        int adx = (x >= cx) ? (x - cx) : (cx - x);
        if (ady <= 4 && adx <= 4) continue;
        plane0[idx] = eval_point_model_fp64(static_cast<double>(x), static_cast<double>(y), pr);
    }

    // 2. Tier 3: 16x16 = 256 sub-pixels per pixel (all 256 threads in lockstep)
    {
        const double inv16 = 1.0 / 16.0;
        const double ox = -0.5 + 0.5 * inv16 + static_cast<double>(tid & 15) * inv16;
        const double oy = -0.5 + 0.5 * inv16 + static_cast<double>(tid >> 4) * inv16;
        for (int i = 0; i < cl.n3; ++i) {
            int x = cl.t3_x[i];
            int y = cl.t3_y[i];
            double val = eval_point_model_fp64(static_cast<double>(x) + ox, static_cast<double>(y) + oy, pr);
            val = warp_reduce_sum_fp64(val);
            if (lane == 0) s_red[warp] = val;
            __syncthreads();
            if (tid == 0) {
                double tot = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                           + s_red[4] + s_red[5] + s_red[6] + s_red[7];
                plane0[y * W + x] = tot * (1.0 / 256.0);
            }
            __syncthreads();
        }
    }

    // 3. Tier 2: 8x8 = 64 sub-pixels per pixel (4 pixels per 256-thread wave)
    {
        const double inv8 = 1.0 / 8.0;
        const int grp = tid >> 6; // 0..3
        const int sub = tid & 63;
        const double ox = -0.5 + 0.5 * inv8 + static_cast<double>(sub & 7) * inv8;
        const double oy = -0.5 + 0.5 * inv8 + static_cast<double>(sub >> 3) * inv8;
        for (int base = 0; base < cl.n2; base += 4) {
            int idx_p = base + grp;
            double val = 0.0;
            if (idx_p < cl.n2) {
                val = eval_point_model_fp64(
                    static_cast<double>(cl.t2_x[idx_p]) + ox,
                    static_cast<double>(cl.t2_y[idx_p]) + oy, pr
                );
            }
            val = warp_reduce_sum_fp64(val);
            if (lane == 0) s_red[warp] = val;
            __syncthreads();
            if (tid < 4 && (base + tid) < cl.n2) {
                int idx_w = base + tid;
                double tot = s_red[2 * tid] + s_red[2 * tid + 1];
                plane0[cl.t2_y[idx_w] * W + cl.t2_x[idx_w]] = tot * (1.0 / 64.0);
            }
            __syncthreads();
        }
    }

    // 4. Tier 1: 4x4 = 16 sub-pixels per pixel (16 pixels per wave, half-warp reduction)
    {
        const double inv4 = 1.0 / 4.0;
        const int grp = tid >> 4; // 0..15
        const int sub = tid & 15;
        const double ox = -0.5 + 0.5 * inv4 + static_cast<double>(sub & 3) * inv4;
        const double oy = -0.5 + 0.5 * inv4 + static_cast<double>(sub >> 2) * inv4;
        for (int base = 0; base < cl.n1; base += 16) {
            int idx_p = base + grp;
            double val = 0.0;
            if (idx_p < cl.n1) {
                val = eval_point_model_fp64(
                    static_cast<double>(cl.t1_x[idx_p]) + ox,
                    static_cast<double>(cl.t1_y[idx_p]) + oy, pr
                );
            }
            val = halfwarp_reduce_sum_fp64(val);
            if (sub == 0 && idx_p < cl.n1) {
                plane0[cl.t1_y[idx_p] * W + cl.t1_x[idx_p]] = val * (1.0 / 16.0);
            }
        }
    }
    __syncthreads();
}

__device__ void fill_unconv_derivs_block_fp64(
    const SersicPrecompFP64 &pr,
    int H, int W, int cx, int cy,
    const CoreLists &cl,
    double *deriv_planes, // [7, HW]
    double *s_red         // size >= 8 * 7 = 56
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int HW = H * W;

    // 1. Outer pixels
    for (int idx = tid; idx < HW; idx += kBlockSize) {
        int y = idx / W;
        int x = idx - y * W;
        int ady = (y >= cy) ? (y - cy) : (cy - y);
        int adx = (x >= cx) ? (x - cx) : (cx - x);
        if (ady <= 4 && adx <= 4) continue;
        double dval[7];
        eval_point_derivs_fp64(static_cast<double>(x), static_cast<double>(y), pr, dval);
        #pragma unroll
        for (int k = 0; k < 7; ++k) deriv_planes[k * HW + idx] = dval[k];
    }

    // 2. Tier 3: 16x16
    {
        const double inv16 = 1.0 / 16.0;
        const double ox = -0.5 + 0.5 * inv16 + static_cast<double>(tid & 15) * inv16;
        const double oy = -0.5 + 0.5 * inv16 + static_cast<double>(tid >> 4) * inv16;
        for (int i = 0; i < cl.n3; ++i) {
            int x = cl.t3_x[i];
            int y = cl.t3_y[i];
            double dval[7];
            eval_point_derivs_fp64(static_cast<double>(x) + ox, static_cast<double>(y) + oy, pr, dval);
            #pragma unroll
            for (int k = 0; k < 7; ++k) {
                double s = warp_reduce_sum_fp64(dval[k]);
                if (lane == 0) s_red[k * 8 + warp] = s;
            }
            __syncthreads();
            if (tid < 7) {
                int k = tid;
                double tot = s_red[k * 8 + 0] + s_red[k * 8 + 1] + s_red[k * 8 + 2] + s_red[k * 8 + 3]
                           + s_red[k * 8 + 4] + s_red[k * 8 + 5] + s_red[k * 8 + 6] + s_red[k * 8 + 7];
                deriv_planes[k * HW + y * W + x] = tot * (1.0 / 256.0);
            }
            __syncthreads();
        }
    }

    // 3. Tier 2: 8x8 (4 pixels per wave)
    {
        const double inv8 = 1.0 / 8.0;
        const int grp = tid >> 6;
        const int sub = tid & 63;
        const double ox = -0.5 + 0.5 * inv8 + static_cast<double>(sub & 7) * inv8;
        const double oy = -0.5 + 0.5 * inv8 + static_cast<double>(sub >> 3) * inv8;
        for (int base = 0; base < cl.n2; base += 4) {
            int idx_p = base + grp;
            double dval[7] = {0, 0, 0, 0, 0, 0, 0};
            if (idx_p < cl.n2) {
                eval_point_derivs_fp64(
                    static_cast<double>(cl.t2_x[idx_p]) + ox,
                    static_cast<double>(cl.t2_y[idx_p]) + oy, pr, dval
                );
            }
            #pragma unroll
            for (int k = 0; k < 7; ++k) {
                double s = warp_reduce_sum_fp64(dval[k]);
                if (lane == 0) s_red[k * 8 + warp] = s;
            }
            __syncthreads();
            if (tid < 28) {
                int p_loc = tid / 7;
                int k = tid - p_loc * 7;
                int idx_w = base + p_loc;
                if (idx_w < cl.n2) {
                    double tot = s_red[k * 8 + 2 * p_loc] + s_red[k * 8 + 2 * p_loc + 1];
                    deriv_planes[k * HW + cl.t2_y[idx_w] * W + cl.t2_x[idx_w]] = tot * (1.0 / 64.0);
                }
            }
            __syncthreads();
        }
    }

    // 4. Tier 1: 4x4 (16 pixels per wave)
    {
        const double inv4 = 1.0 / 4.0;
        const int grp = tid >> 4;
        const int sub = tid & 15;
        const double ox = -0.5 + 0.5 * inv4 + static_cast<double>(sub & 3) * inv4;
        const double oy = -0.5 + 0.5 * inv4 + static_cast<double>(sub >> 2) * inv4;
        for (int base = 0; base < cl.n1; base += 16) {
            int idx_p = base + grp;
            double dval[7] = {0, 0, 0, 0, 0, 0, 0};
            if (idx_p < cl.n1) {
                eval_point_derivs_fp64(
                    static_cast<double>(cl.t1_x[idx_p]) + ox,
                    static_cast<double>(cl.t1_y[idx_p]) + oy, pr, dval
                );
            }
            #pragma unroll
            for (int k = 0; k < 7; ++k) {
                double s = halfwarp_reduce_sum_fp64(dval[k]);
                if (sub == 0 && idx_p < cl.n1) {
                    deriv_planes[k * HW + cl.t1_y[idx_p] * W + cl.t1_x[idx_p]] = s * (1.0 / 16.0);
                }
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ double convolve_smem_point_fp64(
    const double *s_tile,
    int tstride,
    int ty, int tx,
    const double *s_psf,
    int KH, int KW
) {
    double acc = 0.0;
    if (KH == 11 && KW == 11) {
        #pragma unroll
        for (int ky = 0; ky < 11; ++ky) {
            const double *sr = s_tile + (ty + ky) * tstride + tx;
            const double *kr = s_psf + ky * 11;
            #pragma unroll
            for (int kx = 0; kx < 11; ++kx) acc += sr[kx] * kr[kx];
        }
    } else if (KH == 15 && KW == 15) {
        #pragma unroll
        for (int ky = 0; ky < 15; ++ky) {
            const double *sr = s_tile + (ty + ky) * tstride + tx;
            const double *kr = s_psf + ky * 15;
            #pragma unroll
            for (int kx = 0; kx < 15; ++kx) acc += sr[kx] * kr[kx];
        }
    } else {
        for (int ky = 0; ky < KH; ++ky) {
            const double *sr = s_tile + (ty + ky) * tstride + tx;
            const double *kr = s_psf + ky * KW;
            for (int kx = 0; kx < KW; ++kx) acc += sr[kx] * kr[kx];
        }
    }
    return acc;
}

__device__ __forceinline__ double convolve_smem_tile_fp64(
    const double *s_tile,
    int th, int tstride,
    int ty, int tx,
    const double *s_psf, int KH, int KW,
    const double *s_u, const double *s_v, int svd_rank,
    double *s_horiz // size >= th * 17
) {
    if (svd_rank > 0) {
        const int tid = threadIdx.x;
        const int h_elems = th * 16;
        double acc = 0.0;
        for (int m = 0; m < svd_rank; ++m) {
            const double *vm = s_v + m * KW;
            const double *um = s_u + m * KH;
            for (int idx = tid; idx < h_elems; idx += kBlockSize) {
                int ly = idx >> 4;
                int lx = idx & 15;
                const double *sr = s_tile + ly * tstride + lx;
                double hs = 0.0;
                if (KW == 11) {
                    #pragma unroll
                    for (int kx = 0; kx < 11; ++kx) hs += sr[kx] * vm[kx];
                } else if (KW == 15) {
                    #pragma unroll
                    for (int kx = 0; kx < 15; ++kx) hs += sr[kx] * vm[kx];
                } else {
                    for (int kx = 0; kx < KW; ++kx) hs += sr[kx] * vm[kx];
                }
                s_horiz[ly * 17 + lx] = hs;
            }
            __syncthreads();
            double vs = 0.0;
            if (KH == 11) {
                #pragma unroll
                for (int ky = 0; ky < 11; ++ky) vs += s_horiz[(ty + ky) * 17 + tx] * um[ky];
            } else if (KH == 15) {
                #pragma unroll
                for (int ky = 0; ky < 15; ++ky) vs += s_horiz[(ty + ky) * 17 + tx] * um[ky];
            } else {
                for (int ky = 0; ky < KH; ++ky) vs += s_horiz[(ty + ky) * 17 + tx] * um[ky];
            }
            acc += vs;
            if (m + 1 < svd_rank) __syncthreads();
        }
        return acc;
    }
    return convolve_smem_point_fp64(s_tile, tstride, ty, tx, s_psf, KH, KW);
}

__device__ double eval_chi2_and_res_block_fp64(
    const double *plane0,
    int H, int W,
    const double *s_psf, int KH, int KW,
    const double *s_u, const double *s_v, int svd_rank,
    const double *image, const double *inv_var,
    double *res_buf,
    double *s_tile,
    double *s_horiz,
    double *s_red
) {
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int ry = KH >> 1;
    const int rx = KW >> 1;
    const int th = 16 + 2 * ry;
    const int tw = 16 + 2 * rx;
    const int tstride = tw | 1;
    const int tile_elems = th * tw;

    double chi2_loc = 0.0;

    for (int ty0 = 0; ty0 < H; ty0 += 16) {
        for (int tx0 = 0; tx0 < W; tx0 += 16) {
            for (int idx = tid; idx < tile_elems; idx += kBlockSize) {
                int ly = idx / tw;
                int lx = idx - ly * tw;
                int gy = ty0 + ly - ry;
                int gx = tx0 + lx - rx;
                s_tile[ly * tstride + lx] = (gy >= 0 && gy < H && gx >= 0 && gx < W)
                    ? plane0[gy * W + gx] : 0.0;
            }
            __syncthreads();

            double m = convolve_smem_tile_fp64(s_tile, th, tstride, ty, tx, s_psf, KH, KW, s_u, s_v, svd_rank, s_horiz);
            int gy = ty0 + ty;
            int gx = tx0 + tx;
            if (gy < H && gx < W) {
                int gidx = gy * W + gx;
                double r = m - image[gidx];
                res_buf[gidx] = r;
                double w = inv_var[gidx];
                if (w > 0.0) chi2_loc += w * r * r;
            }
            __syncthreads();
        }
    }

    double wsum = warp_reduce_sum_fp64(chi2_loc);
    if (lane == 0) s_red[warp] = wsum;
    __syncthreads();
    if (tid == 0) {
        s_red[0] = s_red[0] + s_red[1] + s_red[2] + s_red[3]
                 + s_red[4] + s_red[5] + s_red[6] + s_red[7];
    }
    __syncthreads();
    return s_red[0];
}

__device__ void accumulate_normal_eqs_block_fp64(
    const double *deriv_planes, // [7, HW]
    int H, int W,
    const double *s_psf, int KH, int KW,
    const double *s_u, const double *s_v, int svd_rank,
    const double *inv_var, const double *res_buf,
    double *s_tile,
    double *s_horiz,
    double *s_red, // size >= 35 * 8 = 280
    double *s_g,   // [7] in shared memory
    double *s_H    // [28] in shared memory
) {
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int HW = H * W;

    const int ry = KH >> 1;
    const int rx = KW >> 1;
    const int th = 16 + 2 * ry;
    const int tw = 16 + 2 * rx;
    const int tstride = tw | 1;
    const int tile_elems = th * tw;

    double g_loc[7] = {0, 0, 0, 0, 0, 0, 0};
    double H_loc[28];
    #pragma unroll
    for (int i = 0; i < 28; ++i) H_loc[i] = 0.0;

    for (int ty0 = 0; ty0 < H; ty0 += 16) {
        for (int tx0 = 0; tx0 < W; tx0 += 16) {
            int gy = ty0 + ty;
            int gx = tx0 + tx;
            bool in_bounds = (gy < H && gx < W);
            double w = 0.0, r = 0.0;
            if (in_bounds) {
                int gidx = gy * W + gx;
                w = inv_var[gidx];
                r = res_buf[gidx];
            }
            double cj[7];
            #pragma unroll
            for (int k = 0; k < 7; ++k) {
                const double *pk = deriv_planes + k * HW;
                for (int idx = tid; idx < tile_elems; idx += kBlockSize) {
                    int ly = idx / tw;
                    int lx = idx - ly * tw;
                    int sy = ty0 + ly - ry;
                    int sx = tx0 + lx - rx;
                    s_tile[ly * tstride + lx] = (sy >= 0 && sy < H && sx >= 0 && sx < W)
                        ? pk[sy * W + sx] : 0.0;
                }
                __syncthreads();
                double cv = convolve_smem_tile_fp64(s_tile, th, tstride, ty, tx, s_psf, KH, KW, s_u, s_v, svd_rank, s_horiz);
                cj[k] = (in_bounds && w > 0.0) ? cv : 0.0;
                __syncthreads();
            }

            if (in_bounds && w > 0.0) {
                int hidx = 0;
                #pragma unroll
                for (int a = 0; a < 7; ++a) {
                    double wa = w * cj[a];
                    g_loc[a] += wa * r;
                    #pragma unroll
                    for (int b = a; b < 7; ++b) {
                        H_loc[hidx++] += wa * cj[b];
                    }
                }
            }
        }
    }

    // Reduce 7 + 28 = 35 accumulators across 8 warps
    #pragma unroll
    for (int a = 0; a < 7; ++a) {
        double v = warp_reduce_sum_fp64(g_loc[a]);
        if (lane == 0) s_red[a * 8 + warp] = v;
    }
    #pragma unroll
    for (int h = 0; h < 28; ++h) {
        double v = warp_reduce_sum_fp64(H_loc[h]);
        if (lane == 0) s_red[(7 + h) * 8 + warp] = v;
    }
    __syncthreads();

    if (tid < 35) {
        const double *row = s_red + tid * 8;
        double tot = row[0] + row[1] + row[2] + row[3] + row[4] + row[5] + row[6] + row[7];
        if (tid < 7) s_g[tid] = tot;
        else s_H[tid - 7] = tot;
    }
    __syncthreads();
}

struct LMSharedStateFP64 {
    CoreLists cl;
    SersicPrecompFP64 pr;
    double p[7], p_trial[7], lo[7], hi[7];
    double g[7], H[28];
    double chi2, lambda, nu;
    int status, iter, gal_idx;
    int action; // 0 = eval trial, 1 = accepted+recompute derivs, 2 = done
};

__global__ void sersic_fit_persistent_kernel_fp64(
    int N, int H, int W,
    const double *__restrict__ images,
    const double *__restrict__ inv_vars,
    const double *__restrict__ p_inits,
    const double *__restrict__ k_flip, int KH, int KW,
    const double *__restrict__ psf_u,
    const double *__restrict__ psf_v,
    int svd_rank,
    int max_iter, double ftol, double xtol, double gtol,
    double *__restrict__ workspace, // [gridDim.x, 10 * HW]
    int *__restrict__ next_gal,
    double *__restrict__ p_outs,
    double *__restrict__ chi2_outs,
    int *__restrict__ status_outs,
    int *__restrict__ iters_outs
) {
    extern __shared__ double smem[];
    const int tid = threadIdx.x;
    const int HW = H * W;

    const int ry = KH >> 1;
    const int rx = KW >> 1;
    const int th = 16 + 2 * ry;
    const int tstride = (16 + 2 * rx) | 1;
    const int psf_elems = KH * KW;
    const int psf_pad = (psf_elems + 7) & ~7;
    const int uv_pad = (kMaxSvdRank * kMaxPsfK + 7) & ~7;
    double *s_psf = smem;
    double *s_u = s_psf + psf_pad;
    double *s_v = s_u + uv_pad;
    double *s_red = s_v + uv_pad;
    double *s_tile = s_red + 280;
    double *s_horiz = s_tile + th * tstride;

    __shared__ LMSharedStateFP64 st;

    for (int i = tid; i < psf_elems; i += kBlockSize) s_psf[i] = k_flip[i];
    if (svd_rank > 0) {
        for (int i = tid; i < svd_rank * KH; i += kBlockSize) s_u[i] = psf_u[i];
        for (int i = tid; i < svd_rank * KW; i += kBlockSize) s_v[i] = psf_v[i];
    }
    __syncthreads();

    double *my_ws = workspace + static_cast<size_t>(blockIdx.x) * (10 * static_cast<size_t>(HW));
    double *plane0 = my_ws;
    double *deriv_planes = my_ws + HW;          // 7 * HW
    double *res_buf = my_ws + 8 * HW;
    double *res_trial = my_ws + 9 * HW;

    while (true) {
        if (tid == 0) {
            st.gal_idx = atomicAdd(next_gal, 1);
        }
        __syncthreads();
        const int gal = st.gal_idx;
        if (gal >= N) break;

        const double *img = images + static_cast<size_t>(gal) * HW;
        const double *wgt = inv_vars + static_cast<size_t>(gal) * HW;
        const double *pin = p_inits + static_cast<size_t>(gal) * 7;

        if (tid == 0) {
            set_bounds_fp64(pin, H, W, st.lo, st.hi);
            for (int i = 0; i < 7; ++i) {
                st.p[i] = fmin(st.hi[i], fmax(st.lo[i], pin[i]));
            }
            int cx = clamp_dev(static_cast<int>(llround(pin[0])), 0, W - 1);
            int cy = clamp_dev(static_cast<int>(llround(pin[1])), 0, H - 1);
            build_core_lists(cx, cy, H, W, st.cl);
            st.pr = make_precomp_fp64(st.p);
            st.lambda = 1e-3;
            st.nu = 2.0;
            st.status = 0;
            st.iter = 0;
        }
        __syncthreads();

        const int cx = clamp_dev(static_cast<int>(llround(pin[0])), 0, W - 1);
        const int cy = clamp_dev(static_cast<int>(llround(pin[1])), 0, H - 1);

        // Initial model, chi2, derivatives, normal equations
        fill_unconv_model_block_fp64(st.pr, H, W, cx, cy, st.cl, plane0, s_red);
        double chi2_init = eval_chi2_and_res_block_fp64(
            plane0, H, W, s_psf, KH, KW, s_u, s_v, svd_rank, img, wgt, res_buf, s_tile, s_horiz, s_red
        );
        if (tid == 0) st.chi2 = chi2_init;
        __syncthreads();

        fill_unconv_derivs_block_fp64(st.pr, H, W, cx, cy, st.cl, deriv_planes, s_red);
        accumulate_normal_eqs_block_fp64(
            deriv_planes, H, W, s_psf, KH, KW, s_u, s_v, svd_rank, wgt, res_buf, s_tile, s_horiz, s_red, st.g, st.H
        );

        for (int iter = 0; iter < max_iter; ++iter) {
            bool accepted_iter = false;
            for (int inner = 0; inner < 30; ++inner) {
                if (tid == 0) {
                    st.action = 0;
                    double dp[7];
                    double g_norm = 0.0;
                    bool chol_ok = lm_compute_step_fp64(st.H, st.g, st.p, st.lo, st.hi, st.lambda, dp, g_norm);
                    double cos_max = g_norm / sqrt(fmax(st.chi2, 1e-30));
                    if (inner == 0 && cos_max <= gtol) {
                        st.status = 1;
                        st.action = 2;
                    } else if (!chol_ok) {
                        st.lambda = fmin(1e12, st.lambda * 4.0);
                        if (st.lambda >= 1e12) {
                            st.status = (cos_max <= 1e-7) ? 4 : -1;
                            st.action = 2;
                        } else {
                            st.action = 3; // retry inner
                        }
                    } else {
                        double step_rel = 0.0;
                        for (int i = 0; i < 7; ++i) {
                            double pt;
                            if (i == 2 || i == 3 || i == 4) {
                                double dz = fmax(-3.0, fmin(3.0, dp[i] / st.p[i]));
                                pt = st.p[i] * exp(dz);
                            } else if (i == 0 || i == 1) {
                                double dxy = fmax(-2.0, fmin(2.0, dp[i]));
                                pt = st.p[i] + dxy;
                            } else {
                                pt = st.p[i] + dp[i];
                            }
                            st.p_trial[i] = fmin(st.hi[i], fmax(st.lo[i], pt));
                            double adp = st.p_trial[i] - st.p[i];
                            double sr = fabs(adp) / fmax(fabs(st.p[i]), 1.0);
                            if (sr > step_rel) step_rel = sr;
                        }
                        if (step_rel == 0.0) {
                            st.status = (cos_max <= 1e-7) ? 4 : -1;
                            st.action = 2;
                        } else {
                            st.pr = make_precomp_fp64(st.p_trial);
                            st.action = 0; // evaluate trial
                        }
                    }
                }
                __syncthreads();

                if (st.action == 2) break;
                if (st.action == 3) continue;

                // Evaluate trial model ONLY (1/8th cost!)
                fill_unconv_model_block_fp64(st.pr, H, W, cx, cy, st.cl, plane0, s_red);
                double chi2_trial = eval_chi2_and_res_block_fp64(
                    plane0, H, W, s_psf, KH, KW, s_u, s_v, svd_rank, img, wgt, res_trial, s_tile, s_horiz, s_red
                );

                if (tid == 0) {
                    double actual_dp[7], eff_dp[7];
                    double step_rel = 0.0;
                    for (int i = 0; i < 7; ++i) {
                        actual_dp[i] = st.p_trial[i] - st.p[i];
                        eff_dp[i] = (i == 2 || i == 3 || i == 4) ? (st.p[i] * log(st.p_trial[i] / st.p[i])) : actual_dp[i];
                        double sr = fabs(actual_dp[i]) / fmax(fabs(st.p[i]), 1.0);
                        if (sr > step_rel) step_rel = sr;
                    }
                    double g_dp = 0.0, dp_H_dp = 0.0;
                    int idx = 0;
                    for (int a = 0; a < 7; ++a) {
                        g_dp += st.g[a] * eff_dp[a];
                        dp_H_dp += st.H[idx++] * eff_dp[a] * eff_dp[a];
                        for (int b = a + 1; b < 7; ++b) {
                            dp_H_dp += 2.0 * st.H[idx++] * eff_dp[a] * eff_dp[b];
                        }
                    }
                    double pred = -(2.0 * g_dp + dp_H_dp);
                    double act = st.chi2 - chi2_trial;
                    if (isfinite(chi2_trial) && act > 0.0) {
                        for (int i = 0; i < 7; ++i) st.p[i] = st.p_trial[i];
                        st.chi2 = chi2_trial;
                        double rho = (pred > 1e-30) ? (act / pred) : 1.0;
                        if (rho > 0.75) st.lambda = fmax(1e-12, st.lambda * 0.2);
                        else if (rho > 0.25) st.lambda = fmax(1e-12, st.lambda / 3.0);
                        else if (rho > 0.05) st.lambda = fmax(1e-12, st.lambda * 0.8);
                        else st.lambda = fmin(1e12, st.lambda * 2.0);
                        if (step_rel <= xtol && st.lambda < 1e4) {
                            st.status = 2;
                            st.action = 2;
                        } else if (act <= ftol * fmax(st.chi2, 1e-30) && fabs(pred) <= ftol * fmax(st.chi2, 1e-30)
                                   && rho > 0.0 && step_rel <= 1e-9) {
                            st.status = 3;
                            st.action = 2;
                        } else {
                            st.action = 1; // accepted, swap res_buf and recompute derivs
                        }
                    } else {
                        st.lambda = fmin(1e12, st.lambda * 4.0);
                        if (st.lambda >= 1e12) {
                            double g_norm = 0.0;
                            int hidx = 0;
                            for (int i = 0; i < 7; ++i) {
                                double hii = st.H[hidx];
                                hidx += (7 - i);
                                double sc = (hii > 1e-30) ? sqrt(hii) : 1.0;
                                bool at_lo = (st.p[i] <= st.lo[i] + 1e-14) && (st.g[i] > 0.0);
                                bool at_hi = (st.p[i] >= st.hi[i] - 1e-14) && (st.g[i] < 0.0);
                                if (!at_lo && !at_hi && hii > 1e-30) {
                                    double gn = fabs(st.g[i]) / sc;
                                    if (gn > g_norm) g_norm = gn;
                                }
                            }
                            double cos_max = g_norm / sqrt(fmax(st.chi2, 1e-30));
                            st.status = (cos_max <= 1e-7 || step_rel <= 1e-9) ? 4 : -1;
                            st.action = 2;
                        } else {
                            st.action = 3;
                        }
                    }
                }
                __syncthreads();

                if (st.action == 2) break;
                if (st.action == 1) {
                    // Swap pointers res_buf <-> res_trial (O(1), zero copy!)
                    double *tmp = res_buf;
                    res_buf = res_trial;
                    res_trial = tmp;
                    accepted_iter = true;
                    fill_unconv_derivs_block_fp64(st.pr, H, W, cx, cy, st.cl, deriv_planes, s_red);
                    accumulate_normal_eqs_block_fp64(
                        deriv_planes, H, W, s_psf, KH, KW, s_u, s_v, svd_rank, wgt, res_buf, s_tile, s_horiz, s_red, st.g, st.H
                    );
                    break;
                }
            }
            if (tid == 0) st.iter = iter + (st.status == 0 ? 1 : 0);
            __syncthreads();
            if (st.status != 0 || !accepted_iter) break;
        }

        if (tid == 0) {
            double *po = p_outs + static_cast<size_t>(gal) * 7;
            for (int i = 0; i < 6; ++i) po[i] = st.p[i];
            po[6] = wrap_pi_fp64(st.p[6]);
            chi2_outs[gal] = st.chi2;
            status_outs[gal] = st.status;
            iters_outs[gal] = st.iter;
        }
        __syncthreads();
    }
}

// Kernel to export exact unconvolved & convolved model + 7 Jacobian planes [8, H, W] for parity
__global__ void sersic_eval_planes_kernel_fp64(
    const double *__restrict__ p_in,
    int H, int W, int cx, int cy,
    const double *__restrict__ k_flip, int KH, int KW,
    const double *__restrict__ psf_u,
    const double *__restrict__ psf_v,
    int svd_rank,
    double *__restrict__ unconv_out, // [8, HW]
    double *__restrict__ conv_out    // [8, HW]
) {
    extern __shared__ double smem[];
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int HW = H * W;

    const int ry = KH >> 1;
    const int rx = KW >> 1;
    const int th = 16 + 2 * ry;
    const int tw = 16 + 2 * rx;
    const int tstride = tw | 1;
    const int tile_elems = th * tw;

    const int psf_elems = KH * KW;
    const int psf_pad = (psf_elems + 7) & ~7;
    const int uv_pad = (kMaxSvdRank * kMaxPsfK + 7) & ~7;
    double *s_psf = smem;
    double *s_u = s_psf + psf_pad;
    double *s_v = s_u + uv_pad;
    double *s_red = s_v + uv_pad;
    double *s_tile = s_red + 280;
    double *s_horiz = s_tile + th * tstride;

    __shared__ CoreLists cl;
    __shared__ SersicPrecompFP64 pr;

    for (int i = tid; i < psf_elems; i += kBlockSize) s_psf[i] = k_flip[i];
    if (svd_rank > 0) {
        for (int i = tid; i < svd_rank * KH; i += kBlockSize) s_u[i] = psf_u[i];
        for (int i = tid; i < svd_rank * KW; i += kBlockSize) s_v[i] = psf_v[i];
    }
    if (tid == 0) {
        double p[7];
        for (int i = 0; i < 7; ++i) p[i] = p_in[i];
        pr = make_precomp_fp64(p);
        build_core_lists(cx, cy, H, W, cl);
    }
    __syncthreads();

    fill_unconv_model_block_fp64(pr, H, W, cx, cy, cl, unconv_out, s_red);
    fill_unconv_derivs_block_fp64(pr, H, W, cx, cy, cl, unconv_out + HW, s_red);

    for (int k = 0; k < 8; ++k) {
        const double *src = unconv_out + k * HW;
        double *dst = conv_out + k * HW;
        for (int ty0 = 0; ty0 < H; ty0 += 16) {
            for (int tx0 = 0; tx0 < W; tx0 += 16) {
                for (int idx = tid; idx < tile_elems; idx += kBlockSize) {
                    int ly = idx / tw;
                    int lx = idx - ly * tw;
                    int sy = ty0 + ly - ry;
                    int sx = tx0 + lx - rx;
                    s_tile[ly * tstride + lx] = (sy >= 0 && sy < H && sx >= 0 && sx < W)
                        ? src[sy * W + sx] : 0.0;
                }
                __syncthreads();
                double cv = convolve_smem_tile_fp64(s_tile, th, tstride, ty, tx, s_psf, KH, KW, s_u, s_v, svd_rank, s_horiz);
                int gy = ty0 + ty;
                int gx = tx0 + tx;
                if (gy < H && gx < W) dst[gy * W + gx] = cv;
                __syncthreads();
            }
        }
    }
}

// =========================================================================
// Persistent device buffer cache (avoids repeated cudaMalloc overhead across warm calls while keeping full H2D+D2H transfers per call)
struct GpuBufPool {
    double *d_images = nullptr, *d_inv_vars = nullptr, *d_p_inits = nullptr;
    double *d_k_flip = nullptr, *d_u = nullptr, *d_v = nullptr, *d_ws = nullptr, *d_p_outs = nullptr, *d_chi2 = nullptr;
    int *d_status = nullptr, *d_iters = nullptr, *d_next = nullptr;
    size_t cap_img = 0, cap_n = 0, cap_k = 0, cap_ws = 0;

    int num_sms = 0;

    void ensure_fp64(size_t img_elems, size_t N, size_t k_elems, size_t ws_elems) {
        if (num_sms == 0) {
            cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
            if (num_sms <= 0) num_sms = 58;
        }
        if (img_elems > cap_img) {
            if (d_images) cudaFree(d_images);
            if (d_inv_vars) cudaFree(d_inv_vars);
            cudaMalloc(&d_images, img_elems * sizeof(double));
            cudaMalloc(&d_inv_vars, img_elems * sizeof(double));
            cap_img = img_elems;
        }
        if (N > cap_n) {
            if (d_p_inits) cudaFree(d_p_inits);
            if (d_p_outs) cudaFree(d_p_outs);
            if (d_chi2) cudaFree(d_chi2);
            if (d_status) cudaFree(d_status);
            if (d_iters) cudaFree(d_iters);
            cudaMalloc(&d_p_inits, N * 7 * sizeof(double));
            cudaMalloc(&d_p_outs, N * 7 * sizeof(double));
            cudaMalloc(&d_chi2, N * sizeof(double));
            cudaMalloc(&d_status, N * sizeof(int));
            cudaMalloc(&d_iters, N * sizeof(int));
            cap_n = N;
        }
        if (k_elems > cap_k) {
            if (d_k_flip) cudaFree(d_k_flip);
            cudaMalloc(&d_k_flip, k_elems * sizeof(double));
            cap_k = k_elems;
        }
        if (!d_u) cudaMalloc(&d_u, kMaxSvdRank * kMaxPsfK * sizeof(double));
        if (!d_v) cudaMalloc(&d_v, kMaxSvdRank * kMaxPsfK * sizeof(double));
        if (ws_elems > cap_ws) {
            if (d_ws) cudaFree(d_ws);
            cudaMalloc(&d_ws, ws_elems * sizeof(double));
            cap_ws = ws_elems;
        }
        if (!d_next) cudaMalloc(&d_next, sizeof(int));
    }

};

static GpuBufPool g_pool;
static std::mutex g_mtx;

} // namespace

extern "C" {

int sersic_eval_planes_gpu(
    const double *p_in,
    int H, int W, int cx, int cy,
    const double *psf, int KH, int KW,
    double *unconv_out,
    double *conv_out
) {
    const size_t HW = static_cast<size_t>(H) * W;
    const size_t k_elems = static_cast<size_t>(KH) * KW;
    double k_flip[kMaxPsfK * kMaxPsfK];
    double h_u[kMaxSvdRank * kMaxPsfK];
    double h_v[kMaxSvdRank * kMaxPsfK];
    if (KH > kMaxPsfK || KW > kMaxPsfK) return -1;
    for (int ky = 0; ky < KH; ++ky)
        for (int kx = 0; kx < KW; ++kx)
            k_flip[ky * KW + kx] = psf[(KH - 1 - ky) * KW + (KW - 1 - kx)];
    int svd_rank = psf_exact_svd_host(k_flip, KH, KW, h_u, h_v, kMaxSvdRank);

    double *d_p = nullptr, *d_k = nullptr, *d_pu = nullptr, *d_pv = nullptr, *d_u = nullptr, *d_c = nullptr;
    cudaMalloc(&d_p, 7 * sizeof(double));
    cudaMalloc(&d_k, k_elems * sizeof(double));
    cudaMalloc(&d_pu, kMaxSvdRank * kMaxPsfK * sizeof(double));
    cudaMalloc(&d_pv, kMaxSvdRank * kMaxPsfK * sizeof(double));
    cudaMalloc(&d_u, 8 * HW * sizeof(double));
    cudaMalloc(&d_c, 8 * HW * sizeof(double));
    cudaMemcpy(d_p, p_in, 7 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k_flip, k_elems * sizeof(double), cudaMemcpyHostToDevice);
    if (svd_rank > 0) {
        cudaMemcpy(d_pu, h_u, svd_rank * KH * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pv, h_v, svd_rank * KW * sizeof(double), cudaMemcpyHostToDevice);
    }

    const int ry = KH >> 1, rx = KW >> 1;
    const int th = 16 + 2 * ry;
    const int psf_pad = (static_cast<int>(k_elems) + 7) & ~7;
    const int uv_pad = (kMaxSvdRank * kMaxPsfK + 7) & ~7;
    const int tile_elems = th * ((16 + 2 * rx) | 1);
    const int horiz_elems = th * 17;
    const size_t smem_bytes = static_cast<size_t>(psf_pad + 2 * uv_pad + 280 + tile_elems + horiz_elems) * sizeof(double);

    sersic_eval_planes_kernel_fp64<<<1, kBlockSize, smem_bytes>>>(
        d_p, H, W, cx, cy, d_k, KH, KW, d_pu, d_pv, svd_rank, d_u, d_c
    );
    cudaError_t err = cudaDeviceSynchronize();
    if (err == cudaSuccess) {
        cudaMemcpy(unconv_out, d_u, 8 * HW * sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(conv_out, d_c, 8 * HW * sizeof(double), cudaMemcpyDeviceToHost);
    }
    cudaFree(d_p); cudaFree(d_k); cudaFree(d_pu); cudaFree(d_pv); cudaFree(d_u); cudaFree(d_c);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

int sersic_fit_batch_gpu(
    int N, int H, int W,
    const double *images,
    const double *inv_vars,
    const double *p_inits,
    const double *psf, int KH, int KW,
    int max_iter, double ftol, double xtol, double gtol,
    double *p_outs,
    double *chi2_outs,
    int *status_outs,
    int *iters_outs
) {
    if (KH > kMaxPsfK || KW > kMaxPsfK) return -1;
    std::lock_guard<std::mutex> lk(g_mtx);

    const size_t HW = static_cast<size_t>(H) * W;
    const size_t img_elems = static_cast<size_t>(N) * HW;
    const size_t k_elems = static_cast<size_t>(KH) * KW;

    double k_flip[kMaxPsfK * kMaxPsfK];
    double h_u[kMaxSvdRank * kMaxPsfK];
    double h_v[kMaxSvdRank * kMaxPsfK];
    for (int ky = 0; ky < KH; ++ky)
        for (int kx = 0; kx < KW; ++kx)
            k_flip[ky * KW + kx] = psf[(KH - 1 - ky) * KW + (KW - 1 - kx)];
    int svd_rank = psf_exact_svd_host(k_flip, KH, KW, h_u, h_v, kMaxSvdRank);

    if (g_pool.num_sms == 0) {
        cudaDeviceGetAttribute(&g_pool.num_sms, cudaDevAttrMultiProcessorCount, 0);
        if (g_pool.num_sms <= 0) g_pool.num_sms = 58;
    }
    int max_blocks = (HW <= 4096) ? (g_pool.num_sms * 3) : (g_pool.num_sms * 2);
    int grid = std::min(N, max_blocks);
    const size_t ws_elems = static_cast<size_t>(grid) * 10 * HW;

    g_pool.ensure_fp64(img_elems, static_cast<size_t>(N), k_elems, ws_elems);

    cudaMemcpy(g_pool.d_images, images, img_elems * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(g_pool.d_inv_vars, inv_vars, img_elems * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(g_pool.d_p_inits, p_inits, static_cast<size_t>(N) * 7 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(g_pool.d_k_flip, k_flip, k_elems * sizeof(double), cudaMemcpyHostToDevice);
    if (svd_rank > 0) {
        cudaMemcpy(g_pool.d_u, h_u, svd_rank * KH * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(g_pool.d_v, h_v, svd_rank * KW * sizeof(double), cudaMemcpyHostToDevice);
    }
    cudaMemset(g_pool.d_next, 0, sizeof(int));

    const int ry = KH >> 1, rx = KW >> 1;
    const int th = 16 + 2 * ry;
    const int psf_pad = (static_cast<int>(k_elems) + 7) & ~7;
    const int uv_pad = (kMaxSvdRank * kMaxPsfK + 7) & ~7;
    const int tile_elems = th * ((16 + 2 * rx) | 1);
    const int horiz_elems = th * 17;
    const size_t smem_bytes = static_cast<size_t>(psf_pad + 2 * uv_pad + 280 + tile_elems + horiz_elems) * sizeof(double);

    sersic_fit_persistent_kernel_fp64<<<grid, kBlockSize, smem_bytes>>>(
        N, H, W,
        g_pool.d_images, g_pool.d_inv_vars, g_pool.d_p_inits,
        g_pool.d_k_flip, KH, KW, g_pool.d_u, g_pool.d_v, svd_rank,
        max_iter, ftol, xtol, gtol,
        g_pool.d_ws, g_pool.d_next,
        g_pool.d_p_outs, g_pool.d_chi2, g_pool.d_status, g_pool.d_iters
    );
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return static_cast<int>(err);

    cudaMemcpy(p_outs, g_pool.d_p_outs, static_cast<size_t>(N) * 7 * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(chi2_outs, g_pool.d_chi2, static_cast<size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(status_outs, g_pool.d_status, static_cast<size_t>(N) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(iters_outs, g_pool.d_iters, static_cast<size_t>(N) * sizeof(int), cudaMemcpyDeviceToHost);
    return 0;
}

} // extern "C"
