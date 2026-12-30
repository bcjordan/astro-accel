from __future__ import annotations

import math
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch

from .image_reference import trimmed_mean_snr_scale

_CUDA_SRC = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// Branchless register update for k=2 trimmed mean (tracks sum, max1, max2, min1, min2)
__device__ __forceinline__ void trim2_update(
    float s, float &sum, float &mx1, float &mx2, float &mn1, float &mn2
) {
    sum += s;
    float nmx1 = fmaxf(mx1, s);
    float smx  = fminf(mx1, s);
    mx2 = fmaxf(mx2, smx);
    mx1 = nmx1;

    float nmn1 = fminf(mn1, s);
    float smn  = fmaxf(mn1, s);
    mn2 = fminf(mn2, smn);
    mn1 = nmn1;
}

// =============================================================================
// VARIANT 2A: Fused FP32 Direct __ldg Coalesced Shift-and-Stack (K_v = 1)
// =============================================================================
extern "C" __global__ void shift_stack_direct_fp32(
    const float* __restrict__ frames, // (N_exp, H, W)
    const float* __restrict__ dt,     // (N_exp,)
    const float* __restrict__ vx,     // (N_vel,)
    const float* __restrict__ vy,     // (N_vel,)
    float* __restrict__ best_snr,     // (H, W)
    int* __restrict__ best_vid,       // (H, W)
    int N_exp, int H, int W, int N_vel, float scale
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    __shared__ float s_dt[64];
    int ltid = threadIdx.y * blockDim.x + threadIdx.x;
    if (ltid < N_exp) s_dt[ltid] = dt[ltid];
    __syncthreads();

    float inv_n = scale / (float)(N_exp - 4);
    float b_snr = -1e9f;
    int b_vid = 0;
    size_t frame_stride = (size_t)H * W;

    for (int iv = 0; iv < N_vel; ++iv) {
        float vxi = vx[iv];
        float vyi = vy[iv];
        float sum = 0.0f;
        float mx1 = -1e30f, mx2 = -1e30f;
        float mn1 =  1e30f, mn2 =  1e30f;

        for (int t = 0; t < N_exp; ++t) {
            float sx = (float)x + vxi * s_dt[t];
            float sy = (float)y + vyi * s_dt[t];
            float val = 0.0f;
            if (sx >= 0.0f && sx <= (float)(W - 1) && sy >= 0.0f && sy <= (float)(H - 1)) {
                int ix = (int)floorf(sx);
                int iy = (int)floorf(sy);
                int ix1 = min(ix + 1, W - 1);
                int iy1 = min(iy + 1, H - 1);
                float fx = sx - (float)ix;
                float fy = sy - (float)iy;
                const float* ft = frames + (size_t)t * frame_stride;
                float v00 = __ldg(&ft[(size_t)iy  * W + ix ]);
                float v01 = __ldg(&ft[(size_t)iy  * W + ix1]);
                float v10 = __ldg(&ft[(size_t)iy1 * W + ix ]);
                float v11 = __ldg(&ft[(size_t)iy1 * W + ix1]);
                val = (v00 * (1.0f - fx) + v01 * fx) * (1.0f - fy)
                    + (v10 * (1.0f - fx) + v11 * fx) * fy;
            }
            trim2_update(val, sum, mx1, mx2, mn1, mn2);
        }
        float snr = (sum - mx1 - mx2 - mn1 - mn2) * inv_n;
        if (snr > b_snr) { b_snr = snr; b_vid = iv; }
    }
    best_snr[(size_t)y * W + x] = b_snr;
    best_vid[(size_t)y * W + x] = b_vid;
}

// =============================================================================
// VARIANT 2B / 2C / 2D: Shared-Memory Velocity-Tiled Shift-and-Stack (K_v = 16)
// Spatial tile: 16 x 16 = 256 threads/block.
// Velocity tile: 16 spatially-grouped velocities per outer iteration!
// Each frame's shifted tile footprint is loaded ONCE into shared memory and
// reused across all 16 velocities (16x global/L2 traffic reduction!).
// =============================================================================
template<typename T>
__device__ __forceinline__ float load_as_float(const T* ptr);

template<>
__device__ __forceinline__ float load_as_float<float>(const float* ptr) {
    return __ldg(ptr);
}

template<>
__device__ __forceinline__ float load_as_float<__half>(const __half* ptr) {
    return __half2float(__ldg(ptr));
}

template<>
__device__ __forceinline__ float load_as_float<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    return __bfloat162float(__ldg(ptr));
}

template<typename T>
__device__ void shift_stack_tiled16_impl(
    const T* __restrict__ frames,       // (N_exp, H, W)
    const float* __restrict__ dt,       // (N_exp,)
    const float* __restrict__ vx_tile,  // (N_vt, 16)
    const float* __restrict__ vy_tile,  // (N_vt, 16)
    const int* __restrict__ vid_tile,   // (N_vt, 16), -1 if padded
    float* __restrict__ best_snr,       // (H, W)
    int* __restrict__ best_vid,         // (H, W)
    int N_exp, int H, int W, int N_vt, float scale
) {
    // 16 x 16 spatial block
    constexpr int BX = 16;
    constexpr int BY = 16;
    // Max shift spread across a 4x4 velocity tile (span <= 6 px + 2 bilinear pad = 8 -> 24x24 = 576 floats = 2.3 KB!)
    constexpr int SM_W = 24;
    constexpr int SM_H = 24;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BX + tx;
    int x0 = blockIdx.x * BX;
    int y0 = blockIdx.y * BY;
    int gx = x0 + tx;
    int gy = y0 + ty;

    __shared__ float s_dt[64];
    __shared__ float s_tile[SM_H * SM_W];
    __shared__ float s_vx[16];
    __shared__ float s_vy[16];
    __shared__ int   s_vid[16];

    if (tid < N_exp) s_dt[tid] = dt[tid];
    __syncthreads();

    float inv_n = scale / (float)(N_exp - 4);
    float b_snr = -1e9f;
    int b_vid = 0;
    size_t frame_stride = (size_t)H * W;

    for (int vt = 0; vt < N_vt; ++vt) {
        if (tid < 16) {
            s_vx[tid]  = vx_tile[vt * 16 + tid];
            s_vy[tid]  = vy_tile[vt * 16 + tid];
            s_vid[tid] = vid_tile[vt * 16 + tid];
        }
        __syncthreads();

        // Find bounding box of velocities in this tile
        float vx_min = s_vx[0], vy_min = s_vy[0];
        #pragma unroll
        for (int k = 1; k < 16; ++k) {
            vx_min = fminf(vx_min, s_vx[k]);
            vy_min = fminf(vy_min, s_vy[k]);
        }

        // 16 velocities accumulated in registers simultaneously!
        float sum[16], mx1[16], mx2[16], mn1[16], mn2[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            sum[k] = 0.0f;
            mx1[k] = -1e30f; mx2[k] = -1e30f;
            mn1[k] =  1e30f; mn2[k] =  1e30f;
        }

        for (int t = 0; t < N_exp; ++t) {
            float dtt = s_dt[t];
            int ox = x0 + (int)floorf(vx_min * dtt);
            int oy = y0 + (int)floorf(vy_min * dtt);
            const T* ft = frames + (size_t)t * frame_stride;

            // Cooperative load of SM_H x SM_W (576 pixels) by 256 threads (~2.25 loads/thread!)
            for (int idx = tid; idx < SM_H * SM_W; idx += 256) {
                int ly = idx / SM_W;
                int lx = idx - ly * SM_W;
                int px = ox + lx;
                int py = oy + ly;
                float pv = 0.0f;
                if (px >= 0 && px < W && py >= 0 && py < H) {
                    pv = load_as_float<T>(&ft[(size_t)py * W + px]);
                }
                s_tile[idx] = pv;
            }
            __syncthreads();

            // Evaluate all 16 velocities directly from shared memory!
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float sx = (float)gx + s_vx[k] * dtt;
                float sy = (float)gy + s_vy[k] * dtt;
                float val = 0.0f;
                if (sx >= 0.0f && sx <= (float)(W - 1) && sy >= 0.0f && sy <= (float)(H - 1)) {
                    int ix = (int)floorf(sx);
                    int iy = (int)floorf(sy);
                    float fx = sx - (float)ix;
                    float fy = sy - (float)iy;
                    int lx = ix - ox;
                    int ly = iy - oy;
                    if (lx >= 0 && lx + 1 < SM_W && ly >= 0 && ly + 1 < SM_H) {
                        int off = ly * SM_W + lx;
                        float v00 = s_tile[off];
                        float v01 = s_tile[off + 1];
                        float v10 = s_tile[off + SM_W];
                        float v11 = s_tile[off + SM_W + 1];
                        // Clamp boundary matching map_coordinates(mode='constant')
                        if (ix + 1 >= W) { v01 = v00; v11 = v10; }
                        if (iy + 1 >= H) { v10 = v00; v11 = v01; }
                        val = (v00 * (1.0f - fx) + v01 * fx) * (1.0f - fy)
                            + (v10 * (1.0f - fx) + v11 * fx) * fy;
                    } else {
                        // Safe fallback if irregular velocity tile exceeded 6px span
                        int ix1 = min(ix + 1, W - 1);
                        int iy1 = min(iy + 1, H - 1);
                        float v00 = load_as_float<T>(&ft[(size_t)iy  * W + ix ]);
                        float v01 = load_as_float<T>(&ft[(size_t)iy  * W + ix1]);
                        float v10 = load_as_float<T>(&ft[(size_t)iy1 * W + ix ]);
                        float v11 = load_as_float<T>(&ft[(size_t)iy1 * W + ix1]);
                        val = (v00 * (1.0f - fx) + v01 * fx) * (1.0f - fy)
                            + (v10 * (1.0f - fx) + v11 * fx) * fy;
                    }
                }
                trim2_update(val, sum[k], mx1[k], mx2[k], mn1[k], mn2[k]);
            }
            __syncthreads();
        }

        // Update thread's running max over the 16 velocities in this tile
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (s_vid[k] >= 0) {
                float snr = (sum[k] - mx1[k] - mx2[k] - mn1[k] - mn2[k]) * inv_n;
                if (snr > b_snr) {
                    b_snr = snr;
                    b_vid = s_vid[k];
                }
            }
        }
    }

    if (gx < W && gy < H) {
        best_snr[(size_t)gy * W + gx] = b_snr;
        best_vid[(size_t)gy * W + gx] = b_vid;
    }
}

extern "C" __global__ void shift_stack_tiled16_fp32(
    const float* __restrict__ frames, const float* __restrict__ dt,
    const float* __restrict__ vx_tile, const float* __restrict__ vy_tile, const int* __restrict__ vid_tile,
    float* __restrict__ best_snr, int* __restrict__ best_vid,
    int N_exp, int H, int W, int N_vt, float scale
) {
    shift_stack_tiled16_impl<float>(frames, dt, vx_tile, vy_tile, vid_tile, best_snr, best_vid, N_exp, H, W, N_vt, scale);
}

extern "C" __global__ void shift_stack_tiled16_fp16(
    const __half* __restrict__ frames, const float* __restrict__ dt,
    const float* __restrict__ vx_tile, const float* __restrict__ vy_tile, const int* __restrict__ vid_tile,
    float* __restrict__ best_snr, int* __restrict__ best_vid,
    int N_exp, int H, int W, int N_vt, float scale
) {
    shift_stack_tiled16_impl<__half>(frames, dt, vx_tile, vy_tile, vid_tile, best_snr, best_vid, N_exp, H, W, N_vt, scale);
}

extern "C" __global__ void shift_stack_tiled16_bf16(
    const __nv_bfloat16* __restrict__ frames, const float* __restrict__ dt,
    const float* __restrict__ vx_tile, const float* __restrict__ vy_tile, const int* __restrict__ vid_tile,
    float* __restrict__ best_snr, int* __restrict__ best_vid,
    int N_exp, int H, int W, int N_vt, float scale
) {
    shift_stack_tiled16_impl<__nv_bfloat16>(frames, dt, vx_tile, vy_tile, vid_tile, best_snr, best_vid, N_exp, H, W, N_vt, scale);
}

// =============================================================================
// VARIANT 2E / 2F (): UNIFORM PRECOMPUTED WEIGHTS + BRANCHLESS INTERIOR
// FAST-PATH + BANK-CONFLICT-FREE SMEM (SM_W = 25) + K_v = 8 vs K_v = 16!
// Key breakthrough: because gx = x0 + tx is an INTEGER, floor(gx + dx) = gx + floor(dx),
// so (lx_base, ly_base, w00, w01, w10, w11) are IDENTICAL for all 256 threads in the block!
// Precomputing them ONCE per frame in shared memory eliminates 100% of floorf(),
// 100% of bilinear weight math, and 100% of inner-loop branches on interior blocks!
// =============================================================================
template<typename T, int KV>
__device__ void shift_stack_uniform_impl(
    const T* __restrict__ frames,       // (N_exp, H, W)
    const float* __restrict__ dt,       // (N_exp,)
    const float* __restrict__ vx_tile,  // (N_vt, KV)
    const float* __restrict__ vy_tile,  // (N_vt, KV)
    const int* __restrict__ vid_tile,   // (N_vt, KV)
    float* __restrict__ best_snr,       // (H, W)
    int* __restrict__ best_vid,         // (H, W)
    int N_exp, int H, int W, int N_vt, float scale
) {
    constexpr int BX = 16;
    constexpr int BY = 16;
    constexpr int SM_W = 25; // Odd stride -> zero 32-bank vertical conflicts!
    constexpr int SM_H = 24;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BX + tx;
    int x0 = blockIdx.x * BX;
    int y0 = blockIdx.y * BY;
    int gx = x0 + tx;
    int gy = y0 + ty;

    __shared__ float s_dt[64];
    __shared__ float s_tile[SM_H * SM_W];
    __shared__ float s_vx[KV];
    __shared__ float s_vy[KV];
    __shared__ int   s_vid[KV];
    // Uniform precomputed per-velocity offsets and bilinear weights for current frame t!
    __shared__ int   s_off[KV];
    __shared__ float s_w00[KV], s_w01[KV], s_w10[KV], s_w11[KV];
    __shared__ int   s_fast_ok;

    if (tid < N_exp) s_dt[tid] = dt[tid];
    __syncthreads();

    float inv_n = scale / (float)(N_exp - 4);
    float b_snr = -1e9f;
    int b_vid = 0;
    size_t frame_stride = (size_t)H * W;
    int thread_sm_off = ty * SM_W + tx;

    for (int vt = 0; vt < N_vt; ++vt) {
        if (tid < KV) {
            s_vx[tid]  = vx_tile[vt * KV + tid];
            s_vy[tid]  = vy_tile[vt * KV + tid];
            s_vid[tid] = vid_tile[vt * KV + tid];
        }
        __syncthreads();

        float vx_min = s_vx[0], vy_min = s_vy[0];
        float vx_max = s_vx[0], vy_max = s_vy[0];
        #pragma unroll
        for (int k = 1; k < KV; ++k) {
            vx_min = fminf(vx_min, s_vx[k]); vy_min = fminf(vy_min, s_vy[k]);
            vx_max = fmaxf(vx_max, s_vx[k]); vy_max = fmaxf(vy_max, s_vy[k]);
        }

        float sum[KV], mx1[KV], mx2[KV], mn1[KV], mn2[KV];
        #pragma unroll
        for (int k = 0; k < KV; ++k) {
            sum[k] = 0.0f;
            mx1[k] = -1e30f; mx2[k] = -1e30f;
            mn1[k] =  1e30f; mn2[k] =  1e30f;
        }

        for (int t = 0; t < N_exp; ++t) {
            float dtt = s_dt[t];
            int ox = x0 + (int)floorf(vx_min * dtt);
            int oy = y0 + (int)floorf(vy_min * dtt);
            int ox_max = x0 + (BX - 1) + (int)floorf(vx_max * dtt) + 1;
            int oy_max = y0 + (BY - 1) + (int)floorf(vy_max * dtt) + 1;
            const T* ft = frames + (size_t)t * frame_stride;

            // Precompute uniform offsets & bilinear weights for all KV velocities (1 thread per k!)
            if (tid < KV) {
                float dx = s_vx[tid] * dtt;
                float dy = s_vy[tid] * dtt;
                int idx_x = (int)floorf(dx);
                int idx_y = (int)floorf(dy);
                float fx = dx - (float)idx_x;
                float fy = dy - (float)idx_y;
                float omfx = 1.0f - fx;
                float omfy = 1.0f - fy;
                s_w00[tid] = omfx * omfy;
                s_w01[tid] = fx   * omfy;
                s_w10[tid] = omfx * fy;
                s_w11[tid] = fx   * fy;
                int lx0 = (x0 + idx_x) - ox;
                int ly0 = (y0 + idx_y) - oy;
                s_off[tid] = ly0 * SM_W + lx0;
            }
            if (tid == 0) {
                bool in_img = (ox >= 0 && ox_max < W && oy >= 0 && oy_max < H);
                bool in_sm  = ((ox_max - ox) < SM_W && (oy_max - oy) < SM_H);
                s_fast_ok = (in_img && in_sm) ? 1 : 0;
            }

            // Cooperative coalesced tile load into SM_H x SM_W shared memory
            if (ox >= 0 && ox + SM_W <= W && oy >= 0 && oy + SM_H <= H) {
                // Fast interior load (zero bounds checks!)
                for (int idx = tid; idx < SM_H * SM_W; idx += 256) {
                    int ly = idx / SM_W;
                    int lx = idx - ly * SM_W;
                    s_tile[idx] = load_as_float<T>(&ft[(size_t)(oy + ly) * W + (ox + lx)]);
                }
            } else {
                for (int idx = tid; idx < SM_H * SM_W; idx += 256) {
                    int ly = idx / SM_W;
                    int lx = idx - ly * SM_W;
                    int px = ox + lx, py = oy + ly;
                    float pv = 0.0f;
                    if (px >= 0 && px < W && py >= 0 && py < H) {
                        pv = load_as_float<T>(&ft[(size_t)py * W + px]);
                    }
                    s_tile[idx] = pv;
                }
            }
            __syncthreads();

            if (s_fast_ok) {
                // ZERO-BRANCH, ZERO-FLOORF, PURE-FMA FAST PATH (~95% of all blocks!)
                #pragma unroll
                for (int k = 0; k < KV; ++k) {
                    int o = thread_sm_off + s_off[k];
                    float val = s_tile[o] * s_w00[k]
                              + s_tile[o + 1] * s_w01[k]
                              + s_tile[o + SM_W] * s_w10[k]
                              + s_tile[o + SM_W + 1] * s_w11[k];
                    trim2_update(val, sum[k], mx1[k], mx2[k], mn1[k], mn2[k]);
                }
            } else {
                // Exact boundary fallback for edge blocks
                #pragma unroll
                for (int k = 0; k < KV; ++k) {
                    float sx = (float)gx + s_vx[k] * dtt;
                    float sy = (float)gy + s_vy[k] * dtt;
                    float val = 0.0f;
                    if (sx >= 0.0f && sx <= (float)(W - 1) && sy >= 0.0f && sy <= (float)(H - 1)) {
                        int ix = (int)floorf(sx);
                        int iy = (int)floorf(sy);
                        int ix1 = min(ix + 1, W - 1);
                        int iy1 = min(iy + 1, H - 1);
                        float fx = sx - (float)ix;
                        float fy = sy - (float)iy;
                        float v00 = load_as_float<T>(&ft[(size_t)iy  * W + ix ]);
                        float v01 = load_as_float<T>(&ft[(size_t)iy  * W + ix1]);
                        float v10 = load_as_float<T>(&ft[(size_t)iy1 * W + ix ]);
                        float v11 = load_as_float<T>(&ft[(size_t)iy1 * W + ix1]);
                        val = (v00 * (1.0f - fx) + v01 * fx) * (1.0f - fy)
                            + (v10 * (1.0f - fx) + v11 * fx) * fy;
                    }
                    trim2_update(val, sum[k], mx1[k], mx2[k], mn1[k], mn2[k]);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int k = 0; k < KV; ++k) {
            if (s_vid[k] >= 0) {
                float snr = (sum[k] - mx1[k] - mx2[k] - mn1[k] - mn2[k]) * inv_n;
                if (snr > b_snr) { b_snr = snr; b_vid = s_vid[k]; }
            }
        }
    }

    if (gx < W && gy < H) {
        best_snr[(size_t)gy * W + gx] = b_snr;
        best_vid[(size_t)gy * W + gx] = b_vid;
    }
}

extern "C" __global__ void shift_stack_uniform8_fp32(
    const float* __restrict__ frames, const float* __restrict__ dt,
    const float* __restrict__ vx_tile, const float* __restrict__ vy_tile, const int* __restrict__ vid_tile,
    float* __restrict__ best_snr, int* __restrict__ best_vid,
    int N_exp, int H, int W, int N_vt, float scale
) {
    shift_stack_uniform_impl<float, 8>(frames, dt, vx_tile, vy_tile, vid_tile, best_snr, best_vid, N_exp, H, W, N_vt, scale);
}

extern "C" __global__ void shift_stack_uniform8_fp16(
    const __half* __restrict__ frames, const float* __restrict__ dt,
    const float* __restrict__ vx_tile, const float* __restrict__ vy_tile, const int* __restrict__ vid_tile,
    float* __restrict__ best_snr, int* __restrict__ best_vid,
    int N_exp, int H, int W, int N_vt, float scale
) {
    shift_stack_uniform_impl<__half, 8>(frames, dt, vx_tile, vy_tile, vid_tile, best_snr, best_vid, N_exp, H, W, N_vt, scale);
}

extern "C" __global__ void shift_stack_uniform16_fp32(
    const float* __restrict__ frames, const float* __restrict__ dt,
    const float* __restrict__ vx_tile, const float* __restrict__ vy_tile, const int* __restrict__ vid_tile,
    float* __restrict__ best_snr, int* __restrict__ best_vid,
    int N_exp, int H, int W, int N_vt, float scale
) {
    shift_stack_uniform_impl<float, 16>(frames, dt, vx_tile, vy_tile, vid_tile, best_snr, best_vid, N_exp, H, W, N_vt, scale);
}

extern "C" __global__ void shift_stack_uniform16_fp16(
    const __half* __restrict__ frames, const float* __restrict__ dt,
    const float* __restrict__ vx_tile, const float* __restrict__ vy_tile, const int* __restrict__ vid_tile,
    float* __restrict__ best_snr, int* __restrict__ best_vid,
    int N_exp, int H, int W, int N_vt, float scale
) {
    shift_stack_uniform_impl<__half, 16>(frames, dt, vx_tile, vy_tile, vid_tile, best_snr, best_vid, N_exp, H, W, N_vt, scale);
}
"""

_MOD = None


def _get_cuda_module():
    global _MOD
    if _MOD is None:
        import cupy as cp

        _MOD = cp.RawModule(code=_CUDA_SRC, options=("--std=c++17", "--use_fast_math"))
    return _MOD


def pack_velocity_tiles(
    vx: np.ndarray, vy: np.ndarray, kv: int = 16
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group arbitrary (vx, vy) vectors into kv-element spatially-compact 2D tiles
    so all kv velocities in a tile share a tiny <=24x25 shared-memory frame patch!"""
    n_vel = len(vx)
    if n_vel >= kv:
        side = int(round(math.sqrt(n_vel)))
        if kv == 16 and side * side == n_vel and side % 4 == 0:
            idx_2d = np.arange(n_vel, dtype=np.int32).reshape(side, side)
            tiles_idx = (
                idx_2d.reshape(side // 4, 4, side // 4, 4)
                .transpose(0, 2, 1, 3)
                .reshape(-1, 16)
            )
            return (
                vx[tiles_idx].astype(np.float32),
                vy[tiles_idx].astype(np.float32),
                tiles_idx.astype(np.int32),
            )
        if kv == 8 and side * side == n_vel and side % 4 == 0 and side % 2 == 0:
            idx_2d = np.arange(n_vel, dtype=np.int32).reshape(side, side)
            tiles_idx = (
                idx_2d.reshape(side // 2, 2, side // 4, 4)
                .transpose(0, 2, 1, 3)
                .reshape(-1, 8)
            )
            return (
                vx[tiles_idx].astype(np.float32),
                vy[tiles_idx].astype(np.float32),
                tiles_idx.astype(np.int32),
            )

    by = np.floor((vy - vy.min()) / 2.5).astype(np.int32)
    order = np.lexsort((vx, by))
    n_vt = (n_vel + kv - 1) // kv
    vx_t = np.zeros((n_vt, kv), dtype=np.float32)
    vy_t = np.zeros((n_vt, kv), dtype=np.float32)
    vid_t = np.full((n_vt, kv), -1, dtype=np.int32)
    for t_i in range(n_vt):
        sub = order[t_i * kv : min((t_i + 1) * kv, n_vel)]
        k = len(sub)
        vx_t[t_i, :k] = vx[sub]
        vy_t[t_i, :k] = vy[sub]
        vid_t[t_i, :k] = sub
        if k < kv:
            vx_t[t_i, k:] = vx[sub[-1]]
            vy_t[t_i, k:] = vy[sub[-1]]
    return vx_t, vy_t, vid_t


def pack_velocity_tiles_4x4(
    vx: np.ndarray, vy: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return pack_velocity_tiles(vx, vy, kv=16)


def run_shift_stack_cuda(
    frames: np.ndarray,
    dt: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    variant: str = "tiled16_fp16",
    k_trim: int = 2,
    frames_gpu: torch.Tensor | None = None,
) -> Dict[str, Any]:
    """Run fused CUDA shift-and-stack across all N_vel vectors.
    variant in {'direct_fp32', 'tiled16_fp32', 'tiled16_fp16', 'tiled16_bf16'}.
    """
    import cupy as cp

    mod = _get_cuda_module()
    n_exp, H, W = frames.shape
    n_vel = len(vx)
    scale = float(trimmed_mean_snr_scale(n_exp, k_trim))

    if frames_gpu is None:
        if variant.endswith("fp16"):
            f_t = (
                torch.from_numpy(frames)
                .to(device="cuda", dtype=torch.float16)
                .contiguous()
            )
        elif variant.endswith("bf16"):
            f_t = (
                torch.from_numpy(frames)
                .to(device="cuda", dtype=torch.bfloat16)
                .contiguous()
            )
        else:
            f_t = (
                torch.from_numpy(frames)
                .to(device="cuda", dtype=torch.float32)
                .contiguous()
            )
    else:
        f_t = frames_gpu

    dt_t = torch.from_numpy(dt.astype(np.float32)).cuda().contiguous()
    best_snr = torch.empty((H, W), device="cuda", dtype=torch.float32)
    best_vid = torch.empty((H, W), device="cuda", dtype=torch.int32)

    stream_ptr = torch.cuda.current_stream().cuda_stream
    if variant == "direct_fp32":
        vx_t = torch.from_numpy(vx.astype(np.float32)).cuda().contiguous()
        vy_t = torch.from_numpy(vy.astype(np.float32)).cuda().contiguous()
        kern = mod.get_function("shift_stack_direct_fp32")
        grid = ((W + 15) // 16, (H + 15) // 16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with cp.cuda.ExternalStream(stream_ptr):
            kern(
                grid,
                (16, 16),
                (
                    f_t.data_ptr(),
                    dt_t.data_ptr(),
                    vx_t.data_ptr(),
                    vy_t.data_ptr(),
                    best_snr.data_ptr(),
                    best_vid.data_ptr(),
                    np.int32(n_exp),
                    np.int32(H),
                    np.int32(W),
                    np.int32(n_vel),
                    np.float32(scale),
                ),
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    else:
        kv = 8 if "uniform8" in variant else 16
        vx_p, vy_p, vid_p = pack_velocity_tiles(vx, vy, kv=kv)
        n_vt = vx_p.shape[0]
        vx_t = torch.from_numpy(vx_p).cuda().contiguous()
        vy_t = torch.from_numpy(vy_p).cuda().contiguous()
        vid_t = torch.from_numpy(vid_p).cuda().contiguous()
        kname = f"shift_stack_{variant}"
        kern = mod.get_function(kname)
        grid = ((W + 15) // 16, (H + 15) // 16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with cp.cuda.ExternalStream(stream_ptr):
            kern(
                grid,
                (16, 16),
                (
                    f_t.data_ptr(),
                    dt_t.data_ptr(),
                    vx_t.data_ptr(),
                    vy_t.data_ptr(),
                    vid_t.data_ptr(),
                    best_snr.data_ptr(),
                    best_vid.data_ptr(),
                    np.int32(n_exp),
                    np.int32(H),
                    np.int32(W),
                    np.int32(n_vt),
                    np.float32(scale),
                ),
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    return {
        "variant": variant,
        "elapsed_s": elapsed,
        "n_vel": n_vel,
        "vel_per_s": n_vel / elapsed,
        "gpix_samples_per_s": (n_vel * n_exp * H * W) / (elapsed * 1e9),
        "best_snr": best_snr.cpu().numpy(),
        "best_vid": best_vid.cpu().numpy(),
    }
