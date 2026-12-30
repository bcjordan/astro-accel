
__device__ __forceinline__ void trim1_update(float s, float &sum, float &mx1,
                                             float &mn1) {
  sum += s;
  mx1 = fmaxf(mx1, s);
  mn1 = fminf(mn1, s);
}

extern "C" __global__ void shift_stack_uniform8_k1_fp32(
    const float *__restrict__ frames, const float *__restrict__ dt,
    const float *__restrict__ vx_tile, const float *__restrict__ vy_tile,
    const int *__restrict__ vid_tile, float *__restrict__ best_snr,
    int *__restrict__ best_vid, int N_exp, int H, int W, int N_vt,
    float scale) {
  constexpr int BX = 16, BY = 16, KV = 8;
  constexpr int SM_W = 25, SM_H = 24;
  int tx = threadIdx.x, ty = threadIdx.y, tid = ty * BX + tx;
  int x0 = blockIdx.x * BX, y0 = blockIdx.y * BY;
  int gx = x0 + tx, gy = y0 + ty;

  __shared__ float s_dt[64], s_tile[SM_H * SM_W];
  __shared__ float s_vx[KV], s_vy[KV];
  __shared__ int s_vid[KV], s_off[KV], s_fast_ok;
  __shared__ float s_w00[KV], s_w01[KV], s_w10[KV], s_w11[KV];

  if (tid < N_exp)
    s_dt[tid] = dt[tid];
  __syncthreads();

  float inv_n = scale * (1.0f / (float)(N_exp - 2));
  float b_snr = -__int_as_float(0x7f800000);
  int b_vid = 0;
  size_t frame_stride = (size_t)H * W;
  int thread_sm_off = ty * SM_W + tx;

  for (int vt = 0; vt < N_vt; ++vt) {
    if (tid < KV) {
      s_vx[tid] = vx_tile[vt * KV + tid];
      s_vy[tid] = vy_tile[vt * KV + tid];
      s_vid[tid] = vid_tile[vt * KV + tid];
    }
    __syncthreads();

    float vx_min = s_vx[0], vy_min = s_vy[0], vx_max = s_vx[0],
          vy_max = s_vy[0];
#pragma unroll
    for (int k = 1; k < KV; ++k) {
      vx_min = fminf(vx_min, s_vx[k]);
      vy_min = fminf(vy_min, s_vy[k]);
      vx_max = fmaxf(vx_max, s_vx[k]);
      vy_max = fmaxf(vy_max, s_vy[k]);
    }

    float sum[KV], mx1[KV], mn1[KV];
#pragma unroll
    for (int k = 0; k < KV; ++k) {
      sum[k] = 0.0f;
      mx1[k] = -__int_as_float(0x7f800000);
      mn1[k] = __int_as_float(0x7f800000);
    }

    for (int t = 0; t < N_exp; ++t) {
      float dtt = s_dt[t];
      int ox = x0 + (int)floorf(vx_min * dtt);
      int oy = y0 + (int)floorf(vy_min * dtt);
      int ox_max = x0 + (BX - 1) + (int)floorf(vx_max * dtt) + 1;
      int oy_max = y0 + (BY - 1) + (int)floorf(vy_max * dtt) + 1;
      const float *ft = frames + (size_t)t * frame_stride;

      if (tid < KV) {
        float dx = s_vx[tid] * dtt, dy = s_vy[tid] * dtt;
        int ix = (int)floorf(dx), iy = (int)floorf(dy);
        float fx = dx - (float)ix, fy = dy - (float)iy;
        s_w00[tid] = (1.0f - fx) * (1.0f - fy);
        s_w01[tid] = fx * (1.0f - fy);
        s_w10[tid] = (1.0f - fx) * fy;
        s_w11[tid] = fx * fy;
        s_off[tid] = ((y0 + iy) - oy) * SM_W + ((x0 + ix) - ox);
      }
      if (tid == 0) {
        bool in_img = (ox >= 0 && ox_max < W && oy >= 0 && oy_max < H);
        bool in_sm = ((ox_max - ox) < SM_W && (oy_max - oy) < SM_H);
        s_fast_ok = (in_img && in_sm) ? 1 : 0;
      }
      for (int idx = tid; idx < SM_H * SM_W; idx += 256) {
        int ly = idx / SM_W, lx = idx - ly * SM_W;
        int px = ox + lx, py = oy + ly;
        float pv = 0.0f;
        if (px >= 0 && px < W && py >= 0 && py < H)
          pv = __ldg(&ft[(size_t)py * W + px]);
        s_tile[idx] = pv;
      }
      __syncthreads();

      if (s_fast_ok) {
#pragma unroll
        for (int k = 0; k < KV; ++k) {
          int o = thread_sm_off + s_off[k];
          float val = s_tile[o] * s_w00[k] + s_tile[o + 1] * s_w01[k] +
                      s_tile[o + SM_W] * s_w10[k] +
                      s_tile[o + SM_W + 1] * s_w11[k];
          trim1_update(val, sum[k], mx1[k], mn1[k]);
        }
      } else {
#pragma unroll
        for (int k = 0; k < KV; ++k) {
          float sx = (float)gx + s_vx[k] * dtt, sy = (float)gy + s_vy[k] * dtt;
          float val = 0.0f;
          if (sx >= 0.0f && sx <= (float)(W - 1) && sy >= 0.0f &&
              sy <= (float)(H - 1)) {
            int ix = (int)floorf(sx), iy = (int)floorf(sy);
            int ix1 = min(ix + 1, W - 1), iy1 = min(iy + 1, H - 1);
            float fx = sx - (float)ix, fy = sy - (float)iy;
            val = (__ldg(&ft[(size_t)iy * W + ix]) * (1 - fx) +
                   __ldg(&ft[(size_t)iy * W + ix1]) * fx) *
                      (1 - fy) +
                  (__ldg(&ft[(size_t)iy1 * W + ix]) * (1 - fx) +
                   __ldg(&ft[(size_t)iy1 * W + ix1]) * fx) *
                      fy;
          }
          trim1_update(val, sum[k], mx1[k], mn1[k]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < KV; ++k) {
      if (s_vid[k] >= 0) {
        float snr = (sum[k] - mx1[k] - mn1[k]) * inv_n;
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
