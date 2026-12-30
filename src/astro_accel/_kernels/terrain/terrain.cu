#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <vector>

namespace {

constexpr int N_AZ = 32;
constexpr int N_STEPS = 16;
constexpr int N_PIT_RADII = 8;
constexpr int N_PIT_AZ = 16;
constexpr double PI_D = 3.14159265358979323846;

__constant__ double c_radii_d[N_STEPS] = {1.0,  2.0,  3.0,  4.0,  6.0,  8.0,
                                          12.0, 16.0, 20.0, 24.0, 32.0, 40.0,
                                          48.0, 64.0, 80.0, 96.0};

__constant__ int c_mip_lvl[N_STEPS] = {0, 0, 0, 0, 1, 1, 1, 2,
                                       2, 2, 2, 3, 3, 3, 3, 3};

// 8 log-spaced pit radii in pixels (at 2 m/px -> D = 12 m to 180 m)
__constant__ double c_pit_radii_d[N_PIT_RADII] = {3.0,  4.5,  7.0,  10.0,
                                                  15.0, 22.0, 32.0, 45.0};

__constant__ int c_pit_mip[N_PIT_RADII] = {0, 0, 0, 0, 1, 1, 2, 2};

__constant__ double c_az_dx_d[N_AZ] = {1.0,
                                       0.9807852804032304,
                                       0.9238795325112867,
                                       0.8314696123025452,
                                       0.7071067811865476,
                                       0.5555702330196023,
                                       0.38268343236508984,
                                       0.19509032201612833,
                                       6.123233995736766e-17,
                                       -0.1950903220161282,
                                       -0.3826834323650897,
                                       -0.555570233019602,
                                       -0.7071067811865475,
                                       -0.8314696123025453,
                                       -0.9238795325112867,
                                       -0.9807852804032304,
                                       -1.0,
                                       -0.9807852804032304,
                                       -0.9238795325112868,
                                       -0.8314696123025455,
                                       -0.7071067811865477,
                                       -0.5555702330196022,
                                       -0.38268343236509034,
                                       -0.19509032201612866,
                                       -1.8369701987210297e-16,
                                       0.1950903220161283,
                                       0.38268343236509,
                                       0.5555702330196018,
                                       0.7071067811865474,
                                       0.8314696123025452,
                                       0.9238795325112865,
                                       0.9807852804032303};
__constant__ double c_az_dy_d[N_AZ] = {0.0,
                                       0.19509032201612825,
                                       0.3826834323650898,
                                       0.5555702330196022,
                                       0.7071067811865475,
                                       0.8314696123025452,
                                       0.9238795325112867,
                                       0.9807852804032304,
                                       1.0,
                                       0.9807852804032304,
                                       0.9238795325112867,
                                       0.8314696123025455,
                                       0.7071067811865476,
                                       0.5555702330196022,
                                       0.3826834323650899,
                                       0.1950903220161286,
                                       1.2246467991473532e-16,
                                       -0.19509032201612836,
                                       -0.38268343236508967,
                                       -0.555570233019602,
                                       -0.7071067811865475,
                                       -0.8314696123025452,
                                       -0.9238795325112865,
                                       -0.9807852804032303,
                                       -1.0,
                                       -0.9807852804032304,
                                       -0.9238795325112866,
                                       -0.8314696123025455,
                                       -0.7071067811865477,
                                       -0.5555702330196022,
                                       -0.3826834323650904,
                                       -0.19509032201612872};

__constant__ double c_paz_dx_d[N_PIT_AZ] = {1.0,
                                            0.9238795325112867,
                                            0.7071067811865476,
                                            0.38268343236508984,
                                            6.123233995736766e-17,
                                            -0.3826834323650897,
                                            -0.7071067811865475,
                                            -0.9238795325112867,
                                            -1.0,
                                            -0.9238795325112868,
                                            -0.7071067811865477,
                                            -0.38268343236509034,
                                            -1.8369701987210297e-16,
                                            0.38268343236509,
                                            0.7071067811865474,
                                            0.9238795325112865};
__constant__ double c_paz_dy_d[N_PIT_AZ] = {0.0,
                                            0.3826834323650898,
                                            0.7071067811865475,
                                            0.9238795325112867,
                                            1.0,
                                            0.9238795325112867,
                                            0.7071067811865476,
                                            0.3826834323650899,
                                            1.2246467991473532e-16,
                                            -0.38268343236508967,
                                            -0.7071067811865475,
                                            -0.9238795325112865,
                                            -1.0,
                                            -0.9238795325112866,
                                            -0.7071067811865477,
                                            -0.3826834323650904};

template <typename T>
__global__ void sanitize_kernel(const T *dem, T *out, uint8_t *valid,
                                size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    T v = dem[i];
    // Lunar DTM elevations relative to 1737.4 km sphere lie within [-15000,
    // +15000] m
    if (isfinite(v) && v > (T)-50000.0 && v < (T)50000.0) {
      out[i] = v;
      valid[i] = 1;
    } else {
      out[i] = (T)0.0;
      valid[i] = 0;
    }
  }
}

template <typename T>
__global__ void downsample_kernel(const T *prev, const uint8_t *pval, int ph,
                                  int pw, T *cur, uint8_t *cval, int ch,
                                  int cw) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= cw || y >= ch)
    return;
  int x0 = 2 * x;
  int x1 = min(x0 + 1, pw - 1);
  int y0 = 2 * y;
  int y1 = min(y0 + 1, ph - 1);
  T sum = (T)0.0;
  int cnt = 0;
  for (int k = 0; k < 4; ++k) {
    int yy = (k < 2) ? y0 : y1;
    int xx = (k % 2 == 0) ? x0 : x1;
    if ((k >= 2 && y1 == y0) || (k % 2 == 1 && x1 == x0))
      continue;
    size_t id = (size_t)yy * pw + xx;
    if (pval[id]) {
      sum += prev[id];
      cnt++;
    }
  }
  size_t oid = (size_t)y * cw + x;
  if (cnt > 0) {
    cur[oid] = sum / (T)cnt;
    cval[oid] = 1;
  } else {
    cur[oid] = (T)0.0;
    cval[oid] = 0;
  }
}

template <typename T>
__global__ void gauss_h_kernel(const T *dem, const uint8_t *valid, int H, int W,
                               const T *kernel, int radius, T *tmp_val,
                               T *tmp_wgt) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H)
    return;
  size_t idx = (size_t)y * W + x;
  if (!valid[idx]) {
    tmp_val[idx] = (T)0.0;
    tmp_wgt[idx] = (T)0.0;
    return;
  }
  int x_lo = max(0, x - radius);
  int x_hi = min(W - 1, x + radius);
  T sv = (T)0.0, sw = (T)0.0;
  const T *row = dem + (size_t)y * W;
  const uint8_t *vrow = valid + (size_t)y * W;
  for (int xx = x_lo; xx <= x_hi; ++xx) {
    if (vrow[xx]) {
      T kw = kernel[xx - x + radius];
      sv += row[xx] * kw;
      sw += kw;
    }
  }
  tmp_val[idx] = sv;
  tmp_wgt[idx] = sw;
}

template <typename T>
__global__ void gauss_v_kernel(const T *dem, const uint8_t *valid,
                               const T *tmp_val, const T *tmp_wgt, int H, int W,
                               const T *kernel, int radius, T *lrm_out) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H)
    return;
  size_t idx = (size_t)y * W + x;
  if (!valid[idx]) {
    lrm_out[idx] = (T)0.0;
    return;
  }
  int y_lo = max(0, y - radius);
  int y_hi = min(H - 1, y + radius);
  T sv = (T)0.0, sw = (T)0.0;
  for (int yy = y_lo; yy <= y_hi; ++yy) {
    size_t o = (size_t)yy * W + x;
    T kw = kernel[yy - y + radius];
    sv += tmp_val[o] * kw;
    sw += tmp_wgt[o] * kw;
  }
  lrm_out[idx] = (sw > (T)1e-12) ? (dem[idx] - sv / sw) : (T)0.0;
}

template <typename T> struct MipDeviceView {
  const T *data[4];
  const uint8_t *valid[4];
  int h[4];
  int w[4];

  __device__ __forceinline__ bool sample(int lvl, T gx, T gy,
                                         T &out_val) const {
    T scale = (T)(1 << lvl);
    T fx = (gx + (T)0.5) / scale - (T)0.5;
    T fy = (gy + (T)0.5) / scale - (T)0.5;
    int W = w[lvl], H = h[lvl];
    if (fx < (T)0.0 || fy < (T)0.0 || fx > (T)(W - 1) || fy > (T)(H - 1)) {
      return false;
    }
    int x0 = (int)floor(fx);
    int y0 = (int)floor(fy);
    int x1 = min(x0 + 1, W - 1);
    int y1 = min(y0 + 1, H - 1);
    T tx = fx - (T)x0;
    T ty = fy - (T)y0;
    const T *d = data[lvl];
    const uint8_t *v = valid[lvl];
    size_t i00 = (size_t)y0 * W + x0;
    size_t i01 = (size_t)y0 * W + x1;
    size_t i10 = (size_t)y1 * W + x0;
    size_t i11 = (size_t)y1 * W + x1;
    if (!(v[i00] & v[i01] & v[i10] & v[i11])) {
      return false;
    }
    T v0 = d[i00] * ((T)1.0 - tx) + d[i01] * tx;
    T v1 = d[i10] * ((T)1.0 - tx) + d[i11] * tx;
    out_val = v0 * ((T)1.0 - ty) + v1 * ty;
    return true;
  }
};

template <typename T>
__device__ __forceinline__ void
get_const_arrays(const T *&radii, const T *&az_dx, const T *&az_dy,
                 const T *&pit_radii, const T *&paz_dx, const T *&paz_dy);

template <>
__device__ __forceinline__ void
get_const_arrays<double>(const double *&radii, const double *&az_dx,
                         const double *&az_dy, const double *&pit_radii,
                         const double *&paz_dx, const double *&paz_dy) {
  radii = c_radii_d;
  az_dx = c_az_dx_d;
  az_dy = c_az_dy_d;
  pit_radii = c_pit_radii_d;
  paz_dx = c_paz_dx_d;
  paz_dy = c_paz_dy_d;
}

template <typename T>
__global__ void svf_openness_slope_kernel(MipDeviceView<T> mip, T pixel_size,
                                          T *svf_out, T *pos_open_out,
                                          T *neg_open_out, T *slope_out) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  int W = mip.w[0], H = mip.h[0];
  if (x >= W || y >= H)
    return;
  size_t idx = (size_t)y * W + x;
  const T *z0_arr = mip.data[0];
  const uint8_t *v0_arr = mip.valid[0];
  if (!v0_arr[idx]) {
    svf_out[idx] = (T)0.0;
    pos_open_out[idx] = (T)0.0;
    neg_open_out[idx] = (T)0.0;
    slope_out[idx] = (T)0.0;
    return;
  }

  const T *radii, *az_dx, *az_dy, *pit_radii, *paz_dx, *paz_dy;
  get_const_arrays<T>(radii, az_dx, az_dy, pit_radii, paz_dx, paz_dy);

  T zc = z0_arr[idx];

  // Horn 3x3 slope
  T slp = (T)0.0;
  if (x > 0 && x < W - 1 && y > 0 && y < H - 1) {
    size_t r0 = (size_t)(y - 1) * W, r1 = (size_t)y * W,
           r2 = (size_t)(y + 1) * W;
    if (v0_arr[r0 + x - 1] && v0_arr[r0 + x] && v0_arr[r0 + x + 1] &&
        v0_arr[r1 + x - 1] && v0_arr[r1 + x + 1] && v0_arr[r2 + x - 1] &&
        v0_arr[r2 + x] && v0_arr[r2 + x + 1]) {
      T dzdx = ((z0_arr[r0 + x + 1] + (T)2.0 * z0_arr[r1 + x + 1] +
                 z0_arr[r2 + x + 1]) -
                (z0_arr[r0 + x - 1] + (T)2.0 * z0_arr[r1 + x - 1] +
                 z0_arr[r2 + x - 1])) /
               ((T)8.0 * pixel_size);
      T dzdy =
          ((z0_arr[r2 + x - 1] + (T)2.0 * z0_arr[r2 + x] + z0_arr[r2 + x + 1]) -
           (z0_arr[r0 + x - 1] + (T)2.0 * z0_arr[r0 + x] +
            z0_arr[r0 + x + 1])) /
          ((T)8.0 * pixel_size);
      slp = atan(sqrt(dzdx * dzdx + dzdy * dzdy));
    }
  }
  slope_out[idx] = slp;

  // 32-azimuth mip-pyramid SVF + Openness
  T svf_sum = (T)0.0;
  T pos_sum = (T)0.0;
  T neg_sum = (T)0.0;
  int valid_az = 0;
  const T half_pi = (T)(0.5 * PI_D);
  for (int a = 0; a < N_AZ; ++a) {
    T dx = az_dx[a], dy = az_dy[a];
    T max_up = (T)(-1e30);
    T max_dn = (T)(-1e30);
    bool any_s = false;
#pragma unroll 4
    for (int k = 0; k < N_STEPS; ++k) {
      T r = radii[k];
      T zv = (T)0.0;
      if (mip.sample(c_mip_lvl[k], (T)x + dx * r, (T)y + dy * r, zv)) {
        T inv_r = (T)1.0 / (r * pixel_size);
        T up = (zv - zc) * inv_r;
        T dn = (zc - zv) * inv_r;
        if (up > max_up)
          max_up = up;
        if (dn > max_dn)
          max_dn = dn;
        any_s = true;
      }
    }
    if (any_s) {
      T ang_up = atan(max_up);
      T ang_dn = atan(max_dn);
      T clamped_up = (ang_up > (T)0.0) ? ang_up : (T)0.0;
      svf_sum += (T)1.0 - sin(clamped_up);
      pos_sum += half_pi - ang_up;
      neg_sum += half_pi - ang_dn;
      valid_az++;
    }
  }
  if (valid_az > 0) {
    T inv_az = (T)1.0 / (T)valid_az;
    svf_out[idx] = svf_sum * inv_az;
    pos_open_out[idx] = pos_sum * inv_az;
    neg_open_out[idx] = neg_sum * inv_az;
  } else {
    svf_out[idx] = (T)1.0;
    pos_open_out[idx] = half_pi;
    neg_open_out[idx] = half_pi;
  }
}

// Fused multi-scale circular steep-wall pit / skylight matched filter
template <typename T>
__global__ void ring_pit_matched_kernel(MipDeviceView<T> mip, const T *svf_in,
                                        T pixel_size, T *pit_score_out,
                                        T *pit_depth_out, T *pit_radius_out,
                                        T *pit_dd_out, T *pit_wall_frac_out,
                                        T *pit_rim_lip_out) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  int W = mip.w[0], H = mip.h[0];
  if (x >= W || y >= H)
    return;
  size_t idx = (size_t)y * W + x;
  if (!mip.valid[0][idx]) {
    pit_score_out[idx] = (T)0.0;
    pit_depth_out[idx] = (T)0.0;
    pit_radius_out[idx] = (T)0.0;
    pit_dd_out[idx] = (T)0.0;
    pit_wall_frac_out[idx] = (T)0.0;
    pit_rim_lip_out[idx] = (T)0.0;
    return;
  }

  const T *radii, *az_dx, *az_dy, *pit_radii, *paz_dx, *paz_dy;
  get_const_arrays<T>(radii, az_dx, az_dy, pit_radii, paz_dx, paz_dy);

  T zc = mip.data[0][idx];
  T svf_val = svf_in[idx];
  T sky_occ = ((T)1.0 - svf_val > (T)0.0) ? ((T)1.0 - svf_val) : (T)0.0;

  T best_score = (T)0.0;
  T best_depth = (T)0.0;
  T best_rad_m = (T)0.0;
  T best_dd = (T)0.0;
  T best_wfrac = (T)0.0;
  T best_lip = (T)0.0;

  // Fast pre-gate: any steep pit / crater floor has non-zero sky occlusion
  if (sky_occ > (T)0.02) {
    for (int ri = 0; ri < N_PIT_RADII; ++ri) {
      T r = pit_radii[ri];
      int ml = c_pit_mip[ri];

      // 4 cardinal inner floor samples at 0.35 * r (vetoes 1-pixel stereo
      // glitches)
      T r_in = (T)0.35 * r;
      T zi0, zi1, zi2, zi3;
      if (!mip.sample(ml, (T)x + r_in, (T)y, zi0) ||
          !mip.sample(ml, (T)x - r_in, (T)y, zi1) ||
          !mip.sample(ml, (T)x, (T)y + r_in, zi2) ||
          !mip.sample(ml, (T)x, (T)y - r_in, zi3)) {
        continue;
      }
      T z_in_mean = (T)0.25 * (zi0 + zi1 + zi2 + zi3);
      T z_floor = (T)0.5 * (zc + z_in_mean);

      T r_rim = (T)1.25 * r;
      T r_out = (T)1.85 * r;
      T z_rim_arr[N_PIT_AZ];
      T z_rim_sum = (T)0.0;
      T z_out_sum = (T)0.0;
      bool ok = true;

      for (int a = 0; a < N_PIT_AZ; ++a) {
        T dx = paz_dx[a], dy = paz_dy[a];
        T zr, zo;
        if (!mip.sample(ml, (T)x + dx * r_rim, (T)y + dy * r_rim, zr) ||
            !mip.sample(ml, (T)x + dx * r_out, (T)y + dy * r_out, zo)) {
          ok = false;
          break;
        }
        z_rim_arr[a] = zr;
        z_rim_sum += zr;
        z_out_sum += zo;
      }
      if (!ok)
        continue;

      T z_rim_mean = z_rim_sum / (T)N_PIT_AZ;
      T z_out_mean = z_out_sum / (T)N_PIT_AZ;
      T depth = z_rim_mean - z_floor;
      if (depth < (T)2.0)
        continue;

      // Require inner 0.35r core to also be depressed (kills single-pixel noise
      // spikes)
      if ((z_rim_mean - z_in_mean) < (T)0.40 * depth)
        continue;

      T dz_min = (T)1e30;
      int cnt_wall = 0;
      T rim_var = (T)0.0;
      for (int a = 0; a < N_PIT_AZ; ++a) {
        T dza = z_rim_arr[a] - z_floor;
        if (dza < dz_min)
          dz_min = dza;
        if (dza >= (T)0.55 * depth)
          cnt_wall++;
        T diff = z_rim_arr[a] - z_rim_mean;
        rim_var += diff * diff;
      }
      if (dz_min <= (T)0.0)
        continue;

      T rim_rms = sqrt(rim_var / (T)N_PIT_AZ);
      T wall_frac = (T)cnt_wall / (T)N_PIT_AZ;
      T rad_m = r * pixel_size;
      T dd = depth / ((T)2.0 * rad_m);

      T sym_w = dz_min / ((T)0.50 * depth);
      if (sym_w > (T)1.0)
        sym_w = (T)1.0;
      if (sym_w < (T)0.0)
        sym_w = (T)0.0;

      T out_drop = z_out_mean - z_floor;
      T plateau_w = out_drop / ((T)0.75 * depth);
      if (plateau_w > (T)1.0)
        plateau_w = (T)1.0;
      if (plateau_w < (T)0.0)
        plateau_w = (T)0.0;

      T flat_w = exp(-(rim_rms / (depth + (T)1.0)) * (T)1.2);
      T capped_d = (depth < (T)40.0) ? depth : (T)40.0;
      T depth_w = sqrt(capped_d / (T)8.0);

      T score = (dd / (T)0.20) * (sky_occ / (T)0.25) * wall_frac * sym_w *
                plateau_w * flat_w * depth_w;
      if (score > best_score) {
        best_score = score;
        best_depth = depth;
        best_rad_m = rad_m;
        best_dd = dd;
        best_wfrac = wall_frac;
        best_lip = (z_rim_mean - z_out_mean) / depth;
      }
    }
  }

  pit_score_out[idx] = best_score;
  pit_depth_out[idx] = best_depth;
  pit_radius_out[idx] = best_rad_m;
  pit_dd_out[idx] = best_dd;
  pit_wall_frac_out[idx] = best_wfrac;
  pit_rim_lip_out[idx] = best_lip;
}

} // namespace

// Workspace and outputs are allocated by the caller on the active device.
extern "C" int terrain_cuda(const double *dem, int h, int w, double pixel_size,
                            const double *kernel, int radius, void **buffers,
                            cudaStream_t stream) {
  MipDeviceView<double> view;
  for (int i = 0; i < 4; ++i) {
    view.h[i] = (h + (1 << i) - 1) >> i;
    view.w[i] = (w + (1 << i) - 1) >> i;
    view.data[i] = (double *)buffers[i];
    view.valid[i] = (uint8_t *)buffers[4 + i];
  }
  auto tmp = (double *)buffers[8], weight = (double *)buffers[9];
  auto out = (double *)buffers[10];
  size_t n = size_t(h) * w;
  dim3 block(16, 16), grid((w + 15) / 16, (h + 15) / 16);
  sanitize_kernel<double><<<(n + 255) / 256, 256, 0, stream>>>(
      dem, (double *)buffers[0], (uint8_t *)buffers[4], n);
  for (int i = 1; i < 4; ++i) {
    dim3 g((view.w[i] + 15) / 16, (view.h[i] + 15) / 16);
    downsample_kernel<double><<<g, block, 0, stream>>>(
        view.data[i - 1], view.valid[i - 1], view.h[i - 1], view.w[i - 1],
        (double *)buffers[i], (uint8_t *)buffers[4 + i], view.h[i], view.w[i]);
  }
  gauss_h_kernel<double><<<grid, block, 0, stream>>>(
      view.data[0], view.valid[0], h, w, kernel, radius, tmp, weight);
  gauss_v_kernel<double>
      <<<grid, block, 0, stream>>>(view.data[0], view.valid[0], tmp, weight, h,
                                   w, kernel, radius, out + 3 * n);
  svf_openness_slope_kernel<double><<<grid, block, 0, stream>>>(
      view, pixel_size, out, out + n, out + 2 * n, out + 4 * n);
  ring_pit_matched_kernel<double><<<grid, block, 0, stream>>>(
      view, out, pixel_size, out + 5 * n, out + 6 * n, out + 7 * n, out + 8 * n,
      out + 9 * n, out + 10 * n);
  return cudaGetLastError();
}
