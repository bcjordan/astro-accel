#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int N_AZ = 32;
constexpr int N_STEPS = 16;
constexpr int N_PIT_RADII = 8;
constexpr int N_PIT_AZ = 16;
constexpr double PI_D = 3.14159265358979323846;

constexpr double RADII_D[N_STEPS] = {1.0,  2.0,  3.0,  4.0,  6.0,  8.0,
                                     12.0, 16.0, 20.0, 24.0, 32.0, 40.0,
                                     48.0, 64.0, 80.0, 96.0};
constexpr int MIP_LVL[N_STEPS] = {0, 0, 0, 0, 1, 1, 1, 2,
                                  2, 2, 2, 3, 3, 3, 3, 3};
constexpr double PIT_RADII_D[N_PIT_RADII] = {3.0,  4.5,  7.0,  10.0,
                                             15.0, 22.0, 32.0, 45.0};
constexpr int PIT_MIP[N_PIT_RADII] = {0, 0, 0, 0, 1, 1, 2, 2};

template <typename T> struct MipHost {
  std::vector<T> data[4];
  std::vector<uint8_t> valid[4];
  int h[4], w[4];

  void build(const T *dem, int H, int W) {
    h[0] = H;
    w[0] = W;
    size_t N = (size_t)H * W;
    data[0].resize(N);
    valid[0].resize(N);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
      T v = dem[i];
      if (std::isfinite(v) && v > (T)-50000.0 && v < (T)50000.0) {
        data[0][i] = v;
        valid[0][i] = 1;
      } else {
        data[0][i] = (T)0.0;
        valid[0][i] = 0;
      }
    }
    for (int l = 1; l < 4; ++l) {
      int ph = h[l - 1], pw = w[l - 1];
      int ch = (ph + 1) / 2, cw = (pw + 1) / 2;
      h[l] = ch;
      w[l] = cw;
      data[l].resize((size_t)ch * cw);
      valid[l].resize((size_t)ch * cw);
      const T *prev = data[l - 1].data();
      const uint8_t *pval = valid[l - 1].data();
      T *cur = data[l].data();
      uint8_t *cval = valid[l].data();
#pragma omp parallel for schedule(static)
      for (int y = 0; y < ch; ++y) {
        int y0 = 2 * y, y1 = std::min(y0 + 1, ph - 1);
        for (int x = 0; x < cw; ++x) {
          int x0 = 2 * x, x1 = std::min(x0 + 1, pw - 1);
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
      }
    }
  }

  inline bool sample(int lvl, T gx, T gy, T &out_val) const {
    T scale = (T)(1 << lvl);
    T fx = (gx + (T)0.5) / scale - (T)0.5;
    T fy = (gy + (T)0.5) / scale - (T)0.5;
    int W = w[lvl], H = h[lvl];
    if (fx < (T)0.0 || fy < (T)0.0 || fx > (T)(W - 1) || fy > (T)(H - 1))
      return false;
    int x0 = (int)std::floor(fx);
    int y0 = (int)std::floor(fy);
    int x1 = std::min(x0 + 1, W - 1);
    int y1 = std::min(y0 + 1, H - 1);
    T tx = fx - (T)x0, ty = fy - (T)y0;
    const T *d = data[lvl].data();
    const uint8_t *v = valid[lvl].data();
    size_t i00 = (size_t)y0 * W + x0, i01 = (size_t)y0 * W + x1;
    size_t i10 = (size_t)y1 * W + x0, i11 = (size_t)y1 * W + x1;
    if (!(v[i00] & v[i01] & v[i10] & v[i11]))
      return false;
    T v0 = d[i00] * ((T)1.0 - tx) + d[i01] * tx;
    T v1 = d[i10] * ((T)1.0 - tx) + d[i11] * tx;
    out_val = v0 * ((T)1.0 - ty) + v1 * ty;
    return true;
  }
};

template <typename T>
void run_cpu_impl(const T *dem, int H, int W, T pixel_size, T lrm_sigma,
                  T *svf_out, T *pos_open_out, T *neg_open_out, T *lrm_out,
                  T *slope_out, T *pit_score_out, T *pit_depth_out,
                  T *pit_radius_out, T *pit_dd_out, T *pit_wall_frac_out,
                  T *pit_rim_lip_out) {
  MipHost<T> mip;
  mip.build(dem, H, W);
  size_t N = (size_t)H * W;

  // 1. Separable Gaussian LRM
  int radius = std::max(1, (int)std::ceil((double)lrm_sigma * 3.0));
  int klen = 2 * radius + 1;
  std::vector<T> kern(klen);
  double ksum = 0.0;
  for (int i = -radius; i <= radius; ++i) {
    double v = std::exp(-0.5 * ((double)i / (double)lrm_sigma) *
                        ((double)i / (double)lrm_sigma));
    kern[i + radius] = (T)v;
    ksum += v;
  }
  for (int i = 0; i < klen; ++i)
    kern[i] = (T)((double)kern[i] / ksum);

  std::vector<T> tmp_val(N, (T)0.0), tmp_wgt(N, (T)0.0);
  const T *z0 = mip.data[0].data();
  const uint8_t *v0 = mip.valid[0].data();

#pragma omp parallel for schedule(static)
  for (int y = 0; y < H; ++y) {
    const T *row = z0 + (size_t)y * W;
    const uint8_t *vrow = v0 + (size_t)y * W;
    for (int x = 0; x < W; ++x) {
      size_t idx = (size_t)y * W + x;
      if (!vrow[x])
        continue;
      int x_lo = std::max(0, x - radius), x_hi = std::min(W - 1, x + radius);
      T sv = (T)0.0, sw = (T)0.0;
      for (int xx = x_lo; xx <= x_hi; ++xx) {
        if (vrow[xx]) {
          T kw = kern[xx - x + radius];
          sv += row[xx] * kw;
          sw += kw;
        }
      }
      tmp_val[idx] = sv;
      tmp_wgt[idx] = sw;
    }
  }

#pragma omp parallel for schedule(static)
  for (int y = 0; y < H; ++y) {
    int y_lo = std::max(0, y - radius), y_hi = std::min(H - 1, y + radius);
    for (int x = 0; x < W; ++x) {
      size_t idx = (size_t)y * W + x;
      if (!v0[idx]) {
        lrm_out[idx] = (T)0.0;
        continue;
      }
      T sv = (T)0.0, sw = (T)0.0;
      for (int yy = y_lo; yy <= y_hi; ++yy) {
        size_t o = (size_t)yy * W + x;
        T kw = kern[yy - y + radius];
        sv += tmp_val[o] * kw;
        sw += tmp_wgt[o] * kw;
      }
      lrm_out[idx] = (sw > (T)1e-12) ? (z0[idx] - sv / sw) : (T)0.0;
    }
  }

  // Precompute azimuth vectors
  T az_dx[N_AZ], az_dy[N_AZ];
  for (int a = 0; a < N_AZ; ++a) {
    double th = (2.0 * PI_D * a) / N_AZ;
    az_dx[a] = (T)std::cos(th);
    az_dy[a] = (T)std::sin(th);
  }
  T paz_dx[N_PIT_AZ], paz_dy[N_PIT_AZ];
  for (int a = 0; a < N_PIT_AZ; ++a) {
    double th = (2.0 * PI_D * a) / N_PIT_AZ;
    paz_dx[a] = (T)std::cos(th);
    paz_dy[a] = (T)std::sin(th);
  }
  const T half_pi = (T)(0.5 * PI_D);

// 2. SVF + Openness + Slope + Ring Pit Matched Filter
#pragma omp parallel for schedule(dynamic, 8)
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      size_t idx = (size_t)y * W + x;
      if (!v0[idx]) {
        svf_out[idx] = pos_open_out[idx] = neg_open_out[idx] = slope_out[idx] =
            (T)0.0;
        pit_score_out[idx] = pit_depth_out[idx] = pit_radius_out[idx] = (T)0.0;
        pit_dd_out[idx] = pit_wall_frac_out[idx] = pit_rim_lip_out[idx] =
            (T)0.0;
        continue;
      }
      T zc = z0[idx];

      // Slope
      T slp = (T)0.0;
      if (x > 0 && x < W - 1 && y > 0 && y < H - 1) {
        size_t r0 = (size_t)(y - 1) * W, r1 = (size_t)y * W,
               r2 = (size_t)(y + 1) * W;
        if (v0[r0 + x - 1] && v0[r0 + x] && v0[r0 + x + 1] && v0[r1 + x - 1] &&
            v0[r1 + x + 1] && v0[r2 + x - 1] && v0[r2 + x] && v0[r2 + x + 1]) {
          T dzdx =
              ((z0[r0 + x + 1] + (T)2.0 * z0[r1 + x + 1] + z0[r2 + x + 1]) -
               (z0[r0 + x - 1] + (T)2.0 * z0[r1 + x - 1] + z0[r2 + x - 1])) /
              ((T)8.0 * pixel_size);
          T dzdy = ((z0[r2 + x - 1] + (T)2.0 * z0[r2 + x] + z0[r2 + x + 1]) -
                    (z0[r0 + x - 1] + (T)2.0 * z0[r0 + x] + z0[r0 + x + 1])) /
                   ((T)8.0 * pixel_size);
          slp = std::atan(std::sqrt(dzdx * dzdx + dzdy * dzdy));
        }
      }
      slope_out[idx] = slp;

      // SVF + Openness
      T svf_sum = (T)0.0, pos_sum = (T)0.0, neg_sum = (T)0.0;
      int valid_az = 0;
      for (int a = 0; a < N_AZ; ++a) {
        T dx = az_dx[a], dy = az_dy[a];
        T max_up = (T)(-1e30), max_dn = (T)(-1e30);
        bool any_s = false;
        for (int k = 0; k < N_STEPS; ++k) {
          T r = (T)RADII_D[k];
          T zv = (T)0.0;
          if (mip.sample(MIP_LVL[k], (T)x + dx * r, (T)y + dy * r, zv)) {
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
          T ang_up = std::atan(max_up);
          T ang_dn = std::atan(max_dn);
          T clamped_up = (ang_up > (T)0.0) ? ang_up : (T)0.0;
          svf_sum += (T)1.0 - std::sin(clamped_up);
          pos_sum += half_pi - ang_up;
          neg_sum += half_pi - ang_dn;
          valid_az++;
        }
      }
      T svf_val = (valid_az > 0) ? (svf_sum / (T)valid_az) : (T)1.0;
      svf_out[idx] = svf_val;
      pos_open_out[idx] = (valid_az > 0) ? (pos_sum / (T)valid_az) : half_pi;
      neg_open_out[idx] = (valid_az > 0) ? (neg_sum / (T)valid_az) : half_pi;

      // Ring pit matched filter
      T sky_occ = ((T)1.0 - svf_val > (T)0.0) ? ((T)1.0 - svf_val) : (T)0.0;
      T best_score = (T)0.0, best_depth = (T)0.0, best_rad_m = (T)0.0;
      T best_dd = (T)0.0, best_wfrac = (T)0.0, best_lip = (T)0.0;

      if (sky_occ > (T)0.02) {
        for (int ri = 0; ri < N_PIT_RADII; ++ri) {
          T r = (T)PIT_RADII_D[ri];
          int ml = PIT_MIP[ri];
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

          T r_rim = (T)1.25 * r, r_out = (T)1.85 * r;
          T z_rim_arr[N_PIT_AZ];
          T z_rim_sum = (T)0.0, z_out_sum = (T)0.0;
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

          T rim_rms = std::sqrt(rim_var / (T)N_PIT_AZ);
          T wall_frac = (T)cnt_wall / (T)N_PIT_AZ;
          T rad_m = r * pixel_size;
          T dd = depth / ((T)2.0 * rad_m);
          T sym_w = std::clamp(dz_min / ((T)0.50 * depth), (T)0.0, (T)1.0);
          T plateau_w = std::clamp((z_out_mean - z_floor) / ((T)0.75 * depth),
                                   (T)0.0, (T)1.0);
          T flat_w = std::exp(-(rim_rms / (depth + (T)1.0)) * (T)1.2);
          T capped_d = std::min(depth, (T)40.0);
          T depth_w = std::sqrt(capped_d / (T)8.0);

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
  }
}

} // namespace

extern "C" {

int terrain_cpu(const double *dem, int H, int W, double pixel_size,
                double lrm_sigma, double *svf_out, double *pos_open_out,
                double *neg_open_out, double *lrm_out, double *slope_out,
                double *pit_score_out, double *pit_depth_out,
                double *pit_radius_out, double *pit_dd_out,
                double *pit_wall_frac_out, double *pit_rim_lip_out) {
  try {
    run_cpu_impl<double>(dem, H, W, pixel_size, lrm_sigma, svf_out,
                         pos_open_out, neg_open_out, lrm_out, slope_out,
                         pit_score_out, pit_depth_out, pit_radius_out,
                         pit_dd_out, pit_wall_frac_out, pit_rim_lip_out);
  } catch (...) {
    return 1;
  }
  return 0;
}
}
