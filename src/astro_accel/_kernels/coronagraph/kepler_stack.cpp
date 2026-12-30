// coronagraph_kepler_stack_cpu — C++17 / OpenMP / AVX2 exact FP64 curved
// shift-and-stack
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>

static inline double sample_bilinear_f64(const double *__restrict__ plane,
                                         int w, double xx, double yy, int h) {
  int i = (int)std::floor(xx);
  int j = (int)std::floor(yy);
  if (i < 0)
    i = 0;
  if (j < 0)
    j = 0;
  if (i > w - 2)
    i = w - 2;
  if (j > h - 2)
    j = h - 2;
  double a = xx - (double)i;
  double b = yy - (double)j;
  const double *p = plane + (size_t)j * (size_t)w + (size_t)i;
  return p[0] * (1.0 - b) * (1.0 - a) + p[1] * (1.0 - b) * a +
         p[w] * b * (1.0 - a) + p[w + 1] * b * a;
}

extern "C" void coronagraph_kepler_stack_full_fp64(
    const double *__restrict__ psi, const double *__restrict__ phi,
    const double *__restrict__ offsets, double *__restrict__ out_raw,
    double *__restrict__ out_trim2, int32_t *__restrict__ out_nvalid,
    double *__restrict__ out_halfmin, int K, int T, int H, int W,
    int min_valid) {
  size_t hw = (size_t)H * (size_t)W;
  int half = T / 2;

#pragma omp parallel for collapse(2) schedule(static)
  for (int k = 0; k < K; ++k) {
    for (int y = 0; y < H; ++y) {
      const double *off_k = offsets + (size_t)k * (size_t)T * 2;
      size_t row_base = (size_t)k * hw + (size_t)y * (size_t)W;
      for (int x = 0; x < W; ++x) {
        double s = 0.0, f = 0.0;
        double s1 = 0.0, f1 = 0.0;
        double s2 = 0.0, f2 = 0.0;
        double max1_u = -1e300, max1_z = 0.0;
        double max2_u = -1e300, max2_z = 0.0;
        int nvalid = 0;

        for (int t = 0; t < T; ++t) {
          double xx = (double)x + off_k[2 * t];
          double yy = (double)y + off_k[2 * t + 1];
          if (xx < 0.0 || xx > (double)(W - 1) || yy < 0.0 ||
              yy > (double)(H - 1))
            continue;
          size_t base = (size_t)t * hw;
          double z = sample_bilinear_f64(phi + base, W, xx, yy, H);
          if (z <= 0.0)
            continue;
          double u = sample_bilinear_f64(psi + base, W, xx, yy, H);
          s += u;
          f += z;
          nvalid++;
          if (t < half) {
            s1 += u;
            f1 += z;
          } else {
            s2 += u;
            f2 += z;
          }
          if (u > max1_u) {
            max2_u = max1_u;
            max2_z = max1_z;
            max1_u = u;
            max1_z = z;
          } else if (u > max2_u) {
            max2_u = u;
            max2_z = z;
          }
        }
        size_t oidx = row_base + (size_t)x;
        out_nvalid[oidx] = nvalid;
        if (nvalid < min_valid || f <= 0.0) {
          out_raw[oidx] = 0.0;
          out_trim2[oidx] = 0.0;
          out_halfmin[oidx] = 0.0;
        } else {
          out_raw[oidx] = s / std::sqrt(f);
          double f_t2 = f - max1_z - max2_z;
          out_trim2[oidx] = (f_t2 > 1e-30 && nvalid >= min_valid + 2)
                                ? ((s - max1_u - max2_u) / std::sqrt(f_t2))
                                : 0.0;
          double snr1 = (f1 > 1e-30) ? (s1 / std::sqrt(f1)) : 0.0;
          double snr2 = (f2 > 1e-30) ? (s2 / std::sqrt(f2)) : 0.0;
          out_halfmin[oidx] = std::min(snr1, snr2);
        }
      }
    }
  }
}
