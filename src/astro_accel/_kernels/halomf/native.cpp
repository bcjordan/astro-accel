#include "common.h"
#include <algorithm>
#include <immintrin.h>
#include <vector>

extern "C" int windows(int count, const double *x, double *w, double *j) {
#pragma omp parallel for
  for (int i = 0; i < count; ++i)
    window(x[i], w[i], j[i]);
  return 0;
}

// Contract four input rows against twelve weighted window columns at once.
// Keep partial sums short to avoid burying the high-k tail in rounding noise.
static void contract(int c, int k, int d, const double *power,
                     const double *bank, double *out) {
#pragma omp parallel for schedule(static)
  for (int r0 = 0; r0 < c; r0 += 16) {
    const int end = std::min(c, r0 + 16);
    for (int t0 = 0; t0 < k; t0 += 128) {
      const int stop = std::min(k, t0 + 128);
      for (int j = 0; j < d; j += 12) {
        for (int r = r0; r < end; r += 4) {
          if (r + 4 <= end && j + 12 <= d) {
            __m256d a[4][3] = {};
            for (int t = t0; t < stop; ++t) {
              auto b0 = _mm256_loadu_pd(bank + t * d + j);
              auto b1 = _mm256_loadu_pd(bank + t * d + j + 4);
              auto b2 = _mm256_loadu_pd(bank + t * d + j + 8);
#pragma GCC unroll 4
              for (int m = 0; m < 4; ++m) {
                auto x = _mm256_broadcast_sd(power + (r + m) * k + t);
                a[m][0] = _mm256_fmadd_pd(x, b0, a[m][0]);
                a[m][1] = _mm256_fmadd_pd(x, b1, a[m][1]);
                a[m][2] = _mm256_fmadd_pd(x, b2, a[m][2]);
              }
            }
            for (int m = 0; m < 4; ++m)
              for (int l = 0; l < 3; ++l) {
                double *ptr = out + (r + m) * d + j + 4 * l;
                _mm256_storeu_pd(ptr,
                                 _mm256_add_pd(a[m][l], _mm256_loadu_pd(ptr)));
              }
          } else {
            for (int i = r; i < std::min(r + 4, end); ++i)
              for (int u = j; u < std::min(j + 12, d); ++u) {
                double a = 0;
                for (int t = t0; t < stop; ++t)
                  a += power[i * k + t] * bank[t * d + u];
                out[i * d + u] += a;
              }
          }
        }
      }
    }
  }
}

extern "C" int evaluate(void *, int c, int k, int n, int nz, int na,
                        const double *power, const double *bank,
                        const double *mass, const double *dl,
                        const double *param, const double *rho,
                        const double *growth, const double *amplitude,
                        double *out) {
  std::vector<double> mom(2 * n * c);
  contract(c, k, 2 * n, power, bank, mom.data());
#pragma omp parallel for schedule(static)
  for (int r = 0; r < c * na * nz; ++r) {
    int i = r / (na * nz), z = r % nz;
    double *row = out + (size_t)r * 11 * n;
    double scale = growth[i * nz + z] * amplitude[(r / nz) % na];
    for (int m = 0; m < n; ++m)
      halo(m, n, mom.data() + i * 2 * n, scale, rho[i], mass[m], param + 7 * z,
           row);
    for (int b = 2; b <= 4; ++b) {
      double *v = row + b * n, *s = v + 6 * n;
      s[n - 1] = 0.;
      for (int j = n - 2; j >= 0; --j)
        s[j] = s[j + 1] + dl[j] * (v[j] + v[j + 1]);
    }
  }
  return 0;
}
