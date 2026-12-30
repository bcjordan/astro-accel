#include "green.h"
#include <immintrin.h>
extern "C" void design(int L, int n, int threads, const double *g,
                       double *out) {
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads)
  for (int i = 0; i < n; i++)
    green::row(L, g[3 * i], g[3 * i + 1], g[3 * i + 2],
               out + i * (L + 1) * (L + 1));
}
extern "C" void moments(double h, double *F) { green::moments(h, false, F); }

// Four maps by eight samples, inner loop over coefficients, contiguous
// design rows in transposed storage. Tail samples use scalar dot products.
extern "C" void batch(int m, int n, int k, int threads, const double *a,
                      const double *bt, double *out) {
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int i = 0; i < m; i += 4) {
    int j = 0;
    if (i + 4 <= m)
      for (; j + 8 <= n; j += 8) {
        __m256d s[4][2] = {};
        for (int p = 0; p < k; p++) {
          auto x = _mm256_loadu_pd(bt + p * n + j),
               y = _mm256_loadu_pd(bt + p * n + j + 4);
          for (int t = 0; t < 4; t++) {
            auto z = _mm256_set1_pd(a[(i + t) * k + p]);
            s[t][0] = _mm256_fmadd_pd(x, z, s[t][0]);
            s[t][1] = _mm256_fmadd_pd(y, z, s[t][1]);
          }
        }
        for (int t = 0; t < 4; t++)
          for (int h = 0; h < 2; h++)
            _mm256_storeu_pd(out + (i + t) * n + j + 4 * h, s[t][h]);
      }
    for (; j < n; j++)
      for (int t = i; t < std::min(i + 4, m); t++) {
        double s = 0;
        for (int p = 0; p < k; p++)
          s += a[t * k + p] * bt[p * n + j];
        out[t * n + j] = s;
      }
  }
}
// Restore cadence order after sharing total and unocculted rows.
extern "C" void restore(int m, int n, int k, int threads, const double *src,
                        const int *index, double *out) {
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int i = 0; i < m; i++) {
    const double *row = src + i * k;
    for (int j = 0; j < n; j++)
      out[i * n + j] = row[index[j]];
  }
}
