#include <algorithm>
#include <cmath>
#include <immintrin.h>
// Complex arrays are interleaved doubles. The padded lag arrays have 2*N-1
// entries.
extern "C" void clean(int rows, int n, int limit, double gain,
                      const double *cut, const double *rms, const double *beam,
                      double *res, double *out, int *counts) {
#pragma omp parallel for schedule(dynamic, 8)
  for (int i = 0; i < rows; i++) {
    double *x = res + 2LL * i * n, *y = out + 2LL * i * n;
    int t = 0;
    for (; t < limit; t++) {
      double mx = -1;
      int p = 0;
      for (int k = 0; k < n; k++) {
        double a = x[2 * k], b = x[2 * k + 1], v = a * a + b * b;
        if (v > mx) {
          mx = v;
          p = k;
        }
      }
      if (mx <= cut[i] * cut[i])
        break;
      double a = gain * x[2 * p], b = gain * x[2 * p + 1];
      int l = n - 1 - p, k = 0;
      auto va = _mm256_set1_pd(a), vb = _mm256_setr_pd(-b, b, -b, b),
           ab = _mm256_setr_pd(a, b, a, b);
      for (; k + 1 < n; k += 2) {
        auto z = _mm256_loadu_pd(rms + 2 * (l + k));
        auto d = _mm256_add_pd(_mm256_mul_pd(va, z),
                               _mm256_mul_pd(vb, _mm256_permute_pd(z, 5)));
        _mm256_storeu_pd(x + 2 * k,
                         _mm256_sub_pd(_mm256_loadu_pd(x + 2 * k), d));
        auto g = _mm256_setr_pd(beam[l + k], beam[l + k], beam[l + k + 1],
                                beam[l + k + 1]);
        _mm256_storeu_pd(y + 2 * k, _mm256_add_pd(_mm256_loadu_pd(y + 2 * k),
                                                  _mm256_mul_pd(g, ab)));
      }
      if (k < n) {
        auto z = rms + 2 * (l + k);
        x[2 * k] -= a * z[0] - b * z[1];
        x[2 * k + 1] -= a * z[1] + b * z[0];
        y[2 * k] += a * beam[l + k];
        y[2 * k + 1] += b * beam[l + k];
      }
    }
    counts[i] = t;
    for (int k = 0; k < 2 * n; k++)
      y[k] += x[k];
  }
}
