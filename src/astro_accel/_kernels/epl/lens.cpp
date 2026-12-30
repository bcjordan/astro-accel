#include "ray.h"
#include <immintrin.h>
extern "C" void evaluate(int count, int size, const double *p, const double *x,
                         const double *y, const double *data, double *out,
                         int maps, double sx, double sy, int fixed,
                         int threads) {
#pragma omp parallel for num_threads(threads) schedule(dynamic, 16)
  for (int i = 0; i < count; i++) {
    double z[576];
    if (maps) {
      for (int j = 0; j < size; j++)
        trace(p + 7 * i, x[j], y[j], out + 4 * (size_t(i) * size + j), sx, sy,
              fixed);
      continue;
    }
    for (int j = 0; j < 576; j++)
      z[j] = trace<double>(p + 7 * i, x[j], y[j], nullptr, sx, sy, false);
    __m256d total = _mm256_setzero_pd();
    for (int j = 0; j < 576; j += 4) {
      auto model = _mm256_setr_pd(blur(z, j), blur(z, j + 1), blur(z, j + 2),
                                  blur(z, j + 3));
      auto diff = _mm256_sub_pd(model, _mm256_loadu_pd(data + j));
      total = _mm256_add_pd(total, _mm256_mul_pd(diff, diff));
    }
    double a[4];
    _mm256_storeu_pd(a, total);
    out[i] = (a[0] + a[1]) + (a[2] + a[3]);
  }
}
