#include "ray.h"
#include <immintrin.h>
extern "C" void evaluate(int n, int threads, const double *p,
                         const double *data, const double *w, const double *psf,
                         double offset, double *out) {
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int m = 0; m < n; m++) {
    Lens<double> lens(p + 7 * m);
    double a[52 * 52] = {}, model[2304];
    for (int i = 0; i < 2304; i++)
      a[(i / 48 + 2) * 52 + i % 48 + 2] = lens.pixel(i, offset);
    for (int i = 0; i < 2304; i += 4) {
      __m256d value = _mm256_setzero_pd();
      for (int j = 0; j < 25; j++) {
        auto x = _mm256_loadu_pd(a + (i / 48 + j / 5) * 52 + i % 48 + j % 5);
        value =
            _mm256_add_pd(value, _mm256_mul_pd(x, _mm256_set1_pd(psf[24 - j])));
      }
      _mm256_storeu_pd(model + i, value);
    }
    double cross = 0, norm = 0, chi = 0;
#pragma omp simd reduction(+ : cross, norm)
    for (int i = 0; i < 2304; i++) {
      cross += w[i] * model[i] * data[i];
      norm += w[i] * model[i] * model[i];
    }
    double amp = cross / norm;
#pragma omp simd reduction(+ : chi)
    for (int i = 0; i < 2304; i++) {
      double r = data[i] - amp * model[i];
      chi += w[i] * r * r;
    }
    out[2 * m] = chi;
    out[2 * m + 1] = amp;
  }
}
