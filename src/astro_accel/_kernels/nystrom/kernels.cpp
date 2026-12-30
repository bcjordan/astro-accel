#include <cstddef>
#include <immintrin.h>

static double sum4(__m256d x) {
  auto v = _mm_add_pd(_mm256_extractf128_pd(x, 1), _mm256_castpd256_pd128(x));
  return _mm_cvtsd_f64(_mm_hadd_pd(v, v));
}
// Contiguous row blocks and independent accumulator chains for DRAM streaming.
extern "C" void shifted(int n, const double *K, const double *x, double mu,
                        double *y) {
#pragma omp parallel for schedule(static) if (n >= 512)
  for (int i = 0; i < n; ++i) {
    auto row = K + size_t(i) * n;
    __m256d a = _mm256_setzero_pd(), b = a, c = a, d = a;
    int j = 0;
    for (; j + 15 < n; j += 16) {
      a = _mm256_fmadd_pd(_mm256_loadu_pd(row + j), _mm256_loadu_pd(x + j), a);
      b = _mm256_fmadd_pd(_mm256_loadu_pd(row + j + 4),
                          _mm256_loadu_pd(x + j + 4), b);
      c = _mm256_fmadd_pd(_mm256_loadu_pd(row + j + 8),
                          _mm256_loadu_pd(x + j + 8), c);
      d = _mm256_fmadd_pd(_mm256_loadu_pd(row + j + 12),
                          _mm256_loadu_pd(x + j + 12), d);
    }
    double s = sum4(_mm256_add_pd(_mm256_add_pd(a, b), _mm256_add_pd(c, d))) +
               mu * x[i];
    for (; j < n; j++)
      s += row[j] * x[j];
    y[i] = s;
  }
}
// Compute actual squared differences. Avoid cancellation in the energy
// identity.
extern "C" void energies(int m, int n, const double *A, const double *B,
                         double *out) {
#pragma omp parallel for schedule(static) if (m * n >= 262144)
  for (int i = 0; i < m; ++i) {
    auto x = A + size_t(i) * n, y = B + size_t(i) * n;
    __m256d a = _mm256_setzero_pd(), b = a;
    int j = 0;
    for (; j + 3 < n; j += 4) {
      auto u = _mm256_loadu_pd(x + j),
           r = _mm256_sub_pd(u, _mm256_loadu_pd(y + j));
      a = _mm256_fmadd_pd(u, u, a);
      b = _mm256_fmadd_pd(r, r, b);
    }
    double s = sum4(a), t = sum4(b);
    for (; j < n; ++j) {
      s += x[j] * x[j];
      t += (x[j] - y[j]) * (x[j] - y[j]);
    }
    out[i] = s;
    out[m + i] = t;
  }
}
