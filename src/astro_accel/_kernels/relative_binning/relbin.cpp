// g++ -O3 -std=c++17 -mavx2 -mfma -fopenmp -fPIC -shared relbin.cpp -o
// relbin.so -lm
#include <cmath>
#include <immintrin.h>
// glibc libmvec, four FP64 lanes
extern "C" __m256d _ZGVdN4v_sin(__m256d);
extern "C" __m256d _ZGVdN4v_cos(__m256d);

extern "C" void likelihood(const double *params, const double *x, int n, int m,
                           double norm, double *y) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i) {
    const auto p = params + 13 * i;
    auto acc = _mm256_setzero_pd();
    int j = 0;
    for (; j + 4 <= m; j += 4) {
      auto phi = _mm256_setzero_pd();
#pragma GCC unroll 12
      for (int k = 0; k < 12; ++k)
        phi = _mm256_fmadd_pd(_mm256_set1_pd(p[k]),
                              _mm256_loadu_pd(x + k * m + j), phi);
      auto c = _ZGVdN4v_cos(phi), s = _ZGVdN4v_sin(phi);
      acc = _mm256_fmadd_pd(c, _mm256_loadu_pd(x + 12 * m + j), acc);
      acc = _mm256_fnmadd_pd(s, _mm256_loadu_pd(x + 13 * m + j), acc);
    }
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, acc);
    double sum = (tmp[0] + tmp[2]) + (tmp[1] + tmp[3]);
    for (; j < m; ++j) {
      double phi = 0;
      for (int k = 0; k < 12; ++k)
        phi += p[k] * x[k * m + j];
      sum += std::cos(phi) * x[12 * m + j] - std::sin(phi) * x[13 * m + j];
    }
    y[i] = p[12] * (sum - .5 * p[12] * norm);
  }
}
