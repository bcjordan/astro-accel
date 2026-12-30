#include <algorithm>
#include <vector>

#include <immintrin.h>

// Retain up to ten independent vectors through the whole channel loop.
// Masked loads preserve bounds at the last channel and the end of a row.
template <int V>
static inline void accumulate(const double *x, const int *d, int C, int T,
                              int n, double *y) {
  __m256d sums[V]{};
  int r = n - 4 * (V - 1);
  auto mask = _mm256_set_epi64x(-(r >= 4), -(r >= 3), -(r >= 2), -1LL);
  for (int c = 0; c < C; c++) {
    auto a = x + size_t(c) * T + d[c];
    for (int j = 0; j < V - 1; j++)
      sums[j] = _mm256_add_pd(sums[j], _mm256_loadu_pd(a + 4 * j));
    sums[V - 1] =
        _mm256_add_pd(sums[V - 1], _mm256_maskload_pd(a + 4 * (V - 1), mask));
  }
  for (int j = 0; j < V - 1; j++)
    _mm256_storeu_pd(y + 4 * j, sums[j]);
  _mm256_maskstore_pd(y + 4 * (V - 1), mask, sums[V - 1]);
}

// Channel-major input. Each DM owns an independent row, with no wraparound.
extern "C" void search(const double *x, const int *delays, const int *widths,
                       const double *scale, double *out, int C, int T, int D,
                       int N, int W, int threads, int blocked) {
#pragma omp parallel num_threads(threads)
  {
    std::vector<double> prefix(N + 1);
#pragma omp for schedule(static)
    for (int d = 0; d < D; ++d) {
      std::fill(prefix.begin(), prefix.end(), 0.);
      switch (blocked ? (N + 3) / 4 : 0) {
#define TILE(V)                                                                \
  case V:                                                                      \
    accumulate<V>(x, delays + d * C, C, T, N, prefix.data() + 1);              \
    break;
        TILE(1)
        TILE(2) TILE(3) TILE(4) TILE(5) TILE(6) TILE(7) TILE(8) TILE(9) TILE(10)
#undef TILE
      default:
        for (int c = 0; c < C; ++c) {
          const double *row = x + size_t(c) * T + delays[d * C + c];
#pragma omp simd
          for (int t = 0; t < N; ++t)
            prefix[t + 1] += row[t];
        }
      }
      for (int t = 1; t <= N; ++t)
        prefix[t] += prefix[t - 1];
      for (int w = 0; w < W; ++w) {
        double *dst = out + (size_t(d) * W + w) * N;
        int n = N - widths[w] + 1;
#pragma omp simd
        for (int t = 0; t < n; ++t)
          dst[t] = (prefix[t + widths[w]] - prefix[t]) * scale[w];
        std::fill(dst + n, dst + N, 0.);
      }
    }
  }
}
