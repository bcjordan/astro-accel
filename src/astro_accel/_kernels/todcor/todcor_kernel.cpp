#include "score.h"
#include <immintrin.h>
#include <vector>
extern "C" void rows(int batch, int n, int stride, int same, int threads,
                     const double *gram, const double *a, const double *b,
                     const double *u, const double *v, double *out) {
  int k = (n - 1) / stride + 1;
  std::vector<int> q(n);
  std::vector<double> fraction(n);
  for (int j = 0; j < n; j++) {
    q[j] = std::min(j / stride, k - 2);
    fraction[j] = double(j - stride * q[j]) / stride;
  }
#pragma omp parallel num_threads(threads)
  {
    std::vector<double> scores(n), ratios(n);
#pragma omp for schedule(static)
    for (int t = 0; t < batch * n; t++) {
      int i = t % n, off = t - i, start = same ? i : 0;
      int j = start;
      auto g = gram + (t / n) * k * k;
      auto h = g + q[i] * k;
      auto F = _mm256_set1_pd(fraction[i]), A = _mm256_set1_pd(a[t]),
           U = _mm256_set1_pd(u[t]);
      auto one = _mm256_set1_pd(1), zero = _mm256_setzero_pd();
      for (; j + 4 <= n; j += 4) {
        auto idx = _mm_loadu_si128((const __m128i *)(q.data() + j));
        auto G = _mm256_loadu_pd(fraction.data() + j);
        auto interp = [&](const double *ptr) {
          auto left = _mm256_i32gather_pd(ptr, idx, 8);
          return left + G * (_mm256_i32gather_pd(ptr + 1, idx, 8) - left);
        };
        auto x = interp(h), y = interp(h + k);
        auto B = _mm256_loadu_pd(b + off + j);
        auto C = (x + F * (y - x)) * U * _mm256_loadu_pd(v + off + j);
        auto D = A - C * B, E = B - C * A;
        auto valid = _mm256_and_pd(_mm256_cmp_pd(D, zero, _CMP_GT_OQ),
                                   _mm256_cmp_pd(E, zero, _CMP_GT_OQ));
        valid = _mm256_and_pd(
            valid, _mm256_cmp_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.), C), one,
                                 _CMP_LT_OQ));
        auto M = _mm256_blendv_pd(one, _mm256_max_pd(D, E), valid);
        auto L = _mm256_blendv_pd(one, D / M, valid),
             R = _mm256_and_pd(E / M, valid);
        auto S = (L * A + R * B) /
                 _mm256_sqrt_pd((L - R) * (L - R) + (L + L) * R * (one + C));
        _mm256_storeu_pd(scores.data() + j,
                         _mm256_max_pd(S, _mm256_max_pd(A, B)));
      }
      for (; j < n; j++)
        scores[j] = cell(i, j, n, stride, g, a + off, b + off, u + off, v + off,
                         ratios[j]);
      int best = start;
      for (int j = start + 1; j < n; j++)
        if (scores[j] > scores[best])
          best = j;
      out[3 * t] = cell(i, best, n, stride, g, a + off, b + off, u + off,
                        v + off, ratios[best]);
      out[3 * t + 1] = best;
      out[3 * t + 2] = ratios[best];
    }
  }
}
