#include <algorithm>
#include <cmath>
#include <immintrin.h>
// GNU libmvec AVX2 exponential, no global fast-math.
extern "C" __m256d _ZGVdN4v_exp(__m256d);
extern "C" void batch(const double *a, const double *s, double *out, int count,
                      int n) {
#pragma omp parallel for schedule(dynamic, 4) num_threads(4)
  for (int i = 0; i < count; i++) {
    auto p = s + 5 * i;
    double u = p[0], v = p[1], b = p[2], c = p[3], d = p[4], start = 0;
    for (int it = 0; it < 200; it++) {
      double det = b * d - c * c, h = (b + d - std::hypot(b - d, 2 * c)) / 2,
             t = sqrt(h);
      if (!it)
        start = t;
      __m256d sums[7] = {};
      for (int y = 0; y < n; y++) {
        auto Y = _mm256_set1_pd(y - v);
        for (int x = 0; x < n; x += 4) {
          auto X = _mm256_set_pd(x + 3 - u, x + 2 - u, x + 1 - u, x - u);
          auto r = (d * X * X - 2 * c * X * Y + b * Y * Y) / det;
          auto w =
              _mm256_loadu_pd(a + (i * n + y) * n + x) * _ZGVdN4v_exp(-.5 * r);
          sums[0] += w;
          sums[1] += w * X;
          sums[2] += w * Y;
          sums[3] += w * (X * X);
          sums[4] += w * (X * Y);
          sums[5] += w * (Y * Y);
          sums[6] += w * r * r;
        }
      }
      double z[7];
      for (int j = 0; j < 7; j++) {
        auto q = sums[j];
        z[j] = (q[0] + q[1]) + (q[2] + q[3]);
      }
      double A = z[0];
      if (!(A > 0))
        break;
      double step[] = {2 * z[1] / (A * t), 2 * z[2] / (A * t),
                       4 * (z[3] / A - .5 * b) / h, 4 * (z[4] / A - .5 * c) / h,
                       4 * (z[5] / A - .5 * d) / h};
      double err = 0;
      for (auto &e : step) {
        e = std::clamp(e, -.25, .25);
        err = std::max(err, fabs(e));
      }
      u += step[0] * t;
      v += step[1] * t;
      b += step[2] * h;
      c += step[3] * h;
      d += step[4] * h;
      if (!(b > 0 && b * d - c * c >= 1e-8 && fabs(u - p[0]) <= 8 &&
            fabs(v - p[1]) <= 8))
        break;
      if (err * std::max(1., start / t) <= 1e-10) {
        double res[] = {u, v, b, c, d, A, z[6] / A};
        std::copy(res, res + 7, out + 7 * i);
        break;
      }
    }
  }
}
