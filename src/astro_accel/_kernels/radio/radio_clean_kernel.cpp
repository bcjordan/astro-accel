#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <vector>
extern "C" void uv(int m, int mode, const int *idx, const double *w,
                   const double *src, double *dst) {
  if (mode == 1) {
    std::vector<std::vector<int>> bins(65536);
    for (int k = 0; k < m * 49; k++)
      bins[idx[k]].push_back(k);
#pragma omp parallel for num_threads(4)
    for (int i = 0; i < 65536; i++) {
      double a = 0, b = 0;
      for (int k : bins[i]) {
        a += w[k] * src[2 * (k / 49)];
        b += w[k] * src[2 * (k / 49) + 1];
      }
      dst[2 * i] = a;
      dst[2 * i + 1] = b;
    }
  } else if (mode == 0) {
    for (int k = 0; k < m * 49; k++)
      for (int j = 0; j < 2; j++)
        dst[2 * idx[k] + j] += src[2 * (k / 49) + j] * w[k];
  } else {
#pragma omp parallel for num_threads(4)
    for (int i = 0; i < m; i++) {
      double a = 0, b = 0;
      for (int k = i * 49; k < i * 49 + 49; k++) {
        a += w[k] * src[2 * idx[k]];
        b += w[k] * src[2 * idx[k] + 1];
      }
      dst[2 * i] = a;
      dst[2 * i + 1] = b;
    }
  }
}
extern "C" int clean(int active, int limit, double threshold, double *r,
                     const double *p, int *ids, double *flux) {
  constexpr int n = 128, N = n * n;
  int peak = 0;
  for (int i = 1; i < N; i++)
    if (fabs(r[i]) > fabs(r[peak]))
      peak = i;
  std::vector<int> list;
  double bound = 0;
  for (int t = 0; t < limit; t++) {
    double top = fabs(r[peak]);
    if (top <= threshold)
      return t;
    if (active && (list.empty() || bound >= top * .8)) {
      list.clear();
      bound = top * .5;
      for (int i = 0; i < N; i++)
        if (fabs(r[i]) >= bound)
          list.push_back(i);
    }
    ids[t] = peak;
    double f = flux[t] = .1 * r[peak];
    auto fac = _mm256_set1_pd(f);
    auto mx = _mm256_setzero_pd();
    const double *q = p + (n - peak / n) * 256 + n - peak % n;
    for (int y = 0; y < n; y++)
      for (int x = 0; x < n; x += 4) {
        auto d = r + y * n + x;
        auto a =
            _mm256_sub_pd(_mm256_loadu_pd(d),
                          _mm256_mul_pd(fac, _mm256_loadu_pd(q + 256 * y + x)));
        _mm256_storeu_pd(d, a);
        if (!active)
          mx = _mm256_max_pd(mx, _mm256_andnot_pd(_mm256_set1_pd(-0.), a));
      }
    peak = 0;
    if (active) {
      // Unit-normalized PSF. Round up the omitted-pixel envelope.
      bound = std::nextafter(bound + fabs(f), INFINITY);
      for (int i : list)
        if (fabs(r[i]) > fabs(r[peak]))
          peak = i;
      if (fabs(r[peak]) <= bound) {
        for (int i = 0; i < N; i++)
          if (fabs(r[i]) > fabs(r[peak]) ||
              (fabs(r[i]) == fabs(r[peak]) && i < peak))
            peak = i;
        list.clear();
      }
    } else {
      double a[4];
      _mm256_storeu_pd(a, mx);
      double best = *std::max_element(a, a + 4);
      auto target = _mm256_set1_pd(best);
      for (int i = 0; i < N; i += 4) {
        auto v = _mm256_andnot_pd(_mm256_set1_pd(-0.), _mm256_loadu_pd(r + i));
        int mask = _mm256_movemask_pd(_mm256_cmp_pd(v, target, _CMP_EQ_OQ));
        if (mask) {
          peak = i + __builtin_ctz(mask);
          break;
        }
      }
    }
  }
  return limit;
}
// Stable counting sort by destination, keeping the reference summation order.
extern "C" void buckets(int n, const int *idx, int *order, int *offset) {
  std::vector<int> cursor(65536);
  for (int k = 0; k < n; k++)
    offset[idx[k] + 1]++;
  for (int i = 1; i <= 65536; i++)
    offset[i] += offset[i - 1];
  std::copy_n(offset, 65536, cursor.begin());
  for (int k = 0; k < n; k++)
    order[cursor[idx[k]]++] = k;
}
