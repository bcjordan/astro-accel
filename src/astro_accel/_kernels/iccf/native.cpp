#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <vector>

// A row contains times, fluxes and right-hand slopes, each of length n.
extern "C" void pack(int m, int n, const double *data, const int *counts,
                     const double *z, double *rows, int *sizes) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i <= m; i++) {
    double *t = rows + 3LL * i * n, *f = t + n, *s = f + n;
    int l = 0;
    for (int j = 0; j < n; j++) {
      long long k = (i - 1LL) * n + j;
      int c = i ? counts[k] : 1;
      if (!c)
        continue;
      t[l] = data[3 * j];
      f[l] = data[3 * j + 1] +
             (i ? z[k] * (data[3 * j + 2] / std::sqrt(double(c))) : 0.);
      if (l)
        s[l - 1] = (f[l] - f[l - 1]) / (t[l] - t[l - 1]);
      l++;
    }
    sizes[i] = l;
  }
}
static inline double sum4(__m256d x) {
  auto pair =
      _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
  return _mm_cvtsd_f64(pair) + _mm_cvtsd_f64(_mm_unpackhi_pd(pair, pair));
}
static inline double pearson(const double *a, const double *b, int n, double ma,
                             double mb) {
  __m256d xx = _mm256_setzero_pd(), yy = xx, xy = xx;
  const auto u = _mm256_set1_pd(ma), v = _mm256_set1_pd(mb);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    const auto x = _mm256_sub_pd(_mm256_loadu_pd(a + i), u);
    const auto y = _mm256_sub_pd(_mm256_loadu_pd(b + i), v);
    xx = _mm256_add_pd(xx, _mm256_mul_pd(x, x));
    yy = _mm256_add_pd(yy, _mm256_mul_pd(y, y));
    xy = _mm256_add_pd(xy, _mm256_mul_pd(x, y));
  }
  double X = sum4(xx), Y = sum4(yy), Z = sum4(xy);
  for (; i < n; i++) {
    double x = a[i] - ma, y = b[i] - mb;
    X += x * x;
    Y += y * y;
    Z += x * y;
  }
  return X > 0 && Y > 0 ? Z / std::sqrt(X * Y) : 0.;
}
static double direct(const double *t, int N, int n, const double *s, int M,
                     int m, double lag, double *y) {
  if (n < 2 || m < 2)
    return 0;
  const double *a = t + N, *b = s + M, *d = b + M;
  int start = 0;
  while (start < n && t[start] + lag < s[0])
    start++;
  int l = 0, j = 0;
  double sx = 0, sy = 0;
  for (int i = start; i < n; i++) {
    double q = t[i] + lag;
    if (q > s[m - 1])
      break;
    while (j + 1 < m && s[j + 1] <= q)
      ++j;
    double v = q == s[j] ? b[j] : b[j] + (q - s[j]) * d[j];
    sx += a[i];
    sy += v;
    y[l++] = v;
  }
  return l > 1 ? pearson(a + start, y, l, sx / l, sy / l) : 0;
}
extern "C" void cpu(int rows, int n, int m, int L, const double *A,
                    const int *na, const double *B, const int *nb,
                    const double *lag, double *out) {
#pragma omp parallel
  {
    std::vector<double> y(std::max(n, m));
#pragma omp for schedule(static)
    for (int i = 0; i < rows; i++) {
      auto a = A + 3LL * n * i, b = B + 3LL * m * i;
      for (int j = 0; j < L; j++)
        out[1LL * i * L + j] =
            .5 * (direct(a, n, na[i], b, m, nb[i], lag[j], y.data()) +
                  direct(b, m, nb[i], a, n, na[i], -lag[j], y.data()));
    }
  }
}
extern "C" void extract(int rows, int L, const double *lag, const double *r,
                        double *out) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < rows; i++) {
    auto f = r + 1LL * i * L;
    int p = std::max_element(f, f + L) - f;
    bool ok = p > 0 && p + 1 < L && f[p] > .8;
    int l = p, h = p;
    while (l >= 0 && f[l] >= .8 * f[p])
      --l;
    while (h < L && f[h] >= .8 * f[p])
      ++h;
    bool accept = ok && l >= 0 && h < L;
    double sw = 0, sx = 0;
    if (accept)
      for (int j = l + 1; j < h; j++) {
        sw += f[j];
        sx += f[j] * lag[j];
      }
    double *v = out + 4LL * i;
    v[0] = lag[p];
    v[1] = accept ? sx / sw : 0.;
    v[2] = ok;
    v[3] = accept;
  }
}
