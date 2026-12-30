#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <vector>

// Uniform cubic spline with two spatial terms. Store the upper band by row.
struct Row {
  double v[8];
};
static inline Row basis(double t, double y) {
  double u = 1 - t, a = u * u * u / 6, b = (4 - 6 * t * t + 3 * t * t * t) / 6,
         c = (4 - 6 * u * u + 3 * u * u * u) / 6, d = t * t * t / 6;
  return {{a, a * y, b, b * y, c, c * y, d, d * y}};
}
static inline void add4(double *dst, const double *src, double factor) {
  _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst),
                                      _mm256_mul_pd(_mm256_loadu_pd(src),
                                                    _mm256_set1_pd(factor))));
}
static bool solve(Row *a, double *b, int n) {
  // Right-looking band Cholesky with fused forward substitution.
  for (int i = 0; i < n; i++) {
    auto r = a[i].v;
    if (!(r[0] > 0))
      return false;
    double inv = 1 / std::sqrt(r[0]);
    r[0] = inv;
    b[i] *= inv;
    int lim = std::min(8, n - i);
    for (int j = 1; j < lim; j++)
      r[j] *= inv;
    for (int j = 1; j < lim; j++) {
      b[i + j] -= r[j] * b[i];
      for (int k = j; k < lim; k++)
        a[i + j].v[k - j] -= r[j] * r[k];
    }
  }
  for (int i = n - 1; i >= 0; i--) {
    for (int j = 1; j < std::min(8, n - i); j++)
      b[i] -= a[i].v[j] * b[i + j];
    b[i] *= a[i].v[0];
  }
  return true;
}
extern "C" int fit(int batch, int pixels, int n, int passes, int threads,
                   int fixed, double sigma, double ridge, const double *data,
                   double *sky, unsigned char *reject) {
  int failed = 0, bad = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)             \
    reduction(+ : failed, bad)
  for (int s = 0; s < batch; s++) {
    std::vector<Row> a(n), rows(pixels);
    std::vector<double> b(n);
    std::vector<int> index(pixels);
    const double *x = data + 5LL * pixels * s;
    const double *y = x + pixels;
    const double *f = y + pixels;
    const double *w = f + pixels;
    const double *err = w + pixels;
    auto out = sky + s * pixels;
    auto mask = reject + s * pixels;
    bool invalid = false;
    for (int i = 0; i < pixels; i++) {
      if (!(x[i] >= 0 && x[i] < n / 2 - 3 && std::isfinite(y[i]) &&
            std::isfinite(f[i]) && w[i] >= 0 && std::isfinite(w[i]) &&
            err[i] > 0 && std::isfinite(err[i]))) {
        invalid = true;
        break;
      }
      int j = int(x[i]);
      index[i] = 2 * j;
      rows[i] = basis(x[i] - j, y[i]);
    }
    if (invalid) {
      bad++;
      continue;
    }
    for (int it = 1; it <= passes + 1; it++) {
      std::fill(a.begin(), a.end(), Row{});
      std::fill(b.begin(), b.end(), 0.);
      for (int i = 0; i < pixels; i++) {
        if (mask[i] || !w[i])
          continue;
        int p = index[i];
        auto r = rows[i].v;
        add4(&b[p], r, w[i] * f[i]);
        add4(&b[p + 4], r + 4, w[i] * f[i]);
#pragma GCC unroll 8
        for (int j = 0; j < 8; j++) {
          double g = w[i] * r[j];
          auto h = a[p + j].v;
          if (j <= 4)
            add4(h, r + j, g);
          if (j == 0)
            add4(h + 4, r + 4, g);
          else
            for (int k = j + (j <= 4 ? 4 : 0); k < 8; k++)
              h[k - j] += g * r[k];
        }
      }
      for (auto &r : a)
        r.v[0] += ridge;
      if (!solve(a.data(), b.data(), n)) {
        failed++;
        break;
      }
      int changes = 0;
      for (int i = 0; i < pixels; i++) {
        double z = 0;
        for (int j = 0; j < 8; j++)
          z += rows[i].v[j] * b[index[i] + j];
        out[i] = z;
        if (it <= passes && w[i] && !mask[i] &&
            std::abs(f[i] - z) > sigma * err[i]) {
          mask[i] = it;
          changes++;
        }
      }
      if (!fixed && !changes)
        break; // Remaining fixed-point passes are identical.
    }
  }
  return bad ? -1 : failed;
}
