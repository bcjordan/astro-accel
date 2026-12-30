#include <cmath>
#include <immintrin.h>
#include <omp.h>
#include <vector>
using V = __m256d;
inline V splat(double x) { return _mm256_set1_pd(x); }
inline V inverse(V d) {
  V y = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(d)));
  for (int k = 0; k < 3; k++)
    y = _mm256_fmadd_pd(y * splat(.5), _mm256_fnmadd_pd(d * y, y, splat(1)), y);
  return y;
}
inline double sum(V v) {
  auto t = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
  return t[0] + t[1];
}
template <bool sym, bool nr>
void solve(int n, const double *x, const double *m, double eps2, double *out) {
  constexpr int B = 128;
  std::vector<double> buf(sym ? 4LL * n * omp_get_max_threads() : 0);
#pragma omp parallel for schedule(dynamic, 1)
  for (int ib = 0; ib < n; ib += B) {
    double *a = sym ? buf.data() + 4LL * n * omp_get_thread_num() : out;
    for (int jb = sym ? ib : 0; jb < n; jb += B)
      for (int i = ib; i < std::min(n, ib + B); i++) {
        V ax = {}, ay = {}, az = {}, p = {};
        int j = sym ? std::max(jb, i + 1) : jb, end = std::min(n, jb + B);
        for (; j + 4 <= end; j += 4) {
          V dx = _mm256_loadu_pd(x + j) - splat(x[i]),
            dy = _mm256_loadu_pd(x + n + j) - splat(x[n + i]),
            dz = _mm256_loadu_pd(x + 2 * n + j) - splat(x[2 * n + i]);
          V d = dx * dx + dy * dy + dz * dz + splat(eps2);
          V r = nr ? inverse(d) : splat(1) / _mm256_sqrt_pd(d);
          if (!sym && j <= i && i < j + 4)
            r[i - j] = 0;
          V w = r * _mm256_loadu_pd(m + j), f = w * (r * r);
          ax += dx * f;
          ay += dy * f;
          az += dz * f;
          p -= w;
          if (sym) {
            V u = r * splat(m[i]), g = u * (r * r);
            auto sub = [&](int k, V v) {
              double *b = a + k * n + j;
              _mm256_storeu_pd(b, _mm256_loadu_pd(b) - v);
            };
            sub(0, dx * g);
            sub(1, dy * g);
            sub(2, dz * g);
            sub(3, u);
          }
        }
        a[i] += sum(ax);
        a[n + i] += sum(ay);
        a[2 * n + i] += sum(az);
        a[3 * n + i] += sum(p);
        for (; j < end; j++)
          if (i != j) {
            double dx = x[j] - x[i], dy = x[n + j] - x[n + i],
                   dz = x[2 * n + j] - x[2 * n + i];
            double r = 1 / std::sqrt(dx * dx + dy * dy + dz * dz + eps2);
            for (int k = 0; k < 3; k++) {
              double f = (x[k * n + j] - x[k * n + i]) * r * r * r;
              a[k * n + i] += m[j] * f;
              if (sym)
                a[k * n + j] -= m[i] * f;
            }
            a[3 * n + i] -= m[j] * r;
            if (sym)
              a[3 * n + j] -= m[i] * r;
          }
      }
  }
  if (sym)
    for (size_t i = 0; i < buf.size(); i++)
      out[i % (4 * n)] += buf[i];
}
extern "C" void grav(int n, const double *x, const double *m, double e,
                     double *a, int mode) {
  (mode == 2   ? solve<true, true>
   : mode == 1 ? solve<false, true>
               : solve<false, false>)(n, x, m, e, a);
}
