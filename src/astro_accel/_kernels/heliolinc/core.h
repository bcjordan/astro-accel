#ifdef __CUDACC__
#define FN __device__ __forceinline__
#else
#include <cmath>
#include <immintrin.h>
#define FN inline
#endif
FN double dot(const double *x, const double *y) {
  return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
}
template <int n> FN constexpr double fact() {
  if constexpr (n == 0)
    return 1.;
  else
    return n * fact<n - 1>();
}
template <int n, int j = 0> FN double stump(double z) {
  if constexpr (j == 10)
    return 1. / fact<20 + n>();
  else
    return 1. / fact<2 * j + n>() - z * stump<n, j + 1>(z);
}
FN void project(const double *x, const double *h, double *y) {
  constexpr double k = .01720209895, mu = k * k;
  double p[2][3], e[2], a[3], v[3], q[3], u[3];
  for (int i = 0; i < 2; ++i) {
    const double *o = x + 7 * i + 1, *l = o + 3;
    double t = o[-1], b = dot(o, l), d = dot(o, o), rho;
    e[i] = t;
    for (int j = 0; j < 7; j++) {
      double r = h[0] + h[1] * e[i] + .5 * h[2] * e[i] * e[i];
      rho = sqrt(b * b + (r * r - d)) - b;
      e[i] = t - rho / 173.144632674240;
    }
    for (int j = 0; j < 3; j++)
      p[i][j] = o[j] + rho * l[j];
  }
  for (int j = 0; j < 3; j++) {
    a[j] = .5 * (p[0][j] + p[1][j]);
    v[j] = (p[1][j] - p[0][j]) / (e[1] - e[0]);
  }
  double dt = -.5 * (e[0] + e[1]), s = sqrt(dot(a, a)), w = dot(a, v) / k,
         alpha = 2 / s - dot(v, v) / mu, chi = k * dt / s;
  for (int i = 0; i < 6; i++) {
    double z = alpha * chi * chi, c = stump<2>(z), l = stump<3>(z);
    chi -= (w * chi * chi * c + (1 - alpha * s) * chi * chi * chi * l +
            s * chi - k * dt) /
           (w * chi * (1 - z * l) + (1 - alpha * s) * chi * chi * c + s);
  }
  double z = alpha * chi * chi, c = stump<2>(z), l = stump<3>(z),
         f = 1 - chi * chi * c / s, g = dt - chi * chi * chi * l / k;
  for (int j = 0; j < 3; j++)
    q[j] = f * a[j] + g * v[j];
  double fd = k * chi * (z * l - 1) / (sqrt(dot(q, q)) * s),
         gd = 1 - chi * chi * c / sqrt(dot(q, q));
  for (int j = 0; j < 3; j++)
    u[j] = fd * a[j] + gd * v[j];
  for (int j = 0; j < 2; j++) {
    y[j] = q[j] / q[2];
    y[j + 2] = (u[j] - y[j] * u[2]) / q[2];
  }
}
FN int cell(double v) {
  return (v >= -2147483648.0 && v < 2147483648.0) ? int(floor(v)) : 0;
}
FN unsigned hash4(const int *c, int group, int mask) {
  unsigned h = unsigned(group) * 2654435761u;
  for (int j = 0; j < 4; j++)
    h = (h ^ unsigned(c[j])) * 16777619u;
  return (h ^ (h >> 16)) & mask;
}
FN double dist2(const double *x, const double *y) {
#ifdef __CUDACC__
  double s = 0;
  for (int j = 0; j < 4; j++) {
    double d = x[j] - y[j];
    s += d * d;
  }
  return s;
#else
  __m256d d = _mm256_sub_pd(_mm256_loadu_pd(x), _mm256_loadu_pd(y));
  double v[4];
  _mm256_storeu_pd(v, _mm256_mul_pd(d, d));
  return v[0] + v[1] + v[2] + v[3];
#endif
}
// Power-of-two cells wider than two radii. Only cells touched by
// the enclosing hypercube are probed. Compare cell IDs on collisions.
FN void query(int i, int n, const double *y, const int *groups, double r,
              double scale, int mask, const int *head, const int *next, int cap,
              long long *out, unsigned long long *count) {
  int lo[4], hi[4], c[4], bits = 0;
  for (int j = 0; j < 4; j++) {
    lo[j] = cell((y[4 * i + j] - r) * scale);
    hi[j] = cell((y[4 * i + j] + r) * scale);
    if (lo[j] != hi[j])
      bits |= 1 << j;
  }
  for (int b = bits;; b = (b - 1) & bits) {
    for (int j = 0; j < 4; j++)
      c[j] = (b >> j & 1) ? hi[j] : lo[j];
    for (int k = head[hash4(c, groups[i], mask)]; k >= 0; k = next[k]) {
      if (k <= i || groups[i] != groups[k] ||
          dist2(y + 4 * i, y + 4 * k) > r * r)
        continue;
      bool same = true;
      for (int j = 0; j < 4; j++)
        same &= cell(y[4 * k + j] * scale) == c[j];
      if (!same)
        continue;
      unsigned long long index;
#ifdef __CUDACC__
      index = atomicAdd(count, 1ULL);
#else
#pragma omp atomic capture
      index = (*count)++;
#endif
      if (index < cap)
        out[index] = (long long)i * n + k;
    }
    if (!b)
      break;
  }
}
