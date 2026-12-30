#include "orbit.h"
#include <immintrin.h>
static inline double dot(int n, const double *a, const double *b) {
  int i = 0;
  __m256d sum = _mm256_setzero_pd();
  for (; i + 4 <= n; i += 4)
    sum = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), sum);
  double r[4];
  _mm256_storeu_pd(r, sum);
  double v = (r[0] + r[2]) + (r[1] + r[3]);
  for (; i < n; i++)
    v += a[i] * b[i];
  return v;
}
// Apply the five stored unit Householder vectors then factor the trailing
// block.
extern "C" int scan(int n, int m, const double *data, const double *grid,
                    double *out) {
  if (n > 96)
    return -1;
#pragma omp parallel for schedule(static)
  for (int k = 0; k < m; k++) {
    alignas(32) double z[4][96];
    for (int i = 0; i < n; i++) {
      double x, y;
      orbit(data[i], grid + 3 * k, x, y);
      z[0][i] = data[2 * n + i] * x;
      z[1][i] = data[n + i] * x;
      z[2][i] = data[2 * n + i] * y;
      z[3][i] = data[n + i] * y;
    }
    double gain = 0;
    double r[96];
    for (int i = 5; i < n; i++)
      r[i] = data[3 * n + i];
    for (int j = 0; j < 9; j++) {
      const double *v;
      if (j < 5)
        v = data + (4 + j) * n;
      else {
        double *u = z[j - 5];
        double norm = sqrt(dot(n - j, u + j, u + j));
        u[j] += copysign(norm, u[j]);
        double inv = 1 / sqrt(dot(n - j, u + j, u + j));
        for (int i = j; i < n; i++)
          u[i] *= inv;
        v = u;
      }
      for (int l = j < 5 ? 0 : j - 4; l < 4; l++) {
        double d = 2 * dot(n - j, v + j, z[l] + j);
        for (int i = j; i < n; i++)
          z[l][i] -= v[i] * d;
      }
      if (j >= 5) {
        // Update the transformed response stored in private scratch.
        // Its first five entries have already been eliminated.
        double b = 2 * dot(n - j, v + j, r + j);
        for (int i = j; i < n; i++)
          r[i] -= b * v[i];
        gain += r[j] * r[j];
      }
    }
    out[k] = gain;
  }
  return 0;
}
