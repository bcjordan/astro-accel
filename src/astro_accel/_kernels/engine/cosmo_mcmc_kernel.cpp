#include "model.h"
#include <immintrin.h>
#include <omp.h>
using V = double __attribute__((vector_size(32)));
// Four walkers per vector, scalar libm preserves canonical rounding.
void batch(double p[][5], const double *d, double *out) {
  V m, k, b, w;
  for (int l = 0; l < 4; l++) {
    m[l] = p[l][0];
    k[l] = p[l][1];
    b[l] = 1. + p[l][2] + p[l][3];
    w[l] = p[l][3];
  }
  double v[4][J], e[4][J];
  for (int j = 0; j < J; j++) {
    V s = {};
    for (int n = 0; n <= N; n++) {
      auto a = d + 125 * j + 5 * n;
      V t = b * a[2] - w * a[3];
      for (int l = 0; l < 4; l++)
        t[l] = exp(t[l]);
      V g = m * a[0] + k * a[1] + (1. - m - k) * t;
      V u = a[4] / _mm256_sqrt_pd(g);
      if (n < N)
        s += u;
      else
        for (int l = 0; l < 4; l++) {
          v[l][j] = s[l];
          e[l][j] = u[l];
        }
    }
  }
  for (int l = 0; l < 4; l++)
    out[l] = valid(p[l], d) ? finish(p[l], d, v[l], e[l]) : -INFINITY;
}
extern "C" void run(int halves, int threads, int simd, const double *d,
                    double *x, const int *partner, const double *s,
                    const double *jac, const double *u, double *ll,
                    unsigned char *ok, double *trace) {
  double old[128];
#pragma omp parallel num_threads(threads)
  {
#pragma omp for
    for (int i = 0; i < 128; i++)
      old[i] = eval1(x + i * 5, d);
    for (int h = 0; h < halves; h++) {
#pragma omp for schedule(static)
      for (int a = 0; a < 64; a += 4) {
        int i = 64 * (h % 2) + a, t = 64 * h + a;
        double q[4][5];
        for (int l = 0; l < 4; l++)
          for (int j = 0; j < 5; j++) {
            double c = x[(64 * (1 - h % 2) + partner[t + l]) * 5 + j];
            q[l][j] = c + s[t + l] * (x[(i + l) * 5 + j] - c);
          }
        if (simd)
          batch(q, d, ll + t);
        else
          for (int l = 0; l < 4; l++)
            ll[t + l] = eval1(q[l], d);
        for (int l = 0; l < 4; l++) {
          bool take = jac[t + l] + (ll[t + l] - old[i + l]) > u[t + l];
          ok[t + l] = take;
          if (take)
            old[i + l] = ll[t + l];
          for (int j = 0; j < 5; j++) {
            double &xx = x[(i + l) * 5 + j];
            if (take)
              xx = q[l][j];
            trace[(t + l) * 5 + j] = xx;
          }
        }
      }
    }
  }
}
extern "C" void scores(int n, int prior, const double *d, const double *p,
                       double *out) {
  for (int i = 0; i < n; i++)
    out[i] = eval1(p + 5 * i, d, prior);
}
