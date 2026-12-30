#ifdef __CUDACC__
#ifndef INFINITY
#define INFINITY __longlong_as_double(0x7ff0000000000000LL)
#endif
#define FN __device__ __forceinline__
#else
#include <cmath>
#define FN inline
#endif
struct Gram {
  double a, b, c, u, h;
};
FN void solve(Gram g, double *out) {
  double l = sqrt(g.a), r = l > 0 ? g.b / l : 0, z = g.c - r * r;
  out[0] = out[1] = 0;
  if (l > 0 && z > 0) {
    double s = sqrt(z), y = g.u / l;
    out[1] = ((g.h - r * y) / s) / s;
    out[0] = (y - r * out[1]) / l;
  }
}
FN void column(int n, int rows, int j, const double *d, const double *b,
               unsigned char *m, double *p, double *f, double *var,
               const double *coef, double t, double q) {
  double sum = 0;
  for (int i = 0; i < rows; i++) {
    int k = j + n * i;
    double a = coef[2 * i] + coef[2 * i + 1] * t;
    p[k] = a > 0 ? a : 0;
    sum += p[k];
  }
  for (int i = 0; i < rows; i++) {
    int k = j + n * i;
    p[k] = sum > 0 ? p[k] / sum : 1. / rows;
  }
  double flux = f[j];
  for (;;) {
    double num = 0, den = 0;
    for (int i = 0; i < rows; i++) {
      int k = j + n * i;
      double w = m[k] * p[k] / (b[k] + fabs(flux * p[k]) / q);
      num += w * d[k];
      den += w * p[k];
    }
    flux = den > 0 ? num / den : 0;
    var[j] = den > 0 ? 1. / den : INFINITY;
    double worst = 25;
    int drop = -1;
    for (int i = 0; i < rows && den > 0; i++) {
      int k = j + n * i;
      double e = d[k] - flux * p[k],
             score = e * e / (b[k] + fabs(flux * p[k]) / q);
      if (m[k] && score > worst) {
        worst = score;
        drop = k;
      }
    }
    if (drop < 0)
      break;
    m[drop] = 0;
  }
  f[j] = flux;
}
