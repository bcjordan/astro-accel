#pragma once
#include <cmath>
#ifdef __CUDACC__
#define FN __device__ __forceinline__
#else
#define FN inline
#endif

// Spherical top-hat and -x W'(x)/3 = j2(x). Avoid subtracting near-equals.
FN void window(double x, double &w, double &j) {
  if (fabs(x) < 0.5) {
    double u = -x * x;
    double a = 1., b = 1.;
#pragma unroll
    for (int n = 8; n > 0; --n) {
      a = 1. + u * a / (2 * n * (2 * n + 3));
      b = 1. + u * b / (2 * n * (2 * n + 5));
    }
    w = a;
    j = -u * b / 15.;
  } else {
    double s, c;
    sincos(x, &s, &c);
    w = 3. * (s - x * c) / (x * x * x);
    j = w - s / x;
  }
}

// Row layout [field, mass]. par holds A(z), a(z), b(z) then bias constants.
FN void halo(int i, int n, const double *mom, double scale, double rho,
             double mass, const double *par, double *row) {
  constexpr double dc = 1.68647;
  double v = mom[i] * scale * scale;
  double slope = mom[n + i] / mom[i], pref = rho / mass * slope;
  double sig = sqrt(v), nu = dc / sig, sq = nu * nu, t = .707 * sq;
  double tp = pow(t, .3), np = pow(nu, par[4]);
  row[i] = v;
  row[n + i] = slope;
  row[2 * n + i] = pref * .79788456080286535588 * nu * exp(-.5 * sq);
  row[3 * n + i] = pref * .3222 * sqrt(.63661977236758134308 * t) *
                   (1. + 1. / tp) * exp(-.5 * t);
  row[4 * n + i] =
      pref * par[0] * (1. + pow(par[2] / sig, par[1])) * exp(-1.19 / v);
  row[5 * n + i] = 1. + (sq - 1.) / dc;
  row[6 * n + i] = 1. + (t - 1. + .6 / (1. + tp)) / dc;
  row[7 * n + i] = 1. - par[3] * np / (np + par[5]) + .183 * nu * sqrt(nu) +
                   par[6] * pow(nu, 2.4);
}
