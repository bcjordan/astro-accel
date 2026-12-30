#pragma once
#include <cmath>
#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#else
#define INLINE inline
#endif
// Safeguarded by the wrapper's high-eccentricity QR route.
INLINE void orbit(double t, const double *g, double &x, double &y) {
  constexpr double pi = 3.141592653589793;
  double e = g[1], m = 2 * pi * ((t - g[2]) / g[0]) + pi;
  m -= 2 * pi * floor(m / (2 * pi));
  m -= pi;
  double E = m + copysign(.85 * e, m);
  for (int i = 0; i < 12; ++i) {
    double d = (E - e * sin(E) - m) / (1 - e * cos(E));
    E -= d;
    if (fabs(d) < 2e-15)
      break;
  }
  x = cos(E) - e;
  y = sqrt(1 - e * e) * sin(E);
}
