extern "C" void covariance(int m, int t, int p, const double *x, double *g) {
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
  for (int b = 0; b < m; b++)
    for (int i = 0; i < t; i++)
      for (int j = 0; j <= i; j++) {
        const double *u = x + (b * t + i) * p, *v = x + (b * t + j) * p;
        double s = 0;
#pragma omp simd reduction(+ : s)
        for (int l = 0; l < p; l++)
          s += u[l] * v[l];
        g[(b * t + i) * t + j] = g[(b * t + j) * t + i] = s;
      }
}
#include <algorithm>
#include <cmath>
// Each row is a private scratch copy. Ignore NaNs and average the middle
// two values for even counts, just as in the reference's nanmedian.
extern "C" void medians(int m, int p, double *x, double *out) {
#pragma omp parallel for if (m * p >= 50000) schedule(static)
  for (int i = 0; i < m; i++) {
    double *v = x + i * p;
    int n = 0;
    for (int j = 0; j < p; j++)
      if (!std::isnan(v[j]))
        v[n++] = v[j];
    if (n == 0) {
      out[i] = NAN;
      continue;
    }
    std::nth_element(v, v + n / 2, v + n);
    out[i] =
        n % 2 ? v[n / 2] : (v[n / 2] + *std::max_element(v, v + n / 2)) * 0.5;
  }
}
