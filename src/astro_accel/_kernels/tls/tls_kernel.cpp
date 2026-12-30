#include <cmath>
#include <vector>
extern "C" void search(int n, int np, int nd, int h, int threads,
                       const double *t, const double *y, const double *w,
                       const double *p, const double *m, double *depth,
                       double *score) {
#pragma omp parallel for num_threads(threads)
  for (int j = 0; j < np; j++) {
    double a[1024] = {}, b[1024] = {};
    for (int i = 0; i < n; i++) {
      int k = (long long)floor((t[i] - t[0]) / p[j] * 512 + .5) & 511;
      a[k] += w[i] * (1 - y[i]);
      b[k] += w[i];
    }
    for (int k = 0; k < 512; k++) {
      a[k + 512] = a[k];
      b[k + 512] = b[k];
    }
    for (int d = 0; d < nd; d++) {
      auto off = (j * nd + d) * 512;
      auto q = m + d * (2 * h + 1);
      double x[512] = {}, z[512] = {};
      for (int r = -h; r <= h; r++) {
        double v = q[r + h];
        if (!v)
          continue;
        int start = (r + 512) & 511;
#pragma omp simd
        for (int e = 0; e < 512; e++) {
          x[e] += a[start + e] * v;
          z[e] += b[start + e] * (v * v);
        }
      }
#pragma omp simd
      for (int e = 0; e < 512; e++) {
        double pos = x[e] > 0 ? x[e] : 0;
        double delta = pos / (z[e] > 0 ? z[e] : 1);
        depth[off + e] = delta;
        score[off + e] = delta * pos;
      }
    }
  }
}
