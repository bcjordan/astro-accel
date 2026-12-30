#include "common.h"
#include <vector>
#include <omp.h>
#include <algorithm>
extern "C" void extract(int batch, int rows, int n, int threads, double q,
                        const double *d, const double *b, unsigned char *m,
                        double *p, double *f, double *var, const double *t) {
  threads = std::min(threads, omp_get_max_threads());
  std::vector<double> coef(batch * rows * 2);
#pragma omp parallel num_threads(threads)
  {
#pragma omp for
    for (int j = 0; j < batch * n; j++) {
      double sum = 0;
      for (int i = 0; i < rows; i++) {
        int k = (j / n * rows + i) * n + j % n;
        sum += m[k] * d[k];
      }
      f[j] = sum;
    }
    for (int pass = 0; pass < 3; pass++) {
#pragma omp for
      for (int i = 0; i < batch * rows; i++) {
        alignas(32) double a[5][32] = {};
        for (int j = 0; j < n; j += 32) {
#pragma omp simd
          for (int l = 0; l < 32; l++) {
            int k = i * n + j + l;
            double x = t[j + l], y = f[i / rows * n + j + l];
            double v = pass ? b[k] + fabs(y * p[k]) / q : b[k];
            double w = m[k] * y / v, g = w * y, h = w * d[k];
            a[0][l] += g;
            a[1][l] += g * x;
            a[2][l] += g * x * x;
            a[3][l] += h;
            a[4][l] += h * x;
          }
        }
        for (auto &s : a)
          for (int h = 16; h; h /= 2)
            for (int l = 0; l < h; l++)
              s[l] += s[l + h];
        solve({a[0][0], a[1][0], a[2][0], a[3][0], a[4][0]},
              coef.data() + 2 * i);
      }
#pragma omp for
      for (int j = 0; j < batch * n; j++) {
        int r = j / n * rows, k = r * n;
        column(n, rows, j % n, d + k, b + k, m + k, p + k, f + j / n * n,
               var + j / n * n, coef.data() + 2 * r, t[j % n], q);
      }
    }
  }
}
