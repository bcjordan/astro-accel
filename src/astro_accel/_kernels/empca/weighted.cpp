#include <cmath>
#include <immintrin.h>
// Packed design contains ten basis rows followed by their upper products.
extern "C" void project(int n, int p, const double *x, const double *w,
                        const double *d, double *y) {
#pragma omp parallel for
  for (int i = 0; i < n; i++) {
    double g[10][10], b[10];
    int r = 0, c = 0;
    for (int t = 0; t < 65; t++) {
      auto s = _mm256_setzero_pd();
      int j = 0;
      for (; j + 4 <= p; j += 4) {
        auto a = _mm256_loadu_pd(w + i * p + j);
        if (t < 10)
          a = _mm256_mul_pd(a, _mm256_loadu_pd(x + i * p + j));
        s = _mm256_fmadd_pd(a, _mm256_loadu_pd(d + t * p + j), s);
      }
      double u[4];
      _mm256_storeu_pd(u, s);
      double z = (u[0] + u[2]) + (u[1] + u[3]);
      for (; j < p; j++)
        z += w[i * p + j] * (t < 10 ? x[i * p + j] : 1) * d[t * p + j];
      if (t < 10)
        b[t] = z;
      else {
        g[c][r] = z;
        if (++c == 10)
          c = ++r;
      }
    }
    for (int a = 0; a < 10; a++) {
      for (int h = 0; h <= a; h++) {
        double v = g[a][h];
        for (int l = 0; l < h; l++)
          v -= g[a][l] * g[h][l];
        g[a][h] = a == h ? sqrt(v) : v / g[h][h];
        if (h < a)
          b[a] -= g[a][h] * b[h];
      }
      b[a] /= g[a][a];
    }
    for (int a = 9; a >= 0; a--) {
      for (int h = a + 1; h < 10; h++)
        b[a] -= g[h][a] * b[h];
      y[i * 10 + a] = b[a] /= g[a][a];
    }
  }
}
// Keep the pixel tile's residual in cache between components.
extern "C" void update(int n, int p, const double *x, const double *w,
                       const double *d, double *y) {
#pragma omp parallel for
  for (int j = 0; j < p; j += 32) {
    int m = p - j < 32 ? p - j : 32;
    for (int a = 0; a < 10; a++) {
      double b[32] = {}, g[32] = {};
      for (int i = 0; i < n; i++) {
        double v = d[i * 10 + a];
#pragma omp simd
        for (int l = 0; l < m; l++) {
          int t = i * p + j + l;
          double z = x[t];
          for (int h = 0; h < a; h++)
            z -= d[i * 10 + h] * y[h * p + j + l];
          b[l] += w[t] * v * z;
          g[l] += w[t] * v * v;
        }
      }
      for (int l = 0; l < m; l++)
        y[a * p + j + l] = g[l] ? b[l] / g[l] : 0;
    }
  }
}

// Copy each tile once into contiguous scratch and fuse the preceding
// component subtraction into the next reduction.
#include <vector>
extern "C" void cached(int n, int p, const double *x, const double *w,
                       const double *d, double *y) {
#pragma omp parallel
  {
    constexpr int T = 16;
    std::vector<double> residual(n * T), weights(n * T);
#pragma omp for
    for (int j = 0; j < p; j += T) {
      int m = std::min(T, p - j);
      for (int i = 0; i < n; i++)
        for (int l = 0; l < m; l++) {
          residual[i * T + l] = x[i * p + j + l];
          weights[i * T + l] = w[i * p + j + l];
        }
      for (int a = 0; a < 10; a++) {
        double b[T] = {}, g[T] = {};
        for (int i = 0; i < n; i++) {
          double v = d[i * 10 + a], prev = a ? d[i * 10 + a - 1] : 0;
#pragma omp simd
          for (int l = 0; l < m; l++) {
            double &z = residual[i * T + l];
            if (a)
              z -= prev * y[(a - 1) * p + j + l];
            double f = weights[i * T + l] * v;
            b[l] += f * z;
            g[l] += f * v;
          }
        }
        for (int l = 0; l < m; l++)
          y[a * p + j + l] = g[l] ? b[l] / g[l] : 0;
      }
    }
  }
}
