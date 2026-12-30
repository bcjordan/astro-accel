// Rows 0..K-1 constrained, last three free. Enumerate active sets
// until the unconstrained face minimizer satisfies the KKT signs.
#ifndef K
#define K 3
#endif
constexpr int D = K + 3;
#ifndef __CUDACC__
#define DEVICE inline
#else
#define DEVICE __device__
#endif
template <class T> DEVICE bool solve_face(const T *g, T *x) {
  for (int mask = (1 << K) - 1; mask >= 0; --mask) {
    T a[D][D + 1];
    int ids[D], n = 0;
    for (int i = 0; i < D; ++i)
      if (i >= K || (mask >> i & 1))
        ids[n++] = i;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j)
        a[i][j] = g[ids[i] * (D + 1) + ids[j]];
      a[i][n] = g[ids[i] * (D + 1) + D];
    }
    bool ok = true;
    for (int i = 0; i < n; ++i) {
      if (!(a[i][i] > 0)) {
        ok = false;
        break;
      }
      for (int j = i + 1; j < n; ++j) {
        T t = a[j][i] / a[i][i];
        for (int k = i + 1; k <= n; ++k)
          a[j][k] -= t * a[i][k];
      }
    }
    if (!ok)
      continue;
    for (int i = 0; i < D; ++i)
      x[i] = 0;
    for (int i = n - 1; i >= 0; --i) {
      T r = a[i][n];
      for (int j = i + 1; j < n; ++j)
        r -= a[i][j] * x[ids[j]];
      x[ids[i]] = r / a[i][i];
      if (ids[i] < K && x[ids[i]] < 0)
        ok = false;
    }
    if (!ok)
      continue;
    for (int i = 0; i < K; ++i)
      if (!(mask >> i & 1)) {
        T r = -g[i * (D + 1) + D];
        // A vanishing dual gradient can round negative on every face.
        T scale = r < 0 ? -r : r;
        for (int j = 0; j < D; ++j) {
          T term = g[i * (D + 1) + j] * x[j];
          scale += term < 0 ? -term : term;
          r += term;
        }
        const T eps =
            sizeof(T) == 8 ? 2.220446049250313e-16 : 1.1920928955078125e-7;
        if (r < -8 * eps * scale)
          ok = false;
      }
    if (ok)
      return true;
  }
  return false;
}
#ifndef __CUDACC__
#include <cmath>
extern "C" void sweep(int nt, int b, int m, int n, const double *A,
                      const double *Y, const double *W, double *out) {
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int q = 0; q < b * m; ++q) {
    auto a = A + (q % m) * D * n, y = Y + (q / m) * n, w = W + (q / m) * n;
    double g[D * (D + 1)], *x = out + q * (D + 1);
    for (int j = 0; j < D; ++j)
      for (int k = j; k <= D; ++k) {
        auto u = a + j * n, v = k == D ? y : a + k * n;
        double s = 0;
#pragma omp simd reduction(+ : s)
        for (int i = 0; i < n; ++i)
          s += u[i] * v[i] * w[i];
        g[j * (D + 1) + k] = s;
        if (k < D)
          g[k * (D + 1) + j] = s;
      }
    if (!solve_face(g, x)) {
      x[D] = NAN;
      continue;
    }
    double s = 0;
#pragma omp simd reduction(+ : s)
    for (int i = 0; i < n; ++i) {
      double r = y[i];
      for (int j = 0; j < D; ++j)
        r -= a[j * n + i] * x[j];
      s += r * r * w[i];
    }
    x[D] = s;
  }
}
#endif
