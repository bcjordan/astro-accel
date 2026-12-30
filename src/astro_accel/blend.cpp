// Same FP64 algebra for OpenMP and NVRTC. Columns stored pixel-contiguous.
#ifdef __CUDACC__
#define FN __device__
#else
#include <cmath>
#define FN inline
#endif

// Cholesky inverse on a principal submatrix, embedded back in the original
// space.
FN bool invert(const double *g, double *c, int n, int mask) {
  double l[225];
  for (int i = 0; i < n; i++) {
    for (int j = 0; j <= i; j++) {
      double s =
          ((mask >> i) & (mask >> j) & 1) ? g[i * n + j] : double(i == j);
      for (int k = 0; k < j; k++)
        s -= l[i * n + k] * l[j * n + k];
      if (i == j && !(s > 1.e-12 * ((mask >> i) & 1 ? g[i * n + i] : 1.)))
        return false;
      l[i * n + j] = i == j ? sqrt(s) : s / l[j * n + j];
    }
  }
  for (int col = 0; col < n; col++) {
    for (int i = 0; i < n; i++) {
      double s = i == col && ((mask >> i) & 1);
      for (int j = 0; j < i; j++)
        s -= l[i * n + j] * c[j * n + col];
      c[i * n + col] = s / l[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
      double s = c[i * n + col];
      for (int j = i + 1; j < n; j++)
        s -= l[j * n + i] * c[j * n + col];
      c[i * n + col] = s / l[i * n + i];
    }
  }
  return true;
}
FN void mul(const double *c, const double *b, double *x, int n) {
  for (int i = 0; i < n; i++) {
    double s = 0;
    for (int j = 0; j < n; j++)
      s += c[i * n + j] * b[j];
    x[i] = s;
  }
}
FN bool fit(const double *g, const double *c, const double *b, double *x, int n,
            int constrained) {
  int k = n - 3;
  mul(c, b, x, n);
  if (!constrained)
    return true;
  bool good = true;
  for (int i = 0; i < k; i++)
    good &= x[i] >= 0;
  if (good)
    return true;
  // For a pair the optimum lies on one of two faces. Condition the full
  // inverse on that boundary, then test feasibility. Both zero is allowed.
  if (k <= 2) {
    for (int i = 0; i < k; i++)
      if (x[i] < 0) {
        double u = x[i] / c[i * n + i];
        if (k == 2 && x[1 - i] - c[(1 - i) * n + i] * u < 0)
          continue;
        for (int j = 0; j < n; j++)
          x[j] -= c[j * n + i] * u;
        x[i] = 0;
        return true;
      }
  }
  int mask = 7 << k;
  double a[225], z[15];
  if (!invert(g, a, n, mask))
    return false;
  mul(a, b, x, n);
  if (k <= 2)
    return true;
  // Lawson-Hanson with the three sky coordinates permanently passive.
  for (int step = 0; step < 8 * k * k; step++) {
    double best = 0;
    int enter = -1;
    for (int i = 0; i < k; i++)
      if (!(mask & (1 << i))) {
        double s = b[i], scale = fabs(s);
        for (int j = 0; j < n; j++) {
          double t = g[i * n + j] * x[j];
          s -= t;
          scale += fabs(t);
        }
        if (s > best && s > 1.e-13 * scale) {
          best = s;
          enter = i;
        }
      }
    if (enter < 0)
      return true;
    mask |= 1 << enter;
    for (int r = 0; r <= k; r++) {
      if (!invert(g, a, n, mask))
        return false;
      mul(a, b, z, n);
      double alpha = 1;
      int drop = -1;
      for (int i = 0; i < k; i++)
        if ((mask & (1 << i)) && z[i] <= 0) {
          double t = x[i] > 0 ? x[i] / (x[i] - z[i]) : 0;
          if (t <= alpha) {
            alpha = t;
            drop = i;
          }
        }
      for (int j = 0; j < n; j++)
        x[j] = drop < 0 ? z[j] : x[j] + alpha * (z[j] - x[j]);
      if (drop < 0)
        break;
      x[drop] = 0;
      mask &= ~(1 << drop);
    }
  }
  return false;
}
#ifdef __CUDACC__
extern "C" __global__ void products(int rows, int n, int p, int gram,
                                    const double *aw, const double *y,
                                    double *out) {
  int id = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (id >= rows)
    return;
  int row = gram ? id / n : id;
  const double *a = aw + row * p,
               *b = y + (gram ? ((row / n) * n + id % n) : id / n) * p;
  double s = 0;
  for (int j = lane; j < p; j += 32)
    s += a[j] * b[j];
  for (int h = 16; h; h /= 2)
    s += __shfl_down_sync(0xffffffff, s, h);
  if (!lane)
    out[id] = s;
}
extern "C" __global__ void small(int m, int n, int mode, const double *g,
                                 double *c, const double *b, double *x,
                                 int *err) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < m)
    err[i] = !(mode < 0 ? invert(g + i * n * n, c + i * n * n, n, (1 << n) - 1)
                        : fit(g + i * n * n, c + i * n * n, b + i * n,
                              x + i * n, n, mode));
}
#else
inline double dot(const double *a, const double *b, int p) {
  double s = 0;
#pragma omp simd reduction(+ : s)
  for (int j = 0; j < p; j++)
    s += a[j] * b[j];
  return s;
}
extern "C" void batch(int m, int n, int p, int mode, const double *aw,
                      const double *y, double *g, double *c, double *x,
                      int *err) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < m; i++) {
    double *gi = g + i * n * n, *ci = c + i * n * n;
    const double *a = aw + i * n * p;
    if (mode < 0) {
      for (int j = 0; j < n; j++)
        for (int l = 0; l <= j; l++)
          gi[j * n + l] = gi[l * n + j] =
              dot(a + j * p, y + (i * n + l) * p, p);
      err[i] = !invert(gi, ci, n, (1 << n) - 1);
    } else {
      double b[15];
      for (int j = 0; j < n; j++)
        b[j] = dot(a + j * p, y + i * p, p);
      err[i] = !fit(gi, ci, b, x + i * n, n, mode);
    }
  }
}
#endif
#ifndef __CUDACC__
extern "C" int prepare(int m, int n, int p, const double *a, const double *w,
                       double *aw, bool *valid) {
  int bad = 0;
#pragma omp parallel for reduction(| : bad)
  for (int i = 0; i < m; i++) {
    int invalid = 0;
#pragma omp simd reduction(| : invalid)
    for (int j = 0; j < p; j++) {
      double weight = w[i * p + j];
      valid[i * p + j] = weight > 0;
      invalid |= !std::isfinite(weight) || weight < 0;
    }
    for (int k = 0; k < n; k++) {
      int base = (i * n + k) * p;
#pragma omp simd reduction(| : invalid)
      for (int j = 0; j < p; j++) {
        aw[base + j] = a[base + j] * w[i * p + j];
        invalid |= !std::isfinite(aw[base + j]);
      }
    }
    bad |= invalid;
  }
  return bad;
}
#endif
