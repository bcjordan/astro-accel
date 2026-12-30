// Width-16 PSWF gridding shared by the OpenMP and CUDA implementations.
// One row per block or CPU work item. Each row owns an oversampled FFT.
#ifdef __CUDACC__
#define KERNEL extern "C" __global__ void
#define INLINE __device__ __forceinline__
#define ROWS(i, b)                                                             \
  int i = blockIdx.x;                                                          \
  if (i < b)
#define POINTS(j, a, e)                                                        \
  for (int j = (a) + threadIdx.x; j < (e); j += blockDim.x)
#define BINS(i, j, b, n)                                                       \
  int i = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;               \
  if (i < b && j < n)
#define ADD(a, v) atomicAdd(&(a), v)
using Z = double2;
#else
#include <cmath>
#include <cstddef>
#define KERNEL extern "C" void
#define INLINE inline
#define ROWS(i, b)                                                             \
  _Pragma("omp parallel for schedule(static)") for (int i = 0; i < b; i++)
#define POINTS(j, a, e) for (int j = a; j < e; j++)
#define BINS(i, j, b, n) ROWS(i, b) for (int j = 0; j < n; j++)
#define ADD(a, v) (a) += (v)
struct Z {
  double x, y;
};
#endif

INLINE Z scale(Z a, double v) { return {a.x * v, a.y * v}; }

// Split reciprocal preserves subcell precision near the periodic boundary.
INLINE int coord(double x, int l, double &u) {
  constexpr double hi = 0.159154943091895335768883763372514362,
                   lo = -9.839338337591242940e-18;
  double a = hi * l, b = fma(hi, double(l), -a) + lo * l;
  int k = int(floor(x * a));
  double t = fma(x, a, -double(k)) + x * b;
  u = 1. - 2. * t;
  int s = k - 7;
  return s < 0 ? s + l : s;
}
INLINE void weights(const double *p, double u, double (&w)[16]) {
#pragma unroll
  for (int i = 0; i < 16 / 2; i++) {
    const double *q = p + i * (16 + 1);
    double ev = q[16], od = q[16 - 1], v = u * u;
#pragma unroll
    for (int d = 16 - 2; d >= 0; d -= 2) {
      ev = ev * v + q[d];
      if (d)
        od = od * v + q[d - 1];
    }
    w[i] = ev + u * od;
    w[16 - 1 - i] = ev - u * od;
  }
}

KERNEL points(int b, int n, int spread, int shared, const int *row,
              const double *x, Z *c, Z *grid, const double *poly) {
  ROWS(i, b) {
    int first = row[i], end = row[i + 1], l = 2 * n;
    Z *a = grid + size_t(i) * l;
    POINTS(j, first, end) {
      double u, w[16];
      int s = coord(x[shared ? j - first : j], l, u);
      weights(poly, u, w);
      Z v = spread ? c[j] : Z{0, 0};
#pragma unroll
      for (int h = 0; h < 16; h++) {
        int k = s + h;
        if (k >= l)
          k -= l;
        if (spread) {
          ADD(a[k].x, w[h] * v.x);
          ADD(a[k].y, w[h] * v.y);
        } else {
          v.x += a[k].x * w[h];
          v.y += a[k].y * w[h];
        }
      }
      if (!spread)
        c[j] = v;
    }
  }
}

KERNEL modes(int b, int n, int spread, Z *f, Z *grid, const double *inv) {
  BINS(i, j, b, n) {
    int k = j - n / 2;
    Z &v = grid[size_t(i) * 2 * n + (k < 0 ? k + 2 * n : k)];
    Z &z = f[size_t(i) * n + j];
    if (spread)
      z = scale(v, inv[abs(k)]);
    else
      v = scale(z, inv[abs(k)]);
  }
}

#ifdef __CUDACC__
__device__ double sumblock(double a) {
  __shared__ double v[256];
  int i = threadIdx.x;
  v[i] = a;
  __syncthreads();
  for (int h = 128; h; h /= 2) {
    if (i < h)
      v[i] += v[i + h];
    __syncthreads();
  }
  double z = v[0];
  __syncthreads();
  return z;
}
#else
INLINE double sumblock(double a) { return a; }
#endif

// Three adjacent transforms: weighted residual, weight and doubled phase.
KERNEL prepare(int b, int n, double df, double f0, const int *off,
               const double *time, const double *y, const double *dy, int *row,
               double *x, Z *c, double *var) {
  constexpr double tau = 6.2831853071795864769;
  ROWS(i, b) {
    int a = off[i], m = off[i + 1] - a;
    double sw = 0, sy = 0;
    POINTS(j, a, a + m) {
      double w = 1. / (dy[j] * dy[j]);
      sw += w;
      sy += w * y[j];
    }
    double total = sumblock(sw), mean = sumblock(sy) / total;
    double vv = 0;
#ifdef __CUDACC__
    if (!threadIdx.x)
#endif
    {
      for (int r = 0; r < 3; r++)
        row[3 * i + r] = 3 * a + r * m;
      if (i == b - 1)
        row[3 * b] = 3 * (a + m);
    }
    POINTS(j, a, a + m) {
      double z = y[j] - mean, w = 1. / (dy[j] * dy[j] * total);
      vv += w * z * z;
      double q = (time[j] - time[a]) * tau;
      double th = q * df;
      int base = 3 * a + j - a;
      x[base] = x[base + m] = th - tau * nearbyint(th / tau);
      x[base + 2 * m] = 2 * th - tau * nearbyint(2 * th / tau);
      double s, u;
      sincos(q * (f0 + df * (n / 2)), &s, &u);
      c[base] = scale({u, s}, w * z);
      c[base + m] = scale({u, s}, w);
      c[base + 2 * m] = scale({u * u - s * s, 2 * u * s}, w);
    }
    vv = sumblock(vv);
#ifdef __CUDACC__
    if (!threadIdx.x)
#endif
      var[i] = vv;
  }
}

// Read deconvolved coefficients directly to avoid materializing three spectra.
KERNEL power(int b, int n, const Z *grid, const double *inv, const double *var,
             double *out) {
  BINS(i, j, b, n) {
    int k = j - n / 2;
    const Z *f = grid + size_t(i) * 6 * n + (k < 0 ? k + 2 * n : k);
    double norm = inv[abs(k)];
    Z a = scale(f[0], norm), w = scale(f[2 * n], norm),
      d = scale(f[4 * n], norm);
    double cc = .5 * (1 + d.x) - w.x * w.x, ss = .5 * (1 - d.x) - w.y * w.y,
           cs = .5 * d.y - w.x * w.y;
    double det = cc * ss - cs * cs;
    out[size_t(i) * n + j] =
        var[i] == 0 ? 0
        : det <= 1.e-7
            ? -1.
            : (ss * a.x * a.x + cc * a.y * a.y - 2 * cs * a.x * a.y) /
                  (det * var[i]);
  }
}
