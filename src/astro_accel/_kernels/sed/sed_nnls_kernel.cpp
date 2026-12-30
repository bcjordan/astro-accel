// Shared CPU/NVRTC implementation. Each thread handles one object, bands are
// SoA.
#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#else
#include <cmath>
#define INLINE inline
#endif
template <class T> INLINE T positive(T x) { return x > 0 ? x : T(0); }

template <class T>
INLINE void fit(int i, int n, int b, int nz, int na, const T *f, const T *w,
                const int *limit, const T *cache, T *out, T *p) {
  int m = nz * na, u = limit[i];
  T low = T(1.0 / 0.0);
  for (int j = 0; j < m; j++) {
    const T *t = cache + 5 * b * j;
    T best[3] = {T(1.0 / 0.0), T(1.0 / 0.0), T(1.0 / 0.0)}, cx = 0, cy = 0;
    // Both smooth regions of the one-sided squared loss.
    for (int h = 0; h <= int(u >= 0); h++) {
      T aa = 0, ab = 0, bb = 0, af = 0, bf = 0;
      for (int k = 0; k < b; k++) {
        int l = k * n + i;
        T v = (k == u && !h) ? 0 : w[l], y = v * f[l];
        const T *r = t + 5 * k;
        aa += v * r[2];
        ab += v * r[3];
        bb += v * r[4];
        af += y * r[0];
        bf += y * r[1];
      }
      T a = aa > 0 ? positive(af / aa) : 0, d = bb > 0 ? positive(bf / bb) : 0;
      T det = aa * bb - ab * ab;
      T x = 0, y = 0;
      if (det > 0) {
        x = (af * bb - bf * ab) / det;
        y = (bf * aa - af * ab) / det;
      }
      if (x <= 0 || y <= 0) {
        bool left = af * a >= bf * d;
        x = left ? a : 0;
        y = left ? 0 : d;
      }
      T s[3] = {0, 0, 0};
      for (int k = 0; k < b; k++) {
        int l = k * n + i;
        T A = t[5 * k], B = t[5 * k + 1], v = f[l];
        T e[3] = {a * A - v, d * B - v, x * A + y * B - v};
        for (int q = 0; q < 3; q++) {
          T r = k == u ? positive(e[q]) : e[q];
          s[q] += w[l] * r * r;
        }
      }
      if (s[2] < best[2]) {
        cx = x;
        cy = y;
      }
      for (int q = 0; q < 3; q++)
        if (s[q] < best[q])
          best[q] = s[q];
    }
    for (int q = 0; q < 3; q++)
      out[(q * m + j) * n + i] = best[q];
    out[(3 * m + j) * n + i] = cx;
    out[(4 * m + j) * n + i] = cy;
    if (best[2] < low)
      low = best[2];
  }
  T total = 0;
  for (int l = 0; l < nz; l++) {
    T v = 0;
    for (int k = 0; k < na; k++)
      v += exp(T(-.5) * (out[(2 * m + l * na + k) * n + i] - low));
    p[l * n + i] = v;
    total += v;
  }
  for (int l = 0; l < nz; l++)
    p[l * n + i] /= total;
}
#ifndef __CUDACC__
extern "C" void run(int n, int b, int nz, int na, const double *f,
                    const double *w, const int *u, const double *t, double *out,
                    double *p, int threads) {
#pragma omp parallel for num_threads(threads)
  for (int i = 0; i < n; i++)
    fit(i, n, b, nz, na, f, w, u, t, out, p);
}
#endif
#ifndef __CUDACC__
#include <immintrin.h>
// GCC vector conditional expressions select independently in each lane.
using V = __m256d;
extern "C" void packed(int n, int b, int nz, int na, const double *f,
                       const double *w, const int *limit, const double *cache,
                       double *out, double *p, int threads) {
#pragma omp parallel for num_threads(threads)
  for (int i = 0; i < n; i += 4) {
    if (i + 4 > n || limit[i] >= 0 || limit[i + 1] >= 0 || limit[i + 2] >= 0 ||
        limit[i + 3] >= 0) {
      for (int l = i; l < n && l < i + 4; l++)
        fit(l, n, b, nz, na, f, w, limit, cache, out, p);
      continue;
    }
    int m = nz * na;
    V low = _mm256_set1_pd(__builtin_inf()), zero = {};
    for (int j = 0; j < m; j++) {
      auto t = cache + 5 * b * j;
      V aa = {}, ab = {}, bb = {}, af = {}, bf = {};
      for (int k = 0; k < b; k++) {
        V v = _mm256_loadu_pd(w + k * n + i),
          y = v * _mm256_loadu_pd(f + k * n + i);
        auto r = t + 5 * k;
        aa += v * r[2];
        ab += v * r[3];
        bb += v * r[4];
        af += y * r[0];
        bf += y * r[1];
      }
      V a = _mm256_max_pd(af / aa, zero), d = _mm256_max_pd(bf / bb, zero);
      V det = aa * bb - ab * ab;
      V x = (af * bb - bf * ab) / det, y = (bf * aa - af * ab) / det;
      auto pos = (det > zero) & (x > zero) & (y > zero),
           left = af * a >= bf * d;
      x = pos ? x : (left ? a : zero);
      y = pos ? y : (left ? zero : d);
      V s[3] = {};
      for (int k = 0; k < b; k++) {
        V v = _mm256_loadu_pd(w + k * n + i),
          r = _mm256_loadu_pd(f + k * n + i);
        double A = t[k * 5], B = t[k * 5 + 1];
        V e[3] = {a * A - r, d * B - r, x * A + y * B - r};
        for (int q = 0; q < 3; q++)
          s[q] += v * e[q] * e[q];
      }
      for (int q = 0; q < 3; q++)
        _mm256_storeu_pd(out + (q * m + j) * n + i, s[q]);
      _mm256_storeu_pd(out + (3 * m + j) * n + i, x);
      _mm256_storeu_pd(out + (4 * m + j) * n + i, y);
      low = _mm256_min_pd(low, s[2]);
    }
    for (int h = 0; h < 4; h++) {
      double total = 0;
      for (int l = 0; l < nz; l++) {
        double v = 0;
        for (int k = 0; k < na; k++)
          v += exp(-.5 * (out[(2 * m + l * na + k) * n + i + h] - low[h]));
        p[l * n + i + h] = v;
        total += v;
      }
      for (int l = 0; l < nz; l++)
        p[l * n + i + h] /= total;
    }
  }
}
#endif
