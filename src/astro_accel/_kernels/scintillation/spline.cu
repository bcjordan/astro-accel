// FP64 only. Identical scalar semantics in CUDA and OpenMP. No contraction.
#ifdef __CUDACC__
#define KERNEL extern "C" __global__ void
#define FN __device__ __forceinline__
#define EACH(i, n)                                                             \
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n);                 \
       i += blockDim.x * gridDim.x)
#else
#include <cmath>
#include <immintrin.h>
#include <omp.h>
using std::fabs;
#define KERNEL extern "C" void
#define FN inline
#define EACH(i, n)                                                             \
  _Pragma("omp parallel for schedule(static)") for (int i = 0; i < (n); ++i)
#endif

// Natural-order LU of a cubic not-a-knot collocation matrix has bandwidth 2.
// One independent solve per time sample. The CPU packs adjacent samples.
KERNEL spline(const double *data, const double *lu, double *coeff, int n,
              int t) {
#ifdef __CUDACC__
  EACH(j, t) {
#else
  EACH(block, (t + 3) / 4) {
    int j = block * 4;
    if (j + 4 <= t) {
      __m256d a = _mm256_setzero_pd(), b = a;
      for (int i = 0; i < n; i++) {
        __m256d v = _mm256_loadu_pd(data + i * t + j);
        v = _mm256_sub_pd(v, _mm256_mul_pd(_mm256_set1_pd(lu[5 * i]), b));
        v = _mm256_sub_pd(v, _mm256_mul_pd(_mm256_set1_pd(lu[5 * i + 1]), a));
        _mm256_storeu_pd(coeff + i * t + j, v);
        b = a;
        a = v;
      }
      a = b = _mm256_setzero_pd();
      for (int i = n - 1; i >= 0; i--) {
        __m256d v = _mm256_loadu_pd(coeff + i * t + j);
        v = _mm256_sub_pd(v, _mm256_mul_pd(_mm256_set1_pd(lu[5 * i + 3]), a));
        v = _mm256_sub_pd(v, _mm256_mul_pd(_mm256_set1_pd(lu[5 * i + 4]), b));
        v = _mm256_div_pd(v, _mm256_set1_pd(lu[5 * i + 2]));
        _mm256_storeu_pd(coeff + i * t + j, v);
        b = a;
        a = v;
      }
      continue;
    }
    for (; j < t; j++) {
#endif
    double a = 0, b = 0;
    for (int i = 0; i < n; i++) {
      double v = data[i * t + j] - lu[5 * i] * b - lu[5 * i + 1] * a;
      coeff[i * t + j] = v;
      b = a;
      a = v;
    }
    a = b = 0;
    for (int i = n - 1; i >= 0; i--) {
      double v = (coeff[i * t + j] - lu[5 * i + 3] * a - lu[5 * i + 4] * b) /
                 lu[5 * i + 2];
      coeff[i * t + j] = v;
      b = a;
      a = v;
    }
#ifndef __CUDACC__
  }
#endif
}
}
KERNEL evaluate(const double *coeff, const int *off, const double *w,
                double *out, int rows, int t) {
  EACH(p, rows * t) {
    int i = p / t, j = p - i * t;
    const double *b = coeff + off[i] * t + j;
    out[p] = w[4 * i] * b[0] + w[4 * i + 1] * b[t] + w[4 * i + 2] * b[2 * t] +
             w[4 * i + 3] * b[3 * t];
  }
}
#ifdef __CUDACC__
// Parallel blocked LU. A length-B triangular solve maps the two boundary
// values to a particular solution plus a precomputed homogeneous response.
// Retain every term, including the unusually wide end rows of the spline.
#define B 32
KERNEL tile_solve(const double *z, const double *lu, const double *basis,
                  const double *carry, double *scratch, int n, int t,
                  int reverse) {
  int tiles = (n + B - 1) / B;
  EACH(p, tiles * t) {
    int h = p / t, j = p - h * t;
    double a = 0, b = 0;
    int left = h * B, right = left + B < n ? left + B : n;
    for (int u = left; u < right; u++) {
      int i = reverse ? n - 1 - u : u;
      double v = z[i * t + j];
      if (reverse) {
        int q = i / B;
        v += basis[2 * i] * carry[2 * q * t + j] +
             basis[2 * i + 1] * carry[(2 * q + 1) * t + j];
        v = (v - lu[5 * i + 3] * a - lu[5 * i + 4] * b) / lu[5 * i + 2];
      } else
        v = v - lu[5 * i] * b - lu[5 * i + 1] * a;
      scratch[i * t + j] = v;
      b = a;
      a = v;
    }
  }
}
KERNEL tile_carry(const double *z, const double *basis, double *carry, int n,
                  int t, int reverse) {
  int tiles = (n + B - 1) / B;
  EACH(j, t) {
    double a = 0, b = 0;
    for (int q = 0; q < tiles; q++) {
      carry[2 * q * t + j] = a;
      carry[(2 * q + 1) * t + j] = b;
      if (q + 1 == tiles)
        break;
      int i = reverse ? n - (q + 1) * B : (q + 1) * B - 1;
      int k = reverse ? i + 1 : i - 1;
      double v = z[i * t + j] + basis[2 * i] * a + basis[2 * i + 1] * b;
      b = z[k * t + j] + basis[2 * k] * a + basis[2 * k + 1] * b;
      a = v;
    }
  }
}
KERNEL tile_correct(double *z, const double *basis, const double *carry, int n,
                    int t) {
  EACH(p, n * t) {
    int i = p / t, j = p - i * t, q = (n - 1 - i) / B;
    z[p] += basis[2 * i] * carry[2 * q * t + j] +
            basis[2 * i + 1] * carry[(2 * q + 1) * t + j];
  }
}
#endif
