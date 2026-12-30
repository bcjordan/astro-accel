// Packed lower triangle, last row is the data cross product.
// Its diagonal starts at zero so the final Schur complement is -b' M^-1 b.
#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#define UNROLL _Pragma("unroll")
using Real = double;
INLINE double invsqrt(double x) { return 1. / sqrt(x); }
#else
#include <immintrin.h>
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 8")
using Real = double __attribute__((vector_size(32)));
INLINE Real invsqrt(Real x) { return 1. / _mm256_sqrt_pd(x); }
#endif

template <int D> struct Gram {
  Real g[(D + 1) * (D + 2) / 2];
  INLINE Real &at(int i, int j) { return g[i * (i + 1) / 2 + j]; }
  INLINE void add(Real s, Real c, Real inv_err, Real yw, Real s3, Real c3) {
    Real x[D + 1];
    x[0] = inv_err;
    x[1] = s * inv_err;
    x[2] = c * inv_err;
    if constexpr (D >= 5) {
      x[3] = (2. * s * c) * inv_err;
      x[4] = (c * c - s * s) * inv_err;
    }
    if constexpr (D == 7) {
      x[5] = s3 * inv_err;
      x[6] = c3 * inv_err;
    }
    x[D] = yw;
    UNROLL
    for (int i = 0; i <= D; i++) {
      UNROLL
      for (int j = 0; j <= i && j < D; j++)
        at(i, j) += x[i] * x[j];
    }
  }
  // In-place Cholesky pivot and rank-one update.
  INLINE void pivot(int k) {
    Real scale = invsqrt(at(k, k));
    UNROLL
    for (int i = k + 1; i <= D; i++)
      at(i, k) *= scale;
    UNROLL
    for (int i = k + 1; i <= D; i++) {
      UNROLL
      for (int j = k + 1; j <= i; j++)
        at(i, j) -= at(i, k) * at(j, k);
    }
  }
  // Fit total coefficients c_k = beta[0:3] + delta_k per band.
  // The penalty lambda ||c_k-beta||² couples only three coordinates.
  INLINE void eliminate(Gram<D> &total, double lambda) {
    Real link[3][3] = {};
    UNROLL
    for (int k = 0; k < 3; k++) {
      at(k, k) += lambda;
      link[k][k] -= lambda;
      total.at(k, k) += lambda;
    }
    UNROLL
    for (int k = 0; k < 3; k++) {
      Real scale = invsqrt(at(k, k));
      UNROLL
      for (int i = 0; i <= k; i++) {
        link[k][i] *= scale;
        UNROLL
        for (int j = 0; j <= i; j++)
          total.at(i, j) -= link[k][i] * link[k][j];
      }
      pivot(k);
      UNROLL
      for (int j = k + 1; j <= D; j++) {
        UNROLL
        for (int i = 0; i <= k; i++) {
          if (j < 3)
            link[j][i] -= link[k][i] * at(j, k);
          else
            total.at(j, i) -= link[k][i] * at(j, k);
        }
      }
    }
    UNROLL
    for (int i = 3; i <= D; i++) {
      UNROLL
      for (int j = 3; j <= i; j++)
        total.at(i, j) += at(i, j);
    }
  }
  INLINE Real power(double norm, Real &weakest) {
    UNROLL
    for (int k = 0; k < D; k++) {
      if (k == 3)
        weakest = at(k, k);
      if (k > 3) {
#ifdef __CUDACC__
        weakest = fmin(weakest, at(k, k));
#else
        weakest = _mm256_min_pd(weakest, at(k, k));
#endif
      }
      pivot(k);
    }
    return -at(D, D) / norm;
  }
};
