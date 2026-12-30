// Each block (GPU) or OpenMP iteration (CPU) owns one primary velocity.
#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#else
#include <cmath>
#define INLINE inline
#endif
template <class T>
INLINE T cell(int i, int j, int n, int stride, const T *gram, const T *a,
              const T *b, const T *inv1, const T *inv2, T &alpha) {
  int k = (n - 1) / stride + 1;
  int p = i / stride, q = j / stride;
  if (p == k - 1)
    --p;
  if (q == k - 1)
    --q;
  T f = T(i - p * stride) / stride, g = T(j - q * stride) / stride;
  auto h = gram + p * k + q;
  T x = h[0] + g * (h[1] - h[0]), y = h[k] + g * (h[k + 1] - h[k]);
  T c = (x + f * (y - x)) * inv1[i] * inv2[j];
  T A = a[i], B = b[j], d = A - c * B, e = B - c * A;
  bool valid = d > 0 && e > 0 && c < 1 && c > -1;
  // Normalized projection length. Use bounded mixing weights to avoid overflow.
  T m = valid ? (d > e ? d : e) : 1;
  T l = valid ? d / m : 1, r = valid ? e / m : 0;
  T s = (l * A + r * B) / sqrt((l - r) * (l - r) + 2 * l * r * (1 + c));
  T edge = A >= B ? A : B;
  alpha = valid && s > edge ? (e / d) * inv2[j] / inv1[i]
                            : (A >= B ? T(0) : (T(1) / T(0)));
  return valid && s > edge ? s : edge;
}
