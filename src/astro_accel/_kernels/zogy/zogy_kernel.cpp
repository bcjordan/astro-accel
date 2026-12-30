// Compile as C++17 or via NVRTC with GPU defined. Contiguous B,C,H,W.
#ifdef GPU
#define ENTRY extern "C" __global__
#define INLINE __device__ inline
#define LOOP(n)                                                                \
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n);                 \
       i += blockDim.x * gridDim.x)
#else
#include <cmath>
#define ENTRY extern "C"
#define INLINE inline
#define LOOP(n)                                                                \
  _Pragma("omp parallel for simd schedule(static)") for (int i = 0; i < (n);   \
                                                         ++i)
#endif
#ifdef SINGLE
using T = float;
#else
using T = double;
#endif
struct Z {
  T x, y;
};
INLINE Z mul(Z a, Z b) {
  return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
INLINE Z sub(Z a, Z b) { return {a.x - b.x, a.y - b.y}; }
INLINE T sq(T x) { return x * x; }

ENTRY void spectral(const Z *__restrict__ f, const Z *__restrict__ k,
                    Z *__restrict__ out, int batch, int m) {
  LOOP(batch * m) {
    int j = i % m, p = (i / m) * 4 * m + j;
    Z n = f[p], r = f[p + m];
    out[p] = sub(mul(n, k[j]), mul(r, k[j + m]));
    out[p + m] = mul(n, k[j + 2 * m]);
    out[p + 2 * m] = mul(r, k[j + 3 * m]);
    Z a = mul(f[p + 2 * m], k[j + 4 * m]), b = mul(f[p + 3 * m], k[j + 5 * m]);
    out[p + 3 * m] = {a.x + b.x, a.y + b.y};
  }
}
ENTRY void correct(const T *__restrict__ x, const T *__restrict__ pd,
                   T *__restrict__ out, int batch, int h, int w, T jitter2) {
  int m = h * w;
  LOOP(batch * m) {
    int j = i % m, p = (i / m) * 4 * m + j;
    int l = j % w ? -1 : w - 1, r = j % w == w - 1 ? 1 - w : 1;
    int u = j < w ? m - w : -w, d = j >= m - w ? w - m : w;
    const T *a = x + p + m, *b = a + m;
    T g = sq(a[l] - a[r]) + sq(a[u] - a[d]) + sq(b[l] - b[r]) + sq(b[u] - b[d]);
    T s = *a - *b;
    out[p] = x[p];
    out[p + m] = pd[j];
    out[p + 2 * m] = s;
    out[p + 3 * m] = s / sqrt(x[p + 3 * m] + T(.25) * jitter2 * g);
  }
}
