#ifndef REAL
#define REAL double
#endif
using T = REAL;
extern "C" __global__ void gravity(int n, const T *x, const T *m, T e, T *out) {
  constexpr int B = 128;
  __shared__ T s[4][B];
  int t = threadIdx.x, i = blockIdx.x * B + t, h = i < n ? i : 0;
  T X = x[h], Y = x[h + n], Z = x[h + 2 * n], a = 0, b = 0, c = 0, p = 0;
  for (int j = 0; j < n; j += B) {
    int k = j + t;
    if (k < n) {
      s[0][t] = x[k];
      s[1][t] = x[k + n];
      s[2][t] = x[k + 2 * n];
      s[3][t] = m[k];
    }
    __syncthreads();
#pragma unroll UNROLL
    for (int l = 0; l < B; l++)
      if (j + l < n && j + l != i) {
        T u = s[0][l] - X, v = s[1][l] - Y, w = s[2][l] - Z;
        T d = FMA(u, u, FMA(v, v, FMA(w, w, e)));
        T r = T(1) / SQRT(d), q = r * s[3][l], f = q * (r * r);
        a = FMA(u, f, a);
        b = FMA(v, f, b);
        c = FMA(w, f, c);
        p -= q;
      }
    __syncthreads();
  }
  if (i < n) {
    out[i] = a;
    out[i + n] = b;
    out[i + 2 * n] = c;
    out[i + 3 * n] = p;
  }
}
