// Concatenated after the shared solve_face definition by the wrapper.
using Real = PRECISION;
__device__ Real reduce_sum(Real x, Real *tmp) {
  int i = threadIdx.x;
  for (int k = 16; k; k /= 2)
    x += __shfl_down_sync(0xffffffff, x, k);
  if (!(i % 32))
    tmp[i / 32] = x;
  __syncthreads();
  Real y = i < blockDim.x / 32 ? tmp[i] : 0;
  __syncthreads();
  for (int k = 16; k; k /= 2)
    y += __shfl_down_sync(0xffffffff, y, k);
  return y;
}
extern "C" __global__ void profile(int m, int n, const Real *A, const Real *Y,
                                   const Real *W, Real *O) {
  int q = blockIdx.x, t = threadIdx.x;
  auto a = A + q % m * D * n, y = Y + q / m * n, w = W + q / m * n;
  __shared__ Real g[D * (D + 1)], tmp[32], x[D];
  __shared__ int ok;
  Real sums[D * (D + 3) / 2] = {};
  for (int i = t; i < n; i += blockDim.x) {
    Real v[D + 1];
    for (int j = 0; j < D; ++j)
      v[j] = a[j * n + i];
    v[D] = y[i];
    int p = 0;
#pragma unroll
    for (int j = 0; j < D; ++j) {
#pragma unroll
      for (int k = j; k <= D; ++k)
        sums[p++] += v[j] * v[k] * w[i];
    }
  }
  int p = 0;
  for (int j = 0; j < D; ++j)
    for (int k = j; k <= D; ++k) {
      Real s = reduce_sum(sums[p++], tmp);
      if (!t) {
        g[j * (D + 1) + k] = s;
        if (k < D)
          g[k * (D + 1) + j] = s;
      }
    }
  if (!t)
    ok = solve_face(g, x);
  __syncthreads();
  Real s = 0;
  for (int i = t; i < n; i += blockDim.x) {
    Real r = y[i];
    for (int j = 0; j < D; ++j)
      r -= a[j * n + i] * x[j];
    s += r * r * w[i];
  }
  s = reduce_sum(s, tmp);
  if (t < D)
    O[q * (D + 1) + t] = x[t];
  if (!t)
    O[q * (D + 1) + D] = ok ? s : 0.0 / 0.0;
}
