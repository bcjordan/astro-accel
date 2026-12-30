// 256 threads per row. Follow warp reduction with one shared-memory exchange.
__device__ double reduce_row(double v) {
  __shared__ double s[8];
  int t = threadIdx.x;
  for (int d = 16; d; d >>= 1)
    v += __shfl_down_sync(0xffffffff, v, d);
  if ((t & 31) == 0)
    s[t >> 5] = v;
  __syncthreads();
  v = t < 8 ? s[t] : 0.;
  __syncthreads();
  if (t < 32)
    for (int d = 4; d; d >>= 1)
      v += __shfl_down_sync(0xffffffff, v, d);
  return v;
}
extern "C" __global__ void shifted(int n, const double *K, const double *x,
                                   double mu, double *y) {
  int i = blockIdx.x;
  double a = 0;
  for (int j = threadIdx.x; j < n; j += 256)
    a = fma(K[(long long)i * n + j], x[j], a);
  a = reduce_row(a);
  if (threadIdx.x == 0)
    y[i] = fma(mu, x[i], a);
}
extern "C" __global__ void energies(int n, const double *A, const double *B,
                                    double *out) {
  int i = blockIdx.x;
  double a = 0, b = 0;
  for (int j = threadIdx.x; j < n; j += 256) {
    long long p = (long long)i * n + j;
    double x = A[p], r = x - B[p];
    a = fma(x, x, a);
    b = fma(r, r, b);
  }
  a = reduce_row(a);
  b = reduce_row(b);
  if (threadIdx.x == 0) {
    out[i] = a;
    out[gridDim.x + i] = b;
  }
}
