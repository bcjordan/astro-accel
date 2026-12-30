// One warp per draw. Fixed geometry is folded into the network weights.
extern "C" __global__ void likelihood(const double *__restrict__ params,
                                      const double *__restrict__ x, int n,
                                      int m, double norm, double *y) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (i >= n)
    return;
  const int lane = threadIdx.x % 32;
  const double *p = params + 13 * i;
  double sum = 0;
  for (int j = lane; j < m; j += 32) {
    double phi = 0;
#pragma unroll
    for (int k = 0; k < 12; ++k)
      phi = fma(p[k], x[k * m + j], phi);
    double s, c;
    sincos(phi, &s, &c);
    sum = fma(c, x[12 * m + j], sum);
    sum = fma(-s, x[13 * m + j], sum);
  }
#pragma unroll
  for (int s = 16; s; s /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, s);
  if (lane == 0)
    y[i] = p[12] * (sum - .5 * p[12] * norm);
}
