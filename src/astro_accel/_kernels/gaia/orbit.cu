#include "orbit.h"
#include <cuda_runtime.h>
INLINE double reduce(double x) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    x += __shfl_xor_sync(0xffffffff, x, d);
  return x;
}
// Each warp holds 96 rows across three registers per column per lane.
template <int J>
__device__ __forceinline__ void step(double (&a)[5][3], const double *data,
                                     int n, int lane) {
  double v[3], sq = 0;
#pragma unroll
  for (int l = 0; l < 3; l++) {
    int i = 32 * l + lane;
    if constexpr (J < 5)
      v[l] = i < n ? data[(4 + J) * n + i] : 0;
    else {
      v[l] = i >= J ? a[J - 5][l] : 0;
      sq += v[l] * v[l];
    }
  }
  if constexpr (J >= 5) {
    double norm = sqrt(reduce(sq));
    if (lane == J)
      v[0] += copysign(norm, v[0]);
    double inv = 1 / sqrt(reduce(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
#pragma unroll
    for (int l = 0; l < 3; l++)
      v[l] *= inv;
  }
#pragma unroll
  for (int c = (J < 5 ? 0 : J - 4); c < (J < 5 ? 4 : 5); c++) {
    double dot = 0;
#pragma unroll
    for (int l = 0; l < 3; l++)
      dot += v[l] * a[c][l];
    double b = 2 * reduce(dot);
#pragma unroll
    for (int l = 0; l < 3; l++)
      a[c][l] -= b * v[l];
  }
  if constexpr (J < 8)
    step<J + 1>(a, data, n, lane);
}
__global__ void fit(int n, int m, const double *data, const double *grid,
                    double *out) {
  int k = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (k >= m)
    return;
  double a[5][3] = {};
#pragma unroll
  for (int l = 0; l < 3; l++) {
    int i = 32 * l + lane;
    if (i < n) {
      double x, y;
      orbit(data[i], grid + 3 * k, x, y);
      a[0][l] = data[2 * n + i] * x;
      a[1][l] = data[n + i] * x;
      a[2][l] = data[2 * n + i] * y;
      a[3][l] = data[n + i] * y;
      a[4][l] = data[3 * n + i];
    }
  }
  step<0>(a, data, n, lane);
  double r = a[4][0], gain = reduce(lane >= 5 && lane < 9 ? r * r : 0.);
  if (!lane)
    out[k] = gain;
}
extern "C" int scan(int n, int m, const double *data, const double *grid,
                    double *out) {
  if (n > 96)
    return -1;
  double *d = nullptr;
  cudaError_t err = cudaMalloc(&d, sizeof(double) * (9 * n + 4LL * m));
  if (err)
    return err;
  if (!(err = cudaMemcpy(d, data, 9 * n * sizeof(double),
                         cudaMemcpyHostToDevice)) &&
      !(err = cudaMemcpy(d + 9 * n, grid, 3LL * m * sizeof(double),
                         cudaMemcpyHostToDevice))) {
    fit<<<(m + 3) / 4, 128>>>(n, m, d, d + 9 * n, d + 9 * n + 3LL * m);
    err = cudaMemcpy(out, d + 9 * n + 3LL * m, m * sizeof(double),
                     cudaMemcpyDeviceToHost);
  }
  cudaFree(d);
  return err;
}
