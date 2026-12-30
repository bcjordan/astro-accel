#include "actions.hpp"
#include <cuda_runtime.h>
__global__ void kernel(int m, const double *q, double *out, const double *w,
                       int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < m)
    one(q + 6 * i, out + 3 * i, w, n);
}
extern "C" int batch(int m, const double *q, double *out, const double *w,
                     int n, int block) {
  double *buf = nullptr;
  cudaError_t err = cudaMalloc(&buf, (9ull * m + 2 * n) * sizeof(double));
  if (err)
    return err;
  double *y = buf + 6 * m, *weights = y + 3 * m;
  err = cudaMemcpy(buf, q, 48ull * m, cudaMemcpyHostToDevice);
  if (!err)
    err = cudaMemcpy(weights, w, 16ull * n, cudaMemcpyHostToDevice);
  if (!err) {
    kernel<<<(m + block - 1) / block, block>>>(m, buf, y, weights, n);
    err = cudaGetLastError();
  }
  if (!err)
    err = cudaMemcpy(out, y, 24ull * m, cudaMemcpyDeviceToHost);
  cudaFree(buf);
  return err;
}
