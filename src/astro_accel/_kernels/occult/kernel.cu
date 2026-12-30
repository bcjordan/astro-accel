#include "green.h"
#include <cuda_runtime.h>
__global__ void evaluate(int L, int n, const double *g, double *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    green::row(L, g[3 * i], g[3 * i + 1], g[3 * i + 2],
               out + i * (L + 1) * (L + 1));
}
extern "C" int design(int L, int n, void *stream, const double *g,
                      double *out) {
  evaluate<<<(n + 63) / 64, 64, 0, (cudaStream_t)stream>>>(L, n, g, out);
  return cudaGetLastError();
}
