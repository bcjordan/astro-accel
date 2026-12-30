#include "core.h"
extern "C" __global__ void run(int n, const double *x, const double *w,
                               double t, double r, double h, double *out) {
  int j = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
  if (j < n)
    solve(x + j * 21, w, t, r, h, out + j * 56);
}
