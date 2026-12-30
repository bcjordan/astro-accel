#include "core.h"
extern "C" __global__ void build(int n, const double *x, const double *h,
                                 double *y, const int *g, double scale,
                                 int mask, int *head, int *next,
                                 int transform) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  if (transform)
    project(x + 14 * i, h, y + 4 * i);
  int c[4];
  for (int j = 0; j < 4; j++)
    c[j] = cell(y[4 * i + j] * scale);
  next[i] = atomicExch(head + hash4(c, g[i], mask), i);
}
extern "C" __global__ void search(int n, const double *y, const int *g,
                                  double r, double scale, int mask,
                                  const int *head, const int *next, int cap,
                                  long long *out, unsigned long long *count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    query(i, n, y, g, r, scale, mask, head, next, cap, out, count);
}
