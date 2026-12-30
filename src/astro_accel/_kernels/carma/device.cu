using V = double;
#define DEVICE __device__ __forceinline__
#define expm1v expm1
#define logv log
#define sinv sin
__device__ inline double bcast(double v) { return v; }
__device__ inline double load(const double *p) { return *p; }
__device__ inline void store(double *p, double v) { *p = v; }
#include "filter.h"
extern "C" __global__ void run(int n, int m, const double *x,
                               const double *model, const double *table,
                               double *out, double *pred) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < m)
    scan<ORDER, PAIRS>(n, m, blockIdx.y, j, x, model, table, out, pred);
}
