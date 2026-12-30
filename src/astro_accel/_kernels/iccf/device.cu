#include <cuda_runtime.h>

// Give each lane one lag. Lanes share the compact, ordered FR/RSS rows.
// Replay interpolation to avoid a per-lane array spilling into device memory.
__device__ inline double direct(const double *t, int N, int n, const double *s,
                                int M, int m, double lag) {
  if (n < 2 || m < 2)
    return 0.;
  const double *a = t + N, *b = s + M, *d = b + M;
  int start = 0;
  while (start < n && t[start] + lag < s[0])
    ++start;
  int end = n;
  while (end > start && t[end - 1] + lag > s[m - 1])
    --end;
  if (end - start < 2)
    return 0.;
  double sx = 0, sy = 0, xx = 0, yy = 0, xy = 0;
#pragma unroll
  for (int pass = 0; pass < 2; pass++) {
    int j = 0;
    for (int i = start; i < end; i++) {
      double q = t[i] + lag;
      while (j + 1 < m && s[j + 1] <= q)
        ++j;
      double v = q == s[j] ? b[j] : b[j] + (q - s[j]) * d[j];
      if (!pass) {
        sx += a[i];
        sy += v;
      } else {
        double x = a[i] - sx, y = v - sy;
        xx += x * x;
        yy += y * y;
        xy += x * y;
      }
    }
    if (!pass) {
      sx /= end - start;
      sy /= end - start;
    }
  }
  return xx > 0 && yy > 0 ? xy / sqrt(xx * yy) : 0.;
}
__global__ void iccf(int n, int m, int L, const double *A, const int *na,
                     const double *B, const int *nb, const double *lag,
                     double *out, bool cache) {
  extern __shared__ double mem[];
  int i = blockIdx.x, j = blockIdx.y * blockDim.x + threadIdx.x;
  const double *a = A + 3LL * i * n, *b = B + 3LL * i * m;
  if (cache) {
    for (int k = threadIdx.x; k < 3 * n; k += blockDim.x)
      mem[k] = a[k];
    for (int k = threadIdx.x; k < 3 * m; k += blockDim.x)
      mem[3 * n + k] = b[k];
    __syncthreads();
    a = mem;
    b = mem + 3 * n;
  }
  if (j < L)
    out[1LL * i * L + j] = .5 * (direct(a, n, na[i], b, m, nb[i], lag[j]) +
                                 direct(b, m, nb[i], a, n, na[i], -lag[j]));
}

struct Buffer {
  void *ptr = nullptr;
  ~Buffer() {
    if (ptr)
      cudaFree(ptr);
  }
  cudaError_t load(const void *src, size_t bytes) {
    auto status = cudaMalloc(&ptr, bytes);
    if (status != cudaSuccess || !src)
      return status;
    return cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice);
  }
};
#define CHECK(op)                                                              \
  do {                                                                         \
    cudaError_t e = (op);                                                      \
    if (e != cudaSuccess)                                                      \
      return cudaGetErrorString(e);                                            \
  } while (0)
extern "C" const char *gpu(int rows, int n, int m, int L, const double *A,
                           const int *na, const double *B, const int *nb,
                           const double *lag, double *out) {
  Buffer a, b, an, bn, x, y;
  CHECK(a.load(A, 24ULL * rows * n));
  CHECK(b.load(B, 24ULL * rows * m));
  CHECK(an.load(na, 4ULL * rows));
  CHECK(bn.load(nb, 4ULL * rows));
  CHECK(x.load(lag, 8ULL * L));
  CHECK(y.load(nullptr, 8ULL * rows * L));
  size_t shared = 24ULL * (n + m);
  if (shared > 49152)
    shared = 0;
  iccf<<<dim3(rows, (L + 127) / 128), 128, shared>>>(
      n, m, L, (double *)a.ptr, (int *)an.ptr, (double *)b.ptr, (int *)bn.ptr,
      (double *)x.ptr, (double *)y.ptr, shared != 0);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(out, y.ptr, 8ULL * rows * L, cudaMemcpyDeviceToHost));
  return nullptr;
}
