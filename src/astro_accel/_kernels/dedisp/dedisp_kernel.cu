// TYPE supplied by the wrapper. Transpose only for time-major streams.
extern "C" __global__ void transpose(const TYPE *src, TYPE *dst, int C, int T) {
  __shared__ TYPE tile[32][33];
  int i = threadIdx.x, j = threadIdx.y;
  int c = blockIdx.x * 32, t = blockIdx.y * 32;
  for (int k = j; k < 32; k += 8)
    if (c + i < C && t + k < T)
      tile[k][i] = src[(t + k) * C + c + i];
  __syncthreads();
  for (int k = j; k < 32; k += 8)
    if (c + k < C && t + i < T)
      dst[(c + k) * T + t + i] = tile[i][k];
}

// One block per DM. Adjacent lanes access contiguous times. Serial scan
// retains the reference prefix order. Direct windows are an alternative.
extern "C" __global__ void fused(const TYPE *x, const int *delays,
                                 const int *widths, const TYPE *scale,
                                 TYPE *out, int C, int T, int N, int W,
                                 int scan) {
  extern __shared__ TYPE p[];
  int d = blockIdx.x, i = threadIdx.x;
  for (int t = i; t < N; t += blockDim.x) {
    TYPE sum = 0;
    for (int c = 0; c < C; c++)
      sum += x[c * T + delays[d * C + c] + t];
    p[t + 1] = sum;
  }
  __syncthreads();
  if (scan && i == 0) {
    p[0] = 0;
    for (int t = 1; t <= N; t++)
      p[t] += p[t - 1];
  }
  __syncthreads();
  for (int a = i; a < W * N; a += blockDim.x) {
    int w = a / N, t = a % N, b = t + widths[w];
    TYPE v = 0;
    if (b <= N) {
      if (scan)
        v = p[b] - p[t];
      else
        for (int k = t + 1; k <= b; k++)
          v += p[k];
    }
    out[d * W * N + a] = v * scale[w];
  }
}

#include <cuda_runtime.h>
// Synchronous host API. Include allocations, copies and release in timings.
extern "C" int launch(const TYPE *x, const int *delays, const int *widths,
                      const TYPE *scale, TYPE *out, int C, int T, int D, int N,
                      int W, int scan, int tiled) {
  size_t inBytes = size_t(C) * T * sizeof(TYPE),
         outBytes = size_t(D) * W * N * sizeof(TYPE);
  size_t delayBytes = size_t(D) * C * sizeof(int), widthBytes = W * sizeof(int);
  char *ptr = nullptr;
  cudaError_t rc =
      cudaMalloc(&ptr, inBytes * (1 + tiled) + outBytes + W * sizeof(TYPE) +
                           delayBytes + widthBytes);
  if (rc != cudaSuccess)
    return rc;
  TYPE *a = (TYPE *)ptr;
  TYPE *z = a + C * T * tiled;
  TYPE *b = z + C * T;
  TYPE *s = b + D * W * N;
  int *d = (int *)(s + W);
  int *w = d + D * C;
#define CHECK(call)                                                            \
  if ((rc = (call)) != cudaSuccess) {                                          \
    cudaFree(ptr);                                                             \
    return rc;                                                                 \
  }
  CHECK(cudaMemcpy(a, x, inBytes, cudaMemcpyHostToDevice))
  CHECK(cudaMemcpy(s, scale, W * sizeof(TYPE), cudaMemcpyHostToDevice))
  CHECK(cudaMemcpy(d, delays, delayBytes, cudaMemcpyHostToDevice))
  CHECK(cudaMemcpy(w, widths, widthBytes, cudaMemcpyHostToDevice))
  if (tiled) {
    transpose<<<dim3((C + 31) / 32, (T + 31) / 32), dim3(32, 8)>>>(a, z, C, T);
    CHECK(cudaGetLastError())
  }
  fused<<<D, 256, (N + 1) * sizeof(TYPE)>>>(z, d, w, s, b, C, T, N, W, scan);
  CHECK(cudaGetLastError())
  CHECK(cudaMemcpy(out, b, outBytes, cudaMemcpyDeviceToHost))
  return cudaFree(ptr);
}
