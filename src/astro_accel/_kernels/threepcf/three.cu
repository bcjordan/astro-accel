#include "kernel.h"
#include <cuda_runtime.h>
constexpr int T = 16384;
// Keep the original partial sums and reduction tree, but assign one
// cooperative block to each partial sum. No per-thread harmonic arrays.
constexpr int Tile = 256, Threads = 128;

__device__ bool accept(Point a, Point q, Cell key) {
  Cell s = cell(q);
  if (s.x != key.x || s.y != key.y || s.z != key.z)
    return false;
  double x = q.x - a.x, y = q.y - a.y, z = q.z - a.z;
  double r2 = x * x + y * y + z * z;
  return r2 > 0 && r2 < 14400;
}

__global__ void count(int n, const Point *p, int mask, const int *h,
                      const int *next, double *buf) {
  __shared__ double re[10][K], im[10][K], self[10][K];
  __shared__ double real[32][K], imag[32][K];
  __shared__ int ids[Tile], bin[32], used, pairs[55], npairs, total;
  int t = threadIdx.x;
  for (int i = blockIdx.x; i < n; i += T) {
    Point a = p[i];
    Cell c = cell(a),
         key = {c.x + t / 9 - 1, c.y + t / 3 % 3 - 1, c.z + t % 3 - 1};
    // One lane per hash chain. Prefix offsets preserve cell and catalog
    // order, including distinct keys colliding in the same hash bucket.
    int j = -1, pos = 0;
    if (t < 32) {
      j = t < 27 ? h[hashcell(key, mask)] : -1;
      int num = 0;
      for (int l = j; l >= 0; l = next[l])
        num += accept(a, p[l], key);
      int end = num;
      for (int d = 1; d < 32; d *= 2) {
        int v = __shfl_up_sync(0xffffffff, end, d);
        if (t >= d)
          end += v;
      }
      pos = end - num;
      if (t == 31) {
        total = end;
        used = 0;
      }
    }
    for (int l = t; l < 10 * K; l += Threads)
      re[l / K][l % K] = im[l / K][l % K] = self[l / K][l % K] = 0;
    __syncthreads();
    for (int start = 0; start < total; start += Tile) {
      int size = min(Tile, total - start);
      // Resume each chain where its previous tile ended. Dense cells
      // need more iterations but have no fixed neighbor limit.
      while (j >= 0 && pos < start + size) {
        if (accept(a, p[j], key))
          ids[pos++ - start] = j;
        j = next[j];
      }
      __syncthreads();
      // A warp evaluates 32 independent directions. The odd tile pitch
      // supports both neighbor-major writes and harmonic-major reads.
      for (int base = 0; base < size; base += 32) {
        int width = min(32, size - base);
        if (t < width) {
          Point q = p[ids[base + t]];
          double x = q.x - a.x, y = q.y - a.y, z = q.z - a.z;
          double r2 = x * x + y * y + z * z;
          int b = 0;
          while (r2 >= 144. * (b + 1) * (b + 1))
            ++b;
          double inv = 1. / sqrt(r2);
          x *= inv;
          y *= inv;
          z *= inv;
          bin[t] = b;
          atomicOr(&used, 1 << b);
          double u = q.w, v = 0;
#pragma unroll
          for (int m = 0; m <= 8; m++) {
            double prev = 0, cur = 1;
#pragma unroll
            for (int r = m; r <= 8; r++) {
              int k = r * (r + 1) / 2 + m;
              real[t][k] = cur * u;
              imag[t][k] = cur * v;
              double tmp =
                  ((2 * r + 1) * z * cur - (r + m) * prev) / (r + 1 - m);
              prev = cur;
              cur = tmp;
            }
            double nu = -(2 * m + 1) * (x * u + y * v);
            v = -(2 * m + 1) * (x * v - y * u);
            u = nu;
          }
        }
        __syncthreads();
        if (t < K) {
          for (int l = 0; l < width; l++) {
            int b = bin[l];
            double u = real[l][t], v = imag[l][t];
            re[b][t] += u;
            im[b][t] += v;
            self[b][t] += u * u + v * v;
          }
        }
        __syncthreads();
      }
    }
    if (t == 0) {
      int len = 0;
      for (int b = 0; b < 10; b++)
        if (used & (1 << b))
          for (int d = 0; d <= b; d++)
            if (used & (1 << d))
              pairs[len++] = b * 10 + d;
      npairs = len;
    }
    __syncthreads();
    for (int l = t; l < npairs * K; l += Threads) {
      int bd = pairs[l / K], b = bd / 10, d = bd % 10, k = l % K;
      int ix = (b * (b + 1) / 2 + d) * K + k;
      buf[blockIdx.x * S + ix] +=
          a.w * (re[b][k] * re[d][k] + im[b][k] * im[d][k] -
                 (b == d ? self[b][k] : 0.));
    }
    __syncthreads();
  }
}
__global__ void reduce(const double *buf, double *out) {
  __shared__ double tmp[256][8];
  int lane = threadIdx.x % 8, k = blockIdx.x * 8 + lane;
  int t = threadIdx.x / 8;
  for (int row = t; row < 256; row += 32) {
    double sum = 0;
    if (k < S)
      for (int i = row; i < T; i += 256)
        sum += buf[i * S + k];
    tmp[row][lane] = sum;
  }
  for (int j = 128; j; j /= 2) {
    __syncthreads();
    for (int row = t; row < j; row += 32)
      tmp[row][lane] += tmp[row + j][lane];
  }
  if (!t && k < S)
    out[k] = tmp[0][lane];
}
#define CHECK(x)                                                               \
  do {                                                                         \
    auto e = (x);                                                              \
    if (e != cudaSuccess)                                                      \
      return int(e);                                                           \
  } while (0)
template <typename U> struct Device {
  U *ptr = nullptr;
  ~Device() {
    if (ptr)
      cudaFree(ptr);
  }
  cudaError_t alloc(int n) { return cudaMalloc(&ptr, n * sizeof(U)); }
};
extern "C" int compute(int n, const Point *p, double *out, int) {
  Grid g(n, p);
  Device<Point> q;
  Device<int> h, next;
  Device<double> buf, res;
  CHECK(q.alloc(n));
  CHECK(h.alloc(g.mask + 1));
  CHECK(next.alloc(n));
  CHECK(buf.alloc(S * T));
  CHECK(res.alloc(S));
  CHECK(cudaMemcpy(q.ptr, p, n * sizeof(Point), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(h.ptr, g.head.data(), (g.mask + 1) * sizeof(int),
                   cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(next.ptr, g.next.data(), n * sizeof(int),
                   cudaMemcpyHostToDevice));
  CHECK(cudaMemset(buf.ptr, 0, S * T * sizeof(double)));
  count<<<std::min(T, n), Threads>>>(n, q.ptr, g.mask, h.ptr, next.ptr,
                                     buf.ptr);
  CHECK(cudaGetLastError());
  reduce<<<(S + 7) / 8, 256>>>(buf.ptr, res.ptr);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(out, res.ptr, S * sizeof(double), cudaMemcpyDeviceToHost));
  return 0;
}
