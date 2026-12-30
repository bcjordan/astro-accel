#include "common.h"
#include <cuda_runtime.h>
// One warp owns a run of targets. All lanes issue the same source
// addresses, allowing broadcast through the read-only cache.
__global__ void p2p(Job a) {
  int h = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
  if (h >= a.ntiles)
    return;
  Tile t = a.tiles[h];
  int i = t.lo + (threadIdx.x & 31), n = a.n;
  if (i >= t.hi)
    return;
  const double *__restrict__ x = a.points;
  double X = x[i], Y = x[n + i], Z = x[2 * n + i], ax = 0, ay = 0, az = 0,
         p = 0;
  for (int s = t.begin; s < t.end; s++) {
    Range r = a.ranges[s];
#pragma unroll 8
    for (int j = r.lo; j < r.hi; j++) {
      double dx = x[j] - X, dy = x[n + j] - Y, dz = x[2 * n + j] - Z;
      double u = rsqrt(fma(dx, dx, fma(dy, dy, fma(dz, dz, a.eps2))));
      double q = i == j ? 0 : u * x[3 * n + j], f = q * (u * u);
      ax = fma(dx, f, ax);
      ay = fma(dy, f, ay);
      az = fma(dz, f, az);
      p -= q;
    }
  }
  a.out[i] = ax;
  a.out[n + i] = ay;
  a.out[2 * n + i] = az;
  a.out[3 * n + i] = p;
}
__device__ int count_deg(int d) { return (d + 1) * (d + 2) * (d + 3) / 6; }
// One CTA per directed interaction. Degree barriers protect the
// Legendre recurrence. Atomic writes combine source cells only.
__global__ void translate(Job a) {
  __shared__ double coef[K + 1], m[K];
  int t = threadIdx.x;
  Range pair = a.far[blockIdx.x];
  Vec u = a.centers[pair.lo], v = a.centers[pair.hi];
  double x = u.x - v.x, y = u.y - v.y, z = u.z - v.z,
         q = 1 / (x * x + y * y + z * z + a.eps2);
  if (t == 0) {
    coef[K] = 0;
    coef[0] = sqrt(q);
  }
  for (int i = t; i < a.k; i += blockDim.x)
    m[i] = a.moments[a.k * pair.hi + i];
  for (int h = 1; h <= a.p; h++) {
    __syncthreads();
    int i = count_deg(h - 1) + t;
    if (i < count_deg(h)) {
      Term b = a.terms[i];
      double lin =
          x * coef[b.lower[0]] + y * coef[b.lower[1]] + z * coef[b.lower[2]];
      double quad = coef[b.lower2[0]] + coef[b.lower2[1]] + coef[b.lower2[2]];
      coef[i] = -q / h * ((2 * h - 1) * lin + (h - 1) * quad);
    }
  }
  __syncthreads();
  // Warp per local coefficient for long rows, scalar lanes for short ones.
  int split = count_deg(a.p - 4);
  for (int i = t / 32; i < split; i += blockDim.x / 32) {
    double d = 0;
    int lo = a.offset[i], end = a.offset[i + 1];
    for (int s = lo + (t & 31); s < end; s += 32) {
      Shift b = a.shift[s];
      d += b.mult * coef[b.sum] * m[s - lo];
    }
    for (int h = 16; h; h >>= 1)
      d += __shfl_down_sync(0xffffffff, d, h);
    if (!(t & 31))
      atomicAdd(a.locals + a.k * pair.lo + i, d);
  }
  for (int i = t + split; i < a.k; i += blockDim.x) {
    double d = 0;
    int lo = a.offset[i], end = a.offset[i + 1];
    for (int s = lo; s < end; s++) {
      Shift b = a.shift[s];
      d += b.mult * coef[b.sum] * m[s - lo];
    }
    atomicAdd(a.locals + a.k * pair.lo + i, d);
  }
}
struct Arena {
  void *ptr[12];
  int size = 0;
  ~Arena() {
    while (size)
      cudaFree(ptr[--size]);
  }
  template <class T> T *get(int n, const T *src = nullptr) {
    if (!n)
      return nullptr;
    T *p = nullptr;
    auto err = cudaMalloc(&p, n * sizeof(T));
    if (err)
      throw err;
    ptr[size++] = p;
    err = src ? cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice)
              : cudaMemset(p, 0, n * sizeof(T));
    if (err)
      throw err;
    return p;
  }
};
extern "C" int launch(Job *h) try {
  Arena mem;
  Job a = *h;
  int len = a.k * a.ncells;
  a.points = mem.get(4 * a.n, h->points);
  a.tiles = mem.get(a.ntiles, h->tiles);
  a.ranges = mem.get(a.nranges, h->ranges);
  a.out = mem.get<double>(4 * a.n);
  if (a.nfar) {
    a.centers = mem.get(a.ncells, h->centers);
    a.far = mem.get(a.nfar, h->far);
    a.moments = mem.get(len, h->moments);
    a.terms = mem.get(a.k, h->terms);
    a.offset = mem.get(a.k + 1, h->offset);
    a.shift = mem.get(a.nshift, h->shift);
    a.locals = mem.get<double>(len);
    translate<<<a.nfar, 128>>>(a);
    if (auto err = cudaGetLastError())
      return err;
  }
  p2p<<<(a.ntiles + 3) / 4, 128>>>(a);
  if (auto err = cudaGetLastError())
    return err;
  if (auto err = cudaMemcpy(h->out, a.out, 4 * a.n * sizeof(double),
                            cudaMemcpyDeviceToHost))
    return err;
  if (a.nfar)
    return cudaMemcpy(h->locals, a.locals, len * sizeof(double),
                      cudaMemcpyDeviceToHost);
  return 0;
} catch (cudaError_t error) {
  return error;
}
