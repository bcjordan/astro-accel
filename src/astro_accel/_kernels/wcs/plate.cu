// Shared C++17/CUDA kernels. Row-vector similarity and a pivot-free
// Householder QR for equilibrated, full rank, two-RHS polynomial fits.
#include <algorithm>
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DEVICE __device__
#else
#define DEVICE
#endif
struct Point {
  double x, y;
};
DEVICE Point diff(Point a, Point b) { return {a.x - b.x, a.y - b.y}; }
DEVICE double dot(Point a, Point b) { return a.x * b.x + a.y * b.y; }
DEVICE double cross(Point a, Point b) { return a.x * b.y - a.y * b.x; }
struct Record {
  double u, v, w, z;
  int field, sign, a, b, c, d;
};
DEVICE int hash3(int u, int v, int w) { return (u * 64 + v) * 128 + 64 + w; }
// Orthogonal interval buckets. Each bit identifies a reference star within
// the candidate x or y interval. Intersection is conservative. Always recheck
// the FP64 Euclidean separation and mask already assigned stars.
struct Grid {
  double x0, y0, f, r2;
  uint64_t bits[2][128];
};
DEVICE int vote(const Point *p, const Point *r, int *q, const Record &h,
                int parity, const Grid &g) {
  Point s = diff(p[q[1]], p[q[0]]), t = diff(r[h.b], r[h.a]);
  double den = dot(s, s);
  double a = (s.x * t.x + parity * s.y * t.y) / den;
  double b = (s.x * t.y - parity * s.y * t.x) / den;
  double c = (s.y * t.x - parity * s.x * t.y) / den;
  double d = (s.y * t.y + parity * s.x * t.x) / den;
  double e = r[h.a].x - (a * p[q[0]].x + c * p[q[0]].y);
  double f = r[h.a].y - (b * p[q[0]].x + d * p[q[0]].y);
  uint64_t used = (1ULL << h.a) | (1ULL << h.b) | (1ULL << h.c) | (1ULL << h.d);
  int count = 0;
  for (int i = 0; i < 64; i++) {
    if (i == 24 && count < 2)
      return 0;
    if (i == q[0] || i == q[1] || i == q[2] || i == q[3])
      continue;
    double x = (a * p[i].x + c * p[i].y) + e, y = (b * p[i].x + d * p[i].y) + f;
    int ix = int((x - g.x0) * g.f), iy = int((y - g.y0) * g.f);
    if (unsigned(ix) < 128 && unsigned(iy) < 128) {
      auto hits = g.bits[0][ix] & g.bits[1][iy] & ~used;
      while (hits) {
#ifdef __CUDACC__
        int j = __ffsll(hits) - 1;
#else
        int j = __builtin_ctzll(hits);
#endif
        double dx = x - r[j].x, dy = y - r[j].y;
        if (dx * dx + dy * dy < g.r2) {
          used |= hits & -hits;
          count++;
          break;
        }
        hits &= hits - 1;
      }
    }
  }
  return count;
}
DEVICE void search(const Point *p, const Point *r, const int *ids,
                   const Record *rec, const int *start, const Grid *tol,
                   double eps, int *out) {
  int q[4], a = 0, b = 0;
  double best = 0;
  for (int i = 0; i < 4; i++)
    for (int j = i + 1; j < 4; j++) {
      Point d = diff(p[ids[j]], p[ids[i]]);
      double l = dot(d, d);
      if (l > best) {
        best = l;
        a = i;
        b = j;
      }
    }
  out[0] = 0;
  out[1] = -1;
  if (best <= 0)
    return;
  q[0] = ids[a];
  q[1] = ids[b];
  int k = 2;
  for (int i = 0; i < 4; i++)
    if (i != a && i != b)
      q[k++] = ids[i];
  Point s = diff(p[q[1]], p[q[0]]), c = diff(p[q[2]], p[q[0]]),
        d = diff(p[q[3]], p[q[0]]);
  double u = dot(s, c) / best, v = dot(s, d) / best, w = cross(s, c) / best,
         z = cross(s, d) / best;
  if (u + v > 1) {
    u = 1 - u;
    v = 1 - v;
    w = -w;
    z = -z;
    int j = q[0];
    q[0] = q[1];
    q[1] = j;
  }
  if (u > v) {
    double j = u;
    u = v;
    v = j;
    j = w;
    w = z;
    z = j;
  }
  int sign = w < 0 ? -1 : 1;
  w *= sign;
  z *= sign;
  for (int x = int((u - eps) * 64 + 64) - 64;
       x <= int((u + eps) * 64) && x < 64; x++)
    for (int y = int((v - eps) * 64 + 64) - 64;
         y <= int((v + eps) * 64) && y < 64; y++)
      for (int l = int((w - eps) * 64 + 64) - 64;
           l <= int((w + eps) * 64) && l < 64; l++) {
        if (x < 0 || y < 0 || l < 0)
          continue;
        int bin = hash3(x, y, l);
        for (int j = start[bin]; j < start[bin + 1]; j++) {
          const Record &h = rec[j];
          if (fabs(z - h.z) > eps || fabs(w - h.w) > eps ||
              fabs(u - h.u) > eps || fabs(v - h.v) > eps)
            continue;
          int n = vote(p, r + 64 * h.field, q, h, sign * h.sign, tol[h.field]);
          if (n > out[0]) {
            out[0] = n;
            out[1] = j;
          }
        }
      }
}
#ifdef __CUDACC__
__global__ void find_all(int nq, const Point *p, const Point *r, const int *ids,
                         const Record *rec, const int *start, const Grid *tol,
                         double eps, int *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < nq)
    search(p + blockIdx.y * 64, r, ids + 4 * i, rec, start, tol, eps,
           out + 2 * (blockIdx.y * nq + i));
}
struct Buffer {
  void *ptr = nullptr;
  size_t capacity = 0;
  ~Buffer() {
    if (ptr)
      cudaFree(ptr);
  }
  cudaError_t copy(const void *host, size_t size) {
    if (capacity < size) {
      if (ptr)
        cudaFree(ptr);
      ptr = nullptr;
      capacity = 0;
      auto e = cudaMalloc(&ptr, size);
      if (e != cudaSuccess)
        return e;
      capacity = size;
    }
    if (!host)
      return cudaSuccess;
    return cudaMemcpy(ptr, host, size, cudaMemcpyHostToDevice);
  }
};
#define CHECK(x)                                                               \
  {                                                                            \
    auto err = (x);                                                            \
    if (err != cudaSuccess)                                                    \
      return int(err);                                                         \
  }
#endif
extern "C" int blind(int n, int nq, int nf, int nr, const Point *p,
                     const Point *r, const int *ids, const Record *rec,
                     const int *start, const Grid *tol, double eps, int *out) {
#ifdef __CUDACC__
  static thread_local Buffer P, R, I, H, S, T, O;
  CHECK(P.copy(p, n * 64 * sizeof(Point)));
  CHECK(R.copy(r, nf * 64 * sizeof(Point)));
  CHECK(I.copy(ids, 16 * nq));
  CHECK(H.copy(rec, nr * sizeof(Record)));
  CHECK(S.copy(start, 4 * 524289));
  CHECK(T.copy(tol, sizeof(Grid) * nf));
  CHECK(O.copy(nullptr, 8 * n * nq));
  find_all<<<dim3((nq + 127) / 128, n), 128>>>(
      nq, (Point *)P.ptr, (Point *)R.ptr, (int *)I.ptr, (Record *)H.ptr,
      (int *)S.ptr, (Grid *)T.ptr, eps, (int *)O.ptr);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(out, O.ptr, 8 * n * nq, cudaMemcpyDeviceToHost));
#else
#pragma omp parallel for schedule(dynamic, 64)
  for (int i = 0; i < n * nq; i++)
    search(p + 64 * (i / nq), r, ids + 4 * (i % nq), rec, start, tol, eps,
           out + 2 * i);
#endif
  return 0;
}
#ifdef __CUDACC__
#define SYNC __syncwarp()
#define LANES 32
#define LANE threadIdx.x
#else
#define SYNC
#define LANES 1
#define LANE 0
#endif
DEVICE double inner(double *a, double *b, int k, int n) {
  double s = 0;
#ifndef __CUDACC__
#pragma omp simd reduction(+ : s)
#endif
  for (int i = k + LANE; i < n; i += LANES)
    s += a[i] * b[i];
#ifdef __CUDACC__
  for (int j = 16; j; j /= 2)
    s += __shfl_down_sync(0xffffffff, s, j);
  s = __shfl_sync(0xffffffff, s, 0);
#endif
  return s;
}
DEVICE void qr(double *m, int n, int p) {
  for (int k = 0; k < p; k++) {
    double *a = m + n * k;
    double norm = sqrt(inner(a, a, k, n));
    double b = -copysign(norm, a[k]);
    SYNC;
    if (LANE == 0)
      a[k] -= b;
    SYNC;
    double f = 1 / (b * a[k]);
    for (int j = k + 1; j < p + 2; j++) {
      double *c = m + n * j;
      double h = f * inner(a, c, k, n);
#ifndef __CUDACC__
#pragma omp simd
#endif
      for (int i = k + LANE; i < n; i += LANES)
        c[i] += a[i] * h;
      SYNC;
    }
    if (LANE == 0)
      a[k] = b;
    SYNC;
  }
  if (LANE == 0) {
    for (int j = p; j < p + 2; j++)
      for (int i = p - 1; i >= 0; i--) {
        double t = m[n * j + i];
        for (int k = i + 1; k < p; k++)
          t -= m[n * k + i] * m[n * j + k];
        m[n * j + i] = t / m[n * i + i];
      }
  }
}
#ifdef __CUDACC__
__global__ void solve_qr(double *m, int n, int p) {
  extern __shared__ double work[];
  int size = n * (p + 2);
  m += blockIdx.x * size;
  for (int i = LANE; i < size; i += 32)
    work[i] = m[i];
  SYNC;
  qr(work, n, p);
  SYNC;
  for (int i = LANE; i < p; i += 32) {
    m[i * n + i] = work[i * n + i];
    m[p * n + i] = work[p * n + i];
    m[(p + 1) * n + i] = work[(p + 1) * n + i];
  }
}
#endif
extern "C" int solve(int size, int n, int p, double *m) {
#ifdef __CUDACC__
  size_t bytes = n * (p + 2) * 8;
  static thread_local Buffer M;
  CHECK(M.copy(m, size * bytes));
  CHECK(cudaFuncSetAttribute(
      solve_qr, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  solve_qr<<<size, 32, bytes>>>((double *)M.ptr, n, p);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(m, M.ptr, size * bytes, cudaMemcpyDeviceToHost));
#else
#pragma omp parallel for
  for (int i = 0; i < size; i++)
    qr(m + i * n * (p + 2), n, p);
#endif
  return 0;
}
// Keep the full sequence of Gauss-Newton updates and clipping on one
// worker/warp. The immutable Jacobian is column major, followed by both RHS.
DEVICE double sum_lanes(double a) {
#ifdef __CUDACC__
  for (int s = 16; s; s /= 2)
    a += __shfl_down_sync(0xffffffff, a, s);
  return __shfl_sync(0xffffffff, a, 0);
#else
  return a;
#endif
}
DEVICE void refine(const double *src, unsigned char *mask, double *c,
                   double *work, int n, int p) {
  for (int k = LANE; k < 2 * p; k += LANES)
    c[k] = 0;
  SYNC;
  for (int iter = 0; iter < 7; iter++) {
    for (int i = LANE; i < n; i += LANES) {
      double u = src[n * p + i], v = src[n * (p + 1) + i];
      for (int k = 0; k < p; k++) {
        double h = src[n * k + i];
        work[n * k + i] = h * mask[i];
        u -= h * c[k];
        v -= h * c[p + k];
      }
      work[n * p + i] = u * mask[i];
      work[n * (p + 1) + i] = v * mask[i];
    }
    SYNC;
    qr(work, n, p);
    SYNC;
    for (int k = LANE; k < p; k += LANES) {
      if (fabs(work[n * k + k]) < 1.e-13)
        c[k] = NAN;
      c[k] += work[n * p + k];
      c[p + k] += work[n * (p + 1) + k];
    }
    SYNC;
    if (iter == 6)
      break;
    double total = 0, count = 0;
    for (int i = LANE; i < n; i += LANES) {
      double u = src[n * p + i], v = src[n * (p + 1) + i];
      for (int k = 0; k < p; k++) {
        double h = src[n * k + i];
        u -= h * c[k];
        v -= h * c[p + k];
      }
      work[i] = u * u + v * v;
      total += mask[i] * work[i];
      count += mask[i];
    }
    total = sum_lanes(total);
    count = sum_lanes(count);
    double limit = fmax(1e-18, 4.5 * total / fmax(1., count - p));
    double removed = 0;
    for (int i = LANE; i < n; i += LANES)
      if (mask[i] && work[i] > limit) {
        mask[i] = 0;
        removed++;
      }
    SYNC;
    if (sum_lanes(removed) == 0)
      break;
  }
}
#ifdef __CUDACC__
__global__ void clip_kernel(const double *src, unsigned char *mask, double *dst,
                            int n, int p) {
  extern __shared__ double scratch[];
  int i = blockIdx.x;
  double *c = scratch + n * (p + 2);
  refine(src + i * n * (p + 2), mask + i * n, c, scratch, n, p);
  SYNC;
  for (int k = LANE; k < 2 * p; k += LANES)
    dst[2 * i * p + k] = c[k];
}
#endif
extern "C" int clipped(int size, int n, int p, const double *src,
                       unsigned char *mask, double *dst) {
  int len = n * (p + 2);
#ifdef __CUDACC__
  static thread_local Buffer Src, Mask, Dst;
  CHECK(Src.copy(src, size_t(size) * len * 8));
  CHECK(Mask.copy(mask, size * n));
  CHECK(Dst.copy(nullptr, size * 2 * p * 8));
  int bytes = (len + 2 * p) * 8;
  if (bytes > 49152)
    CHECK(cudaFuncSetAttribute(
        clip_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  clip_kernel<<<size, 32, bytes>>>((double *)Src.ptr, (unsigned char *)Mask.ptr,
                                   (double *)Dst.ptr, n, p);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(dst, Dst.ptr, size * 2 * p * 8, cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(mask, Mask.ptr, size * n, cudaMemcpyDeviceToHost));
#else
#pragma omp parallel
  {
    auto work = new double[len];
#pragma omp for schedule(dynamic)
    for (int i = 0; i < size; i++)
      refine(src + i * len, mask + i * n, dst + i * 2 * p, work, n, p);
    delete[] work;
  }
#endif
  return 0;
}
// Bounded per-field nearest neighbor on the compact verification catalogs.
DEVICE void closest(int i, int n, const Point *x, const int *tile,
                    const int *offsets, const Point *r, int *k, double *d) {
  int f = tile[i / n];
  int best = offsets[f];
  double ds = INFINITY;
  for (int j = best; j < offsets[f + 1]; j++) {
    Point p = diff(x[i], r[j]);
    double z = dot(p, p);
    if (z < ds) {
      ds = z;
      best = j;
    }
  }
  d[i] = sqrt(ds);
  k[i] = best;
}
#ifdef __CUDACC__
__global__ void match_kernel(int n, const Point *x, const int *tile,
                             const int *offsets, const Point *r, int *k,
                             double *d) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n)
    closest(j + n * blockIdx.y, n, x, tile, offsets, r, k, d);
}
#endif
extern "C" int neighbors(int size, int n, int nf, const Point *x,
                         const int *tile, const int *offsets, const Point *r,
                         int *k, double *d) {
#ifdef __CUDACC__
  static thread_local Buffer X, T, O, R, K, D;
  CHECK(X.copy(x, size * n * sizeof(Point)));
  CHECK(T.copy(tile, size * 4));
  CHECK(O.copy(offsets, (nf + 1) * 4));
  CHECK(R.copy(r, offsets[nf] * sizeof(Point)));
  CHECK(K.copy(nullptr, size * n * 4));
  CHECK(D.copy(nullptr, size * n * 8));
  match_kernel<<<dim3((n + 127) / 128, size), 128>>>(
      n, (Point *)X.ptr, (int *)T.ptr, (int *)O.ptr, (Point *)R.ptr,
      (int *)K.ptr, (double *)D.ptr);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(k, K.ptr, size * n * 4, cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(d, D.ptr, size * n * 8, cudaMemcpyDeviceToHost));
#else
#pragma omp parallel for schedule(static)
  for (int i = 0; i < size * n; i++)
    closest(i, n, x, tile, offsets, r, k, d);
#endif
  return 0;
}
