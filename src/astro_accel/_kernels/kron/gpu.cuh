// Sparse components that fit in a block use the same deterministic tree and
// heap as the CPU. Oversize parents use OpenMP. All apertures run on device.
#include <cuda_runtime.h>
constexpr int LIMIT = 256;
static void check(cudaError_t err) {
  if (err != cudaSuccess)
    throw runtime_error(cudaGetErrorString(err));
}
template <class T> struct Buf {
  T *d;
  Buf(size_t n, const T *src = nullptr) {
    check(cudaMallocAsync(&d, n * sizeof(T), cudaStreamPerThread));
    if (src)
      check(cudaMemcpy(d, src, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  void get(T *dst, size_t n) {
    check(cudaMemcpy(dst, d, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
  ~Buf() { cudaFreeAsync(d, cudaStreamPerThread); }
};
__global__ void trees(const Pixel *p, const int *off, int *lab, int *count) {
  int k = blockIdx.x, lo = off[k], n = off[k + 1] - lo;
  if (n > LIMIT)
    return;
  __shared__ Pixel pixels[LIMIT];
  __shared__ Node nodes[LIMIT];
  __shared__ Item heap[LIMIT];
  __shared__ int labels[LIMIT];
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    pixels[i] = p[lo + i];
  __syncthreads();
  if (threadIdx.x == 0)
    count[k] = split(pixels, n, nodes, heap, labels);
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    lab[lo + i] = labels[i];
}
void tree_gpu(Pixel *p, const vector<int> &off, int *lab, int *count,
              int *stats) {
  int m = off.size() - 1;
  for (int k = 0; k < m; k++)
    if (off[k + 1] - off[k] <= LIMIT) {
      stats[0]++;
      stats[1] += off[k + 1] - off[k];
    }
  // Transfer only the device's share of the sparse forest.
  if (!stats[0])
    return;
  vector<int> bounds{0}, where;
  unique_ptr<Pixel[]> compact(new Pixel[stats[1]]);
  for (int k = 0; k < m; k++)
    if (off[k + 1] - off[k] <= LIMIT) {
      where.push_back(k);
      int len = off[k + 1] - off[k];
      memcpy(compact.get() + bounds.back(), p + off[k], len * sizeof(Pixel));
      bounds.push_back(bounds.back() + len);
    }
  int small = stats[0], size = stats[1];
  Buf<Pixel> src(size, compact.get());
  Buf<int> idx(small + 1, bounds.data()), out(size), num(small);
  trees<<<small, 64>>>(src.d, idx.d, out.d, num.d);
  check(cudaGetLastError());
  vector<int> results(size), numbers(small);
  out.get(results.data(), size);
  num.get(numbers.data(), small);
  for (int i = 0; i < small; i++) {
    int j = where[i];
    count[j] = numbers[i];
    copy(results.begin() + bounds[i], results.begin() + bounds[i + 1],
         lab + off[j]);
  }
}
__device__ double warp_sum(double x) {
  for (int s = 16; s > 0; s >>= 1)
    x += __shfl_down_sync(0xffffffff, x, s);
  return x;
}
// All galaxy moments, including those of oversized components, run on device.
__device__ double block_sum(double x) {
  __shared__ double temp[32];
  x = warp_sum(x);
  __syncthreads();
  if (!(threadIdx.x % 32))
    temp[threadIdx.x / 32] = x;
  __syncthreads();
  x = threadIdx.x < blockDim.x / 32 ? temp[threadIdx.x] : 0.;
  x = warp_sum(x);
  if (!threadIdx.x)
    temp[0] = x;
  __syncthreads();
  return temp[0];
}
__global__ void sizes(const Sample *p, const int *off, int W, double *cat,
                      int *seg, double *rad) {
  int k = blockIdx.x, l = off[k], r = off[k + 1], i0 = l + threadIdx.x;
  int x0 = p[l].pos % W, y0 = p[l].pos / W;
  Sum f, sx, sy;
  for (int i = i0; i < r; i += blockDim.x) {
    double z = p[i].z;
    if (seg)
      seg[p[i].pos] = k + 1;
    f.add(z);
    sx.add(z * (p[i].pos % W - x0));
    sy.add(z * (p[i].pos / W - y0));
  }
  double total = block_sum(f.val);
  double x = block_sum(sx.val) / total, y = block_sum(sy.val) / total;
  Sum xx, yy, xy;
  for (int i = i0; i < r; i += blockDim.x) {
    double z = p[i].z, u = p[i].pos % W - x0 - x, v = p[i].pos / W - y0 - y;
    xx.add(z * u * u);
    yy.add(z * v * v);
    xy.add(z * u * v);
  }
  double A = block_sum(xx.val) / total + 1. / 12,
         B = block_sum(yy.val) / total + 1. / 12, C = block_sum(xy.val) / total;
  double half = .5 * (A + B), d = hypot(.5 * (A - B), C);
  double a = sqrt(half + d), b = sqrt(half - d), t = .5 * atan2(2 * C, A - B);
  double cs = cos(t), sn = sin(t);
  for (int i = i0; i < r; i += blockDim.x) {
    double u = p[i].pos % W - x0 - x, v = p[i].pos / W - y0 - y;
    double dx = (cs * u + sn * v) / a, dy = (cs * v - sn * u) / b;
    rad[i] = sqrt(dx * dx + dy * dy);
  }
  double cut = 6, rk = 0;
  for (int it = 0; it < 3; it++) {
    Sum num, den;
    for (int i = i0; i < r; i += blockDim.x)
      if (rad[i] <= cut) {
        num.add(rad[i] * p[i].z);
        den.add(p[i].z);
      }
    double w = block_sum(den.val);
    rk = w ? block_sum(num.val) / w : 1;
    cut = 3 * fmax(1., rk);
  }
  double rp = 1;
  for (; rp < 6; rp += .25) {
    double inner = 0, ring = 0;
    for (int i = i0; i < r; i += blockDim.x) {
      if (rad[i] <= rp)
        inner += p[i].z;
      if (rad[i] > .8 * rp && rad[i] <= 1.25 * rp)
        ring += p[i].z;
    }
    inner = block_sum(inner);
    ring = block_sum(ring);
    if (inner && ring <= .2 * inner * (1.25 * 1.25 - .8 * .8))
      break;
  }
  if (!threadIdx.x) {
    double *c = cat + k * 10;
    c[0] = x + x0;
    c[1] = y + y0;
    c[2] = a;
    c[3] = b;
    c[4] = t;
    c[5] = rk;
    c[6] = rp;
    c[7] = A;
    c[8] = B;
    c[9] = C;
  }
}
void measure_gpu(Sample *p, const vector<int> &off, int W, double *cat,
                 int *seg) {
  int m = off.size() - 1;
  Buf<Sample> src(off.back(), p);
  Buf<int> idx(m + 1, off.data());
  Buf<double> out(10 * m), rad(off.back());
  sizes<<<m, 128>>>(src.d, idx.d, W, out.d, seg, rad.d);
  check(cudaGetLastError());
  out.get(cat, 10 * m);
}
__global__ void integrate(const double *d, const double *v, const int *seg,
                          int H, int W, const double *ap, double *out) {
  int k = blockIdx.x;
  Ellipse e(ap + 6 * k);
  int id = ap[6 * k + 5];
  int l = max(0, int(ceil(e.x - e.rx - .5))),
      r = min(W - 1, int(floor(e.x + e.rx + .5)));
  int b = max(0, int(ceil(e.y - e.ry - .5))),
      t = min(H - 1, int(floor(e.y + e.ry + .5)));
  int width = max(0, r - l + 1), size = width * max(0, t - b + 1);
  double f = 0, z = 0, a = 0;
  for (int u = threadIdx.x; u < size; u += blockDim.x) {
    int x = l + u % width, y = b + u / width, j = y * W + x;
    if (id && seg[j] && seg[j] != id)
      continue;
    double w = e.area(x - e.x, y - e.y);
    f += w * d[j];
    z += w * v[j];
    a += w;
  }
  __shared__ double subtotal[3][32];
  double sums[] = {f, z, a};
  for (int i = 0; i < 3; i++) {
    double val = warp_sum(sums[i]);
    if (threadIdx.x % 32 == 0)
      subtotal[i][threadIdx.x / 32] = val;
  }
  __syncthreads();
  if (threadIdx.x < 32)
    for (int i = 0; i < 3; i++) {
      double val = warp_sum(
          threadIdx.x < blockDim.x / 32 ? subtotal[i][threadIdx.x] : 0.);
      if (!threadIdx.x)
        out[3 * k + i] = val;
    }
}
void photo_gpu(const double *d, const double *v, const int *s, int H, int W,
               const double *a, int n, double *out) {
  Buf<double> data(H * W, d), var(H * W, v), ap(6 * n, a), z(3 * n);
  Buf<int> seg(H * W, s);
  integrate<<<n, 256>>>(data.d, var.d, seg.d, H, W, ap.d, z.d);
  check(cudaGetLastError());
  z.get(out, 3 * n);
}
__global__ void areas(const double *ap, const double *pix, int n, double *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    Ellipse e(ap + 6 * int(pix[3 * i + 2]));
    out[i] = e.area(pix[3 * i] - e.x, pix[3 * i + 1] - e.y);
  }
}
void weights_gpu(const double *a, int n, const double *p, int m, double *out) {
  Buf<double> ap(6 * n, a), pix(3 * m, p), z(m);
  areas<<<(m + 255) / 256, 256>>>(ap.d, pix.d, m, z.d);
  check(cudaGetLastError());
  z.get(out, m);
}
