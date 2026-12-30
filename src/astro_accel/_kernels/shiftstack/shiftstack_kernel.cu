// T is supplied by RawKernel. Each warp follows neighboring starts.
__device__ inline T sample4(const T *p, int w, T a, T b) {
  return p[0] * (1 - b) * (1 - a) + p[1] * (1 - b) * a + p[w] * b * (1 - a) +
         p[w + 1] * b * a;
}
extern "C" __global__ void coadd(const T *planes, const T *offsets, T *out,
                                 int nt, int h, int w) {
  int x = blockIdx.x * blockDim.x + threadIdx.x,
      y = blockIdx.y * blockDim.y + threadIdx.y, v = blockIdx.z;
  if (x >= w || y >= h)
    return;
  long n = long(w) * h, total = n * gridDim.z;
  T s = 0, f = 0, best = 0, drop = 0, count = 0;
  for (int t = 0; t < nt; t++) {
    const T *d = offsets + 2 * (v * nt + t);
    T xx = x + d[0], yy = y + d[1];
    if (xx < 0 || xx > w - 1 || yy < 0 || yy > h - 1)
      continue;
    int i = min(int(xx), w - 2), j = min(int(yy), h - 2);
    const T *p = planes + 2 * t * n + j * w + i;
    T u = sample4(p, w, xx - i, yy - j), z = sample4(p + n, w, xx - i, yy - j);
    s += u;
    f += z;
    count += z > 0;
    if (u > best) {
      best = u;
      drop = z;
    }
  }
  long idx = v * n + y * w + x;
  out[idx] = f > 0 ? s / sqrt(f) : 0;
  out[idx + total] = f > drop ? (s - best) / sqrt(f - drop) : 0;
  out[idx + 2 * total] = count;
}
