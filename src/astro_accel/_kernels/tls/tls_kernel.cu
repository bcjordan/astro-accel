extern "C" __global__ void fold(int n, const double *t, const double *y,
                                const double *w, const double *p, double *a,
                                double *b) {
  int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int k = j * 512 + ((long long)floor((t[i] - t[0]) / p[j] * 512 + .5) & 511);
  atomicAdd(a + k, w[i] * (1 - y[i]));
  atomicAdd(b + k, w[i]);
}
extern "C" __global__ void dotgrid(int nd, int h, const double *a,
                                   const double *b, const double *m,
                                   double *depth, double *score) {
  int j = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
  for (int d = blockIdx.z; d < nd; d += gridDim.z) {
    double x = 0, z = 0;
    for (int r = -h; r <= h; r++) {
      int k = j * 512 + ((e + r) & 511);
      double v = m[d * (2 * h + 1) + h + r];
      x += a[k] * v;
      z += b[k] * (v * v);
    }
    int o = (j * nd + d) * 512 + e;
    double pos = fmax(x, 0.);
    depth[o] = z > 0 ? pos / z : 0;
    score[o] = pos * depth[o];
  }
}
