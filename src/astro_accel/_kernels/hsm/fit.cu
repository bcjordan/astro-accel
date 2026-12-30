// One CTA per stamp. Every thread retains the fitted state in registers.
extern "C" __global__ void batch(const double *a, const double *s, double *out,
                                 int n) {
  int i = blockIdx.x, l = threadIdx.x, lane = l % 32, warp = l / 32;
  auto p = s + 5 * i;
  double u = p[0], v = p[1], b = p[2], c = p[3], d = p[4], start = 0;
  __shared__ double tmp[7][32];
  for (int it = 0; it < 200; it++) {
    double det = b * d - c * c, h = (b + d - hypot(b - d, 2 * c)) / 2,
           t = sqrt(h);
    if (!it)
      start = t;
    double z[7] = {};
    for (int j = l; j < n * n; j += blockDim.x) {
      double X = j % n - u, Y = j / n - v;
      double r = (d * X * X - 2 * c * X * Y + b * Y * Y) / det;
      double w = a[i * n * n + j] * exp(-.5 * r);
      z[0] += w;
      z[1] += w * X;
      z[2] += w * Y;
      z[3] += w * (X * X);
      z[4] += w * (X * Y);
      z[5] += w * (Y * Y);
      z[6] += w * r * r;
    }
#pragma unroll
    for (int j = 0; j < 7; j++) {
      for (int k = 16; k; k /= 2)
        z[j] += __shfl_down_sync(0xffffffff, z[j], k);
      if (!lane)
        tmp[j][warp] = z[j];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 7; j++) {
      double r = lane < blockDim.x / 32 ? tmp[j][lane] : 0;
      for (int k = blockDim.x / 64; k; k /= 2)
        r += __shfl_down_sync(0xffffffff, r, k);
      z[j] = __shfl_sync(0xffffffff, r, 0);
    }
    __syncthreads();
    double A = z[0];
    if (!(A > 0))
      return;
    double step[] = {2 * z[1] / (A * t), 2 * z[2] / (A * t),
                     4 * (z[3] / A - .5 * b) / h, 4 * (z[4] / A - .5 * c) / h,
                     4 * (z[5] / A - .5 * d) / h};
    double err = 0;
    for (int j = 0; j < 5; j++) {
      double e = step[j] = fmin(.25, fmax(-.25, step[j]));
      err = fmax(err, fabs(e));
    }
    u += step[0] * t;
    v += step[1] * t;
    b += step[2] * h;
    c += step[3] * h;
    d += step[4] * h;
    if (!(b > 0 && b * d - c * c >= 1e-8 && fabs(u - p[0]) <= 8 &&
          fabs(v - p[1]) <= 8))
      return;
    if (err * fmax(1., start / t) <= 1e-10) {
      if (!l) {
        double res[] = {u, v, b, c, d, A, z[6] / A};
        for (int j = 0; j < 7; j++)
          out[7 * i + j] = res[j];
      }
      return;
    }
  }
}
