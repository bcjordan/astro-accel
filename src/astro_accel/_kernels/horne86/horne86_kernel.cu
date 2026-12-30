// common.h is prepended by the NVRTC wrapper.
extern "C" __global__ void fit(int rows, int n, int pass, double q,
                               const double *d, const double *b,
                               const unsigned char *m, const double *p,
                               double *f, const double *t, double *coef) {
  int i = blockIdx.x, l = threadIdx.x, base = i / rows * n;
  double a[5] = {};
  for (int j = l; j < n; j += 32) {
    int k = i * n + j;
    double y = f[base + j], x = t[j];
    double v = pass ? b[k] + fabs(y * p[k]) / q : b[k];
    double w = m[k] * y / v, g = w * y, h = w * d[k];
    a[0] += g;
    a[1] += g * x;
    a[2] += g * x * x;
    a[3] += h;
    a[4] += h * x;
  }
  for (int h = 16; h; h /= 2)
    for (int r = 0; r < 5; r++)
      a[r] += __shfl_down_sync(0xffffffff, a[r], h);
  if (!l)
    solve({a[0], a[1], a[2], a[3], a[4]}, coef + 2 * i);
}
extern "C" __global__ void cols(int rows, int n, int pass, double q,
                                const double *d, const double *b,
                                unsigned char *m, double *p, double *f,
                                const double *t, double *coef, double *var) {
  int j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * rows,
      k = r * n;
  if (j >= n)
    return;
  f += blockIdx.y * n;
  if (pass < 0) {
    double sum = 0;
    for (int i = 0; i < rows; i++)
      sum += m[k + i * n + j] * d[k + i * n + j];
    f[j] = sum;
  } else
    column(n, rows, j, d + k, b + k, m + k, p + k, f, var + blockIdx.y * n,
           coef + 2 * r, t[j], q);
}
