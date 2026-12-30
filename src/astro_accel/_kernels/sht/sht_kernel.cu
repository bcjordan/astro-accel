// One warp per (order, 32 northern rings), second reduction in CuPy.
extern "C" __global__ void latitude(int n, int L, const double *z,
                                    const double *d, const int *e,
                                    const double *a, const double *b,
                                    const double2 *f, double2 *out) {
  int m = blockIdx.x, j = blockIdx.y * 32 + threadIdx.x, i = m * n + j;
  double x = j < n ? z[j] : 0, p = j < n ? d[i] : 0, q = 0;
  int exponent = j < n ? e[i] : 0;
  double2 even = j < n ? f[2 * i] : make_double2(0, 0),
          odd = j < n ? f[2 * i + 1] : make_double2(0, 0);
  for (int l = m; l <= L; l++) {
    int k = m * (L + 1) + l;
    double2 F = (l - m) & 1 ? odd : even;
    double y = exponent ? ldexp(p, exponent) : p;
    double r = y * F.x, t = y * F.y;
    for (int s = 16; s; s >>= 1) {
      r += __shfl_down_sync(0xffffffff, r, s);
      t += __shfl_down_sync(0xffffffff, t, s);
    }
    if (!threadIdx.x)
      out[blockIdx.y * (L + 1) * (L + 1) + k] = make_double2(r, t);
    if (l < L) {
      double next = a[k + 1] * x * p - b[k + 1] * q;
      q = p;
      p = next;
    }
  }
}
