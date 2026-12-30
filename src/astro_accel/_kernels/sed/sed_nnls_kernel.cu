// Append to sed_nnls_kernel.cpp for NVRTC.
#define ENTRY(NAME, T)                                                         \
  extern "C" __global__ void NAME(int n, int b, int nz, int na, const T *f,    \
                                  const T *w, const int *u, const T *t,        \
                                  T *out, T *p) {                              \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                             \
    if (i < n)                                                                 \
      fit(i, n, b, nz, na, f, w, u, t, out, p);                                \
  }
ENTRY(run64, double)
ENTRY(run32, float)

// Second pass, coalesced reads across objects. Retain the first minimum.
extern "C" __global__ void check64(int n, int b, int m, const double *f,
                                   const double *w, const double *out,
                                   unsigned char *flags) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  double energy = 0;
  for (int k = 0; k < b; k++) {
    int l = k * n + i;
    energy += w[l] * f[l] * f[l];
  }
  double eps = 1.e-11 * (1 + energy);
  bool bad = false;
  int win = 0;
  for (int q = 0; q < 2; q++) {
    double first = 1. / 0., second = 1. / 0.;
    for (int j = 0; j < (q ? m : 2 * m); j++) {
      double v = out[((q ? 2 * m : 0) + j) * n + i];
      if (v < first) {
        second = first;
        first = v;
        if (q)
          win = j;
      } else if (v < second)
        second = v;
    }
    bad |= (second - first <= eps);
  }
  double x = out[(3 * m + win) * n + i], y = out[(4 * m + win) * n + i];
  flags[i] = bad || fabs(x - y) <= 1.e-10 * (fabs(x) + fabs(y));
}
