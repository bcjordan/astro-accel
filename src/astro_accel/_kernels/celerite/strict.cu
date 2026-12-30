// Symmetric rank-three implementation. Transition rows indexed by exact
// spacings.
#ifndef __CUDACC__
#include <cmath>
#define KERNEL
#else
#define KERNEL __global__
#endif
extern "C" KERNEL void strict(int n, int m, int width, int stars,
                              const double *data, const double *p,
                              const int *steps, const int *freq,
                              const double *table, const double *decay,
                              double *y) {
#ifdef __CUDACC__
  int star = blockIdx.y;
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= m)
    return;
#else
#pragma omp parallel for num_threads(4)
  for (long long job = 0; job < 1LL * stars * m; ++job)
#endif
  {
#ifndef __CUDACC__
    int star = job / m, q = job % m;
#endif
    auto x = data + 3LL * n * star;
    auto dt = steps + 1LL * (n - 1) * star;
    double A = 0, B = 0, C = 0, D = 0, E = 0, F = 0, u = 0, r = 0, s = 0,
           total = 0, err = 0;
    for (int i = 0; i < n; i++) {
      double l = p[8 * q] - (A + C), b = p[8 * q + 2] - (B + E),
             o = p[8 * q + 4] - (C + F);
      double d = x[2LL * n + i] + l + o, z = x[n + i] - u - s;
      if (!(d > 0)) {
        total = 0. / 0.;
        break;
      }
      double inc = 1.8378770664093455 + log(d) + z * z / d - err;
      double tmp = total + inc;
      err = (tmp - total) - inc;
      total = tmp;
      if (i + 1 == n)
        break;
      u += l * z / d;
      r += b * z / d;
      s += o * z / d;
      A += l * l / d;
      B += l * b / d;
      C += l * o / d;
      D += b * b / d;
      E += b * o / d;
      F += o * o / d;
#ifdef __CUDACC__
      auto h = table + 2LL * width * dt[i] + freq[q];
      double j = h[0], k = h[width];
#else
      auto h = table + 2LL * (1LL * width * freq[q] + dt[i]);
      double j = h[0], k = h[1];
#endif
      double f = decay[dt[i]];
      double un = j * u + k * r;
      r = j * r - k * u;
      u = un;
      s *= f;
      double an = j * j * A + 2 * j * k * B + k * k * D;
      double bn = (j * j - k * k) * B + j * k * (D - A);
      D = k * k * A - 2 * j * k * B + j * j * D;
      A = an;
      B = bn;
      double cn = f * (j * C + k * E);
      E = f * (j * E - k * C);
      C = cn;
      F = f * f * F;
    }
    y[1LL * star * m + q] = -.5 * total;
  }
}
