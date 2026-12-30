// Shared pair algebra. Columns: unit vector, west, north, g1,g2,
// patch, population (0 lens, 1 source, -1 unused), chi, D_A.
#ifdef __CUDACC__
#define DEVICE __device__ __forceinline__
#define ADD(p, v) atomicAdd((unsigned long long *)(p), (unsigned long long)(v))
#else
#define DEVICE inline
#define ADD(p, v) (*(p) += (v))
#endif
using I = long long;
DEVICE void rotate(const double *p, double x, double y, double z, double &t,
                   double &c) {
  double a = x * p[3] + y * p[4] + z * p[5], b = x * p[6] + y * p[7] + z * p[8];
  double d = a * a + b * b, u = (b * b - a * a) / d, v = (2 * a * b) / d;
  t = p[9] * u - p[10] * v;
  c = p[10] * u + p[9] * v;
}
// Split into exact integer limbs before unordered addition. Bounded by
// 2^30 accepted pairs, |term| < 16. No atomic FP rounding dependence.
DEVICE void record(I *h, int bin, const double *s) {
  h += 13 * bin;
  ADD(h, 1);
  for (int k = 0; k < 4; k++) {
    double y = s[k] * 67108864.;
    I hi = (I)y;
    double rem = (y - hi) * 4294967296.;
    I lo = (I)rem;
    ADD(h + 1 + 3 * k, hi);
    ADD(h + 2 + 3 * k, lo);
    ADD(h + 3 + 3 * k, (I)((rem - lo) * 4294967296.));
  }
}
DEVICE void pair_spin(const double *p, const double *q, const double *edges,
                      int nb, int mode, I *h) {
  if (mode && (p[12] != 0 || q[12] != 1))
    return;
  double x = q[0] - p[0], y = q[1] - p[1], z = q[2] - p[2],
         r = x * x + y * y + z * z;
  if (mode == 2)
    edges += int(p[15]) * (nb + 1);
  if (r < edges[0] || r >= edges[nb])
    return;
  int b = 0, top = nb;
  while (top > b + 1) {
    int m = (top + b) / 2;
    if (r >= edges[m])
      b = m;
    else
      top = m;
  }
  double t, c, a, d, s[4] = {1, 0, 0, 0};
  rotate(q, x, y, z, t, c);
  if (!mode) {
    rotate(p, x, y, z, a, d);
    s[1] = a * t + d * c;
    s[2] = a * t - d * c;
    s[3] = a * c + d * t;
  } else if (mode == 1) {
    s[1] = t;
    s[2] = c;
  } else {
    // efficiency in units of (1000 Msun/pc^2)^-1
    double w = p[14] * (1 - p[13] / q[13]) / 1662.916540175601;
    s[0] = w * w;
    s[1] = w * t;
  }
  record(h, b, s);
  record(h, b + nb * (1 + int(p[11])), s);
  if (p[11] != q[11])
    record(h, b + nb * (1 + int(q[11])), s);
}
#ifdef __CUDACC__
extern "C" __global__ void spin(const double *v, const int *tiles, int nt,
                                const double *e, int nb, int mode, I *h) {
  int k = blockIdx.x;
  if (k >= nt)
    return;
  const int *r = tiles + 4 * k;
  int width = r[3] - r[2];
  for (int a = threadIdx.x; a < (r[1] - r[0]) * width; a += blockDim.x) {
    int i = r[0] + a / width, j = r[2] + a % width;
    if (mode || i < j)
      pair_spin(v + 16 * i, v + 16 * j, e, nb, mode, h);
  }
}
#endif
