#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#else
#define INLINE inline
#endif
INLINE double cash(double n, double m) {
  if (n == 0)
    return 2 * m;
  // Difference of logs avoids overflow in n/m for subnormal m.
  double d = (m - n) / n;
  if (fabs(d) < 0.125)
    return 2 * n * (d - log1p(d));
  return 2 * (m - n + n * (log(n) - log(m)));
}
INLINE double wstat(double n, double b, double a, double m) {
  double q = (1 + a) * m - a * (n + b), h = a * (1 + a);
  double d = sqrt(q * q + 4 * h * b * m);
  double u =
      q < 0 ? (d - q) / (2 * h) : (b == 0 || m == 0 ? 0 : 2 * b * m / (d + q));
  return cash(n, m + a * u) + cash(b, u);
}
