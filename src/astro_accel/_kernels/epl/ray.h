#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#else
#include <cmath>
#define INLINE inline
#endif
// Output beta_x, beta_y, signed inverse magnification, Fermat functional.
template <class T>
INLINE T trace(const T *p, T x, T y, T *out, T sx, T sy, bool fixed) {
  T t = p[1] - 1, q = p[2], c = cos(p[3]), s = sin(p[3]), h = p[4], k = p[5],
    m = p[6];
  T X = q * (x * c + y * s), Y = y * c - x * s, r = sqrt(X * X + Y * Y),
    B = p[0] * sqrt(q);
  T u = X / r, v = Y / r, f = (q - 1) / (q + 1), wr = f * (u * u - v * v),
    wi = 2 * f * u * v;
  T a = u, b = v;
  for (int n = 1; n <= 80; ++n) {
    T scale = (T(n - 1) + t / 2) / (T(n + 1) - t / 2);
    T tmp = (wr * u - wi * v) * scale;
    v = (wi * u + wr * v) * scale;
    u = tmp;
    a += u;
    b += v;
    if (u * u + v * v < T(sizeof(T) == 8 ? 1e-36 : 1e-18))
      break;
  }
  T power = pow(B / r, t - 1), amp = 2 * B / (1 + q) * power;
  T ex = amp * (c * a - s * b), ey = amp * (s * a + c * b);
  T ax = ex + h * x + k * y, ay = ey + k * x - h * y;
  T px = x - ax / 2, py = y - ay / 2, dx = px - T(.51), dy = py - T(.28),
    Q = T(.87), rs = T(.12);
  T rr = Q * dx * dx + dy * dy / Q, R = sqrt(rr) / rs, d = R * R - 1;
  T L = log(R / 2), angle = R < 1 ? acosh(1 / R) : acos(1 / R);
  T F = R == 1 ? T(1) : angle / sqrt(fabs(d)), H = L + F;
  if (R < T(.01)) {
    T z = R * R;
    H = z * (-L / 2 - T(.25) +
             z * (-3 * L / 8 - T(7. / 32) + z * (-5 * L / 16 - T(37. / 192))));
  }
  T j = m * H / rr, bx = x - ax - j * Q * dx, by = y - ay - j * dy / Q;
  if (out) {
    T K = (2 - t) * power * B / r / 2, rx = (1 - t) * ex - K * x,
      ry = (1 - t) * ey - K * y;
    T re = (rx * x - ry * y) / (x * x + y * y) + h,
      im = (rx * y + ry * x) / (x * x + y * y) + k;
    T l = K + re, n = K - re;
    T W = fabs(d) < T(.0001) ? T(1. / 3) - d / 5 + d * d / 7 - d * d * d / 9
                             : (1 - F) / d;
    T J = (m * W / (rs * rs) - 2 * j) / rr;
    T U = j * Q + J * (dx * Q) * (dx * Q), V = J * dx * dy,
      D = j / Q + J * (dy / Q) * (dy / Q);
    T aa = 1 - l - U + (U * l + V * im) / 2,
      bb = -im - V + (U * im + V * n) / 2;
    T cc = -im - V + (V * l + D * im) / 2,
      dd = 1 - n - D + (V * im + D * n) / 2;
    T psi = (x * ex + y * ey) / (2 - t) + h * (x * x - y * y) / 2 + k * x * y;
    if (!fixed) {
      sx = bx;
      sy = by;
    }
    out[0] = bx;
    out[1] = by;
    out[2] = aa * dd - bb * cc;
    out[3] = ((x - px) * (x - px) + (y - py) * (y - py) - psi +
              (px - sx) * (px - sx) + (py - sy) * (py - sy) -
              m * (L * L + (R < 1 ? -angle * angle : angle * angle))) /
             2;
  }
  bx -= T(.09);
  by += T(.04);
  return exp(-(bx * bx + by * by) / T(.08));
}
INLINE double blur(const double *z, int i) {
  double sum = 0;
  for (int j = -1; j <= 1; j++)
    for (int k = -1; k <= 1; k++)
      if (unsigned(i / 24 + j) < 24 && unsigned(i % 24 + k) < 24)
        sum += z[i + 24 * j + k] * (j ? 1 : 2) * (k ? 1 : 2);
  return sum / 16;
}
