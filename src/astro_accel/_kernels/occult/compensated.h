// Compensated FP64 products and sums for near-null Fourier components.
// These helpers use two binary64 words on both targets.
namespace guard {
struct Pair {
  double h, l;
  HD Pair(double x = 0, double y = 0) : h(x), l(y) {}
};
HD Pair sum(double a, double b) {
  double s = a + b, t = s - a;
  return Pair(s, (a - (s - t)) + (b - t));
}
HD Pair operator+(Pair a, Pair b) {
  Pair s = sum(a.h, b.h);
  return sum(s.h, s.l + (a.l + b.l));
}
HD Pair operator-(Pair a, Pair b) { return a + Pair(-b.h, -b.l); }
HD Pair operator*(Pair a, Pair b) {
  double x = a.h * b.h;
  return sum(x, fma(a.h, b.h, -x) + (a.h * b.l + a.l * b.h));
}
HD Pair operator/(Pair a, Pair b) {
  double x = a.h / b.h;
  return sum(x, (a - b * x).h / b.h);
}
HD Pair root(Pair a) {
  if (a.h <= 0)
    return 0;
  double x = sqrt(a.h);
  return sum(x, (a - Pair(x) * x).h / (2 * x));
}
HD Pair pi() { return Pair(M_PI, 1.2246467991473532072e-16); }
HD Pair angle(Pair c) {
  bool neg = c.h < 0;
  Pair s = (1. - (neg ? 0. - c : c)) * .5;
  // Two half-angle reductions keep the asin series argument below 0.2.
  for (int i = 0; i < 2; i++)
    s = s / (2. * (1. + root(1. - s)));
  Pair a = root(s), v = a;
  for (int n = 1; n <= 25; n++) {
    a = a * s * ((2 * n - 1) * (2 * n - 1)) / (2 * n * (2 * n + 1));
    v = v + a;
  }
  return neg ? pi() - 8. * v : 8. * v;
}
// Integral_C^1 v^k sqrt(1-v²) dv.
HD void elementary(int L, Pair c, Pair *I) {
  Pair w = root(1. - c * c), p = w * w * w;
  I[0] = (angle(c) - c * w) * .5;
  I[1] = p / 3.;
  for (int k = 2; k <= L; k++) {
    p = p * c;
    I[k] = ((k - 1) * I[k - 2] + p) / (k + 2);
  }
}
// Near internal tangency use the complementary-modulus series for K and
// its derivative. Take moments in u = sin²(w/2)/scale. The logarithmic
// term drops out of the leading finite moment at the tangent.
HD void elliptic(int L, Pair h, Pair *I) {
  Pair d = 1. - h;
  if (d.h <= 0) {
    for (int n = 0; n <= L; n++)
      I[n] = Pair(4.) / ((2 * n + 3) * (2 * n + 5));
    return;
  }
  Pair K = 0, dK = 0, coef = 1, H = log(4. / sqrt(d.h));
  for (int j = 0; j < 13; j++) {
    K = K + coef * H;
    dK = dK + coef * (j * H - .5);
    H = H - Pair(1.) / ((2 * j + 1) * (j + 1));
    coef = coef * d * ((2 * j + 1) * (2 * j + 1)) / ((2 * j + 2) * (2 * j + 2));
  }
  Pair E = d * K - 2. * h * dK;
  Pair w[20];
  w[0] = 2. * K;
  w[1] = 2. * (K - E) / h;
  for (int n = 1; n < L + 3; n++)
    w[n + 1] =
        (2 * n * (1. + h) * w[n] - (2 * n - 1) * w[n - 1]) / ((2 * n + 1) * h);
  for (int n = 0; n <= L; n++)
    I[n] = w[n + 1] - (1. + h) * w[n + 2] + h * w[n + 3];
}
// Imaginary solid harmonic divided by y and, for odd l-m, by z.
// Polynomial recurrences are evaluated only on the cancellation branch.
HD double mode(int l, int m, Pair b, Pair r, Pair v0, Pair v1, const Pair *I) {
  Pair x = b - r * v0, dx = 0. - r * v1,
       z2 = 1. - b * b - r * r + 2. * b * r * v0, dz = 2. * b * r * v1;
  Pair p[16], q[16];
  q[0] = 1;
  for (int j = 1; j < m; j++) {
    for (int k = j; k >= 0; k--) {
      Pair next = 2. * x * q[k] - (1. - z2) * p[k];
      if (k)
        next = next + 2. * dx * q[k - 1] + dz * p[k - 1];
      p[k] = q[k];
      q[k] = next;
    }
  }
  for (int k = 0; k <= l; k++)
    p[k] = 0;
  for (int j = m; j < l; j++) {
    for (int k = l - 1; k >= 0; k--) {
      Pair s = q[k];
      if ((j - m) % 2)
        s = z2 * s + (k ? dz * q[k - 1] : Pair(0.));
      Pair next = ((2 * j + 1) * s - (j + m) * p[k]) / (j + 1 - m);
      p[k] = q[k];
      q[k] = next;
    }
  }
  Pair integral = 0;
  for (int n = 0; n < l; n++)
    integral = integral + I[n] * q[n];
  double norm = 2. * (2 * l + 1);
  for (int j = l - m + 1; j <= l + m; j++)
    norm /= j;
  norm = sqrt(norm);
  for (int j = 1; j <= m; j++)
    norm *= -(2 * j - 1);
  return -2. * b.h * r.h * r.h * norm * integral.h / (m * M_PI);
}
HD void refine(int L, double b0, double r0, double *out) {
  Pair b = b0, r = r0, A = 1. - (b - r) * (b - r), B = 4. * b * r;
  Pair scale = A.h < B.h ? A / B : Pair(1), h = A.h < B.h ? scale : B / A;
  Pair E[16], O[16];
  bool even = false, odd = false;
  for (int l = 1; l <= L; l++)
    for (int m = 1; m <= l; m++) {
      double &current = out[l * (l + 1) + m];
      if (fabs(current) >= 1.e-6)
        continue;
      if ((l - m) % 2 == 0) {
        if (!even) {
          elementary(L, 1. - 2. * scale, E);
          even = true;
        }
        current = mode(l, m, b, r, 0, 1, E);
      } else if (h.h > .999) {
        if (!odd) {
          elliptic(L, h, O);
          odd = true;
        }
        current = 4. * scale.h * sqrt(scale.h * A.h) *
                  mode(l, m, b, r, 1., -2. * scale, O);
      }
    }
}
} // namespace guard
