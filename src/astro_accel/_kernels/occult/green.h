#pragma once
#include "upstream/limbdark.h"
#define HD EXOPLANET_INLINE_OR_DEVICE
namespace green {
constexpr int N = 18;
constexpr double eps = 2.220446049250313e-16;

// F[n] = integral_0^pi cos((n+offset)t)/sqrt(1-h sin²(t/2)) dt.
// Integrate d(sin(nu*t)*sqrt(D)). The homogeneous complementary
// solution grows geometrically. Eliminate it from the high end when stiff.
HD void moments(double h, bool half, double *F) {
  double a = 1 - .5 * h, c = .5 * h, d = sqrt(1 - h);
  using exoplanet::internal::ellip::CEL;
  F[0] = half ? (h == 0 ? 2 : 2 * atan2(sqrt(h), d) / sqrt(h))
              : 2 * CEL(double(eps), h, 1., 1., 1.);
  if (h > .99) {
    if (!half)
      F[1] = (2 * CEL(double(eps), h, 1., 1., 1. - h) - a * F[0]) / c;
    for (int n = half ? 0 : 1; n < N; n++) {
      double v = n + (half ? .5 : 0), rhs = half ? (n % 2 ? -d : d) : 0;
      F[n + 1] =
          (2 * (rhs - v * a * F[n]) - c * (v - .5) * (n ? F[n - 1] : 0)) /
          (c * (v + .5));
    }
  } else {
    int last = h < .5 ? 44 : h < .9 ? 86 : 238;
    double p = 0, q = 0, P[N + 1], Q[N + 1];
    for (int n = last; n >= 1; n--) {
      double v = n + (half ? .5 : 0), rhs = half ? (n % 2 ? -d : d) : 0;
      double upper = c * (v + .5), den = 2 * v * a + upper * p;
      p = -c * (v - .5) / den;
      q = (2 * rhs - upper * q) / den;
      if (n <= N) {
        P[n] = p;
        Q[n] = q;
      }
    }
    for (int n = 1; n <= N; n++)
      F[n] = P[n] * F[n - 1] + Q[n];
  }
}

// Cosine moments of dw and z dw on the upper occultor arc.
// sin(w/2) = sqrt(scale) sin(t/2). All remaining integrands
// are finite polynomials in cos t. DCT interpolation is exact in degree.
HD void weights(bool partial, double h, double A, double *even, double *odd) {
  double F[N + 1], H[N + 1];
  if (h < 1) {
    moments(h, false, F);
#ifdef TEST_UNSTABLE_UPWARD
    // Diagnostic only. Seed at the true first two values rounded to float.
    float p = F[0], q = F[1], c = .5 * h, a = 1 - c;
    for (int n = 1; n < N; n++) {
      float next = (-2 * n * a * q - c * (n - .5f) * p) / (c * (n + .5f));
      F[n + 1] = next;
      p = q;
      q = next;
    }
#endif
    if (partial)
      moments(h, true, H);
  }
  for (int n = 0; n < N; n++) {
    int j = n ? n - 1 : 1;
    even[n] = n ? 0 : M_PI;
    if (h == 1)
      odd[n] = sqrt(A) * (n % 2 ? -2. : 2.) / (1. - 4. * n * n);
    else if (partial) {
      even[n] = .5 * sqrt(h) * (H[n] + H[n ? n - 1 : 0]);
      odd[n] = sqrt(A * h) * (.5 * F[n] + .25 * (F[j] + F[n + 1]));
    } else
      odd[n] = sqrt(A) * ((1 - .5 * h) * F[n] + .25 * h * (F[j] + F[n + 1]));
  }
}

// Integral_z^1 u P_l(u) du / (1-z²), from Legendre derivatives.
HD void radial(int L, double z, double *f) {
  double D[17] = {0, 1};
  for (int l = 2; l <= L + 1; l++)
    D[l] = ((2 * l - 1) * z * D[l - 1] - l * D[l - 2]) / (l - 1);
  f[0] = .5;
  for (int l = 2; l <= L; l++)
    f[l] = (D[l + 1] / (l + 2) + D[l - 1] / (l - 1)) / (2 * l + 1);
}

// For a tiny exposed crescent, choose a gauge vanishing at the limb.
// Integrate each Legendre coefficient from 0 to z. The reciprocal is
// analytic here and its omitted terms are below floating point noise.
HD void crescent(int L, double z, double *f) {
  for (int l = 0; l <= L; l++) {
    double coef = 1;
    for (int k = 1; k <= l; k++)
      coef *= (2. * k - 1) / k;
    double v = 0;
    for (int j = 0; j <= l / 2; j++) {
      v = v * z * z + coef / (l - 2 * j + 2);
      coef *= -.5 * (l - 2 * j) * (l - 2 * j - 1) /
              ((j + 1) * (2 * l - 2 * j - 1.));
    }
    f[l] = -v * z * z * (l % 2 ? z : 1) / (1 - z * z);
  }
}

#include "center.h"
#include "compensated.h"

HD void row(int L, double b, double r, double alpha, double *out) {
  for (int i = 0; i < (L + 1) * (L + 1); i++)
    out[i] = 0;
  if (b <= r - 1)
    return;
  double f[16] = {};
  radial(L, 0, f);
  bool outside = b >= 1 + r || r == 0;
  double A = (r >= 1 ? (b - (r - 1)) * (r + 1 - b)
                     : (1 - (b - r)) * (1 + (b - r))),
         B = 4 * b * r;
  bool partial = A < B, tiny = !outside && r > b && A < .005;
  double arc = M_PI;
  if (!outside && partial)
    arc = atan2(sqrt(A * (B - A)), (r - b) * (r + b) - 1);
  if (!tiny)
    for (int l = 0; l <= L; l++)
      out[l * (l + 1)] = 2 * arc / M_PI * sqrt(2 * l + 1.) * f[l];
  if (outside) {
    if (L)
      out[2] = 2 / sqrt(3.);
    return;
  }
  if (L && !tiny) {
    double s[3];
    exoplanet::limbdark::quad_solution_vector<false, double>(eps, b, r, s,
                                                             nullptr, nullptr);
    out[2] = sqrt(3.) * s[1] / M_PI;
  }
  double h = partial ? A / B : B / A, scale = partial ? h : 1;
  double E[N], O[N];
  weights(partial, h, A, E, O);
  for (int i = 0; i < N; i++) {
    double t = M_PI * (i + .5) / N, u = cos(t), v = .5 * (1 - u), q = scale * v;
    double z = sqrt(A * (1 - (partial ? 1 : h) * v));
    double x = (b - r) + 2 * r * q, y = 2 * r * sqrt(q * (1 - q));
    double we = E[0], wo = O[0], prev = 1, cur = u;
    for (int n = 1; n < N; n++) {
      we += 2 * E[n] * cur;
#ifdef TEST_UNSTABLE_UPWARD
      if (n <= L)
#endif
        wo += 2 * O[n] * cur;
      double next = 2 * u * cur - prev;
      prev = cur;
      cur = next;
    }
    we *= -2. / (N * M_PI);
    wo *= -2. / (N * M_PI * z);
    if (tiny)
      crescent(L, z, f);
    else {
      radial(L, z, f);
      if (A < .005) {
        // Odd zonals above l=1 vanish over the whole disk. Use the
        // limb gauge for these terms even at external tangency.
        double small[16];
        crescent(L, z, small);
        for (int l = 3; l <= L; l += 2)
          f[l] = small[l];
      }
    }
    for (int l = 0; l <= L; l++)
      if (l != 1 || tiny)
        out[l * (l + 1)] += (l % 2 ? wo : we) * sqrt(2. * l + 1) * f[l] * r *
                            ((r - b) + 2 * b * q);
    // Angular Green primitive sin(m phi)/m. Work with solid harmonics
    // on the unit sphere, avoiding divisions by projected radius.
    double re = 1, im = 0;
    for (int m = 1; m <= L; m++) {
      double k = m == 1 ? -sqrt(3.) : -sqrt((2. * m + 1) / (2. * m));
      double temp = k * (x * re - y * im);
      im = k * (x * im + y * re);
      re = temp;
      double p = 0, s = im * b * y / m;
      for (int l = m; l <= L; l++) {
        out[l * (l + 1) + m] += ((l - m) % 2 ? wo : we) * s;
        double a =
            sqrt((2. * l + 3) * (2. * l + 1) / ((l + 1.) * (l + 1) - m * m));
        double d = sqrt((l * l - m * m) / (4. * l * l - 1));
        double next = a * (z * s - d * p);
        p = s;
        s = next;
      }
    }
  }
  if (b > 0 && b + r < 1 && 2 * b * r < .001 * ((1 - r) * (1 + r) - b * b))
    center(L, b, r, out);
  else if (b > 0 && b <= 2.5 && r <= 2.5 && (A > .005 || r == 1.0 && b < .005))
    guard::refine(L, b, r, out);
  for (int m = 1; m <= L; m++) {
    double c = cos(m * alpha), s = sin(m * alpha);
    for (int l = m; l <= L; l++) {
      int j = l * (l + 1);
      out[j - m] = s * out[j + m];
      out[j + m] *= c;
    }
  }
}
} // namespace green
