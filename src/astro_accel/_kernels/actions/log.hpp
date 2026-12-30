#pragma once
#include <cmath>
#ifdef __CUDACC__
#define HD __device__
#else
#include <immintrin.h>
using std::isfinite;
#define HD inline
#endif
constexpr double rc = .2375, b = .035, a = .375, mb = .05000000020793908,
                 md = .7574802019371595, mh = 4.852230533527998,
                 g6 = 1.4891922488128173;
HD double sq(double v) { return v * v; }
// Upper incomplete gamma, power series below 2 and Lentz fraction above.
HD double upper(double s, double x, double gamma) {
  if (x > 50)
    return 0;
  double f = exp(s * log(x) - x);
  if (x < 2) {
    double p = 1 / s, h = p;
    for (int k = 1; k <= 64; k++) {
      p *= x / (k + s);
      h += p;
      if (p < h * 1e-17)
        break;
    }
    return gamma - f * h;
  }
  double B = x + 1 - s, C = 1e100, D = 1 / B, h = D;
  for (int k = 1; k <= 100; k++) {
    double A = k * (s - k);
    B += 2;
    D = 1 / (A * D + B);
    C = B + A / C;
    double step = C * D;
    h *= step;
    if (fabs(step - 1) < 3e-16)
      break;
  }
  return f * h;
}
HD double mass(double r) { return 1 - upper(.6, sq(r / rc), g6) / g6; }
HD double bulge(double r) {
  return -mb *
         (mass(r) / r + upper(.1, sq(r / rc), 9.513507698668732) / (rc * g6));
}
struct Point {
  double r, h, d, B, L;
  HD Point(double r2, double z2)
      : r(sqrt(r2)), h(sqrt(b * b + z2)),
        d(sqrt(r2 + a * a + b * b + 2 * a * h)), B(bulge(r)), L(log1p(r / 2)) {}
  // Potential increment with rationalized disk and NFW differences.
  HD double change(double dr2, double dz2) const {
    double t = sqrt(r * r + dr2), dr = dr2 / (t + r);
    double hh = sqrt(h * h + dz2), dd2 = dr2 + 2 * a * dz2 / (hh + h),
           dd = sqrt(d * d + dd2);
    double db;
    if (fabs(dr) < .001 * r) {
      double l = r + dr * .21132486540518713, u = r + dr * .7886751345948129;
      db = .5 * mb * dr * (mass(l) / sq(l) + mass(u) / sq(u));
    } else
      db = bulge(t) - B;
    return db + md * dd2 / ((d + dd) * d * dd) +
           mh * (L * dr / r - log1p(dr / (2 + r))) / t;
  }
};
struct Orbit {
  double D, x, y, K, C, pu, pv, E;
  Point mid, here;
  HD Orbit(const double *q)
      : D(q[5]),
        x(.5 * ((sq(q[0]) + sq(q[3])) / D - 1 +
                sqrt(sq((sq(q[0]) + sq(q[3])) / D - 1) + 4 * sq(q[0]) / D))),
        y(sq(q[3]) / (D * (1 + x))), K(.5 * (sq(q[1]) + sq(q[2]) + sq(q[4]))),
        C(.5 * sq(q[0] * q[2]) / D), mid(D * x, 0),
        here(D * (x + y), sq(q[3])) {
    double A = sqrt((1 + x) * (1 - y)), B = sqrt(x) * q[3] / sqrt(D * (1 + x));
    pu = .5 * sq(A * q[1] + B * q[4]);
    pv = .5 * sq(B * q[1] - A * q[4]);
    E = K + mid.change(D * y, sq(q[3]));
  }
  HD double radial(double s) const {
    return pu + s * (E + C / (x * (x + s))) -
           (1 + x + s) * mid.change(D * s, 0);
  }
  HD double vertical(double s) const {
    return pv - s * (K + C / ((1 - y) * (1 - y - s))) -
           (1 + x - y - s) * here.change(D * s, D * (1 + x) * s);
  }
  HD double root(int side) const {
    double l = 0, h = side == 0 ? -x : side == 1 ? x : 1 - y;
    if (side == 1) {
      for (int i = 0; i < 24 && radial(h) > 0; i++)
        h *= 2;
      if (radial(h) > 0)
        return NAN;
    }
    for (int i = 0; i < 82; i++) {
      double m = .5 * (l + h);
      if (m == l || m == h)
        break;
      double f = side == 2 ? vertical(m) : radial(m);
      if (!isfinite(f))
        return NAN;
      if (f > 0)
        l = m;
      else
        h = m;
    }
    return .5 * (l + h);
  }
};
HD void one(const double *q, double *out, const double *w, int n) {
  Orbit o(q);
  double lo = o.root(0), hi = o.root(1), top = sqrt(o.y + o.root(2));
  double R = 0, Z = 0;
  if (!isfinite(lo + hi + top)) {
    out[0] = out[1] = out[2] = NAN;
    return;
  }
  const double span = log1p((hi - lo) / (o.x + lo));
  int i = 0;
#ifndef __CUDACC__
  // Four Gauss nodes per vector, retaining scalar summation order.
  for (; i + 3 < n; i += 4) {
    alignas(32) double fr[4], fz[4], denr[4], denz[4];
    for (int j = 0; j < 4; j++) {
      double s = lo + (o.x + lo) * expm1(span * w[2 * (i + j)]), X = o.x + s,
             v = sq(top * w[2 * (i + j)]);
      fr[j] = o.radial(s);
      fz[j] = o.vertical(v - o.y);
      if (!isfinite(fr[j] + fz[j])) {
        out[0] = out[1] = out[2] = NAN;
        return;
      }
      denr[j] = (1 + X) / X;
      denz[j] = 1 - v;
    }
    auto weight =
        _mm256_i64gather_pd(w + 2 * i, _mm256_set_epi64x(7, 5, 3, 1), 8);
    auto term = [&](double *f, double *den) {
      auto num = _mm256_max_pd(_mm256_load_pd(f), _mm256_setzero_pd());
      _mm256_store_pd(f, _mm256_mul_pd(weight, _mm256_sqrt_pd(_mm256_div_pd(
                                                   num, _mm256_load_pd(den)))));
    };
    term(fr, denr);
    term(fz, denz);
    for (int j = 0; j < 4; j++) {
      R += fr[j];
      Z += fz[j];
    }
  }
#endif
  for (; i < n; i++) {
    double s = lo + (o.x + lo) * expm1(span * w[2 * i]), X = o.x + s,
           t = top * w[2 * i], v = t * t;
    double fr = o.radial(s), fz = o.vertical(v - o.y);
    if (!isfinite(fr + fz)) {
      R = Z = NAN;
      break;
    }
    R += w[2 * i + 1] * sqrt(fmax(0., fr) / ((1 + X) / X));
    Z += w[2 * i + 1] * sqrt(fmax(0., fz) / (1 - v));
  }
  double scale = 1760 * sqrt(2 * o.D) / 3.141592653589793;
  out[0] = scale * .5 * span * R;
  out[1] = 1760 * (q[0] * q[2]);
  out[2] = scale * 2 * top * Z;
}
