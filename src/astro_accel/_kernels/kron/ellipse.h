// Counterclockwise boundary of (pixel intersect ellipse), in pixel coordinates.
// A straight edge contributes a triangle. Each gap adds its chord triangle
// and a circular segment multiplied by the determinant of the affine map.
#pragma once
#include <cmath>
#ifdef __CUDACC__
#define BOTH __host__ __device__ inline
#else
#define BOTH inline
#endif
constexpr double pi = 3.141592653589793238462643383279502884;
struct Point {
  double x, y;
};
BOTH double cross(Point p, Point q) { return p.x * q.y - p.y * q.x; }
BOTH double segment(double t) {
  if (t > .25)
    return t - sin(t);
  double z = t * t;
  return t * z *
         (1. / 6 -
          z * (1. / 120 -
               z * (1. / 5040 - z * (1. / 362880 -
                                     z * (1. / 39916800 - z / 6227020800.)))));
}
struct Ellipse {
  double x, y, a, b, c, s, rx, ry, cov, ab, ia, ib;
  BOTH Ellipse(const double *p)
      : x(p[0]), y(p[1]), a(p[2]), b(p[3]), c(cos(p[4])), s(sin(p[4])) {
    rx = sqrt((a * c) * (a * c) + (b * s) * (b * s));
    ry = sqrt((a * s) * (a * s) + (b * c) * (b * c));
    cov = c * s * (a * a - b * b);
    ab = a * b;
    ia = 1 / a;
    ib = 1 / b;
  }
  BOTH double r2(double u, double v) const {
    double m = (c * u + s * v) * ia, n = (c * v - s * u) * ib;
    return m * m + n * n;
  }
  BOTH double bridge(Point p, Point q, double u, double v) const {
    double dx = p.x - q.x, dy = p.y - q.y;
    if (dx == 0 && dy == 0)
      return 0;
    // Translate the polygon to its pixel center before accumulation.
    // The determinant of two far-away vertices loses precision at the tip.
    double d = dx * p.y - dy * p.x, d2 = r2(dx, dy);
    double t = atan2(d / ab, 1 - .5 * d2);
    if (t < 0 && d2 > 1e-24)
      t += 2 * pi;
    return cross({p.x - u, p.y - v}, {q.x - u, q.y - v}) + ab * segment(t);
  }
  BOTH double area(double u, double v) const {
    if (fabs(u) >= rx + .5 || fabs(v) >= ry + .5)
      return 0;
    double m = fabs(c * u + s * v), n = fabs(c * v - s * u),
           w = .5 * (fabs(c) + fabs(s));
    double i = fmax(m - w, 0.) * ia, j = fmax(n - w, 0.) * ib;
    if (i * i + j * j >= 1.)
      return 0;
    i = (m + w) * ia;
    j = (n + w) * ib;
    if (i * i + j * j <= 1.)
      return 1;
    Point first{}, prev{};
    int count = 0;
    double total = 0, cap = 0;
    for (int e = 0; e < 4; e++) {
      bool vert = e & 1;
      double dir = e < 2 ? 1. : -1.;
      double fixed = (vert ? u : v) + (vert ? .5 : -.5) * dir;
      double R = vert ? rx : ry;
      if (fabs(fixed) >= R)
        continue;
      // Intersect by completing the square. Factoring the discriminant
      // preserves the grazing height even when R and |fixed| almost agree.
      double center = dir * cov * fixed / (R * R);
      double h = sqrt((R - fabs(fixed)) * (R + fabs(fixed))) / R;
      double half = ab * h / R, mid = dir * (vert ? v : u);
      double l = fmax(mid - .5, center - half),
             r = fmin(mid + .5, center + half);
      if (l >= r)
        continue;
      Point p = vert ? Point{fixed, dir * l} : Point{dir * l, fixed};
      Point q = vert ? Point{fixed, dir * r} : Point{dir * r, fixed};
      if (count)
        total += bridge(prev, p, u, v);
      else {
        first = p;
        cap = (vert ? 1. : -1.) * dir * fixed;
      }
      prev = q;
      total += .5 * (r - l);
      ++count;
    }
    if (!count)
      return fabs(u) < .5 && fabs(v) < .5 ? pi * ab : 0.;
    if (count == 1) {
      // A single secant bounds a cap. Avoid recovering its angle
      // from the difference of two nearly coincident endpoints.
      double R = (first.x == prev.x) ? rx : ry;
      double t =
          2 * atan2(sqrt(fmax(0., (R - fabs(cap)) * (R + fabs(cap)))), -cap);
      return fmin(1., .5 * ab * segment(t));
    }
    return fmin(1., fmax(0., .5 * (total + bridge(prev, first, u, v))));
  }
};
struct Sum {
  double val = 0, cor = 0;
  BOTH void add(double x) {
    double y = x - cor, t = val + y;
    cor = (t - val) - y;
    val = t;
  }
};
