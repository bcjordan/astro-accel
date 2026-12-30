// A vector spans the nine Cartesian coordinates of a star and two planets.
#ifdef __CUDACC__
#define FN __device__ __forceinline__
#define AXIS _Pragma("unroll") for (int i = 0; i < 1; i++)
#define N 1
#define K (threadIdx.x % 16)
#define UNROLL _Pragma("unroll")
#else
#include <algorithm>
#include <cmath>
using std::abs;
using std::pow;
using std::sqrt;
#define FN inline
#define AXIS _Pragma("omp simd") for (int i = 0; i < 9; i++)
#define K i
#define N 9
#define UNROLL
#endif
#ifdef SINGLE
using Real = float;
#else
using Real = double;
#endif
struct Vec {
  Real a[N];
  FN Real get(int j) const {
#ifdef __CUDACC__
    return __shfl_sync((0xffffu << ((threadIdx.x % 32) / 16 * 16)), a[0], j,
                       16);
#else
    return a[j];
#endif
  }
  FN Real norm() const {
    Real r = 0;
#ifdef __CUDACC__
    r = K < 9 ? abs(a[0]) : 0;
    UNROLL
    for (int j = 8; j; j /= 2)
      r = fmax(r, __shfl_xor_sync((0xffffu << ((threadIdx.x % 32) / 16 * 16)),
                                  r, j, 16));
#else
    for (int j = 0; j < 9; j++)
      r = fmax(r, abs(a[j]));
#endif
    return r;
  }
};
FN Vec force(Vec x, const Real *m, Vec delta = {}) {
  Vec f = {};
#ifdef __CUDACC__
  int b = (K % 9) / 3;
  UNROLL
  for (int j = 1; j <= 2; j++) {
    int c = (b + j) % 3;
    Real d = (x.get(3 * c + K % 3) - x.a[0]) +
             (delta.get(3 * c + K % 3) - delta.a[0]);
    Real s = d * d;
    Real r = s +
             __shfl_sync((0xffffu << ((threadIdx.x % 32) / 16 * 16)), s,
                         3 * b + (K + 1) % 3, 16) +
             __shfl_sync((0xffffu << ((threadIdx.x % 32) / 16 * 16)), s,
                         3 * b + (K + 2) % 3, 16);
    // Use identical distance rounding for all components.
    r = __shfl_sync((0xffffu << ((threadIdx.x % 32) / 16 * 16)), r, 3 * b, 16);
    f.a[0] += (c == 0 ? m[0] : c == 1 ? m[1] : m[2]) * d / (r * sqrt(r));
  }
#else
  for (int j = 0; j < 6; j += 3)
    for (int l = j + 3; l < 9; l += 3) {
      Real d[3], r = 0;
      for (int q = 0; q < 3; q++) {
        d[q] = (x.a[l + q] - x.a[j + q]) + (delta.a[l + q] - delta.a[j + q]);
        r += d[q] * d[q];
      }
      Real z = 1 / (r * sqrt(r));
      for (int q = 0; q < 3; q++) {
        f.a[j + q] += m[l / 3] * z * d[q];
        f.a[l + q] -= m[j / 3] * z * d[q];
      }
    }
#endif
  return f;
}
FN Real energy(Vec x, Vec v, const Real *m, Real &sep, Vec cx = {}) {
  Real e = 0;
  UNROLL
  for (int j = 0; j < 9; j++)
    e += Real(.5) * m[j / 3] * v.get(j) * v.get(j);
  UNROLL
  for (int j = 0; j < 6; j += 3) {
    UNROLL
    for (int l = j + 3; l < 9; l += 3) {
      Real r = 0;
      UNROLL
      for (int q = 0; q < 3; q++) {
        Real d =
            (x.get(l + q) - x.get(j + q)) - (cx.get(l + q) - cx.get(j + q));
        r += d * d;
      }
      sep = sqrt(r);
      e -= m[j / 3] * m[l / 3] / sep;
    }
  }
  return e;
}
FN Real dot(Vec x, Vec v, int j) {
  return (x.get(j) - x.get(0)) * (v.get(j) - v.get(0)) +
         (x.get(j + 1) - x.get(1)) * (v.get(j + 1) - v.get(1));
}
FN Real add(Real a, Real b, Real &c) {
  Real d = b - c, z = a + d;
  c = (z - a) - d;
  return z;
}
FN Vec weighted(const double *w, Vec *f, bool centered = false) {
  Vec r = {};
  UNROLL
  for (int k = 0; k < 8; k++) {
    AXIS r.a[i] += Real(w[k]) * (f[k].a[i] - (centered ? f[0].a[i] : 0));
  }
  return r;
}
FN void solve(const double *data, const double *W, Real T, Real R, Real H,
              double *out) {
  Real m[3] = {Real(data[0]), Real(data[1]), Real(data[2])};
  Vec x, v, cx = {}, cv = {};
  AXIS {
    int j = 3 + 6 * ((K % 9) / 3) + K % 3;
    x.a[i] = data[j];
    v.a[i] = data[j + 3];
  }
  Real sep, E = energy(x, v, m, sep), peak = 0, closest = sep;
  Real t = 0, h = fmin(.1, T), ct = 0;
  int n0 = 0, n1 = 0, steps = 0, reject = 0;
#ifdef __CUDACC__
  bool write = K == 0;
#else
  bool write = true;
#endif
  for (int attempt = 0; attempt < 50000 && t < T; attempt++) {
    h = fmin(h, T - t);
    if (h <= 0 || t + h == t)
      break;
    Vec f[8];
    Vec offset;
    AXIS offset.a[i] = -cx.a[i];
    f[0] = force(x, m, offset);
    Real scale = f[0].norm();
    UNROLL
    for (int k = 1; k < 8; k++)
      f[k] = f[0];
    bool ok = false;
    for (int it = 0; it < 16; it++) {
      Real err = 0;
      // Gauss-Seidel updates of the same integrated Radau equations.
      UNROLL
      for (int k = 1; k < 8; k++) {
        Vec a = weighted(W + 8 * (k - 1), f), p;
        AXIS p.a[i] = h * (Real(W[72 + k]) * v.a[i] + h * a.a[i]) - cx.a[i];
        Vec next = force(x, m, p), diff;
        AXIS diff.a[i] = next.a[i] - f[k].a[i];
        err = fmax(err, diff.norm());
        f[k] = next;
      }
      if (err <= Real(4e-15) * scale) {
        ok = true;
        break;
      }
    }
    if (!ok) {
      reject++;
      h *= Real(.5);
      continue;
    }
    Real tail = weighted(W + 136, f, true).norm();
    Real ratio = .9 * pow(1e-9 / fmax(1e-25, tail / scale), 1. / 7);
    if (ratio < .9) {
      reject++;
      h *= fmax(.2, ratio);
      continue;
    }
    Vec ax = weighted(W + 56, f), av = weighted(W + 64, f), y, w;
    AXIS {
      y.a[i] = add(x.a[i], h * (v.a[i] + h * ax.a[i]), cx.a[i]);
      w.a[i] = add(v.a[i], h * av.a[i], cv.a[i]);
    }
    for (int j = 3; j <= 6; j += 3) {
      if (dot(x, v, j) < 0 && dot(y, w, j) >= 0) {
        Real lo = 0, hi = 1, u = .5, r[3], s[3], a[3];
        bool found = false;
        for (int it = 0; it < 64; it++) {
          Real g = 0, dg = 0;
          UNROLL
          for (int q = 0; q < 3; q++) {
            Real b = v.get(j + q) - v.get(q);
            r[q] = x.get(j + q) - x.get(q) + h * u * b;
            s[q] = b;
            a[q] = 0;
            Real p = 1;
            UNROLL
            for (int k = 1; k <= 8; k++) {
              Vec co = weighted(W + 8 * (9 + k), f, k > 1);
              Real z = p * (co.get(j + q) - co.get(q));
              a[q] += z;
              s[q] += h * u * z / k;
              r[q] += h * h * u * u * z / (k * (k + 1));
              p *= u;
            }
            if (q < 2) {
              g += r[q] * s[q];
              dg += s[q] * s[q] + r[q] * a[q];
            }
          }
          Real du = g / (h * dg);
          if (abs(du) < 2e-14 || hi - lo < 4e-14) {
            found = true;
            break;
          }
          if (g < 0)
            lo = u;
          else
            hi = u;
          u = (lo < u - du && u - du < hi && it < 10) ? u - du : (lo + hi) * .5;
        }
        int b = j / 3 - 1;
        if (!found) {
          if (write)
            out[5] = -2;
          return;
        }
        if (r[2] > 0 && r[0] * r[0] + r[1] * r[1] < R * R) {
          if ((b == 0 ? n0 : n1) >= 16) {
            if (write)
              out[5] = -3;
            return;
          }
          if (write)
            out[6 + 16 * b + (b == 0 ? n0 : n1)] = t + h * u;
          if (b == 0)
            n0++;
          else
            n1++;
        }
      }
    }
    x = y;
    v = w;
    Real ee = energy(x, v, m, sep, cx);
    peak = fmax(peak, abs((ee - E) / E));
    closest = fmin(closest, sep);
    t = add(t, h, ct);
    steps++;
    h *= fmin(2., ratio);
  }
  if (write) {
    out[0] = n0;
    out[1] = n1;
    out[2] = closest / H;
    out[3] = peak;
    out[4] = steps;
    out[5] = t >= T ? reject : -1;
  }
  AXIS {
    if (K < 9) {
      int j = 38 + 6 * (K / 3) + K % 3;
      out[j] = x.a[i];
      out[j + 3] = v.a[i];
    }
  }
}
