// Each lane owns a complete short arc. FP contraction must remain off.
#ifdef __CUDACC__
#define FN __device__ inline
#else
#include <cmath>
#include <immintrin.h>
using namespace std;
#define FN inline
#endif
constexpr double K = .01720209895, MU = K * K, C = 173.144632674240,
                 AS = 206264.80624709636;
FN double dot(const double *a, const double *b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
FN double norm(const double *a) { return sqrt(dot(a, a)); }
FN double poly(double r, double D, double E, double F) {
  double w = r * r * r;
  return ((r * r - D) * w - E) * w - F;
}
FN bool gauss(const double *x, double *p) {
  const double *a = x, *b = x + 18, *c = x + 42, *sun = x + 48, *v = x + 51;
  double t = -a[0], u = c[0], h = t + u;
  double n[] = {a[5] - c[5], c[4] - a[4], a[4] * c[5] - a[5] * c[4]};
  double d = n[0] * b[4] + n[1] * b[5] + n[2];
  if (d == 0)
    d = 1e-100;
  double L[3], R[3], M[3];
  for (int i = 0; i < 3; i++) {
    L[i] = a[i + 1] - sun[i] + t * v[i];
    R[i] = b[i + 1] - sun[i];
    M[i] = c[i + 1] - sun[i] - u * v[i];
  }
  double l = dot(n, L) * u / h, m = dot(n, M) * t / h,
         A = (l + m - dot(n, R)) / d,
         B = MU / 6 * (l * (h * h - u * u) + m * (h * h - t * t)) / d;
  double e = R[0] * b[4] + R[1] * b[5] + R[2],
         f = 1 + b[4] * b[4] + b[5] * b[5];
  double D = dot(R, R) + 2 * A * e + A * A * f, E = 2 * B * (e + A * f),
         F = B * B * f;
  double hi = 256, lo = hi;
  bool found = false;
  for (int j = 0; j < 115; j++) {
    lo *= .94;
    if (poly(lo, D, E, F) <= 0 && poly(hi, D, E, F) > 0) {
      found = true;
      break;
    }
    hi = lo;
  }
  for (int j = 0; j < 56; j++) {
    double mid = (hi + lo) * .5;
    if (poly(mid, D, E, F) > 0)
      hi = mid;
    else
      lo = mid;
  }
  double rho = A + B / (hi * hi * hi);
  bool ok = found && rho > .04 && rho < 150 && rho + R[2] > .12;
  double da = c[4] - a[4], db = c[5] - a[5];
  if (!ok)
    rho = fmin(100., fmax(.4, .012 / (sqrt(da * da + db * db) / h + 1e-7)));
  rho = fmax(rho, .4 - R[2]);
  double z = b[3] + rho;
  p[5] = v[2];
  for (int i = 0; i < 2; i++) {
    p[i] = b[i + 1] + rho * b[i + 4];
    p[i + 3] = ((c[i + 1] + c[i + 4] * (z + v[2] * u - c[3])) -
                (a[i + 1] + a[i + 4] * (z - v[2] * t - a[3]))) /
               h;
  }
  double scale = fmin(1., .045 / fmax(norm(p + 3), 1e-20));
  for (int i = 3; i < 6; i++)
    p[i] *= scale;
  z += p[5] * (rho / C);
  for (int i = 0; i < 2; i++)
    p[i] += p[i + 3] * (rho / C);
  p[2] = 1;
  for (int i = 0; i < 6; i++)
    p[i] /= z;
  return ok;
}
FN void state(const double *p, double *s) {
  for (int i = 0; i < 6; i++)
    s[i] = (i == 2 ? 1. : p[i]) / p[2];
}
FN void stump(double x, double q, double &y, double &z) {
  double a = x * x * q;
  int n = 0;
  while (fabs(a) > .125 && n < 22) {
    n++;
    a *= .25;
  }
  double c = 1. / 2432902008176640000., s = 1. / 51090942171709440000.;
  c = 1.5619206968586225e-16 - a * c;
  s = 8.22063524662433e-18 - a * s;
  c = 4.779477332387385e-14 - a * c;
  s = 2.8114572543455206e-15 - a * s;
  c = 1.1470745597729725e-11 - a * c;
  s = 7.647163731819816e-13 - a * s;
  c = 2.08767569878681e-09 - a * c;
  s = 1.6059043836821613e-10 - a * s;
  c = 2.755731922398589e-07 - a * c;
  s = 2.505210838544172e-08 - a * s;
  c = 2.48015873015873e-05 - a * c;
  s = 2.7557319223985893e-06 - a * s;
  c = 0.001388888888888889 - a * c;
  s = 0.0001984126984126984 - a * s;
  c = 0.041666666666666664 - a * c;
  s = 0.008333333333333333 - a * s;
  c = 0.5 - a * c;
  s = 0.16666666666666666 - a * s;
  while (n-- > 0) {
    s = (s + c * (1 - a * s)) * .25;
    c = c * (1 - .5 * a * c);
    a *= 4;
  }
  y = x * x * c;
  z = x * x * x * s;
}
// Universal anomaly, implicit differentiation of Kepler's equation and
// retardation.
FN bool project(const double *s, double t, const double *o, const double *sun,
                double *d, double J[3][6], double *stm, double &tau) {
  double r[3], v[3], pos[3], u[3], av[3];
  for (int i = 0; i < 3; i++) {
    r[i] = s[i] - sun[i];
    v[i] = s[i + 3] - sun[i + 3];
    d[i] = s[i] - o[i];
  }
  tau = norm(d) / C;
  double R = norm(r), W = dot(r, v) / K, q = 2 / R - dot(v, v) / MU,
         H = 1 - q * R;
  double x = 0, y = 0, z = 0, U = 0, D = 0, f = 0, g = 0, L = 0;
  bool root = false, done = false;
  for (int k = 0; k < 9; k++) {
    double dt = t - tau;
    x = K * dt * fmax(q, 1 / R);
    if (q < 0 && fabs(x) > 2)
      x = copysign(2., x);
    double lo = dt >= 0 ? 0 : -1.e6, hi = dt >= 0 ? 1.e6 : 0;
    for (int j = 0; j < 64; j++) {
      stump(x, q, y, z);
      U = x - q * z;
      D = R + W * U + H * y;
      double dx = (R * x + W * y + H * z - K * dt) / D;
      root =
          fabs(dx) < 2e-15 * (1 + fabs(x)) || hi - lo < 4e-15 * (1 + fabs(x));
      if (root || j == 63)
        break;
      if (dx < 0)
        lo = x;
      else
        hi = x;
      double trial = x - dx;
      if (trial <= lo || trial >= hi)
        trial = .5 * (lo + hi);
      if (fabs(trial) > 2 * fabs(x))
        trial = 2 * x;
      x = trial;
    }
    f = 1 - y / R;
    g = dt - z / K;
    for (int i = 0; i < 3; i++) {
      pos[i] = f * r[i] + g * v[i];
      d[i] = pos[i] + sun[i] + dt * sun[i + 3] - o[i];
    }
    L = norm(d);
    done = fabs(L / C - tau) < (fabs(t) > 30 ? 1e-12 : 1e-14);
    if (done || k == 8)
      break;
    tau = L / C;
  }
  double fd = -K * U / R / D, gd = 1 - y / D;
  for (int i = 0; i < 3; i++) {
    u[i] = d[i] / L;
    av[i] = fd * r[i] + gd * v[i] + sun[i + 3];
  }
  double a = x * x * q, yq, zq;
  if (fabs(a) < .1) {
    double yc = 0, zc = 0;
    yc = -1.249536557486898e-15 - a * yc;
    zc = -6.576508197299464e-17 - a * zc;
    yc = -3.3456341326711696e-13 - a * yc;
    zc = -1.9680200780418645e-14 - a * zc;
    yc = -6.882447358637835e-11 - a * yc;
    zc = -4.58829823909189e-12 - a * zc;
    yc = -1.043837849393405e-08 - a * yc;
    zc = -8.029521918410807e-10 - a * zc;
    yc = -1.1022927689594355e-06 - a * yc;
    zc = -1.0020843354176688e-07 - a * zc;
    yc = -7.440476190476191e-05 - a * yc;
    zc = -8.267195767195768e-06 - a * zc;
    yc = -0.002777777777777778 - a * yc;
    zc = -0.0003968253968253968 - a * zc;
    yc = -0.041666666666666664 - a * yc;
    zc = -0.008333333333333333 - a * zc;
    yq = x * x * x * x * yc;
    zq = x * x * x * x * x * zc;
  } else {
    yq = (x * U - 2 * y) / (2 * q);
    zq = (x * y - 3 * z) / (2 * q);
  }
  for (int j = 0; j < 6; j++) {
    double dr = j < 3 ? r[j] / R : 0, dw = (j < 3 ? v[j] : r[j - 3]) / K,
           dq = (-2 / (R * R)) * dr - (j < 3 ? 0 : 2 * v[j - 3] / MU);
    double dx = -(U * dr + y * dw + (W * yq + H * zq - R * z) * dq) / D;
    double dy = U * dx + yq * dq, dz = y * dx + zq * dq,
           df = y / (R * R) * dr - dy / R, dg = -dz / K;
    double A[3];
    for (int i = 0; i < 3; i++)
      A[i] = f * (i == j) + g * (i + 3 == j) + r[i] * df + v[i] * dg;
    double dt = -dot(u, A) / (C + dot(u, av));
    for (int i = 0; i < 3; i++)
      J[i][j] = A[i] + av[i] * dt;
    if (stm) {
      double dD = dot(pos, A) / D, dU = dx - z * dq - q * dz,
             dfd = (-K / R / D) * dU - fd * (dr / R + dD / D),
             dgd = y / (D * D) * dD - dy / D;
      for (int i = 0; i < 3; i++) {
        stm[6 * i + j] = A[i];
        stm[6 * (i + 3) + j] =
            fd * (i == j) + gd * (i + 3 == j) + r[i] * dfd + v[i] * dgd;
      }
    }
  }
  return root && done;
}
struct Normal {
  double a[6][6], b[6], chi;
};
FN bool evaluate(const double *x, const double *p, Normal &N) {
  double s[6];
  state(p, s);
  N = Normal{};
  for (int i = 0; i < 8; i++) {
    const double *o = x + i * 6;
    double d[3], J[3][6], tau;
    if (!project(s, o[0], o + 1, x + 48, d, J, nullptr, tau) || !(d[2] > 0))
      return false;
    for (int k = 0; k < 2; k++) {
      double e = d[k] / d[2], res = e - o[4 + k], v[6];
      for (int j = 0; j < 6; j++)
        v[j] = (J[k][j] - e * J[2][j]) / d[2];
      double z = -v[0] * s[0];
      for (int j = 1; j < 6; j++)
        z -= v[j] * s[j];
      v[2] = z;
      for (int j = 0; j < 6; j++)
        v[j] /= p[2];
      for (int j = 0; j < 6; j++) {
        N.b[j] -= v[j] * res;
#if !defined(__CUDACC__) && !defined(SINGLE)
        __m256d row = _mm256_loadu_pd(N.a[j]);
        _mm256_storeu_pd(N.a[j],
                         _mm256_add_pd(row, _mm256_mul_pd(_mm256_set1_pd(v[j]),
                                                          _mm256_loadu_pd(v))));
        for (int l = 4; l < 6; l++)
#else
        for (int l = 0; l < 6; l++)
#endif
          N.a[j][l] += v[j] * v[l];
      }
      N.chi += res * res;
    }
  }
  return true;
}
FN bool factor(const Normal &N, double lam, double L[6][6]) {
  for (int j = 0; j < 6; j++) {
    for (int i = 0; i <= j; i++) {
      double v = N.a[j][i];
      if (i == j)
        v *= 1 + lam;
      for (int k = 0; k < i; k++)
        v -= L[j][k] * L[i][k];
      if (i == j) {
        if (!(v > 0))
          return false;
        L[j][i] = sqrt(v);
      } else
        L[j][i] = v / L[i][i];
    }
  }
  return true;
}
FN void solve(double L[6][6], const double *b, double *v) {
  for (int j = 0; j < 6; j++) {
    v[j] = b[j];
    for (int k = 0; k < j; k++)
      v[j] -= L[j][k] * v[k];
    v[j] /= L[j][j];
  }
  for (int j = 5; j >= 0; j--) {
    for (int k = j + 1; k < 6; k++)
      v[j] -= L[k][j] * v[k];
    v[j] /= L[j][j];
  }
}
FN void one(const double *x, double *out) {
  double p[6], s[6], lam = 1e-5, L[6][6];
  out[0] = gauss(x, p);
  out[1] = 0;
  Normal N, T;
  if (!evaluate(x, p, N))
    return;
  for (int i = 0; i < 32; i++) {
    double v[6], b[6];
    bool valid = factor(N, lam, L);
    if (valid) {
      solve(L, N.b, v);
      for (int j = 0; j < 6; j++)
        b[j] = p[j] + v[j];
      state(b, s);
      for (int j = 0; j < 6; j++)
        s[j] -= x[48 + j];
      valid = b[2] > .005 && b[2] < 12 && norm(s) > .35 && norm(s + 3) < .09;
    }
    if (valid && evaluate(x, b, T) && T.chi < N.chi) {
      double gain = N.chi - T.chi;
      for (int j = 0; j < 6; j++)
        p[j] = b[j];
      N = T;
      lam = fmax(1e-14, lam * .2);
      if (gain < 1e-10 * (N.chi + 1e-24))
        break;
    } else {
      lam *= 10;
      if (lam >= 1e9)
        break;
    }
  }
  state(p, s);
  double sigma = x[58];
  out[2] = N.chi / (sigma * sigma);
  for (int j = 0; j < 6; j++) {
    out[3 + j] = p[j];
    out[9 + j] = s[j];
  }
  if (!factor(N, 0, L))
    return;
  double *cov = out + 15;
  for (int j = 0; j < 6; j++) {
    double b[6], v[6];
    for (int i = 0; i < 6; i++)
      b[i] = (i == 2 ? -s[j] : double(i == j)) / p[2];
    solve(L, b, v);
    for (int i = 0; i < 6; i++)
      cov[i * 6 + j] =
          ((i == 2 ? 0. : v[i]) - s[i] * v[2]) / p[2] * (sigma * sigma);
  }
  double d[3], J[3][6], tau;
  bool ok = project(s, x[54], x + 55, x + 48, d, J, out + 59, tau);
  out[58] = tau;
  double R = norm(d), *u = out + 51;
  for (int j = 0; j < 3; j++)
    u[j] = d[j] / R;
  double h = sqrt(u[0] * u[0] + u[1] * u[1]),
         e[2][3] = {{-u[1] / h, u[0] / h, 0}, {0, 0, 0}};
  e[1][0] = -u[2] * e[0][1];
  e[1][1] = u[2] * e[0][0];
  e[1][2] = u[0] * e[0][1] - u[1] * e[0][0];
  double H[2][6];
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 6; j++)
      H[i][j] = (e[i][0] * J[0][j] + e[i][1] * J[1][j] + e[i][2] * J[2][j]) *
                (AS / R);
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++) {
      double z = 0;
      for (int a = 0; a < 6; a++) {
        double w = 0;
        for (int b = 0; b < 6; b++)
          w += H[i][b] * cov[b * 6 + a];
        z += w * H[j][a];
      }
      out[54 + 2 * i + j] = z;
    }
  out[1] = ok && h > 0;
}
#ifdef __CUDACC__
extern "C" __global__ void batch(int n, const double *x, double *y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    one(x + 59 * i, y + 95 * i);
}
#else
extern "C" void batch(int n, const double *x, double *y) {
#pragma omp parallel for schedule(dynamic, 4)
  for (int i = 0; i < n; i++)
    one(x + 59 * i, y + 95 * i);
}
#endif
