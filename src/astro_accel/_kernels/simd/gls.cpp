// Adapted from v3 gls.cpp. Identical stride-eight arithmetic on all ISAs.
// Regular grid, positive frequencies. Moments are thread-local and L1 resident.
int scan(int n, const double *t, const double *y, const double *dy, int m,
         double start, double step, int threads, double *out) {
  constexpr int B = 256;
  constexpr double tau = 6.2831853071795864769;
  if (n < 4 || m < 1 || threads < 1 || !(start > 0 && step > 0))
    return 1;
  std::vector<double> w(n), z(n), dc(n), ds(n);
  double sw = 0, sy = 0, yy = 0;
  for (int i = 0; i < n; i++) {
    if (!(dy[i] > 0) || !std::isfinite(t[i] + y[i] + dy[i]))
      return 1;
    w[i] = 1 / (dy[i] * dy[i]);
    sw += w[i];
    sy += w[i] * (y[i] - y[0]);
    dc[i] = std::cos(tau * step * t[i]);
    ds[i] = std::sin(tau * step * t[i]);
  }
  for (int i = 0; i < n; i++) {
    double r = (y[i] - y[0]) - sy / sw;
    w[i] /= sw;
    z[i] = w[i] * r;
    yy += z[i] * r;
  }
  if (!(yy > 0 && std::isfinite(yy)))
    return 2;
  // Normalize weighted residuals by an exact power of two. Power is
  // homogeneous of degree zero; apply the squared scale to yy.
  int e = std::clamp(-std::ilogb(std::sqrt(yy)), -256, 256);
  int ix = 0;
#if SIMD == 5
  for (; ix + 8 <= n; ix += 8)
    _mm512_storeu_pd(
        z.data() + ix,
        _mm512_scalef_pd(_mm512_loadu_pd(z.data() + ix), _mm512_set1_pd(e)));
#endif
  for (; ix < n; ix++)
    z[ix] = std::scalbn(z[ix], e);
  yy = std::scalbn(yy, 2 * e);
  int bad = 0;
#pragma omp parallel for num_threads(threads) reduction(| : bad)               \
    schedule(static)
  for (int base = 0; base < m; base += B) {
    alignas(64) double C[B] = {}, S[B] = {}, CC[B] = {}, CS[B] = {}, YC[B] = {},
                       YS[B] = {};
    for (int i = 0; i < n; i++) {
      double angle = tau * (start + step * base) * t[i];
      alignas(64) double c[8], s[8];
      c[0] = std::cos(angle);
      s[0] = std::sin(angle);
      double a = dc[i], b = ds[i];
      for (int stride = 1; stride <= 4; stride *= 2) {
        for (int l = 0; l < stride; l++) {
          c[l + stride] = c[l] * a - s[l] * b;
          s[l + stride] = s[l] * a + c[l] * b;
        }
        double tmp = a * a - b * b;
        b = 2 * a * b;
        a = tmp;
      }
      for (int j = 0; j < B; j += 8) {
#if SIMD
#if SIMD == 5
#define OP(x) _mm512_##x##_pd
        constexpr int V = 8;
#else
#define OP(x) _mm256_##x##_pd
        constexpr int V = 4;
#endif
        for (int l = 0; l < 8; l += V) {
          auto x = OP(load)(c + l), v = OP(load)(s + l),
               wx = OP(set1)(w[i]) * x;
          int k = j + l;
          OP(store)(C + k, OP(load)(C + k) + wx);
#define ACC(P, A, B) OP(store)(P + k, OP(fmadd)(A, B, OP(load)(P + k)))
          ACC(S, OP(set1)(w[i]), v);
          ACC(CC, wx, x);
          ACC(CS, wx, v);
          ACC(YC, OP(set1)(z[i]), x);
          ACC(YS, OP(set1)(z[i]), v);
#undef ACC
          OP(store)(c + l, OP(fmsub)(x, OP(set1)(a), v * OP(set1)(b)));
          OP(store)(s + l, OP(fmadd)(v, OP(set1)(a), x * OP(set1)(b)));
        }
#undef OP
#else
        for (int l = 0; l < 8; l++) {
          double x = c[l], v = s[l], wx = w[i] * x;
          int k = j + l;
          C[k] += wx;
          S[k] = std::fma(w[i], v, S[k]);
          CC[k] = std::fma(wx, x, CC[k]);
          CS[k] = std::fma(wx, v, CS[k]);
          YC[k] = std::fma(z[i], x, YC[k]);
          YS[k] = std::fma(z[i], v, YS[k]);
          c[l] = std::fma(x, a, -v * b);
          s[l] = std::fma(v, a, x * b);
        }
#endif
      }
    }
    for (int j = 0; j < std::min(B, m - base); j++) {
      double u = CC[j] - C[j] * C[j], v = 1 - CC[j] - S[j] * S[j],
             h = CS[j] - C[j] * S[j];
      double det = u * v - h * h;
      double p =
          (v * YC[j] * YC[j] + u * YS[j] * YS[j] - 2 * h * YC[j] * YS[j]) /
          (det * yy);
      if (!(det > 1e-12 && std::isfinite(p)))
        bad = 4;
      out[base + j] = p;
    }
  }
  return bad;
}
