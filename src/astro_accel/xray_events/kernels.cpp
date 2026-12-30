// NVRTC and GNU C++17 share one set of likelihoods. Compile without fast math.
#ifdef __CUDACC__
#define FN extern "C" __global__ void
#define D __device__ inline
#define ROW(n)                                                                 \
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n);                 \
       i += blockDim.x * gridDim.x)
#define WARP(n)                                                                \
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < (n);          \
       i += blockDim.x * gridDim.x / 32)
#define LANE (threadIdx.x % 32)
#define STEP 32
#define SYNC __syncwarp()
#else
#include <cmath>
#include <immintrin.h>
#include <omp.h>
#define FN extern "C" void
#define D inline
#define ROW(n)                                                                 \
  _Pragma("omp parallel for schedule(static)") for (int i = 0; i < (n); ++i)
#define WARP(n) ROW(n)
#define LANE 0
#define STEP 1
#define SYNC
extern "C" __m256d _ZGVdN4v_log(__m256d);
extern "C" __m256d _ZGVdN4v_sin(__m256d);
extern "C" __m256d _ZGVdN4v_cos(__m256d);
#endif
using F = const double *;
D void update(double v, int j, double &best, int &arg) {
  if (v > best || (v == best && j < arg)) {
    best = v;
    arg = j;
  }
}
FN blocks(int rows, int pitch, F count, F width, F prior, const int *size,
          double *dp, int *prev) {
  WARP(rows) {
    int s = i * pitch;
    for (int k = 1; k <= size[i]; k++) {
      double top = -1e300;
      int arg = 0;
      int j = LANE;
#ifndef __CUDACC__
      const auto n = _mm256_set1_pd(count[s + k]),
                 w = _mm256_set1_pd(width[s + k]), one = _mm256_set1_pd(1.);
      for (; j + 3 < k; j += 4) {
        auto a = n - _mm256_loadu_pd(count + s + j);
        auto b = _mm256_max_pd(w - _mm256_loadu_pd(width + s + j),
                               _mm256_set1_pd(1e-6));
        auto fit = a * (_ZGVdN4v_log(_mm256_max_pd(one, a) / b) - one);
        auto v = fit + _mm256_loadu_pd(dp + s + j) - _mm256_set1_pd(prior[i]);
        for (int l = 0; l < 4; l++)
          update(v[l], j + l, top, arg);
      }
#endif
      for (; j < k; j += STEP) {
        double n = count[s + k] - count[s + j],
               w = fmax(1.e-6, width[s + k] - width[s + j]);
        update(dp[s + j] + (n > 0 ? n * (log(n / w) - 1) : 0) - prior[i], j,
               top, arg);
      }
#ifdef __CUDACC__
      for (int d = 16; d; d /= 2) {
        double v = __shfl_down_sync(0xffffffff, top, d);
        int a = __shfl_down_sync(0xffffffff, arg, d);
        update(v, a, top, arg);
      }
#endif
      if (!LANE) {
        dp[s + k] = top;
        prev[s + k] = arg;
      }
      SYNC;
    }
  }
}
D int bound(F a, int n, double x, bool right) {
  int l = 0;
  while (l < n) {
    int m = (l + n) / 2;
    if (a[m] < x || (right && a[m] == x))
      l = m + 1;
    else
      n = m;
  }
  return l;
}
D double live(F start, F end, F prefix, int ng, double t) {
  int j = bound(start, ng, t, true) - 1;
  return j < 0 ? 0 : prefix[j] + (fmin(end[j], t) - start[j]);
}
// P(X>=k) = regularized lower gamma P(k,mu). Sum the smaller
// side by recursion from its first mass, including subnormal tails.
D double logtail(int k, double mu, F lf) {
  if (k == 0)
    return 0;
  if (mu == 0)
    return -1. / 0.;
  bool upper = mu <= k;
  int n = upper ? k : k - 1;
  double lp = n * log(mu) - mu - lf[n], term = 1, sum = 1;
  if (!upper && lp < -50 - log((double)k))
    return 0;
  if (upper) {
    for (int j = k + 1; term > sum * 1e-16; ++j) {
      term *= mu / j;
      sum += term;
    }
  } else {
    for (int j = k - 1; j > 0 && term > sum * 1e-16; --j) {
      term *= j / mu;
      sum += term;
    }
  }
  double z = lp + log(sum);
  return (upper ? z : log1p(-exp(z))) * 0.43429448190325182765;
}
FN scan(int rows, int n, int ng, int nw, F t, F start, F end, F prefix,
        F scales, F rates, F lf, double *out) {
#ifndef __CUDACC__
  // Monotone left and right pointers avoid two binary searches per photon.
  ROW(rows * nw) {
    int r = i / nw, lo = 0, hi = 0, gs = 0, ge = 0;
    F a = t + r * n;
    for (int k = 0; k < n; k++) {
      double x = a[k], y = x + scales[i % nw];
      while (a[lo] < x)
        ++lo;
      while (hi < n && a[hi] <= y)
        ++hi;
      while (gs + 1 < ng && start[gs + 1] <= x)
        ++gs;
      while (ge + 1 < ng && start[ge + 1] <= y)
        ++ge;
      double dt = prefix[ge] + (fmin(end[ge], y) - start[ge]) -
                  (prefix[gs] + (x - start[gs]));
      out[i * n + k] = logtail(hi - lo, rates[r] * dt, lf);
    }
  }
#else
  ROW(rows * n * nw) {
    int r = i / (n * nw), k = i % n, w = (i / n) % nw;
    F a = t + r * n;
    double x = a[k], y = x + scales[w];
    int c = bound(a, n, y, true) - bound(a, n, x, false);
    double dt =
        live(start, end, prefix, ng, y) - live(start, end, prefix, ng, x);
    out[i] = logtail(c, rates[r] * dt, lf);
  }
#endif
}
// Dekker two-product in FP64. Keep the low word through range reduction.
D double phase(double x, double f) {
  double a = 134217729. * x, b = 134217729. * f;
  double xh = a - (a - x), fh = b - (b - f), xl = x - xh, fl = f - fh,
         p = x * f;
  double low = (((xh * fh - p) + xh * fl) + xl * fh) + xl * fl;
  return ((p - nearbyint(p)) + low) * 6.2831853071795864769;
}
FN fold(int nf, int n, int na, int chunks, int h, F time, F freq, double *out) {
  WARP(nf * chunks * 2) {
    int cam = i / (nf * chunks), q = i % chunks;
    int first = cam ? na : 0, last = cam ? n : na;
    double f = freq[(i / chunks) % nf], a[20] = {}, b[20] = {};
#ifndef __CUDACC__
    if (h == 2) {
      __m256d ar = {}, ai = {}, br = {}, bi = {};
      const auto vf = _mm256_set1_pd(f), split = _mm256_set1_pd(134217729.);
      auto tmp = vf * split, fh = tmp - (tmp - vf), fl = vf - fh;
      for (; first + 3 < last; first += 4) {
        auto v = _mm256_loadu_pd(time + first);
        auto d = v * split, xh = d - (d - v), xl = v - xh, prod = v * vf;
        auto low = (((xh * fh - prod) + xh * fl) + xl * fh) + xl * fl;
        auto ph = (prod -
                   _mm256_round_pd(prod, _MM_FROUND_TO_NEAREST_INT |
                                             _MM_FROUND_NO_EXC) +
                   low) *
                  _mm256_set1_pd(6.2831853071795864769);
        auto s = _ZGVdN4v_sin(ph), c = _ZGVdN4v_cos(ph);
        ar += c;
        ai += s;
        br += c * c - s * s;
        bi += s * c + c * s;
      }
      for (int j = 0; j < 4; j++) {
        a[0] += ar[j];
        b[0] += ai[j];
        a[1] += br[j];
        b[1] += bi[j];
      }
    }
#endif
    for (int j = first + q * STEP + LANE; j < last; j += chunks * STEP) {
      double p = phase(time[j], f), c, s;
      sincos(p, &s, &c);
      double x = c, y = s;
      for (int k = 0; k < h; k++) {
        a[k] += x;
        b[k] += y;
        double tmp = x * c - y * s;
        y = x * s + y * c;
        x = tmp;
      }
    }
    for (int k = 0; k < h; k++) {
      double u = a[k], v = b[k];
#ifdef __CUDACC__
      for (int d = 16; d; d /= 2) {
        u += __shfl_down_sync(0xffffffff, u, d);
        v += __shfl_down_sync(0xffffffff, v, d);
      }
#endif
      if (!LANE) {
        out[(i * h + k) * 2] = u;
        out[(i * h + k) * 2 + 1] = v;
      }
    }
  }
}
D double total(double a) {
#ifdef __CUDACC__
  for (int d = 16; d; d /= 2)
    a += __shfl_down_sync(0xffffffff, a, d);
  return __shfl_sync(0xffffffff, a, 0);
#else
  return a;
#endif
}
FN response(int nc, int ne, F rmf, F templates, double *out) {
  WARP(nc) {
    double a = 0, b = 0, c = 0, d = 0;
#ifndef __CUDACC__
#pragma omp simd reduction(+ : a, b, c, d)
#endif
    for (int j = LANE; j < ne; j += STEP) {
      double r = rmf[i * ne + j];
      a += r * templates[j];
      b += r * templates[ne + j];
      c += r * templates[2 * ne + j];
      d += r * templates[3 * ne + j];
    }
    a = total(a);
    b = total(b);
    c = total(c);
    d = total(d);
    if (!LANE) {
      out[i] = a;
      out[nc + i] = b;
      out[2 * nc + i] = c;
      out[3 * nc + i] = d;
    }
  }
}
D double dev(double a, double m) {
  return m - a + (a > 0 ? a * log(a / fmax(m, 1.e-90)) : 0);
}
struct Objective {
  double w, x, y, xx, xy, yy;
};
D Objective eval(int n, F on, F off, F pl, F line, double alpha, double x,
                 double y) {
  double w = 0, g = 0, h = 0, r = 0, s = 0, t = 0;
  for (int j = LANE; j < n; j += STEP) {
    double p = pl[j], q = line ? line[j] : 0, a = on[j], b = off[j],
           m = x * p + y * q;
    double u = alpha * (a + b) - (1 + alpha) * m;
    double z = sqrt(u * u + 4 * alpha * (1 + alpha) * b * m);
    double bg = alpha == 0 ? b
                           : (u < 0 ? 2 * b * m / (z - u)
                                    : (u + z) / (2 * alpha * (1 + alpha)));
    double mu = m + alpha * bg;
    w += dev(a, mu) + dev(b, bg);
    double score = 1 - a / fmax(mu, 1.e-90);
    double k = a / fmax(mu * mu, 1.e-90);
    // Schur complement after profiling out the independent off count.
    if (alpha > 0 && bg > 0)
      k *= b / fmax(b + alpha * alpha * k * bg * bg, 1.e-90);
    g += p * score;
    h += q * score;
    r += p * p * k;
    s += p * q * k;
    t += q * q * k;
  }
  return {total(w), total(g), total(h), total(r), total(s), total(t)};
}
// Damped constrained Newton/LM on the two nonnegative amplitudes.
// Four fits per draw: continuum only and one alternative per Fe energy.
FN fit(int rows, int nc, F on, F off, F tpl, F init, F ratio, double *out) {
  WARP(rows * 4) {
    int row = i / 4, k = i % 4;
    F a = on + row * nc, b = off + row * nc, l = k ? tpl + k * nc : nullptr;
    double x = init[row], y = 0, alpha = ratio[row], lambda = 1.e-6;
    auto o = eval(nc, a, b, tpl, l, alpha, x, y);
    int it = 0;
    for (; it < 80; it++) {
      double gx = x <= 0 ? fmin(0., o.x) : o.x,
             gy = y <= 0 ? fmin(0., o.y) : o.y;
      if (fmax(fabs(gx), fabs(gy)) < 1.e-9)
        break;
      double xx = o.xx + lambda * fmax(o.xx, 1.e-6),
             yy = o.yy + lambda * fmax(o.yy, 1.e-6), xy = o.xy;
      double dy = (xy * o.x - xx * o.y) / (xx * yy - xy * xy);
      dy = fmax(-y, dy);
      double dx = -(o.x + xy * dy) / xx;
      if (dx < -x) {
        dx = -x;
        dy = fmax(-y, -(o.y + xy * dx) / yy);
      }
      auto q = eval(nc, a, b, tpl, l, alpha, x + dx, y + dy);
      if (q.w <= o.w + 1.e-13 * fmax(1., o.w)) {
        x += dx;
        y += dy;
        o = q;
        lambda = fmax(1.e-12, lambda * .25);
      } else
        lambda *= 10;
    }
    if (!LANE) {
      out[i * 4] = o.w * 2;
      out[i * 4 + 1] = x;
      out[i * 4 + 2] = y;
      out[i * 4 + 3] = it;
    }
  }
}
// Consume partial sums on the same device, sharing the GTI integral for both
// cameras. Each warp emits the full harmonic sequence for a single frequency.
FN summarize(int nf, int n, int na, int chunks, int h, int ng, F freq, F gt,
             F partial, double *out) {
  WARP(nf) {
    double z[2] = {}, best[2] = {};
    double duration = 0;
    for (int j = LANE; j < ng; j += STEP)
      duration += gt[2 * j + 1] - gt[2 * j];
    duration = total(duration);
    for (int k = 0; k < h; k++) {
      double omega = 6.2831853071795864769 * freq[i] * (k + 1), re = 0, im = 0;
      for (int j = LANE; j < ng; j += STEP) {
        double sa, ca, sb, cb;
        sincos(omega * gt[2 * j], &sa, &ca);
        sincos(omega * gt[2 * j + 1], &sb, &cb);
        re += sb - sa;
        im += ca - cb;
      }
      re = total(re) / (duration * omega);
      im = total(im) / (duration * omega);
      double a[2], b[2];
      for (int cam = 0; cam < 2; cam++) {
        double x = 0, y = 0;
        for (int j = LANE; j < chunks; j += STEP) {
          int pos = (((cam * nf + i) * chunks + j) * h + k) * 2;
          x += partial[pos];
          y += partial[pos + 1];
        }
        double cnt = cam ? n - na : na;
        a[cam] = (total(x) - cnt * re) / sqrt(cnt);
        b[cam] = (total(y) - cnt * im) / sqrt(cnt);
        z[cam] += 2 * (a[cam] * a[cam] + b[cam] * b[cam]);
        best[cam] = fmax(best[cam], z[cam] - 4 * k);
        if (!LANE) {
          int ix = (cam * nf + i) * h + k;
          out[2 * ix] = a[cam];
          out[2 * ix + 1] = b[cam];
          out[4 * nf * h + ix] = z[cam];
          out[7 * nf * h + cam * nf + i] = best[cam];
        }
      }
      if (!LANE)
        out[6 * nf * h + i * h + k] = a[0] * a[1] + b[0] * b[1];
    }
  }
}
