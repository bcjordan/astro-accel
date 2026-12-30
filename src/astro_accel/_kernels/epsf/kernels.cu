// Shared primitives for the OpenMP and CUDA implementations.
#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#else
#include <cmath>
#include <immintrin.h>
#include <omp.h>
#define INLINE inline __attribute__((always_inline))
#endif
constexpr int W = 45, L = W * W, K = 6, STRIDE = 27;
INLINE double clamp(double x, double lim) {
  return x < -lim ? -lim : (x > lim ? lim : x);
}
INLINE int weights(double shift, double *w, double *d) {
  double z = -4 * shift, i = floor(z), t = z - i;
  w[0] = t * (-.5 + t * (1 - .5 * t));
  w[1] = 1 + t * t * (-2.5 + 1.5 * t);
  w[2] = t * (.5 + t * (2 - 1.5 * t));
  w[3] = t * t * (-.5 + .5 * t);
  d[0] = -4 * (-.5 + t * (2 - 1.5 * t));
  d[1] = -4 * t * (-5 + 4.5 * t);
  d[2] = -4 * (.5 + t * (4 - 4.5 * t));
  d[3] = -4 * t * (-1 + 1.5 * t);
  return int(i);
}
#ifndef __CUDACC__
INLINE double hsum(__m256d x) {
  __m128d t =
      _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
  return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
}
#endif
struct Spline {
  double u[4], du[4], v[4], dv[4];
  int start;
  INLINE void init(const double *s) {
    start = (5 + weights(s[1], v, dv)) * W + 5 + weights(s[0], u, du);
  }
  INLINE void evaluate(int j, const double *grid, const double *p,
                       double *m) const {
    int origin = start + 4 * ((j / 9) * W + j % 9);
    m[0] = m[1] = m[2] = 0;
#pragma unroll
    for (int y = 0; y < 4; y++) {
      const double *g = grid + origin + y * W;
#ifdef __CUDACC__
      double val = 0, dx = 0;
#pragma unroll
      for (int x = 0; x < 4; x++) {
        double a = 0;
#pragma unroll
        for (int k = 0; k < K; k++)
          a += g[k * L + x] * p[k];
        val += a * u[x];
        dx += a * du[x];
      }
#else
      __m256d a = _mm256_setzero_pd();
      for (int k = 0; k < K; k++)
        a = _mm256_add_pd(
            a, _mm256_mul_pd(_mm256_loadu_pd(g + k * L), _mm256_set1_pd(p[k])));
      double val = hsum(_mm256_mul_pd(a, _mm256_loadu_pd(u)));
      double dx = hsum(_mm256_mul_pd(a, _mm256_loadu_pd(du)));
#endif
      m[0] += val * v[y];
      m[1] += dx * v[y];
      m[2] += val * dv[y];
    }
  }
};
// Packed lower triangular Cholesky, overwrites normal matrix and RHS.
template <int N> INLINE void solve(double *a, double *b, double ridge) {
#pragma unroll
  for (int i = 0; i < N; i++) {
    int r = i * (i + 1) / 2;
    a[r + i] += ridge;
    for (int j = 0; j <= i; j++) {
      int c = j * (j + 1) / 2;
      double t = a[r + j];
      for (int k = 0; k < j; k++)
        t -= a[r + k] * a[c + k];
      a[r + j] = (i == j) ? sqrt(t) : t / a[c + j];
    }
    for (int k = 0; k < i; k++)
      b[i] -= a[r + k] * b[k];
    b[i] /= a[r + i];
  }
  for (int i = N - 1; i >= 0; i--) {
    for (int j = i + 1; j < N; j++)
      b[i] -= a[j * (j + 1) / 2 + i] * b[j];
    b[i] /= a[i * (i + 1) / 2 + i];
  }
}
INLINE void normal(double *q, const double *m, double r) {
  int h = 0;
  for (int k = 0; k < 3; k++) {
    for (int t = 0; t <= k; t++)
      q[h++] += m[k] * m[t];
    q[6 + k] += m[k] * r;
  }
}
INLINE void finish(double *s, double *q, unsigned char *trace, int mode) {
  if (mode == 0) {
    double *d = q + 6;
    solve<3>(q, d, 1.e-10);
    *trace = s[3] == 0 && fabs(d[1]) < 1.e-5 && fabs(d[2]) < 1.e-5;
    if (s[3] == 0) {
      s[2] *= 1 + clamp(d[0], .4);
      s[0] = clamp(s[0] + clamp(d[1], .22), .74);
      s[1] = clamp(s[1] + clamp(d[2], .22), .74);
    }
  } else if (mode == 1) {
    s[4] = sqrt(q[0]);
    if (s[4] > .10)
      s[3] = 1;
    *trace = s[3] != 0;
  }
}
INLINE void add(double *a, double v) {
#ifdef __CUDACC__
  atomicAdd(a, v);
#else
  *a += v;
#endif
}
INLINE void deposit(int j, const double *s, const double *p, double r,
                    double *acc) {
  int id = (6 + 4 * (j / 9) + int(floor(.5 - 4 * s[1]))) * W + 6 + 4 * (j % 9) +
           int(floor(.5 - 4 * s[0]));
  double *dst = acc + STRIDE * id;
  int h = 0;
#pragma unroll
  for (int k = 0; k < K; k++) {
    for (int t = 0; t <= k; t++)
      add(dst + h++, p[k] * p[t]);
    add(dst + 21 + k, p[k] * r);
  }
}
INLINE void correction(int i, double *q, const double *g, double *next) {
  solve<6>(q, q + 21, .25);
  for (int k = 0; k < K; k++)
    next[k * L + i] = g[k * L + i] + .85 * q[21 + k];
}
INLINE double lap(const double *g, int i) {
  int j = i % L;
  return (j % W ? g[i - 1] : 0) + (j % W < W - 1 ? g[i + 1] : 0) +
         (j >= W ? g[i - W] : 0) + (j < L - W ? g[i + W] : 0) - 4 * g[i];
}
#ifdef __CUDACC__
// One block per star. Mode 0 fits, 1 tests rejection, 2 seeds residuals.
extern "C" __global__ void fit(const double *a, const double *phi,
                               double *state, const double *g, double *res,
                               unsigned char *trace, int mode) {
  int n = blockIdx.x, j = threadIdx.x;
  double *s = state + 5 * n;
  __shared__ double work[9][128];
  double q[9] = {};
  if (j < 81) {
    Spline sp;
    sp.init(s);
    double m[3];
    sp.evaluate(j, g, phi + 6 * n, m);
    double r = a[n * 81 + j] / s[2] - m[0];
    if (!mode)
      normal(q, m, r);
    else {
      res[n * 81 + j] = r;
      q[0] = r * r;
    }
  }
  if (mode == 2)
    return;
  for (int i = 0; i < (mode ? 1 : 9); i++)
    work[i][j] = q[i];
  for (int d = 64; d > 0; d >>= 1) {
    __syncthreads();
    if (j < d)
      for (int i = 0; i < (mode ? 1 : 9); i++)
        work[i][j] += work[i][j + d];
  }
  if (j == 0) {
    for (int i = 0; i < (mode ? 1 : 9); i++)
      q[i] = work[i][0];
    finish(s, q, trace + n, mode);
  }
}
extern "C" __global__ void scatter(const double *p, const double *s,
                                   const double *r, double *acc) {
  int n = blockIdx.x, j = threadIdx.x;
  if (j < 81 && s[n * 5 + 3] == 0)
    deposit(j, s + 5 * n, p + 6 * n, r[81 * n + j], acc);
}
extern "C" __global__ void update(const double *acc, const double *g,
                                  double *next) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= L)
    return;
  double q[STRIDE];
  for (int j = 0; j < STRIDE; j++)
    q[j] = acc[i * STRIDE + j];
  correction(i, q, g, next);
}
extern "C" __global__ void smooth(const double *a, double *b,
                                  const double *next, int final) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < K * L)
    b[i] = final ? next[i] - .002 * lap(a, i) : lap(a, i);
}
#else
extern "C" void fit(int count, const double *a, const double *phi,
                    double *state, const double *g, double *res,
                    unsigned char *trace, int mode) {
#pragma omp parallel for schedule(static)
  for (int n = 0; n < count; n++) {
    double *s = state + 5 * n;
    Spline sp;
    sp.init(s);
    double q[9] = {};
    for (int j = 0; j < 81; j++) {
      double m[3];
      sp.evaluate(j, g, phi + 6 * n, m);
      double r = a[n * 81 + j] / s[2] - m[0];
      if (!mode)
        normal(q, m, r);
      else {
        res[n * 81 + j] = r;
        q[0] += r * r;
      }
    }
    finish(s, q, trace + n, mode);
  }
}
extern "C" void rebuild(int count, const double *p, const double *s,
                        const double *r, double *g, double *acc, double *next,
                        double *temp, int nt) {
#pragma omp parallel num_threads(nt)
  {
    double *mine = acc + STRIDE * L * omp_get_thread_num();
    for (int i = 0; i < STRIDE * L; i++)
      mine[i] = 0;
#pragma omp for schedule(static)
    for (int n = 0; n < count; n++)
      if (!s[5 * n + 3]) {
        for (int j = 0; j < 81; j++)
          deposit(j, s + 5 * n, p + 6 * n, r[81 * n + j], mine);
      }
#pragma omp for schedule(static)
    for (int i = 0; i < L; i++) {
      double q[STRIDE] = {};
      for (int t = 0; t < omp_get_num_threads(); t++)
        for (int j = 0; j < STRIDE; j++)
          q[j] += acc[(t * L + i) * STRIDE + j];
      correction(i, q, g, next);
    }
#pragma omp for
    for (int i = 0; i < K * L; i++)
      temp[i] = lap(next, i);
#pragma omp for
    for (int i = 0; i < K * L; i++)
      g[i] = next[i] - .002 * lap(temp, i);
  }
}
extern "C" int threads() { return omp_get_max_threads(); }
#endif
