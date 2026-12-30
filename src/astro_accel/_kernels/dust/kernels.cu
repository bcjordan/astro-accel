#ifdef __CUDACC__
#define KERNEL extern "C" __global__
#define FN __device__ __forceinline__
#else
#include <cmath>
#include <immintrin.h>
#define KERNEL extern "C"
#define FN inline
#endif

FN double horner(const double *a, double x) {
  return ((a[0] * x + a[1]) * x + a[2]) * x + a[3];
}
FN double deriv(const double *a, double x) {
  return (3 * a[0] * x + 2 * a[1]) * x + a[2];
}
// Four contiguous coefficients of the final axis move together.
FN void contract(const double *c, int step, double x, double *f, double *df) {
#ifdef __CUDACC__
#pragma unroll
  for (int j = 0; j < 4; j++) {
    double a = c[j], b = c[step + j], v = c[2 * step + j], w = c[3 * step + j];
    f[j] = ((a * x + b) * x + v) * x + w;
    if (df)
      df[j] = (3 * a * x + 2 * b) * x + v;
  }
#else
  auto a = _mm256_loadu_pd(c), b = _mm256_loadu_pd(c + step),
       v = _mm256_loadu_pd(c + 2 * step), w = _mm256_loadu_pd(c + 3 * step),
       t = _mm256_set1_pd(x);
  _mm256_storeu_pd(f, ((a * t + b) * t + v) * t + w);
  if (df)
    _mm256_storeu_pd(
        df, (_mm256_set1_pd(3) * a * t + _mm256_set1_pd(2) * b) * t + v);
#endif
}
FN int idx(double x, int n) { return int(x) < n ? int(x) : n - 1; }
KERNEL void interp(int n, int d, int ny, int nz, int nx, const double *coeff,
                   const double *points, double *out) {
#ifdef __CUDACC__
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
#else
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; ++i)
#endif
  {
    const double *q = points + i * d;
    double *o = out + i * (d + 1);
    int a = idx(q[0], nx), b = idx(q[1], ny);
    double x = q[0] - a, y = q[1] - b;
    double f[4], fx[4], fy[4];
    long long cell = (long long)a * ny + b;
    if (d == 2) {
      contract(coeff + 16 * cell, 4, x, f, fx);
      o[0] = horner(f, y);
      o[1] = horner(fx, y);
      o[2] = deriv(f, y);
    } else {
      int k = idx(q[2], nz);
      double z = q[2] - k;
      const double *c = coeff + 64 * (cell * nz + k);
      double r[16], rx[16];
#pragma unroll
      for (int j = 0; j < 16; j += 4)
        contract(c + j, 16, x, r + j, rx + j);
      contract(r, 4, y, f, fy);
      contract(rx, 4, y, fx, nullptr);
      o[0] = horner(f, z);
      o[1] = horner(fx, z);
      o[2] = horner(fy, z);
      o[3] = deriv(f, z);
    }
  }
}

constexpr int M = 31, H = 91, T = 16;
FN void residual(const double *y, const double *t, const double *R, double e,
                 double &a, double &b) {
  double r[6], sum = 0;
#pragma unroll
  for (int k = 0; k < 6; k++) {
    r[k] = (y[k] - t[k]) - R[k] * e;
    sum += r[k];
  }
  a = sum / 6.0;
  b = 0;
#pragma unroll
  for (int k = 0; k < 6; k++) {
    double d = r[k] - a;
    b += d * d;
  }
}
// Decompose into a color chi-square independent of distance and a gray offset.
KERNEL void grid(int n, double scale, const double *phot, const double *pi,
                 const double *sed, const double *mu, const double *E,
                 const double *R, double *g) {
#ifdef __CUDACC__
  int i = blockIdx.x, lane = threadIdx.x;
  __shared__ double a[T * H], b[T * H];
  for (int j = lane; j < T * H; j += blockDim.x)
    residual(phot + i * 6, sed + (j / H) * 6, R, E[j % H], a[j], b[j]);
  __syncthreads();
  for (int j = lane; j < M * H; j += blockDim.x) {
    int m = j / H, h = j % H;
    double v[T], best = -1.e300;
#pragma unroll
    for (int k = 0; k < T; k++) {
      double d = a[k * H + h] - mu[m];
      v[k] = scale * (b[k * H + h] + 6 * (d * d));
      best = fmax(best, v[k]);
    }
    // Keep all maxima out of the tail and combine with log1p as in SciPy.
    // exp(-746) rounds to zero even in the subnormal range.
    int count = 0, mask = 0;
#pragma unroll
    for (int k = 0; k < T; k++) {
      count += v[k] == best;
      mask |= int(v[k] != best && v[k] >= best - 746.) << k;
    }
    double sum = 0;
    // Compact surviving exponentials to reduce warp divergence.
    while (mask) {
      int k = __ffs(mask) - 1;
      double d = a[k * H + h] - mu[m];
      double term = scale * (b[k * H + h] + 6 * (d * d));
      sum += exp(term - best);
      mask &= mask - 1;
    }
    g[i * M * H + j] =
        (best +
         (count == 1 ? log1p(sum) : log1p(sum / count) + log(double(count)))) +
        pi[i * M + m];
  }
#else
#pragma omp parallel for schedule(static)
  for (int i = 0; i < n; i++) {
    for (int h = 0; h < H; h++) {
      alignas(32) double a[T], b[T];
      for (int k = 0; k < T; k++)
        residual(phot + i * 6, sed + k * 6, R, E[h], a[k], b[k]);
      for (int m = 0; m < M; m++) {
        alignas(32) double v[T];
        auto hi = _mm256_set1_pd(-1.e300);
        auto u = _mm256_set1_pd(mu[m]);
        for (int k = 0; k < T; k += 4) {
          auto d = _mm256_load_pd(a + k) - u;
          auto z = _mm256_set1_pd(scale) *
                   (_mm256_load_pd(b + k) + _mm256_set1_pd(6) * (d * d));
          _mm256_store_pd(v + k, z);
          hi = _mm256_max_pd(hi, z);
        }
        double best = fmax(fmax(hi[0], hi[1]), fmax(hi[2], hi[3])), sum = 0;
        int count = 0;
        for (double z : v)
          count += z == best;
        auto boundary = _mm256_set1_pd(best - 746.);
        for (int k = 0; k < T; k += 4) {
          int bits = _mm256_movemask_pd(
              _mm256_cmp_pd(_mm256_load_pd(v + k), boundary, _CMP_GE_OQ));
          while (bits) {
            int lane = __builtin_ctz(bits);
            double z = v[k + lane];
            if (z != best)
              sum += exp(z - best);
            bits &= bits - 1;
          }
        }
        g[(i * M + m) * H + h] =
            (best + (count == 1 ? log1p(sum)
                                : log1p(sum / count) + log(double(count)))) +
            pi[i * M + m];
      }
    }
  }
#endif
}

FN int draw(double *x, int n, double u) {
  double hi = x[0];
  for (int k = 1; k < n; k++)
    hi = fmax(hi, x[k]);
  double total = 0;
  for (int k = 0; k < n; k++) {
    total += exp(x[k] - hi);
    x[k] = total;
  }
  int k = 0;
  while (k < n - 1 && x[k] < u * total)
    k++;
  return k;
}
FN int sample_mu(const double *g, const int *e, double u) {
  double x[M];
  for (int m = 0; m < M; m++)
    x[m] = g[m * H + e[m]];
  return draw(x, M, u);
}

#ifndef __CUDACC__
FN double ladd(double a, double b) {
  double d = fabs(a - b);
  return fmax(a, b) + (d > 746 ? 0 : log1p(exp(-d)));
}
KERNEL void gibbs(int l, int s, int it, double jump, double a, const double *u,
                  const double *grid, int *path, const int *initial) {
#pragma omp parallel for schedule(static)
  for (int i = 0; i < l; i++) {
    const double *g = grid + i * s * M * H;
    int e[M] = {};
    double f[M][H], x[H];
    for (int t = 0; t < it; t++) {
      const double *r = u + (i * it + t) * (s + M);
      for (auto &row : f)
        for (double &v : row)
          v = 0;
      for (int j = 0; j < s; j++) {
        int m = t == 0 ? initial[i * s + j] : sample_mu(g + j * M * H, e, r[j]);
        for (int h = 0; h < H; h++)
          f[m][h] += g[(j * M + m) * H + h];
      }
      for (int h = 1; h < H; h++)
        f[0][h] += jump + a * h;
      // Forward log filter. Prefix mass handles all strictly lower states.
      for (int m = 1; m < M; m++) {
        double *prev = f[m - 1];
        double prefix = prev[0];
        f[m][0] += prev[0];
        for (int h = 1; h < H; h++) {
          f[m][h] += ladd(prev[h], prefix + jump + a * h);
          prefix = ladd(prefix, prev[h] - a * h);
        }
      }
      for (int m = M - 1; m >= 0; m--) {
        int top = m == M - 1 ? H - 1 : e[m + 1];
        for (int h = 0; h <= top; h++)
          x[h] =
              f[m][h] + ((m == M - 1 || h == top) ? 0 : jump + a * (top - h));
        path[(i * it + t) * M + m] = e[m] = draw(x, top + 1, r[s + m]);
      }
    }
  }
}
#else
// Stable scaled sums. Each warp scans one 32-state segment.
struct Mass {
  double hi, sum;
};
FN Mass merge_mass(Mass a, Mass b) {
  if (a.hi < b.hi)
    return {b.hi, b.sum + a.sum * exp(a.hi - b.hi)};
  return {a.hi, a.sum + b.sum * exp(b.hi - a.hi)};
}
// One sightline per block. Build deterministic lists in star order for
// emissions.
KERNEL void gibbs(int l, int s, int it, double jump, double a, const double *u,
                  const double *grid, int *path, const int *initial) {
  int i = blockIdx.x, j = threadIdx.x;
  const double *g = grid + i * s * M * H;
  __shared__ int e[M], bin[256], list[256], start[M + 1];
  __shared__ double f[M][H];
  __shared__ Mass chunks[3];
  if (j < M)
    e[j] = 0;
  __syncthreads();
  for (int t = 0; t < it; t++) {
    const double *r = u + (i * it + t) * (s + M);
    if (j < s)
      bin[j] = t == 0 ? initial[i * s + j] : sample_mu(g + j * M * H, e, r[j]);
    __syncthreads();
    if (j < M) {
      int p = 0;
      for (int k = 0; k < s; k++)
        p += bin[k] < j;
      start[j] = p;
      for (int k = 0; k < s; k++)
        if (bin[k] == j)
          list[p++] = k;
      if (j == M - 1)
        start[M] = s;
    }
    __syncthreads();
    for (int z = j; z < M * H; z += blockDim.x) {
      int m = z / H, h = z % H;
      double sum = 0;
      for (int k = start[m]; k < start[m + 1]; k++)
        sum += g[list[k] * M * H + z];
      f[m][h] = sum + ((m == 0 && h > 0) ? jump + a * h : 0.);
    }
    __syncthreads();
    // Prefix mass of strictly smaller predecessor states, in log-scaled units.
    constexpr unsigned full = 0xffffffffu;
    int lane = j & 31, warp = j >> 5;
    for (int m = 1; m < M; m++) {
      Mass z = {-1.e300, 0.};
      if (j < 96) {
        if (j > 0 && j < H)
          z = {f[m - 1][j - 1] - a * (j - 1), 1.};
#pragma unroll
        for (int h = 1; h < 32; h *= 2) {
          Mass left = {__shfl_up_sync(full, z.hi, h),
                       __shfl_up_sync(full, z.sum, h)};
          if (lane >= h)
            z = merge_mass(z, left);
        }
        if (lane == 31)
          chunks[warp] = z;
      }
      __syncthreads();
      if (j < H) {
        if (warp >= 1)
          z = merge_mass(z, chunks[0]);
        if (warp == 2)
          z = merge_mass(z, chunks[1]);
        z.hi += jump + a * j;
        z = merge_mass(z, {f[m - 1][j], 1.});
        f[m][j] += z.hi + log(z.sum);
      }
      __syncthreads();
    }
    // Each lane has up to three adjacent states. Scan the 32 group masses.
    if (j < 32) {
      int top = H - 1;
      for (int m = M - 1; m >= 0; m--) {
        double w[3], hi = -1.e300;
#pragma unroll
        for (int k = 0; k < 3; k++) {
          int h = j * 3 + k;
          w[k] = h > top ? -1.e300
                         : f[m][h] + ((m == M - 1 || h == top)
                                          ? 0.
                                          : jump + a * (top - h));
          hi = fmax(hi, w[k]);
        }
#pragma unroll
        for (int k = 16; k; k /= 2)
          hi = fmax(hi, __shfl_xor_sync(full, hi, k));
#pragma unroll
        for (int k = 0; k < 3; k++)
          w[k] = exp(w[k] - hi);
        double end = w[0] + w[1] + w[2];
#pragma unroll
        for (int k = 1; k < 32; k *= 2) {
          double v = __shfl_up_sync(full, end, k);
          if (j >= k)
            end += v;
        }
        double cut = r[s + m] * __shfl_sync(full, end, 31);
        double prev = __shfl_up_sync(full, end, 1);
        if (j == 0)
          prev = 0;
        int who = __ffs(__ballot_sync(full, end >= cut)) - 1;
        int h = j * 3 + (prev + w[0] < cut) + (prev + w[0] + w[1] < cut);
        top = min(top, __shfl_sync(full, h, who));
        if (j == 0)
          path[(i * it + t) * M + m] = e[m] = top;
      }
    }
    __syncthreads();
  }
}
#endif
