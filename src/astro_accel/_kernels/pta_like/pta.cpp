// FP64 row-major buffers. LAPACK upper triangle aliases the row-major lower.
#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <vector>
namespace {
using Potrf = void (*)(char *, int *, double *, int *, int *);
using Trsv = void (*)(char *, char *, char *, int *, double *, int *, double *, int *);
inline double dot(const double *x, const double *y, int n) {
  __m256d acc = _mm256_setzero_pd();
  int i = 0;
  for (; i + 4 <= n; i += 4)
    acc = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i), acc);
  alignas(32) double a[4];
  _mm256_store_pd(a, acc);
  double s = (a[0] + a[2]) + (a[1] + a[3]);
  for (; i < n; i++)
    s += x[i] * y[i];
  return s;
}
inline bool factor(double *a, int n, double &score, Potrf potrf) {
  int info;
  char upper = 'U';
  potrf(&upper, &n, a, &n, &info);
  if (info)
    return false;
  double s = 0;
  for (int j = 0; j < n; j++)
    s += std::log(a[j * n + j]);
  score += 2 * s;
  return true;
}
// Keeping the small blocks in thread-local storage avoids the global
// BLAS dispatch overhead for hundreds of thousands of short factorizations.
inline bool local_factor(double *a, int n, double &score) {
  double logs = 0.;
  for (int k = 0; k < n; k++) {
    auto row = &a[k * n];
    const double pivot = row[k] - dot(row, row, k);
    if (!(pivot > 0))
      return false;
    row[k] = std::sqrt(pivot);
    logs += std::log(row[k]);
    const double inv = 1. / row[k];
    for (int i = k + 1; i < n; i++) {
      auto ri = &a[i * n];
      ri[k] = (ri[k] - dot(ri, row, k)) * inv;
    }
  }
  score += 2 * logs;
  return true;
}
inline void solve(double *a, double *v, int n, Trsv trsv) {
  int one = 1;
  char upper='U', transpose='T', nonunit='N';
  trsv(&upper, &transpose, &nonunit, &n, a, &n, v, &one);
}
} // namespace
// z = [log10(A), slope] for common, then each pulsar. logf is log(f yr).
extern "C" void evaluate(int b, int p, int m, int hd, int nt, const double *z,
                         const double *logf, double norm, const double *R,
                         const double *y, const double *gram, const double *rhs,
                         const double *ki, double logdet, double *out, Potrf potrf, Trsv trsv) {
  const int n = p * m, mm = m * m;
  const double ln10 = std::log(10.);
#pragma omp parallel num_threads(nt)
  {
    std::vector<double> dense(hd ? n * n : 0, 0.), vec(n), a(mm), u(mm), v(mm),
        d(m), w(m);
    if (hd)
      for (int i = 0; i < p; i++)
        for (int j = 0; j < i; j++)
          for (int k = 0; k < m; k++)
            dense[(i * m + k) * n + j * m + k] = ki[i * p + j];
#pragma omp for schedule(static)
    for (int t = 0; t < b; t++) {
      auto theta = z + 2 * (p + 1) * t;
      for (int k = 0; k < m; k++)
        w[k] = std::sqrt(norm *
                         std::exp(2 * ln10 * theta[0] - theta[1] * logf[k]));
      double score = hd ? logdet * m : 0.;
      bool ok = true;
      for (int h = 0; h < p; h++) {
        auto r = R + h * mm, s = y + h * m;
        auto x = vec.data() + h * m;
        auto red = theta + 2 * (h + 1);
        for (int k = 0; k < m; k++)
          d[k] = norm * std::exp(2 * ln10 * red[0] - red[1] * logf[k]);
        if (!hd) {
          for (int i = 0; i < m; i++) {
            d[i] = std::sqrt(d[i] + w[i] * w[i]);
            x[i] = rhs[h * m + i] * d[i];
            for (int j = 0; j <= i; j++)
              a[i * m + j] = (i == j) + gram[h * mm + i * m + j] * d[i] * d[j];
          }
          if (!local_factor(a.data(), m, score)) {
            ok = false;
            break;
          }
          for (int i = 0; i < m; i++)
            x[i] = (x[i] - dot(x, &a[i * m], i)) / a[i * m + i];
          score += dot(s, s, m) - dot(x, x, m);
          continue;
        }
        // Absorb intrinsic noise into the block diagonal base covariance.
        for (int i = 0; i < m; i++) {
          for (int j = 0; j < m; j++)
            u[i * m + j] = r[i * m + j] * d[j];
          for (int j = 0; j <= i; j++)
            a[i * m + j] = (i == j) + dot(&u[i * m], r + j * m, m);
        }
        if (!local_factor(a.data(), m, score)) {
          ok = false;
          break;
        }
        // Forward substitution on all columns at once.
        for (int i = 0; i < m; i++) {
          std::copy_n(r + i * m, m, &u[i * m]);
          d[i] = s[i];
          for (int k = 0; k < i; k++) {
            const double lik = a[i * m + k];
            d[i] -= lik * d[k];
#pragma omp simd
            for (int j = 0; j < m; j++)
              u[i * m + j] -= lik * u[k * m + j];
          }
          double inv = 1. / a[i * m + i];
          d[i] *= inv;
          for (int j = 0; j < m; j++) {
            u[i * m + j] *= inv;
            v[j * m + i] = u[i * m + j] * w[j];
          }
        }
        score += dot(d.data(), d.data(), m);
        for (int i = 0; i < m; i++) {
          x[i] = dot(&v[i * m], d.data(), m);
          for (int j = 0; j <= i; j++)
            dense[(h * m + i) * n + h * m + j] =
                dot(&v[i * m], &v[j * m], m) + (i == j ? ki[h * p + h] : 0.);
        }
      }
      if (hd && ok) {
        ok = factor(dense.data(), n, score, potrf);
        if (ok) {
          solve(dense.data(), vec.data(), n, trsv);
          score -= dot(vec.data(), vec.data(), n);
        }
        // POTRF overwrote the lower triangle. Restore the fixed off-diagonal
        // blocks.
        for (int i = 0; i < p; i++)
          for (int k = 0; k < m; k++) {
            auto row = &dense[(i * m + k) * n];
            std::fill_n(row, i * m, 0.);
            for (int j = 0; j < i; j++)
              row[j * m + k] = ki[i * p + j];
          }
      }
      out[t] = ok ? -.5 * score : NAN;
    }
  }
}
