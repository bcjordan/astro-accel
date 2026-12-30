// Rows are contiguous in ring, columns of output are contiguous in degree.
#include <cmath>
#include <immintrin.h>
static double sum(__m256d v) {
  auto p = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
  return _mm_cvtsd_f64(_mm_add_sd(p, _mm_unpackhi_pd(p, p)));
}
extern "C" void project(int n, int L, const double *z, const double *d,
                        const int *e, const double *a, const double *b,
                        const double *f, double *out, int simd) {
#pragma omp parallel for schedule(dynamic, 1)
  for (int m = 0; m <= L; m++) {
    int base = m * (L + 1);
    for (int j = 0; j < n;) {
      int i = m * n + j;
      // Only scaled lanes need exponent bookkeeping.
      if (simd && j + 4 <= n && !(e[i] | e[i + 1] | e[i + 2] | e[i + 3])) {
        auto x = _mm256_loadu_pd(z + j), p = _mm256_loadu_pd(d + i),
             q = _mm256_setzero_pd();
        for (int l = m; l <= L; l++) {
          int k = base + l, h = 2 * (i + n * (m + ((l - m) & 1)));
          auto u = _mm256_loadu_pd(f + h), v = _mm256_loadu_pd(f + h + 4);
          auto r = _mm256_unpacklo_pd(u, v), t = _mm256_unpackhi_pd(u, v);
          out[2 * k] += sum(_mm256_permute4x64_pd(p, 0xd8) * r);
          out[2 * k + 1] += sum(_mm256_permute4x64_pd(p, 0xd8) * t);
          if (l < L) {
            auto next = (_mm256_set1_pd(a[k + 1]) * x) * p -
                        _mm256_set1_pd(b[k + 1]) * q;
            q = p;
            p = next;
          }
        }
        j += 4;
      } else {
        double p = d[i], q = 0;
        for (int l = m; l <= L; l++) {
          int k = base + l, h = 2 * (i + n * (m + ((l - m) & 1)));
          double y = std::ldexp(p, e[i]);
          out[2 * k] += y * f[h];
          out[2 * k + 1] += y * f[h + 1];
          if (l < L) {
            double next = a[k + 1] * z[j] * p - b[k + 1] * q;
            q = p;
            p = next;
          }
        }
        j++;
      }
    }
  }
}

#if __has_include(<fftw3.h>)
#include <complex>
#include <fftw3.h>
#include <mutex>
#include <vector>
using Complex = std::complex<double>;

// Reuse one real FFT plan per ring length. Serialize FFTW planner operations.
struct Rings {
  std::vector<fftw_plan> plans;
  explicit Rings(int N) : plans(N + 1) {
    std::vector<double> tmp(4 * N);
    std::vector<Complex> freq(2 * N + 1);
    for (int i = 1; i <= N; i++)
      plans[i] = fftw_plan_dft_r2c_1d(
          4 * i, tmp.data(), reinterpret_cast<fftw_complex *>(freq.data()),
          FFTW_ESTIMATE | FFTW_UNALIGNED);
  }
  ~Rings() {
    for (auto plan : plans)
      if (plan)
        fftw_destroy_plan(plan);
  }
};
static std::mutex planning;
extern "C" Rings *create_rings(int N) {
  std::lock_guard<std::mutex> guard(planning);
  return new Rings(N);
}
extern "C" void free_rings(Rings *r) {
  std::lock_guard<std::mutex> guard(planning);
  delete r;
}
static Complex mode(Complex *f, int m, int n) {
  int k = m % n;
  return k <= n / 2 ? f[k] : std::conj(f[n - k]);
}
extern "C" void fold(Rings *r, int N, int L, double *x, const long long *start,
                     const Complex *phase, Complex *out) {
  int count = 2 * N;
#pragma omp parallel
  {
    std::vector<Complex> north(count + 1), south(count + 1);
#pragma omp for schedule(static)
    for (int j = 0; j < count; j++) {
      int k = std::min(j + 1, N), other = 2 * count - 2 - j;
      fftw_execute_dft_r2c(r->plans[k], x + start[j],
                           reinterpret_cast<fftw_complex *>(north.data()));
      if (j != other)
        fftw_execute_dft_r2c(r->plans[k], x + start[other],
                             reinterpret_cast<fftw_complex *>(south.data()));
      for (int m = 0; m <= L; m++) {
        auto rot = phase[m * (2 * count - 1) + j];
        Complex a = mode(north.data(), m, 4 * k) * rot;
        Complex b = j == other ? Complex{} : mode(south.data(), m, 4 * k) * rot;
        out[2 * m * count + j] = a + b;
        out[(2 * m + 1) * count + j] = a - b;
      }
    }
  }
}
#endif
