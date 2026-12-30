#include "normal.h"
#include <algorithm>
#include <cmath>
static inline Real all(double x) { return _mm256_set1_pd(x); }
static inline void direct(Real angle, Real &s, Real &c) {
  for (int l = 0; l < 4; l++)
    sincos(angle[l], &s[l], &c[l]);
}

template <int D>
void scan(int nf, int nb, const int *edges, const double *t, const double *inv,
          const double *yw, const double *omega, double lambda, double norm,
          double step, int threads, double *out) {
  constexpr int T = 16;
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int base = 0; base < nf; base += 4 * T) {
    Gram<D> total[T] = {};
    int m = std::min(T, (nf - base + 3) / 4);
    for (int b = 0; b < nb; b++) {
      Gram<D> band[T] = {};
      for (int n = edges[b]; n < edges[b + 1]; n++) {
        Real s = {}, c = {}, sd = {}, cd = {};
        const double a0 = omega[base] * t[n], d = step * t[n];
        if (step) {
          double sa, ca, ss, cc;
          sincos(a0, &sa, &ca);
          sincos(d, &ss, &cc);
          const double s2 = 2 * ss * cc, c2 = cc * cc - ss * ss;
          Real u = {0, ss, s2, ss * c2 + cc * s2},
               v = {1, cc, c2, cc * c2 - ss * s2};
          s = v * sa + u * ca;
          c = v * ca - u * sa;
          sd = all(2 * s2 * c2);
          cd = all(c2 * c2 - s2 * s2);
        }
        for (int j = 0; j < m; j++) {
          Real w = _mm256_loadu_pd(omega + base + 4 * j);
          Real a = w * t[n], sn, cs, s3 = {}, c3 = {};
          if (step) {
            // Correct to each Astropy-rounded omega*t, even on a regular grid.
            Real idx = {0, 1, 2, 3};
            Real eps = _mm256_fnmadd_pd(idx + double(4 * j), all(d), a - a0);
            sn = _mm256_fmadd_pd(c, eps, s);
            cs = _mm256_fnmadd_pd(s, eps, c);
            Real next = _mm256_fmadd_pd(c, sd, s * cd);
            c = _mm256_fnmadd_pd(s, sd, c * cd);
            s = next;
          } else
            direct(a, sn, cs);
          if constexpr (D == 7)
            direct((3. * w) * t[n], s3, c3);
          band[j].add(sn, cs, all(inv[n]), all(yw[n]), s3, c3);
        }
      }
      for (int j = 0; j < m; j++)
        band[j].eliminate(total[j], lambda);
    }
    for (int j = 0; j < m; j++) {
      Real weakest = {};
      _mm256_storeu_pd(out + base + 4 * j, total[j].power(norm, weakest));
      if constexpr (D > 3)
        _mm256_storeu_pd(out + ((nf + 3) & ~3) + base + 4 * j, weakest);
    }
  }
}
extern "C" void scan_cpu(int h, int nf, int nb, const int *edges,
                         const double *t, const double *inv, const double *yw,
                         const double *omega, double lambda, double norm,
                         double step, int threads, double *out) {
  (h == 1   ? scan<3>
   : h == 2 ? scan<5>
            : scan<7>)(nf, nb, edges, t, inv, yw, omega, lambda, norm, step,
                       threads, out);
}
