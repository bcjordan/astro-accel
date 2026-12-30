#include "spin.cu"
#include <immintrin.h>
#include <omp.h>
#include <vector>
extern "C" void spin(const double *v, const int *tiles, int nt, const double *e,
                     int nb, int mode, I *out, int size, int threads) {
  std::vector<I> buf(size * threads);
#pragma omp parallel num_threads(threads)
  {
    I *h = buf.data() + size * omp_get_thread_num();
#pragma omp for schedule(dynamic, 32)
    for (int k = 0; k < nt; k++) {
      const int *r = tiles + 4 * k;
      for (int i = r[0]; i < r[1]; i++) {
        const double *p = v + 16 * i;
        if (mode && p[12] != 0)
          continue;
        int j = mode ? r[2] : std::max(i + 1, r[2]);
        __m256d limit =
            _mm256_set1_pd(e[nb + (mode == 2 ? int(p[15]) * (nb + 1) : 0)]);
        for (; j + 3 < r[3]; j += 4) {
          __m256d d = _mm256_setzero_pd();
          for (int l = 0; l < 3; l++) {
            const double *q = v + 16 * j + l;
            auto x = _mm256_sub_pd(_mm256_set_pd(q[48], q[32], q[16], q[0]),
                                   _mm256_set1_pd(p[l]));
            d = _mm256_add_pd(d, _mm256_mul_pd(x, x));
          }
          int mask = _mm256_movemask_pd(_mm256_cmp_pd(d, limit, _CMP_LT_OQ));
          while (mask) {
            pair_spin(p, v + 16 * (j + __builtin_ctz(mask)), e, nb, mode, h);
            mask &= mask - 1;
          }
        }
        for (; j < r[3]; j++)
          pair_spin(p, v + 16 * j, e, nb, mode, h);
      }
    }
  }
  for (int i = 0; i < size * threads; i++)
    out[i % size] += buf[i];
}
