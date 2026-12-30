#include <immintrin.h>
using V = __m256d;
inline V bcast(double v) { return _mm256_set1_pd(v); }
inline V load(const double *p) { return _mm256_loadu_pd(p); }
inline void store(double *p, V v) { _mm256_storeu_pd(p, v); }
extern "C" V _ZGVdN4v_log(V), _ZGVdN4v_expm1(V), _ZGVdN4v_sin(V);
#define DEVICE inline
#define expm1v _ZGVdN4v_expm1
#define logv _ZGVdN4v_log
#define sinv _ZGVdN4v_sin
#include "filter.h"
template <int P, int K>
void parallel(int n, int m, int count, const double *x, const double *bank,
              const double *tab, double *out, double *pred) {
#pragma omp parallel for collapse(2) schedule(static)
  for (int c = 0; c < count; c++)
    for (int j = 0; j < m; j += 4)
      scan<P, K>(n, m, c, j, x, bank, tab, out, pred);
}
extern "C" int run(int p, int k, int n, int m, int count, const double *x,
                   const double *bank, const double *tab, double *out,
                   double *pred) {
#define RUN(P, K)                                                              \
  if (p == P && k == K) {                                                      \
    parallel<P, K>(n, m, count, x, bank, tab, out, pred);                      \
    return 0;                                                                  \
  }
  RUN(1, 0)
  RUN(2, 0) RUN(2, 1) RUN(3, 0) RUN(3, 1) RUN(4, 0) RUN(4, 1) RUN(4, 2)
      RUN(2, -1) RUN(3, -1) RUN(4, -1) return 1;
}
