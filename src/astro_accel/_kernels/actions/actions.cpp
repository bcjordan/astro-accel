#include "actions.hpp"
#include <math.h>
extern "C" int batch(int m, const double *q, double *out, const double *w,
                     int n, int threads) {
#pragma omp parallel for num_threads(threads) schedule(dynamic, 64)
  for (int i = 0; i < m; i++)
    one(q + 6 * i, out + 3 * i, w, n);
  return 0;
}
