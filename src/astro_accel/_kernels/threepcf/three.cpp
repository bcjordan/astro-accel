#include "kernel.h"
#include <omp.h>
extern "C" int compute(int n, const Point *p, double *out, int nt) {
  Grid g(n, p);
  constexpr int size = 256;
  int blocks = (n + size - 1) / size;
  std::vector<double> sums(size_t(blocks) * S);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int b = 0; b < blocks; ++b) {
    for (int i = b * size; i < std::min(n, (b + 1) * size); ++i)
      primary(i, p, g.mask, g.head.data(), g.next.data(),
              sums.data() + size_t(b) * S, 1);
  }
#pragma omp parallel for num_threads(nt)
  for (int k = 0; k < S; ++k) {
#ifdef WIDE
    long double total = 0;
#else
    double total = 0;
#endif
    for (int b = 0; b < blocks; ++b)
      total += sums[size_t(b) * S + k];
    out[k] = total;
  }
  return 0;
}
