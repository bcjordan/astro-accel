#include "core.h"
#include <vector>
extern "C" unsigned long long solve(int n, const double *x, const double *h,
                                    double *y, const int *g, double r,
                                    double scale, int mask, int cap,
                                    long long *out, int threads) {
  std::vector<int> head(mask + 1, -1), next(n);
  unsigned long long count = 0;
#pragma omp parallel for num_threads(threads)
  for (int i = 0; i < n; i++)
    if (x)
      project(x + 14 * i, h, y + 4 * i);
  for (int i = 0; i < n; i++) {
    int c[4];
    for (int j = 0; j < 4; j++)
      c[j] = cell(y[4 * i + j] * scale);
    int bucket = hash4(c, g[i], mask);
    next[i] = head[bucket];
    head[bucket] = i;
  }
#pragma omp parallel for num_threads(threads)
  for (int i = 0; i < n; i++)
    query(i, n, y, g, r, scale, mask, head.data(), next.data(), cap, out,
          &count);
  return count;
}
