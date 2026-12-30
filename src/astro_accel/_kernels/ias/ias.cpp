#include "core.h"
extern "C" void run(int n, const double *x, const double *w, double t, double r,
                    double h, double *out) {
#pragma omp parallel for schedule(dynamic, 4)
  for (int j = 0; j < n; j++)
    solve(x + j * 21, w, t, r, h, out + j * 56);
}
