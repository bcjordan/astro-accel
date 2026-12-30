#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <vector>
using D = const double *;
using I = const int *;
// A private true-energy x 32 panel fits in L2 on most server CPUs.
// Each coefficient is broadcast once to eight independent AVX accumulators.
extern "C" void fold(int ne, int nc, int np, int nm, I ptr, I idx, D val,
                     D atten, D base, double *out) {
#pragma omp parallel
  {
    std::vector<double> panel(ne * 32);
#pragma omp for schedule(static)
    for (int first = 0; first < nm; first += 32) {
      int width = std::min(nm - first, 32);
      for (int e = 0; e < ne; e++)
        for (int j = 0; j < width; j++) {
          int i = first + j;
          panel[e * 32 + j] =
              atten[e * (nm / np) + i / np] * base[e * np + i % np];
        }
      for (int c = 0; c < nc; c++) {
        __m256d acc[8] = {};
        for (int k = ptr[c]; k < ptr[c + 1]; k++) {
          __m256d v = _mm256_set1_pd(val[k]);
          const double *x = panel.data() + 32 * idx[k];
#pragma GCC unroll 8
          for (int z = 0; z < 8; z++)
            acc[z] = _mm256_fmadd_pd(v, _mm256_loadu_pd(x + 4 * z), acc[z]);
        }
        alignas(32) double tmp[32];
        for (int z = 0; z < 8; z++)
          _mm256_store_pd(tmp + 4 * z, acc[z]);
        std::copy_n(tmp, width, out + c * nm + first);
      }
    }
  }
}
#include "score.h"
// mode 0 is fixed amplitude, 1 profiles Cash, 2 also evaluates W.
extern "C" void score(int nc, int nm, int ns, int mode, D src, D on, D off,
                      D alpha, D total, double *out) {
#pragma omp parallel for collapse(2) schedule(static)
  for (int s = 0; s < ns; s++)
    for (int first = 0; first < nm; first += 16) {
      int width = std::min(16, nm - first);
      double sums[16] = {}, norm[16], C[16] = {}, W[16] = {};
      if (mode)
        for (int c = 0; c < nc; c++)
          for (int j = 0; j < width; j++)
            sums[j] += src[c * nm + first + j];
      for (int j = 0; j < width; j++)
        norm[j] = !mode ? 1 : (sums[j] > 0 ? total[s] / sums[j] : 0);
      for (int c = 0; c < nc; c++) {
        double n = on[s * nc + c];
        for (int j = 0; j < width; j++) {
          double m = norm[j] * src[c * nm + first + j];
          C[j] += cash(n, m);
          if (mode == 2)
            W[j] += wstat(n, off[c], alpha[c], m);
        }
      }
      for (int j = 0; j < width; j++) {
        int i = s * nm + first + j;
        out[i] = C[j];
        out[ns * nm + i] = W[j];
        out[2 * ns * nm + i] = norm[j];
      }
    }
}
