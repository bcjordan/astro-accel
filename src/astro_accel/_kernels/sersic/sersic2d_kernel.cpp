#include <algorithm>
extern "C" void convolution(const double *a, const double *psf, double *out) {
  // Pixel-major eight-channel AVX2, same accumulation order as convolve2d
  for (int y = 0; y < 25; y++)
    for (int x = 0; x < 25; x++) {
      double acc[8] = {};
      for (int j = std::max(0, y - 22); j <= std::min(4, y + 2); j++)
        for (int i = std::max(0, x - 22); i <= std::min(4, x + 2); i++) {
          const double *v = a + 8 * ((y + 2 - j) * 25 + x + 2 - i);
#pragma omp simd
          for (int l = 0; l < 8; l++)
            acc[l] += psf[5 * j + i] * v[l];
        }
      std::copy(acc, acc + 8, out + 8 * (25 * y + x));
    }
}
