// Layout [channel][block * m + slope][offset + m - 1].
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

extern "C" void filter_rows(int n, const double *in, const double *taps,
                            double *out) {
#pragma omp parallel for schedule(static)
  for (int r = 0; r < 2 * n; r++) {
    auto dst = out + r * n;
    auto src = in + r * n;
    std::fill_n(dst, n, 0.);
    for (int t = -4; t <= 4; t++) {
      const double p = taps[(r >= n) * 9 + 4 + t];
#pragma omp simd
      for (int j = std::max(0, -t); j < n - std::max(t, 0); ++j)
        dst[j] += p * src[j + t];
    }
  }
}

extern "C" void combine(int n, int m, const double *in, double *out) {
  const int h = m / 2, w = n + h - 1, W = w + h;
#pragma omp parallel for schedule(static)
  for (int r = 0; r < 2 * n; r++) {
    const int s = r % m, z = (s + 1) / 2, gap = h - z;
    auto a = in + (r - s + s / 2) * w, b = a + h * w;
    auto dst = out + r * W;
    // Clip each child separately. The first 'gap' entries are padding.
    std::fill_n(dst, gap, 0.);
    std::copy_n(b, z, dst + gap);
    int j = 0;
    for (; j + 4 <= w - z; j += 4) {
      const auto l = _mm256_loadu_pd(a + j), rr = _mm256_loadu_pd(b + z + j);
      _mm256_storeu_pd(dst + h + j, _mm256_add_pd(l, rr));
    }
    for (; j < w - z; j++)
      dst[h + j] = a[j] + b[j + z];
    std::copy_n(a + w - z, z, dst + W - z);
  }
}

extern "C" void normalize(int count, const double *in, double *out) {
#pragma omp parallel for simd schedule(static)
  for (int i = 0; i < count; i++) {
    double v = in[i + count];
    out[i] = v > 0 ? in[i] / std::sqrt(v) : 0.;
  }
}

// Independent cubic baseline. Digit expansion yields each sample coordinate
// directly, with no sub-line sums. One contiguous vector add per major row.
extern "C" void direct(int n, const double *in, double *out, int threads) {
  const int W = 2 * n - 1;
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int r = 0; r < 2 * n; r++) {
    int s = r % n;
    auto row = out + r * W;
    std::fill_n(row, W, 0.);
    for (int i = 0; i < n; i++) {
      int delta = 0;
      for (int bit = n / 2, t = s; bit; bit >>= 1, t >>= 1)
        if (i & bit)
          delta += (t + 1) / 2;
      auto src = in + ((r / n) * n + i) * n;
      auto dst = row + n - 1 - delta;
#pragma omp simd
      for (int j = 0; j < n; j++)
        dst[j] += src[j];
    }
  }
}
