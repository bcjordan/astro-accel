#include <cstdint>
#include <immintrin.h>

static inline void clear(float *counts) {
  for (int j = 0; j < 65536; j += 8)
    _mm256_store_ps(counts + j, _mm256_setzero_ps());
}
static inline double weight(const double *axis, int i) {
  return i == int(axis[0]) ? axis[2] : i + 1 == int(axis[1]) ? axis[3] : 1.;
}

template <class T, int bias>
void mode(const T *data, const uint8_t *mask, int masked, const double *xs,
          const double *ys, int w, int oh, int ow, int nodata, int tie,
          int *dst, int threads) {
#pragma omp parallel num_threads(threads)
  {
    alignas(32) float counts[65536];
    uint16_t touched[1024];
    clear(counts);
#pragma omp for schedule(static)
    for (int y = 0; y < oh; ++y) {
      const double *ay = ys + 4LL * y;
      for (int x = 0; x < ow; ++x) {
        const double *ax = xs + 4LL * x;
        const bool sparse = (ax[1] - ax[0]) * (ay[1] - ay[0]) <= 1024;
        int used = 0, best = -1;
        float high = 0;
        bool found = false;
        for (int j = int(ay[0]); j < int(ay[1]); ++j) {
          double wy = weight(ay, j);
          for (int i = int(ax[0]); i < int(ax[1]); ++i) {
            int pos = j * w + i, value = data[pos];
            if ((masked && !mask[pos]) || value == nodata)
              continue;
            found = true;
            int bin = value + bias;
            if (sparse)
              touched[used++] = static_cast<uint16_t>(bin);
            float score = counts[bin] += float(wy * weight(ax, i));
            if (score > high ||
                (score == high &&
                 ((tie == 1 && value < best) || (tie == 2 && value > best)))) {
              best = value;
              high = score;
            }
          }
        }
        dst[y * ow + x] = found ? best : 65536;
        if (sparse) {
          for (int i = 0; i < used; ++i)
            counts[touched[i]] = 0;
        } else
          clear(counts);
      }
    }
  }
}
#define ENTRY(name, T, bias)                                                   \
  extern "C" void name(const T *a, const uint8_t *mask, int masked,            \
                       const double *xs, const double *ys, int w, int h2,      \
                       int w2, int nd, int tie, int, int *dst, int threads) {  \
    mode<T, bias>(a, mask, masked, xs, ys, w, h2, w2, nd, tie, dst, threads);  \
  }
ENTRY(mode_u16, uint16_t, 0)
ENTRY(mode_i16, int16_t, 32768)
