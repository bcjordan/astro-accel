#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <vector>

// Column counts are at most 255, window counts at most 255^2.
struct alignas(32) Histogram {
  uint16_t bins[272]{};
  inline void update(int value, int delta) {
    bins[value] += delta;
    bins[256 + (value >> 4)] += delta;
  }
  inline void slide(const Histogram &enter, const Histogram &leave) {
    for (int i = 0; i < 272; i += 16) {
      auto read = [i](const Histogram &h) {
        return _mm256_load_si256(reinterpret_cast<const __m256i *>(h.bins + i));
      };
      auto v = _mm256_add_epi16(_mm256_sub_epi16(read(*this), read(leave)),
                                read(enter));
      _mm256_store_si256(reinterpret_cast<__m256i *>(bins + i), v);
    }
  }
  inline uint8_t select(int k) const {
    int group = 0;
    while (k >= bins[256 + group])
      k -= bins[256 + group++];
    int value = group << 4;
    while (k >= bins[value])
      k -= bins[value++];
    return static_cast<uint8_t>(value);
  }
};

extern "C" void median_u8(const uint8_t *src, int h, int w, int size,
                          uint8_t *dst, int threads) {
  const int pitch = w + size - 1, rank = size * size / 2;
  constexpr int tile = 160;
  const Histogram empty;
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int x0 = 0; x0 < w; x0 += tile) {
    const int width = std::min(tile, w - x0), count = width + size - 1;
    std::vector<Histogram> cols(count);
    for (int j = 0; j < size; ++j)
      for (int x = 0; x < count; ++x)
        cols[x].update(src[j * pitch + x0 + x], 1);
    for (int y = 0; y < h; ++y) {
      if (y) {
        const auto *old = src + (y - 1) * pitch + x0;
        const auto *fresh = old + size * pitch;
        for (int x = 0; x < count; ++x) {
          cols[x].update(old[x], -1);
          cols[x].update(fresh[x], 1);
        }
      }
      Histogram window;
      for (int x = 0; x < size; ++x)
        window.slide(cols[x], empty);
      auto *row = dst + y * w + x0;
      row[0] = window.select(rank);
      for (int x = 1; x < width; ++x) {
        window.slide(cols[x + size - 1], cols[x - 1]);
        row[x] = window.select(rank);
      }
    }
  }
}
