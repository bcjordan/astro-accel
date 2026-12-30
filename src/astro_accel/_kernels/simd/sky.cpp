// Based on v3 sky.cpp. Private sliding tree per horizontal stripe.
// Four-level radix tree. Max bin occupancy 1600, even on a flat field.
struct Tree {
  uint16_t a[16]{}, b[256]{}, c[4096]{}, d[65536]{};
  template <int delta> inline void change(int16_t pixel) {
    unsigned x = int(pixel) + 32768;
    a[x >> 12] += delta;
    b[x >> 8] += delta;
    c[x >> 4] += delta;
    d[x] += delta;
  }
  static inline unsigned descend(const uint16_t *p, unsigned base, int &k) {
    unsigned j = base * 16;
#if SIMD
    // Inclusive scan of all 16 child counts. Occupancy never exceeds 1600.
    auto v = _mm256_loadu_si256((const __m256i *)(p + j));
    const auto idx = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                                      13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                                      23, 24, 25, 26, 27, 28, 29, 30, 31);
#if SIMD == 5
    for (int bytes = 2; bytes <= 16; bytes *= 2)
      v = _mm256_add_epi16(v, _mm256_maskz_permutexvar_epi8(
                                  0xffffffffu << bytes,
                                  _mm256_sub_epi8(idx, _mm256_set1_epi8(bytes)),
                                  v));
#else
    const auto lane = _mm256_and_si256(idx, _mm256_set1_epi8(15));
    for (int bytes = 2; bytes <= 8; bytes *= 2)
      v = _mm256_add_epi16(
          v, _mm256_shuffle_epi8(
                 v, _mm256_sub_epi8(lane, _mm256_set1_epi8(bytes))));
    auto carry = _mm256_shuffle_epi8(_mm256_permute2x128_si256(v, v, 8),
                                     _mm256_set1_epi16(0x0f0e));
    v = _mm256_add_epi16(v, carry);
#endif
    unsigned mask =
        _mm256_movemask_epi8(_mm256_cmpgt_epi16(v, _mm256_set1_epi16(k)));
    int bin = __builtin_ctz(mask) / 2;
    alignas(32) uint16_t prefix[16];
    _mm256_store_si256((__m256i *)prefix, v);
    if (bin)
      k -= prefix[bin - 1];
    j += bin;
#else
    while (k >= p[j])
      k -= p[j++];
#endif
    return j;
  }
  int select(int k) const {
    unsigned j = descend(a, 0, k);
    j = descend(b, j, k);
    j = descend(c, j, k);
    return int(descend(d, j, k)) - 32768;
  }
};

void sky(const int16_t *im, int h, int w, int16_t *q, double *z,
         uint8_t *flag) {
  if (h < 41 || w < 41)
    return;

  const int n = (w - 40) * (h - 40);
#pragma omp parallel
  {
    int first = (h - 40) * omp_get_thread_num() / omp_get_num_threads();
    int last = (h - 40) * (omp_get_thread_num() + 1) / omp_get_num_threads();
    auto t = std::make_unique<Tree>();
    for (int y = first; y < last; y++) {
      const int dir = (y & 1) ? -1 : 1;
      int x = dir > 0 ? 0 : w - 41;
      const auto *p = im + y * w + x;
      if (y == first) {
        for (int j = 0; j < 41; j++)
          for (int i = 0; i < 41; i++)
            if (j < 16 || j > 24 || i < 16 || i > 24)
              t->change<1>(p[j * w + i]);
      } else {
        for (int i = 0; i < 41; i++) {
          t->change<-1>(p[i - w]);
          t->change<1>(p[i + 40 * w]);
        }
        for (int i = 16; i <= 24; i++) {
          t->change<1>(p[i + 15 * w]);
          t->change<-1>(p[i + 24 * w]);
        }
      }
      for (;;) {
        int k = y * (w - 40) + x;
        int lo = t->select(400), med = t->select(800), hi = t->select(1200);
        q[k] = lo;
        q[n + k] = med;
        q[2 * n + k] = hi;
        z[k] =
            (p[20 * w + 20] - med) * 1.3489795003921634 / std::max(1, hi - lo);
        flag[k] = z[k] >= 5.;
        x += dir;
        if (x < 0 || x > w - 41)
          break;
        const int left = dir > 0 ? 0 : 40, right = dir > 0 ? 41 : -1;
        for (int j = 0; j < 41; j++) {
          t->change<-1>(p[j * w + left]);
          t->change<1>(p[j * w + right]);
        }
        for (int j = 16; j <= 24; j++) {
          t->change<1>(p[j * w + left + 16 * dir]);
          t->change<-1>(p[j * w + right - 16 * dir]);
        }
        p += dir;
      }
    }
  }
}
