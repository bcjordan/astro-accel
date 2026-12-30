// Each lane sums at most 256 bytes before widening. 256*255 fits uint16.
void radio(const uint8_t *x, const int *delays, const int *widths,
           const double *scale, double *out, int C, int T, int D, int N,
           int W) {
#pragma omp parallel for schedule(static)
  for (int d = 0; d < D; d++) {
    std::vector<double> prefix(N + 1);
    for (int start = 0; start < N; start += 128) {
      alignas(64) uint32_t tile[128] = {};
      int end = std::min(N - start, 128);
      for (int lo = 0; lo < C; lo += 256) {
        int hi = std::min(C, lo + 256), j = 0;
#if SIMD
#if SIMD == 5
        constexpr int V = 32;
#else
        constexpr int V = 16;
#endif
        for (; j + V <= end; j += V) {
#if SIMD == 5
          auto sum = _mm512_setzero_si512();
          for (int c = lo; c < hi; c++) {
            const auto *p = x + size_t(c) * T + delays[d * C + c] + start + j;
            sum = _mm512_add_epi16(sum, _mm512_cvtepu8_epi16(_mm256_loadu_si256(
                                            (const __m256i *)p)));
          }
          for (int k = 0; k < 2; k++) {
            auto y = k ? _mm512_extracti64x4_epi64(sum, 1)
                       : _mm512_castsi512_si256(sum);
            auto z = tile + j + 16 * k;
            _mm512_store_si512(z, _mm512_add_epi32(_mm512_load_si512(z),
                                                   _mm512_cvtepu16_epi32(y)));
          }
#else
          auto sum = _mm256_setzero_si256();
          for (int c = lo; c < hi; c++) {
            const auto *p = x + size_t(c) * T + delays[d * C + c] + start + j;
            sum = _mm256_add_epi16(
                sum, _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)p)));
          }
          for (int k = 0; k < 2; k++) {
            auto y = k ? _mm256_extracti128_si256(sum, 1)
                       : _mm256_castsi256_si128(sum);
            auto z = (__m256i *)(tile + j + 8 * k);
            _mm256_store_si256(z, _mm256_add_epi32(_mm256_load_si256(z),
                                                   _mm256_cvtepu16_epi32(y)));
          }
#endif
        }
#endif
        for (int c = lo; c < hi; c++) {
          auto p = x + size_t(c) * T + delays[d * C + c] + start;
          for (int k = j; k < end; k++)
            tile[k] += p[k];
        }
      }
      for (int i = 0; i < end; i++)
        prefix[start + i + 1] = prefix[start + i] + tile[i];
    }
    for (int w = 0; w < W; w++) {
      int b = widths[w], len = N - b + 1;
      auto dst = out + (size_t(d) * W + w) * N;
      for (int i = 0; i < len; i++)
        dst[i] = (prefix[i + b] - prefix[i]) * scale[w];
      std::fill(dst + len, dst + N, 0.);
    }
  }
}
