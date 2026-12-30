// Stage definitions and the pruned Batcher generator derive from v3 lacosmic.
#define FN inline
#include "cosmic.h"
#if SIMD
#if SIMD == 5
using T = __m512d;
#define PD(x) _mm512_##x##_pd
#else
using T = __m256d;
#define PD(x) _mm256_##x##_pd
#endif
#define EX(i, j)                                                               \
  {                                                                            \
    T lo = PD(min)(a[i], a[j]);                                                \
    a[j] = PD(max)(a[i], a[j]);                                                \
    a[i] = lo;                                                                 \
  }
#include "net.h"
#undef EX
constexpr int lanes = sizeof(T) / 8;
#else
constexpr int lanes = 1;
#endif
template <int K> void median(double *src, double *dst, int w, int h) {
  constexpr int R = K / 2;
#pragma omp parallel for collapse(2) schedule(static)
  for (int y0 = 0; y0 < h; y0 += 16)
    for (int x0 = 0; x0 < w; x0 += 128)
      for (int y = y0; y < std::min(h, y0 + 16); y++)
        for (int x = x0; x < std::min(w, x0 + 128); x += lanes) {
#if SIMD
          T v[K * K];
          for (int j = -R; j <= R; j++) {
            auto p = src + w * clampi(y + j, h);
            for (int k = -R; k <= R; k++) {
              int z = x + k;
              T &val = v[(j + R) * K + k + R];
              if (z >= 0 && z + lanes <= w)
                val = PD(loadu)(p + z);
              else
                for (int l = 0; l < lanes; l++)
                  val[l] = p[clampi(z + l, w)];
            }
          }
          T r = K == 3 ? med3(v) : K == 5 ? med5(v) : med7(v);
          if (x + lanes <= w)
            PD(storeu)(dst + y * w + x, r);
          else
            for (int k = 0; k < w - x; k++)
              dst[y * w + x + k] = r[k];
#else
          double v[K * K];
          int count = 0;
          for (int j = -R; j <= R; j++)
            for (int k = -R; k <= R; k++)
              v[count++] = src[w * clampi(y + j, h) + clampi(x + k, w)];
          std::nth_element(v, v + K * K / 2, v + count);
          dst[y * w + x] = v[K * K / 2];
#endif
        }
}
void pass(int op, PARAMS) {
#pragma omp parallel for schedule(static)
  for (int y = 0; y < h; y++) {
    int i = y * w, end = i + w;
#if SIMD
    if (op == 1)
      for (; i + lanes <= end; i += lanes) {
        T q = PD(loadu)(s + i) - PD(loadu)(b + i);
        PD(storeu)(b + i, q);
        T noise = PD(sqrt)(PD(max)(PD(loadu)(m + i), PD(set1)(.00001)) +
                           PD(set1)(25));
        T ratio = q / PD(max)((PD(loadu)(f + i) - PD(loadu)(g + i)) / noise,
                              PD(set1)(.01));
#if SIMD == 5
        auto a0 = _mm512_maskz_set1_epi32(
            _mm512_cmp_pd_mask(PD(loadu)(a + i), PD(set1)(65000), _CMP_LT_OQ),
            -1);
        auto a1 = _mm512_maskz_set1_epi32(
            _mm512_cmp_pd_mask(q, PD(set1)(4.5), _CMP_GT_OQ), -1);
        auto a2 = _mm512_maskz_set1_epi32(
            _mm512_cmp_pd_mask(ratio, PD(set1)(5), _CMP_GT_OQ), -1);
        _mm512_mask_cvtepi32_storeu_epi8(
            seed + i, 255, _mm512_ternarylogic_epi32(a0, a1, a2, 0x80));
#else
        int bits = _mm256_movemask_pd(_mm256_and_pd(
            _mm256_cmp_pd(PD(loadu)(a + i), PD(set1)(65000), _CMP_LT_OQ),
            _mm256_and_pd(_mm256_cmp_pd(q, PD(set1)(4.5), _CMP_GT_OQ),
                          _mm256_cmp_pd(ratio, PD(set1)(5), _CMP_GT_OQ))));
        for (int l = 0; l < lanes; l++)
          seed[i + l] = (bits >> l) & 1;
#endif
      }
#endif
    for (; i < end; i++)
      stage(op, i, ARGS);
  }
}
#define MED(K, X, Y) median<K>(X, Y, w, h)
#define PASS(OP) pass(OP, ARGS)
int cosmic(PARAMS) { ITERATE return 0; }
#undef MED
#undef PASS
#undef ITERATE
#undef ARGS
#undef PARAMS
#undef FN
#undef PD
