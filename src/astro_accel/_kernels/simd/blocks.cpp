// libmvec screens candidates only. Rescore the winner with scalar libm.
// Ambiguous vector maxima trigger a complete scalar prefix scan.
#if SIMD == 5
extern "C" __m512d _ZGVeN8v_log(__m512d);
#elif SIMD == 2
extern "C" __m256d _ZGVdN4v_log(__m256d);
#endif
void blocks(int rows, int pitch, const double *count, const double *width,
            const double *prior, const int *size, double *dp, int *prev) {
#pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; r++) {
    int s = r * pitch;
    for (int k = 1; k <= size[r]; k++) {
      auto exact = [&](int j) {
        double n = count[s + k] - count[s + j],
               w = std::max(1e-6, width[s + k] - width[s + j]);
        return dp[s + j] + n * (std::log(std::max(1., n) / w) - 1) - prior[r];
      };
      double top = -INFINITY;
      int arg = 0, j = 0;
#if SIMD
#if SIMD == 5
#define OP(x) _mm512_##x##_pd
      using Vec = __m512d;
#else
#define OP(x) _mm256_##x##_pd
      using Vec = __m256d;
#endif
      constexpr int V = sizeof(Vec) / 8;
      Vec best = OP(set1)(-INFINITY), ids = OP(set1)(0), lane, second = best;
      for (int l = 0; l < V; l++)
        lane[l] = l;
      for (; j + V <= k; j += V) {
        Vec n = OP(set1)(count[s + k]) - OP(loadu)(count + s + j);
        Vec w = OP(max)(OP(set1)(1.e-6),
                        OP(set1)(width[s + k]) - OP(loadu)(width + s + j));
        Vec ratios = OP(max)(OP(set1)(1), n) / w, logs;
#if SIMD == 5
        logs = _ZGVeN8v_log(ratios);
#else
        logs = _ZGVdN4v_log(ratios);
#endif
        Vec score = OP(loadu)(dp + s + j) + n * (logs - OP(set1)(1)) -
                    OP(set1)(prior[r]);
#if SIMD == 5
        ids = _mm512_mask_mov_pd(
            ids, _mm512_cmp_pd_mask(score, best, _CMP_GT_OQ), lane);
#else
        ids =
            _mm256_blendv_pd(ids, lane, _mm256_cmp_pd(score, best, _CMP_GT_OQ));
#endif
        second = OP(max)(second, OP(min)(best, score));
        best = OP(max)(score, best);
        lane += OP(set1)(V);
      }
      if (j) {
        double runner = -INFINITY;
        for (int l = 0; l < V; l++) {
          runner = std::max({runner, second[l], std::min(top, best[l])});
          if (best[l] > top) {
            top = best[l];
            arg = int(ids[l]);
          }
        }
        // Wide safety band for libm differences and cancellation in fits.
        if (!std::isfinite(top) ||
            top - runner <= 1e-9 * (1 + count[s + k] + std::abs(top))) {
          j = 0;
          arg = 0;
          top = -INFINITY;
        } else
          top = exact(arg);
      }
#undef OP
#endif
      for (; j < k; j++) {
        double val = exact(j);
        if (val > top) {
          arg = j;
          top = val;
        }
      }
      dp[s + k] = top;
      prev[s + k] = arg;
    }
  }
}
