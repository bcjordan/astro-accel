#include <cmath>
#include <immintrin.h>
#include <limits>

// MIN(a,b) selects its second argument when equal or unordered. Passing the
// incumbent second therefore implements exactly "if (candidate < best)".
struct F32 {
  using V = __m256;
  static V fill(float x) { return _mm256_set1_ps(x); }
  static V update(const float *x, V c, V best) {
    return _mm256_min_ps(_mm256_add_ps(_mm256_loadu_ps(x), c), best);
  }
  static void store(float *x, V v) { _mm256_storeu_ps(x, v); }
};
struct F64 {
  using V = __m256d;
  static V fill(double x) { return _mm256_set1_pd(x); }
  static V update(const double *x, V c, V best) {
    return _mm256_min_pd(_mm256_add_pd(_mm256_loadu_pd(x), c), best);
  }
  static void store(double *x, V v) { _mm256_storeu_pd(x, v); }
};

template <class T, class Simd>
void apply(const T *src, const int *offset, const T *cost, int count, int h,
           int w, int stride, int safe_width, T *dst, int threads) {
  constexpr int lanes = 32 / sizeof(T);
  constexpr T inf = std::numeric_limits<T>::infinity();
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int y = 0; y < h; ++y) {
    const T *in = src + y * stride;
    T *out = dst + y * w;
    int x = 0;
    if (!safe_width) {
      for (; x <= w - lanes * 4; x += lanes * 4) {
        auto a = Simd::fill(inf), b = a, c = a, d = a;
        for (int k = 0; k < count; ++k) {
          const T *p = in + x + offset[k];
          auto v = Simd::fill(cost[k]);
          a = Simd::update(p, v, a);
          b = Simd::update(p + lanes, v, b);
          c = Simd::update(p + 2 * lanes, v, c);
          d = Simd::update(p + 3 * lanes, v, d);
        }
        Simd::store(out + x, a);
        Simd::store(out + x + lanes, b);
        Simd::store(out + x + 2 * lanes, c);
        Simd::store(out + x + 3 * lanes, d);
      }
    }
    for (; x < w; ++x) {
      T best = inf;
      for (int k = 0; k < count; ++k) {
        T v = in[x + offset[k]] + cost[k];
        if (v < best || (safe_width && std::isnan(v)))
          best = v;
        if (safe_width && std::isnan(best) && (k + 1) % safe_width == 0)
          break;
      }
      out[x] = best;
    }
  }
}
#define ENTRY(name, T, S)                                                      \
  extern "C" void name(const T *a, const int *off, const T *c, int n, int h,   \
                       int w, int pitch, int safe, T *dst, int threads) {      \
    apply<T, S>(a, off, c, n, h, w, pitch, safe, dst, threads);                \
  }
ENTRY(rolling_f32, float, F32)
ENTRY(rolling_f64, double, F64)
