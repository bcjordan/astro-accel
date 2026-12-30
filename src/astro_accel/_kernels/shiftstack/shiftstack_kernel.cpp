#include <algorithm>
#include <cmath>
static inline double sample(const double *p, int w, double a, double b) {
  return p[0] * (1 - b) * (1 - a) + p[1] * (1 - b) * a + p[w] * b * (1 - a) +
         p[w + 1] * b * a;
}
template <int B>
void run(const double *planes, const double *offsets, double *out, int nv,
         int nt, int h, int w, int threads) {
  const long n = long(h) * w, total = n * nv;
#pragma omp parallel for collapse(3) num_threads(threads) schedule(static)
  for (int v = 0; v < nv; v++)
    for (int ty = 0; ty < h; ty += 8)
      for (int tx = 0; tx < w; tx += B) {
        for (int y = ty; y < std::min(h, ty + 8); y++) {
          double s[B] = {}, f[B] = {}, best[B] = {}, drop[B] = {}, cnt[B] = {};
          int len = std::min(B, w - tx);
          for (int t = 0; t < nt; t++) {
            const double *d = offsets + 2 * (v * nt + t);
            double yy = y + d[1];
            if (yy < 0 || yy > h - 1)
              continue;
            int j = std::min(int(yy), h - 2);
            double b = yy - j;
            const double *p = planes + 2 * t * n + j * w;
            // Common interior path has contiguous taps across all SIMD lanes.
            int base = int(std::floor(tx + d[0]));
            if (base >= 0 && base + len < w &&
                int(std::floor(tx + len - 1 + d[0])) == base + len - 1 &&
                (d[0] == std::floor(d[0]) ||
                 std::abs(d[0] - std::round(d[0])) > w * 3e-16)) {
#pragma omp simd
              for (int k = 0; k < len; k++) {
                double a = (tx + k + d[0]) - (base + k);
                double u = sample(p + base + k, w, a, b),
                       z = sample(p + n + base + k, w, a, b);
                s[k] += u;
                f[k] += z;
                cnt[k] += z > 0;
                drop[k] = u > best[k] ? z : drop[k];
                best[k] = u > best[k] ? u : best[k];
              }
            } else
              for (int k = 0; k < len; k++) {
                double x = tx + k + d[0];
                if (x < 0 || x > w - 1)
                  continue;
                int i = std::min(int(x), w - 2);
                double u = sample(p + i, w, x - i, b),
                       z = sample(p + n + i, w, x - i, b);
                s[k] += u;
                f[k] += z;
                cnt[k] += z > 0;
                if (u > best[k]) {
                  best[k] = u;
                  drop[k] = z;
                }
              }
          }
          for (int k = 0; k < len; k++) {
            long i = v * n + y * w + tx + k;
            out[i] = f[k] > 0 ? s[k] / sqrt(f[k]) : 0;
            out[i + total] =
                f[k] > drop[k] ? (s[k] - best[k]) / sqrt(f[k] - drop[k]) : 0;
            out[i + 2 * total] = cnt[k];
          }
        }
      }
}
extern "C" void stack(const double *p, const double *d, double *o, int v, int t,
                      int h, int w, int threads, int tile) {
  (tile ? run<64> : run<1>)(p, d, o, v, t, h, w, threads);
}
