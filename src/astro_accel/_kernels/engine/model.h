#ifdef __CUDACC__
#define FN __device__ inline
#else
#include <cmath>
using namespace std;
#define FN inline
#endif
// Packed constants: 7 sets of (24 GL nodes + endpoint) x 5,
// then seven z, twelve (index, type), 12 data, 144 Cholesky, 10 bounds, scale.
enum {
  N = 24,
  J = 7,
  Z = 875,
  ROW = 882,
  Y = 906,
  L = 918,
  B = 1062,
  SCALE = 1072
};
template <class T> FN bool valid(const T *p, const T *d) {
  for (int i = 0; i < 5; i++)
    if (!(p[i] >= d[B + i] && p[i] <= d[B + 5 + i]))
      return false;
  return true;
}
template <class T> FN T node(const T *p, const T *a) {
  T e = p[0] * a[0] + p[1] * a[1] +
        (T(1) - p[0] - p[1]) * exp((T(1) + p[2] + p[3]) * a[2] - p[3] * a[3]);
  return e > 0 ? a[4] / sqrt(e) : T(NAN);
}
template <class T>
FN T finish(const T *p, const T *d, const T *integral, const T *end) {
  T dm[J], dh[J], r[12], sum = 0, k = p[1], h = sqrt(abs(k));
  for (int j = 0; j < J; j++) {
    T v = integral[j];
    dm[j] = d[SCALE] * (k == 0 ? v : (k > 0 ? sinh(h * v) : sin(h * v)) / h);
    dh[j] = d[SCALE] * end[j];
  }
  for (int i = 0; i < 12; i++) {
    int j = int(d[ROW + 2 * i]), t = int(d[ROW + 2 * i + 1]);
    T v = (t == 0   ? dm[j]
           : t == 1 ? dh[j]
                    : cbrt(d[Z + j] * dm[j] * dm[j] * dh[j])) -
          d[Y + i];
    for (int a = 0; a < i; a++)
      v -= d[L + 12 * i + a] * r[a];
    r[i] = v / d[L + 13 * i];
    sum += r[i] * r[i];
  }
  return isfinite(sum) ? T(-.5) * sum : T(-INFINITY);
}
template <class T> FN T eval1(const T *p, const T *d, bool prior = true) {
  if (prior && !valid(p, d))
    return -INFINITY;
  T v[J] = {}, e[J];
  for (int j = 0; j < J; j++) {
    const T *a = d + j * 125;
    for (int n = 0; n < N; n++)
      v[j] += node(p, a + n * 5);
    e[j] = node(p, a + 120);
  }
  return finish(p, d, v, e);
}
