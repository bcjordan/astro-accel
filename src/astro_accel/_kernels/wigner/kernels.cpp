#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
// t[r]=binom(2r,r)/4^r. With k=a-b+2r and g=a+r,
// the squared symbol is t[r] t[a-b+r] t[b-r] / ((2g+1)t[g]).
extern "C" void master(int n, const double *w, double *out, int threads) {
  vector<double> t(2 * n, 1), inv(2 * n), v(2 * n);
  for (int i = 1; i < 2 * n; i++)
    t[i] = t[i - 1] * (2 * i - 1) / (2 * i);
  for (int i = 0; i < 2 * n - 1; i++) {
    inv[i] = 1 / ((2 * i + 1) * t[i]);
    v[i] = w[i] * (2 * i + 1) / (4 * M_PI);
  }
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads)
  for (int a = 0; a < n; a++)
    for (int b = 0; b <= a; b++) {
      double sum = 0;
#pragma omp simd reduction(+ : sum)
      for (int r = 0; r <= b; r++)
        sum += v[a - b + 2 * r] * t[r] * t[a - b + r] * t[b - r] * inv[a + r];
      out[a * n + b] = sum * (2 * b + 1);
      out[b * n + a] = sum * (2 * a + 1);
    }
}
// Cyclic order (j,a,b; z,x,y). Match adjacent values near the
// midpoint of the classical transverse-vector interval in J^2.
template <class T>
void sequence(int a, int b, int x, int y, double *out, bool scale) {
  int z = -x - y, lo = max(abs(a - b), abs(z)), hi = a + b;
  T aa = T(a) * (a + 1), bb = T(b) * (b + 1);
  auto A = [&](int j) {
    return sqrt(T(j - abs(a - b)) * (j + abs(a - b)) * T(hi + 1 - j) *
                (hi + 1 + j) * T(j - abs(z)) * (j + abs(z)));
  };
  auto B = [&](int j) {
    return (2 * j + T(1)) * ((aa - bb) * z - T(j) * (j + 1) * (y - x));
  };
  T phase = (a - b - z) % 2 ? -1 : 1;
  if (lo == hi) {
    out[0] = phase / sqrt(T(2 * hi + 1));
    return;
  }
  int mid = clamp(int(sqrt(max(T(0), aa + bb + 2 * T(x) * y) + T(.25)) - .5),
                  lo, hi - 1);
  vector<T> f(hi + 2), g(hi + 2);
  f[lo] = 1;
  g[hi] = phase;
  T lim = sizeof(T) == 4 ? T(1e12) : T(1e120);
  for (int j = lo; j <= mid; j++) {
    f[j + 1] = j == 0
                   ? T(x) / sqrt(aa)
                   : (B(j) * f[j] - (j + 1) * A(j) * (j == lo ? 0 : f[j - 1])) /
                         (j * A(j + 1));
    if (scale && abs(f[j + 1]) > lim)
      for (int k = lo; k <= j + 1; k++)
        f[k] /= lim;
  }
  for (int j = hi; j > mid; j--) {
    g[j - 1] = (B(j) * g[j] - j * A(j + 1) * g[j + 1]) / ((j + 1) * A(j));
    if (scale && abs(g[j - 1]) > lim)
      for (int k = j - 1; k <= hi; k++)
        g[k] /= lim;
  }
  T u = max(abs(f[mid]), abs(f[mid + 1])),
    v = max(abs(g[mid]), abs(g[mid + 1]));
  T sign = (f[mid] / u) * (g[mid] / v) + (f[mid + 1] / u) * (g[mid + 1] / v) < 0
               ? -1
               : 1;
  T norm = 0;
  for (int j = lo; j <= hi; j++) {
    T h = j <= mid ? sign * f[j] / u : g[j] / v;
    out[j - lo] = h;
    norm += (2 * j + 1) * h * h;
  }
  for (int j = lo; j <= hi; j++)
    out[j - lo] = T(out[j - lo]) / sqrt(norm);
}
extern "C" void symbols(int a, int b, int x, int y, double *out, int mode) {
  if (mode)
    sequence<float>(a, b, x, y, out, mode == 1);
  else
    sequence<double>(a, b, x, y, out, true);
}
