using B = unsigned char;
FN int clampi(int x, int n) { return x < 0 ? 0 : x >= n ? n - 1 : x; }
FN double pos(double x) { return x > 0 ? x : 0; }
// Keep ndimage's row-major order even for cancellation-prone inputs.
FN double lap(double c, double u, double l, double r, double d) {
  return pos((((-u - l) + 4 * c) - r) - d);
}
FN double significance(const double *a, int i, int w, int h, double m) {
  double c = a[i], u = i < w ? c : a[i - w],
         d = i >= (h - 1) * w ? c : a[i + w];
  double l = i % w ? a[i - 1] : c, r = i % w == w - 1 ? c : a[i + 1];
  double sum = lap(c, u, l, c, c) + lap(c, u, c, r, c) + lap(c, c, l, c, d) +
               lap(c, c, c, r, d);
  return (sum / 4) / (2 * sqrt(fmax(m, .00001) + 25));
}
FN bool near(const B *a, int i, int w, int h) {
  for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++)
      if (a[clampi(i / w + y, h) * w + clampi(i % w + x, w)])
        return true;
  return false;
}
FN double clean(const double *a, const B *mask, int i, int w, int h,
                double fallback) {
  double buf[25];
  int n = 0;
  for (int y = i / w - 2; y <= i / w + 2; y++)
    for (int x = i % w - 2; x <= i % w + 2; x++) {
      if (y < 0 || y >= h || x < 0 || x >= w)
        continue;
      int j = y * w + x;
      if (mask[j] || a[j] >= 65000)
        continue;
      int k = n++;
      while (k && buf[k - 1] > a[j]) {
        buf[k] = buf[k - 1];
        --k;
      }
      buf[k] = a[j];
    }
  return n ? (buf[n / 2] + buf[(n - 1) / 2]) * .5 : fallback;
}
#define PARAMS                                                                 \
  double *a, double *m, double *s, double *b, double *f, double *g, B *seed,   \
      B *grown, B *mask, int w, int h
#define ARGS a, m, s, b, f, g, seed, grown, mask, w, h
// b starts as M5(S) and becomes S'. g is reused as the output image.
FN void stage(int op, int i, PARAMS) {
  if (op == 0)
    s[i] = significance(a, i, w, h, m[i]);
  if (op == 1) {
    b[i] = s[i] - b[i];
    double noise = sqrt(fmax(m[i], .00001) + 25);
    seed[i] = a[i] < 65000 && b[i] > 4.5 &&
              b[i] / fmax((f[i] - g[i]) / noise, .01) > 5;
  }
  if (op == 2)
    grown[i] = a[i] < 65000 && b[i] > 4.5 && near(seed, i, w, h);
  if (op == 3)
    mask[i] |= a[i] < 65000 && b[i] > .3 * 4.5 && near(grown, i, w, h);
  if (op == 4)
    g[i] = mask[i] ? clean(a, mask, i, w, h, m[i]) : a[i];
}
#define ITERATE                                                                \
  for (int it = 0; it < 4; it++) {                                             \
    MED(5, a, m);                                                              \
    PASS(0);                                                                   \
    MED(5, s, b);                                                              \
    MED(3, a, f);                                                              \
    MED(7, f, g);                                                              \
    PASS(1);                                                                   \
    PASS(2);                                                                   \
    PASS(3);                                                                   \
    PASS(4);                                                                   \
    double *tmp = a;                                                           \
    a = g;                                                                     \
    g = tmp;                                                                   \
  }
