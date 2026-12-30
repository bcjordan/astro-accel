// A lane owns one complete scalar-observation filter. All arrays are SoA.
// K conjugate pairs occupy the leading 2*K slots. K=-1 uses a companion
// realization with precomputed transitions and finite-interval noise.
template <int P, int K>
DEVICE void scan(int n, int m, int c, int j, const double *x,
                 const double *model, const double *table, double *out,
                 double *pred) {
  const double *t = x + 3LL * c * n;
  const double *y = t + n;
  const double *err = y + n;
  const long long id = (long long)c * m + j;
  V mu[P] = {}, h[P], rate[P], v[P][P], p[P][P];
  for (int a = 0; a < P; a++) {
    h[a] = load(model + (P + a) * m + j);
    rate[a] = load(model + a * m + j);
    for (int b = 0; b < P; b++)
      v[a][b] = p[a][b] = load(model + (2 * P + a * P + b) * m + j);
  }
  V cost = {}, carry = {};
  for (int i = 0; i < n; i++) {
    if (i) {
      V f[P][P] = {}, temp[P][P] = {}, next[P] = {};
      if constexpr (K < 0) {
        auto tab = table + ((long long)c * n + i) * 2 * P * P * m + j;
        for (int a = 0; a < P; a++)
          for (int b = 0; b < P; b++)
            f[a][b] = load(tab + (a * P + b) * m);
        for (int a = 0; a < P; a++)
          for (int b = 0; b < P; b++) {
            next[a] += f[a][b] * mu[b];
            for (int l = 0; l < P; l++)
              temp[a][b] += f[a][l] * p[l][b];
          }
        for (int a = 0; a < P; a++)
          for (int b = 0; b <= a; b++) {
            V z = load(tab + (P * P + a * P + b) * m);
            for (int l = 0; l < P; l++)
              z += temp[a][l] * f[b][l];
            p[a][b] = p[b][a] = z;
          }
      } else {
        // D = F - I. Compute P + D(P-V) + F(P-V)D^T, avoiding
        // subtraction of two nearly equal stationary variances at short lags.
        const double dt = t[i] - t[i - 1];
        for (int a = 0; a < 2 * K; a += 2) {
          V u = expm1v(rate[a] * dt);
          V angle = rate[a + 1] * dt;
          V half_sine = sinv(.5 * angle);
          V z = u - (2. + 2. * u) * half_sine * half_sine;
          V s = (1. + u) * sinv(angle);
          f[a][a] = f[a + 1][a + 1] = z;
          f[a][a + 1] = -s;
          f[a + 1][a] = s;
        }
        for (int a = 2 * K; a < P; a++)
          f[a][a] = expm1v(rate[a] * dt);
        for (int a = 0; a < P; a++) {
          next[a] = mu[a];
          for (int l = 0; l < P; l++) {
            next[a] += f[a][l] * mu[l];
            for (int b = 0; b < P; b++)
              temp[a][b] += f[a][l] * (p[l][b] - v[l][b]);
          }
        }
        V moved[P][P];
        for (int a = 0; a < P; a++)
          for (int b = 0; b < P; b++)
            moved[a][b] = p[a][b] - v[a][b] + temp[a][b];
        for (int a = 0; a < P; a++)
          for (int b = 0; b <= a; b++) {
            V z = p[a][b] + temp[a][b];
            for (int l = 0; l < P; l++)
              z += moved[a][l] * f[b][l];
            p[a][b] = p[b][a] = z;
          }
      }
      for (int a = 0; a < P; a++)
        mu[a] = next[a];
    }
    V r = bcast(err[i] * err[i]), s = r, e = bcast(y[i]), u[P] = {};
    for (int a = 0; a < P; a++) {
      e -= h[a] * mu[a];
      for (int b = 0; b < P; b++)
        u[a] += p[a][b] * h[b];
      s += h[a] * u[a];
    }
    if (pred) {
      store(pred + (2LL * c * n + 2 * i) * m + j, e);
      store(pred + (2LL * c * n + 2 * i + 1) * m + j, s);
    }
    V inv = 1. / s;
    V add = logv(s) + e * e * inv - carry;
    V total = cost + add;
    carry = (total - cost) - add;
    cost = total;
    // Joseph update J P J^T + R gg^T, storing one symmetric triangle.
    V g[P], jp[P][P], jh[P] = {};
    for (int a = 0; a < P; a++) {
      g[a] = u[a] * inv;
      mu[a] += g[a] * e;
      for (int b = 0; b < P; b++) {
        jp[a][b] = p[a][b] - g[a] * u[b];
        jh[a] += jp[a][b] * h[b];
      }
    }
    for (int a = 0; a < P; a++)
      for (int b = 0; b <= a; b++)
        p[a][b] = p[b][a] = jp[a][b] - jh[a] * g[b] + r * g[a] * g[b];
  }
  store(out + id, -.5 * (cost + n * 1.83787706640934548356));
}
