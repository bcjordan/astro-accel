// Series for a nearly concentric interior disk. Let c = cos(w), so
// z = sqrt(1-b²-r²+2br c). The j-th Fourier mode is O(b^j).
// Extract it directly from the Taylor coefficients instead of cancelling
// values sampled around the arc. For 2br/(1-b²-r²) < .001, 26 terms
// give at least ten guard orders beyond the highest requested Fourier mode.
HD void center(int L, double b, double r, double *out) {
  constexpr int K = 26;
  double a = (1 - r) * (1 + r) - b * b, z[K], norm = 1;
  z[0] = sqrt(a);
  for (int n = 1; n < K; n++)
    z[n] = z[n - 1] * (1.5 - n) / n * (2 * b * r / a);
  for (int m = 1; m <= L; m++) {
    norm *= m == 1 ? -sqrt(3.) : -sqrt((2. * m + 1) / (2. * m));
    double p[K] = {}, q[K] = {}, next[K];
    q[0] = norm;
    for (int l = m; l <= L; l++) {
      double harmonic = 0;
      // Im (b-r exp(-iw))^m and sin(w) sin(jw) product.
      double factor = 1;
      for (int j = 1; j <= m; j++) {
        factor *= (-r) * (m - j + 1) / j;
        double fourier = 0, weight = ldexp(1., 1 - j);
        for (int n = j - 1; n < K; n += 2) {
          // Mean of cos^n(w) [cos((j-1)w)-cos((j+1)w)].
          fourier += weight * q[n] * (2. * j) / (n + j + 1);
          weight *= (n + 2.) * (n + 1.) / ((n + 3. - j) * (n + 1. + j));
        }
        harmonic = harmonic * b + factor * fourier;
      }
      out[l * (l + 1) + m] = b * r * harmonic / m;
      double u =
          sqrt((2. * l + 3) * (2. * l + 1) / ((l + 1.) * (l + 1) - m * m));
      double v = sqrt((l * l - m * m) / (4. * l * l - 1));
      for (int n = 0; n < K; n++) {
        double s = 0;
        if ((l + 1 - m) % 2 || 2 * n <= l + 1 - m) {
          for (int k = 0; k <= n; k++)
            s += z[k] * q[n - k];
          s = u * (s - v * p[n]);
        }
        next[n] = s;
      }
      for (int n = 0; n < K; n++) {
        p[n] = q[n];
        q[n] = next[n];
      }
    }
  }
}
