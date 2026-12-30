// NVRTC kernel. M and HD are specialization constants. Shared memory holds
// the lower factor and simultaneous whitened right hand sides per pulsar.
extern "C" __global__ void local_blocks(const double *z, const double *lf,
                                        double norm, const double *r,
                                        const double *y, const double *gram,
                                        const double *rhs, double *score,
                                        double *dense, double *vec, int p) {
  constexpr int m = M;
  int t = threadIdx.x, h = blockIdx.x % p, b = blockIdx.x / p, n = p * m;
  r += h * m * m;
  y += h * m;
  gram += h * m * m;
  rhs += h * m;
  z += b * 2 * (p + 1);
#if !HD && M <= 32
  // A lane owns one row in registers. Broadcast the pivot column and
  // update the right hand side with the trailing matrix. Inactive lanes
  // still participate in every shuffle.
  constexpr unsigned all = 0xffffffffu;
  int i = t < m ? t : 0;
  const double log100 = 4.605170185988091368;
  double scale =
      sqrt(norm * (exp(log100 * z[0] - lf[i] * z[1]) +
                   exp(log100 * z[h * 2 + 2] - lf[i] * z[h * 2 + 3])));
  double row[m], v = scale * rhs[i], diag = 1., answer = 0.;
#pragma unroll
  for (int j = 0; j < m; j++) {
    row[j] = (t == j) + gram[j * m + i] * scale * __shfl_sync(all, scale, j);
  }
#pragma unroll
  for (int k = 0; k < m; k++) {
    double pivot = sqrt(__shfl_sync(all, row[k], k));
    double inv = 1. / pivot;
    double col = row[k] * inv;
    double solved = __shfl_sync(all, v, k) * inv;
    if (t == k) {
      diag = pivot;
      answer = solved;
    }
    v -= col * solved;
#pragma unroll
    for (int j = k + 1; j < m; j++)
      row[j] -= col * __shfl_sync(all, col, j);
  }
  double part = t < m ? y[i] * y[i] - answer * answer + 2 * log(diag) : 0.;
#pragma unroll
  for (int mask = 16; mask; mask >>= 1)
    part += __shfl_down_sync(all, part, mask);
  if (t == 0)
    score[blockIdx.x] = part;
  return;
#else
  __shared__ double l[m][m + 1], d[m], w[m], x[m];
#if HD
  extern __shared__ double u[][m + 1];
#endif
  if (t < m) {
    const double log100 = 4.605170185988091368;
    double g = norm * exp(log100 * z[0] - lf[t] * z[1]);
    double s = norm * exp(log100 * z[h * 2 + 2] - lf[t] * z[h * 2 + 3]);
    d[t] = HD ? s : sqrt(s + g);
    w[t] = sqrt(g);
  }
  __syncthreads();
  for (int ij = t; ij < m * m; ij += blockDim.x) {
    int i = ij / m, j = ij % m;
    if (j <= i) {
#if HD
      double value = (i == j);
      for (int k = 0; k < m; k++)
        value += r[i * m + k] * d[k] * r[j * m + k];
      l[i][j] = value;
#else
      l[i][j] = (i == j) + gram[ij] * d[i] * d[j];
#endif
    }
  }
  __syncthreads();
  // One thread owns each row of the trailing update.
  for (int k = 0; k < m; k++) {
    if (t == k)
      l[k][k] = sqrt(l[k][k]);
    __syncthreads();
    if (t > k && t < m)
      l[t][k] /= l[k][k];
    __syncthreads();
    if (t > k && t < m)
      for (int j = k + 1; j <= t; j++)
        l[t][j] -= l[t][k] * l[j][k];
    __syncthreads();
  }
  if (t == 0) {
    double s = 0;
    for (int i = 0; i < m; i++) {
      double v = HD ? y[i] : rhs[i] * d[i];
      for (int j = 0; j < i; j++)
        v -= l[i][j] * x[j];
      x[i] = v / l[i][i];
      s += 2 * log(l[i][i]) + (HD ? x[i] * x[i] : y[i] * y[i] - x[i] * x[i]);
    }
    score[blockIdx.x] = s;
  }
#if HD
  if (t < m) {
    for (int i = 0; i < m; i++) {
      double v = r[i * m + t] * w[t];
      for (int j = 0; j < i; j++)
        v -= l[i][j] * u[j][t];
      u[i][t] = v / l[i][i];
    }
  }
  __syncthreads();
  if (t < m) {
    double v = 0;
    for (int i = 0; i < m; i++)
      v += u[i][t] * x[i];
    vec[b * n + h * m + t] = v;
  }
  for (int ij = t; ij < m * m; ij += blockDim.x) {
    int i = ij / m, j = ij % m;
    if (j <= i) {
      double s = 0;
      for (int k = 0; k < m; k++)
        s += u[k][i] * u[k][j];
      dense[(b * n + h * m + i) * n + h * m + j] += s;
    }
  }
#endif
#endif
}
