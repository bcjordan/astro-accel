// One block per weighted system. For the M sweep the input matrices are
// transposed. Cross-products let the ordered residual update stay on chip.
extern "C" __global__ void sweep(int p, const double *x, const double *w,
                                 const double *d, double *y, int m) {
  int i = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
  double s[65] = {};
  for (int j = t; j < p; j += 128) {
    double v[10], a = w[i * p + j], b = x[i * p + j] * a;
#pragma unroll
    for (int k = 0; k < 10; k++) {
      v[k] = d[k * p + j];
      s[k] += b * v[k];
    }
    int z = 10;
#pragma unroll
    for (int k = 0; k < 10; k++) {
      double f = a * v[k];
#pragma unroll
      for (int h = k; h < 10; h++)
        s[z++] += f * v[h];
    }
  }
  __shared__ double partial[4][65], g[10][10], rhs[10];
#pragma unroll
  for (int k = 0; k < 65; k++) {
    double v = s[k];
    for (int h = 16; h; h >>= 1)
      v += __shfl_down_sync(0xffffffff, v, h);
    if (!lane)
      partial[warp][k] = v;
  }
  __syncthreads();
  if (t < 65) {
    double v = partial[0][t] + partial[1][t] + partial[2][t] + partial[3][t];
    if (t < 10)
      rhs[t] = v;
    else {
      int a = 0, b = t - 10;
      while (b >= 10 - a) {
        b -= 10 - a;
        a++;
      }
      g[b + a][a] = v;
    }
  }
  __syncthreads();
  if (t == 0) {
    for (int k = 0; k < 10; k++) {
      for (int h = 0; h <= k; h++) {
        if (!m) {
          double v = g[k][h];
          for (int j = 0; j < h; j++)
            v -= g[k][j] * g[h][j];
          g[k][h] = h == k ? sqrt(v) : v / g[h][h];
        }
        if (h < k)
          rhs[k] -= g[k][h] * rhs[h];
      }
      rhs[k] = m && g[k][k] == 0 ? 0 : rhs[k] / g[k][k];
    }
    for (int k = 9; k >= 0; k--) {
      if (!m) {
        for (int j = k + 1; j < 10; j++)
          rhs[k] -= g[j][k] * rhs[j];
        rhs[k] /= g[k][k];
      }
      y[i * 10 + k] = rhs[k];
    }
  }
}
