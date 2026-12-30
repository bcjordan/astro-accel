// Consecutive lanes read consecutive model fluxes. Pad the panel stride to
// avoid L2 set conflicts; split long response rows across four warps.
extern "C" __global__ void expand(int ne, int np, int nm, int stride,
                                  const double *att, const double *base,
                                  double *panel) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, e = blockIdx.y;
  if (i < nm)
    panel[e * stride + i] = att[e * (nm / np) + i / np] * base[e * np + i % np];
}
extern "C" __global__ void fold(int nm, int stride, const int *ptr,
                                const int *idx, const double *val,
                                const double *panel, double *out) {
  int c = blockIdx.x, i = blockIdx.y * 32 + threadIdx.x, y = threadIdx.y;
  __shared__ double partial[4][32];
  double sum = 0;
  if (i < nm) {
    int hi = ptr[c + 1];
    for (int j = ptr[c] + y; j < hi; j += 4)
      sum = fma(val[j], panel[idx[j] * stride + i], sum);
  }
  partial[y][threadIdx.x] = sum;
  __syncthreads();
  if (!y && i < nm)
    out[c * nm + i] = (sum + partial[1][threadIdx.x]) +
                      (partial[2][threadIdx.x] + partial[3][threadIdx.x]);
}
extern "C" __global__ void score(int nc, int nm, int ns, int mode,
                                 const double *src, const double *on,
                                 const double *off, const double *alpha,
                                 const double *total, double *out) {
  int x = threadIdx.x, y = threadIdx.y, i = blockIdx.x * 32 + x, s = blockIdx.y;
  __shared__ double a[8][32], b[8][32];
  double sum = 0;
  if (i < nm && mode)
    for (int c = y; c < nc; c += 8)
      sum += src[c * nm + i];
  a[y][x] = sum;
  __syncthreads();
  sum = 0;
  for (int j = 0; j < 8; j++)
    sum += a[j][x];
  double norm = !mode ? 1 : (sum > 0 ? total[s] / sum : 0);
  __syncthreads();
  double C = 0, W = 0;
  if (i < nm)
    for (int c = y; c < nc; c += 8) {
      double m = src[c * nm + i] * norm, n = on[s * nc + c];
      C += cash(n, m);
      if (mode == 2)
        W += wstat(n, off[c], alpha[c], m);
    }
  a[y][x] = C;
  b[y][x] = W;
  __syncthreads();
  if (!y && i < nm) {
    for (int j = 1; j < 8; j++) {
      C += a[j][x];
      W += b[j][x];
    }
    int k = s * nm + i;
    out[k] = C;
    out[ns * nm + k] = W;
    out[2 * ns * nm + k] = norm;
  }
}
