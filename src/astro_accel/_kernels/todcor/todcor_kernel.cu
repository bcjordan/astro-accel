extern "C" __global__ void rows(int n, int stride, int same, const Real *gram,
                                const Real *a, const Real *b, const Real *u,
                                const Real *v, Real *out) {
  int t = blockIdx.x, i = t % n, off = t - i, j = threadIdx.x,
      k = (n - 1) / stride + 1;
  __shared__ Real scores[256], ratios[256];
  __shared__ int index[256];
  Real alpha = 0;
  scores[j] = j < n && (!same || j >= i)
                  ? cell(i, j, n, stride, gram + (t / n) * k * k, a + off,
                         b + off, u + off, v + off, alpha)
                  : Real(-2);
  ratios[j] = alpha;
  index[j] = j;
  __syncthreads();
  for (int step = 128; step; step /= 2) {
    if (j < step) {
      int p = index[j], q = index[j + step];
      if (scores[q] > scores[p] || (scores[q] == scores[p] && q < p))
        index[j] = q;
    }
    __syncthreads();
  }
  if (!j) {
    int p = index[0];
    out[3 * t] = scores[p];
    out[3 * t + 1] = p;
    out[3 * t + 2] = ratios[p];
  }
}
