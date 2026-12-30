// Inputs are two contiguous planes, (image * inverse variance, inverse
// variance).
extern "C" __global__ void filter_rows(int n, int q, const double *in,
                                       const double *taps, double *out) {
  int v = blockIdx.x * blockDim.x + threadIdx.x, u = blockIdx.y, c = blockIdx.z;
  if (v >= n)
    return;
  double result = 0;
#pragma unroll
  for (int t = -4; t <= 4; t++) {
    int b = v + t;
    if ((unsigned)b < (unsigned)n) {
      if (q >= 2)
        b = n - 1 - b;
      int idx = (q == 0 || q == 3) ? b * n + u : u * n + b;
      result += in[c * n * n + idx] * taps[c * 9 + t + 4];
    }
  }
  out[(c * n + u) * n + v] = result;
}
extern "C" __global__ void combine(int n, int m, const double *in,
                                   double *out) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  const int h = m / 2, w = n + h - 1, W = w + h;
  if (j >= W)
    return;
  int s = r & (m - 1), ia = j - h, ib = ia + ((s + 1) >> 1);
  auto a = in + (r - s + (s >> 1)) * w;
  out[r * W + j] = ((unsigned)ia < (unsigned)w ? a[ia] : 0.) +
                   ((unsigned)ib < (unsigned)w ? a[h * w + ib] : 0.);
}
extern "C" __global__ void normalize(int count, const double *in, double *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    double v = in[count + i];
    out[i] = v > 0 ? in[i] / sqrt(v) : 0.;
  }
}
