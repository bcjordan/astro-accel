extern "C" __global__ void gather(int n, int adj, const int *idx,
                                  const int *order, const int *offset,
                                  const double *w, const double2 *src,
                                  double2 *dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  double2 s = {0., 0.};
  for (int l = adj ? 49 * i : offset[i];
       l < (adj ? 49 * i + 49 : offset[i + 1]); l++) {
    int k = adj ? l : order[l];
    auto v = src[adj ? idx[k] : k / 49];
    s.x += v.x * w[k];
    s.y += v.y * w[k];
  }
  dst[i] = s;
}
extern "C" __global__ void minor(int limit, double threshold, double *r,
                                 const double *p, int *ids, double *flux,
                                 int *count) {
  __shared__ int arg[256];
  int j = threadIdx.x;
  for (int t = 0; t < limit; t++) {
    int k = j;
    for (int i = j + 256; i < 16384; i += 256)
      if (fabs(r[i]) > fabs(r[k]))
        k = i;
    arg[j] = k;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
      if (j < step) {
        int a = arg[j], b = arg[j + step];
        if (fabs(r[b]) > fabs(r[a]) || (fabs(r[b]) == fabs(r[a]) && b < a))
          arg[j] = b;
      }
      __syncthreads();
    }
    int best = arg[0];
    double v = r[best], f = .1 * v;
    __syncthreads();
    if (fabs(v) <= threshold)
      break;
    if (!j) {
      ids[t] = best;
      flux[t] = f;
      *count = t + 1;
    }
    for (int i = j; i < 16384; i += 256)
      r[i] -=
          f *
          p[(128 + i / 128 - best / 128) * 256 + 128 + i % 128 - best % 128];
    __syncthreads();
  }
}
