// Concatenate ray.h before NVRTC compilation.
extern "C" __global__ void likelihood(const double *p, const double *x,
                                      const double *y, const double *data,
                                      double *out) {
  __shared__ double z[576], sums[256];
  int i = blockIdx.x, t = threadIdx.x;
  for (int j = t; j < 576; j += blockDim.x)
    z[j] = trace<double>(p + 7 * i, x[j], y[j], nullptr, 0, 0, false);
  __syncthreads();
  double sum = 0;
  for (int j = t; j < 576; j += blockDim.x) {
    double d = blur(z, j) - data[j];
    sum += d * d;
  }
  sums[t] = sum;
  for (int step = blockDim.x / 2; step; step /= 2) {
    __syncthreads();
    if (t < step)
      sums[t] += sums[t + step];
  }
  if (!t)
    out[i] = sums[0];
}
#define MAP(NAME, T)                                                           \
  extern "C" __global__ void NAME(const T *p, const T *x, const T *y, T *out,  \
                                  int n, T sx, T sy, int fixed) {              \
    int i = blockIdx.x;                                                        \
    for (int j = threadIdx.x; j < n; j += blockDim.x)                          \
      trace(p + 7 * i, x[j], y[j], out + 4 * ((long long)i * n + j), sx, sy,   \
            fixed);                                                            \
  }
MAP(map64, double)
MAP(map32, float)
