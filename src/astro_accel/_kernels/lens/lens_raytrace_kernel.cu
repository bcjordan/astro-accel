// ray.h is prepended by the NVRTC wrapper.
template <class T> __device__ T reduce_block(T x, T *buf) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int i = 16; i; i /= 2)
    x += __shfl_down_sync(0xffffffff, x, i);
  if (!lane)
    buf[warp] = x;
  __syncthreads();
  x = lane < blockDim.x / 32 ? buf[lane] : 0;
  for (int i = 16; i; i /= 2)
    x += __shfl_down_sync(0xffffffff, x, i);
  __syncthreads();
  return __shfl_sync(0xffffffff, x, 0);
}
template <class T>
__global__ void trace(const T *p, const T *data, const T *w, const T *psf,
                      T offset, T *out) {
  __shared__ T a[52 * 52], buf[32];
  int t = threadIdx.x, m = blockIdx.x;
  Lens<T> lens(p + 7 * m);
  for (int i = t; i < 52 * 52; i += blockDim.x) {
    int x = i % 52 - 2, y = i / 52 - 2;
    a[i] = (unsigned(x) < 48 && unsigned(y) < 48)
               ? lens.pixel(y * 48 + x, offset)
               : 0;
  }
  __syncthreads();
  T cross = 0, norm = 0;
  // Convert the padded tile to a dense model only after all reads finish.
  T vals[18];
  for (int i = t; i < 2304; i += blockDim.x) {
    T v = 0;
#pragma unroll
    for (int j = 0; j < 25; j++)
      v += a[(i / 48 + j / 5) * 52 + i % 48 + j % 5] * psf[24 - j];
    vals[i / blockDim.x] = v;
    cross += w[i] * v * data[i];
    norm += w[i] * v * v;
  }
  T num = reduce_block(cross, buf);
  T amp = num / reduce_block(norm, buf);
  T chi = 0;
  for (int i = t; i < 2304; i += blockDim.x) {
    T r = data[i] - amp * vals[i / blockDim.x];
    chi += w[i] * r * r;
  }
  chi = reduce_block(chi, buf);
  if (!t) {
    out[2 * m] = chi;
    out[2 * m + 1] = amp;
  }
}
