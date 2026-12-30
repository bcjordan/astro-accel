#include "expanding_arc.h"

template <typename T> __device__ void score(ARC_ARGS(T)) {
  const int k = blockIdx.x, i = threadIdx.x;
  if (blockDim.x != 96 || blockDim.y != 1 || blockDim.z != 1 ||
      gridDim.x != count || gridDim.y != 1 || gridDim.z != 1 ||
      !valid_window(dt, frames, count))
    return;
  __shared__ Sector<T> s[sectors];
  __shared__ Arc<T> results[sectors];
  if (i < sectors)
    s[i] = score_sector(psi, phi, dt, cosine, sine, bank + 5 * k, frames, i);
  __syncthreads();
  if (i < sectors)
    results[i] = best_width(s, i);
  __syncthreads();
  if (i == 0)
    store_best(results, k, snr, fraction, width, start);
}

extern "C" __global__ void expanding_arc_f64(ARC_ARGS(double)) {
  score(ARC_INPUTS);
}
extern "C" __global__ void expanding_arc_f32(ARC_ARGS(float)) {
  score(ARC_INPUTS);
}
