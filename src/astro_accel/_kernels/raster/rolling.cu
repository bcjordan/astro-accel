// Spell out gradual underflow in PTX. Compiler wrappers can append a
// flush-to-zero option even when the caller passed --ftz=false.
__device__ float add_cost(float x, float c) {
  float v;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(v) : "f"(x), "f"(c));
  return v;
}
__device__ double add_cost(double x, double c) { return x + c; }

__device__ float ordered_min(float candidate, float best) {
  float v;
  asm("{ .reg .pred p; setp.lt.f32 p, %1, %2; selp.f32 %0, %1, %2, p; }"
      : "=f"(v)
      : "f"(candidate), "f"(best));
  return v;
}
__device__ double ordered_min(double candidate, double best) {
  return candidate < best ? candidate : best;
}

// CUDA arithmetic can canonicalize NaNs. Restore the host quiet-bit convention.
__device__ float host_nan(float v) {
  return __int_as_float(isnan(v) ? (__float_as_int(v) | 0x00400000)
                                 : 0xffc00000);
}
__device__ double host_nan(double v) {
  return __longlong_as_double(
      isnan(v) ? (__double_as_longlong(v) | 0x8000000000000LL)
               : 0xfff8000000000000ULL);
}

template <class T>
__device__ void ball(const T *src, const int *offset, const T *cost, int count,
                     int h, int w, int stride, int safe_width, T *dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= h * w)
    return;
  const T *in = src + (i / w) * stride + i % w;
  T best = __int_as_float(0x7f800000);
  if (safe_width) {
    for (int k = 0; k < count; ++k) {
      T v = add_cost(in[offset[k]], cost[k]);
      if (isnan(v))
        best = host_nan(in[offset[k]]);
      else
        best = ordered_min(v, best);
      if (isnan(best) && (k + 1) % safe_width == 0)
        break;
    }
  } else {
#pragma unroll 8
    for (int k = 0; k < count; ++k) {
      T v = add_cost(in[offset[k]], cost[k]);
      best = ordered_min(v, best);
    }
  }
  dst[i] = best;
}
#define ENTRY(name, T)                                                         \
  extern "C" __global__ void name(const T *a, const int *off, const T *c,      \
                                  int n, int h, int w, int pitch, int safe,    \
                                  T *dst) {                                    \
    ball(a, off, c, n, h, w, pitch, safe, dst);                                \
  }
ENTRY(rolling_f32, float)
ENTRY(rolling_f64, double)
