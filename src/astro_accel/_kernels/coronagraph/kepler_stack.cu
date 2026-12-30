// coronagraph_kepler_stack_cuda — Exact FP64 Curved-Orbit Coronagraph
// Shift-and-Stack Targets NVIDIA Ada Lovelace (L4, sm_89) with top-2 cosmic-ray
// drop & half-split consistency.
#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#else
typedef int int32_t;
typedef unsigned char uint8_t;
#endif

template <typename T>
__device__ __forceinline__ T sample_bilinear(const T *__restrict__ plane, int w,
                                             T xx, T yy, int h) {
  int i = (int)floor(xx);
  int j = (int)floor(yy);
  if (i < 0)
    i = 0;
  if (j < 0)
    j = 0;
  if (i > w - 2)
    i = w - 2;
  if (j > h - 2)
    j = h - 2;
  T a = xx - (T)i;
  T b = yy - (T)j;
  const T *p = plane + (size_t)j * (size_t)w + (size_t)i;
  T p00 = p[0];
  T p01 = p[1];
  T p10 = p[w];
  T p11 = p[w + 1];
  return p00 * ((T)1 - b) * ((T)1 - a) + p01 * ((T)1 - b) * a +
         p10 * b * ((T)1 - a) + p11 * b * a;
}

// 1. Exact FP64 full [K, H, W] curved shift-and-stack for bit-accurate parity
// vs Python/SciPy & C++/AVX2. Output layout: out_raw[k,y,x], out_trim2[k,y,x],
// out_nvalid[k,y,x], out_halfmin[k,y,x]
extern "C" __global__ void coronagraph_kepler_stack_full_fp64(
    const double *__restrict__ psi,     // [T, H, W]
    const double *__restrict__ phi,     // [T, H, W]
    const double *__restrict__ offsets, // [K, T, 2] (dx, dy)
    double *__restrict__ out_raw,       // [K, H, W]
    double *__restrict__ out_trim2,     // [K, H, W]
    int32_t *__restrict__ out_nvalid,   // [K, H, W]
    double *__restrict__ out_halfmin,   // [K, H, W]
    int K, int T, int H, int W, int min_valid) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  int k = blockIdx.z;
  if (x >= W || y >= H || k >= K)
    return;

  size_t hw = (size_t)H * (size_t)W;
  const double *off_k = offsets + (size_t)k * (size_t)T * 2;

  double s = 0.0, f = 0.0;
  double s1 = 0.0, f1 = 0.0;
  double s2 = 0.0, f2 = 0.0;
  double max1_u = -1e300, max1_z = 0.0;
  double max2_u = -1e300, max2_z = 0.0;
  int nvalid = 0;
  int half = T / 2;

  for (int t = 0; t < T; ++t) {
    double xx = (double)x + off_k[2 * t];
    double yy = (double)y + off_k[2 * t + 1];
    if (xx < 0.0 || xx > (double)(W - 1) || yy < 0.0 || yy > (double)(H - 1))
      continue;
    size_t base = (size_t)t * hw;
    double z = sample_bilinear<double>(phi + base, W, xx, yy, H);
    if (z <= 0.0)
      continue;
    double u = sample_bilinear<double>(psi + base, W, xx, yy, H);
    s += u;
    f += z;
    nvalid++;
    if (t < half) {
      s1 += u;
      f1 += z;
    } else {
      s2 += u;
      f2 += z;
    }
    if (u > max1_u) {
      max2_u = max1_u;
      max2_z = max1_z;
      max1_u = u;
      max1_z = z;
    } else if (u > max2_u) {
      max2_u = u;
      max2_z = z;
    }
  }

  size_t oidx = (size_t)k * hw + (size_t)y * (size_t)W + (size_t)x;
  out_nvalid[oidx] = nvalid;
  if (nvalid < min_valid || f <= 0.0) {
    out_raw[oidx] = 0.0;
    out_trim2[oidx] = 0.0;
    out_halfmin[oidx] = 0.0;
    return;
  }
  out_raw[oidx] = s / sqrt(f);
  double f_t2 = f - max1_z - max2_z;
  double s_t2 = s - max1_u - max2_u;
  out_trim2[oidx] =
      (f_t2 > 1e-30 && nvalid >= min_valid + 2) ? (s_t2 / sqrt(f_t2)) : 0.0;
  double snr1 = (f1 > 1e-30) ? (s1 / sqrt(f1)) : 0.0;
  double snr2 = (f2 > 1e-30) ? (s2 / sqrt(f2)) : 0.0;
  out_halfmin[oidx] = (snr1 < snr2) ? snr1 : snr2;
}
