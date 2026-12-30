// Specialized 4096-cell radix-eight FFT for 2000 periodogram bins.
// The shared stencil cache has exactly 256 slots per tap.
constexpr int W = 14;
template <class T> using Z = double2;
template <class T> __device__ __forceinline__ Z<T> mul(Z<T> a, Z<T> b) {
  return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
template <class T> __device__ __forceinline__ Z<T> scale(Z<T> a, T b) {
  return {a.x * b, a.y * b};
}
template <class T> __device__ __forceinline__ Z<T> add(Z<T> a, Z<T> b) {
  return {a.x + b.x, a.y + b.y};
}
// Use a split reciprocal and retain the local sub-cell residual even for
// large grids. Input contract is -pi <= x <= pi (including rounded endpoints).
template <int W, class T>
__device__ __forceinline__ int coord(T x, int l, T &u) {
  constexpr double hi = 0.159154943091895335768883763372514362;
  constexpr double lo = -9.839338337591242940e-18;
  double a = hi * l, b = __fma_rn(hi, double(l), -a) + lo * l;
  int k = __double2int_rd(double(x) * a);
  double t = __fma_rn(double(x), a, -double(k)) + double(x) * b;
  u = T(1. - 2. * t);
  int s = k + 1 - W / 2;
  return s < 0 ? s + l : s;
}
template <class T> __device__ __forceinline__ Z<T> sub(Z<T> a, Z<T> b) {
  return {a.x - b.x, a.y - b.y};
}
template <int R> __device__ __forceinline__ int perm(int j, int q) {
  return (j % R) * q + (__brev(unsigned(j / R)) >> (32 - __ffs(q) + 1));
}
namespace octet {

__device__ __forceinline__ void four(double2 &a, double2 &b, double2 &c,
                                     double2 &d) {
  double2 e = add<double>(a, b), o = sub<double>(a, b);
  double2 y = add<double>(c, d), v = sub<double>(c, d), z = {-v.y, v.x};
  a = add<double>(e, y);
  b = add<double>(o, z);
  c = sub<double>(e, y);
  d = sub<double>(o, z);
}
// One register butterfly per lane at each of four stages. Twiddle multipliers
// follow binary-reversed order within the radix-eight butterfly.
template <int H>
__device__ __forceinline__ void stage(double2 *a, const double2 *tw,
                                      double2 *result) {
  int t = threadIdx.x, j = t & (H - 1), base = 8 * t - 7 * j;
  double2 v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = a[base + i * H];
    if (i != 0 && H != 1) {
      int r = __brev(unsigned(i)) >> 29;
      v[i] = mul<double>(v[i], tw[r * j * (512 / H)]);
    }
  }
  four(v[0], v[1], v[2], v[3]);
  four(v[4], v[5], v[6], v[7]);
  constexpr double s = 0.7071067811865475244;
  v[5] = mul<double>(v[5], {s, s});
  v[6] = {-v[6].y, v[6].x};
  v[7] = mul<double>(v[7], {-s, s});
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if constexpr (H == 512) {
      result[i] =
          i < 2 ? add<double>(v[i], v[i + 4]) : sub<double>(v[i], v[i + 4]);
    } else {
      a[base + i * H] = add<double>(v[i], v[i + 4]);
      a[base + (i + 4) * H] = sub<double>(v[i], v[i + 4]);
    }
  }
  if constexpr (H != 512)
    __syncthreads();
}
__device__ __forceinline__ void transform(double2 *a, const double2 *tw,
                                          double2 *result) {
  stage<1>(a, tw, result);
  stage<8>(a, tw, result);
  stage<64>(a, tw, result);
  stage<512>(a, tw, result);
}
} // namespace octet
__device__ double reduce512(double v, double *tmp) {
  int t = threadIdx.x;
  tmp[t] = v;
  __syncthreads();
#pragma unroll
  for (int s = 256; s; s /= 2) {
    if (t < s)
      tmp[t] += tmp[t + s];
    __syncthreads();
  }
  v = tmp[0];
  __syncthreads();
  return v;
}
// Each lane retains four bins of
// of complex moments across the three transforms. No output spectrum.
extern "C" __global__ void __launch_bounds__(512)
    fused_period(const int *row, const double *time, const double *values,
                 const double *errors, double f0, double df, const double *poly,
                 const double *inv, const double2 *tw, double *powers,
                 int begin, int *repair) {
  extern __shared__ double2 plane[];
  int b = blockIdx.x + begin, t = threadIdx.x, j = row[b] + t;
  bool live = j < row[b + 1];
  auto cached = reinterpret_cast<double *>(plane + 4096);
  auto scratch = reinterpret_cast<double *>(plane);
  double x = live ? time[j] - time[row[b]] : 0, y = live ? values[j] : 0;
  double w = live ? 1. / (errors[j] * errors[j]) : 0.;
  double sw = reduce512(w, scratch), mean = reduce512(w * y, scratch) / sw;
  w /= sw;
  y -= mean;
  double variance = reduce512(w * y * y, scratch);
  constexpr double tau = 6.283185307179586476925286766559;
  double a = tau * x * df, s, c;
  sincos(tau * x * (f0 + df * 1000), &s, &c);
  double2 data[4], weight_sum[4];
#pragma unroll
  for (int h = 0; h < 3; h++) {
#pragma unroll
    for (int i = t; i < 4096; i += 512)
      plane[i] = {0, 0};
    __syncthreads();
    if (live) {
      double q = h == 2 ? 2 * a : a;
      double u;
      int start = coord<W>(q - tau * nearbyint(q / tau), 4096, u);
      double2 phase =
          h == 2 ? double2{c * c - s * s, 2 * c * s} : double2{c, s};
      auto v = scale<double>(phase, h == 0 ? w * y : w);
#pragma unroll 1
      for (int i = 0; i < W / 2; i++) {
        const int back = W - 1 - i;
        double left, right;
        if (h == 1) {
          left = cached[i * 256 + t];
          right = cached[back * 256 + t];
        } else {
          const double *p = poly + i * 17;
          double even = p[16], odd = p[15], u2 = u * u;
#pragma unroll
          for (int j = 14; j >= 0; j -= 2) {
            even = even * u2 + p[j];
            if (j)
              odd = odd * u2 + p[j - 1];
          }
          left = even + u * odd;
          right = even - u * odd;
          if (!h) {
            cached[i * 256 + t] = left;
            cached[back * 256 + t] = right;
          }
        }
        int a0 = perm<1>((start + i) & 4095, 4096),
            a1 = perm<1>((start + back) & 4095, 4096);
        atomicAdd_block(&plane[a0].x, v.x * left);
        atomicAdd_block(&plane[a0].y, v.y * left);
        atomicAdd_block(&plane[a1].x, v.x * right);
        atomicAdd_block(&plane[a1].y, v.y * right);
      }
    }
    __syncthreads();
    double2 band[4];
    octet::transform(plane, tw, band);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int k = t + 512 * (i < 2 ? i : i - 4), col = k + 1000;
      if (col >= 0 && col < 2000) {
        auto z = scale<double>(band[i], inv[abs(k)]);
        if (h == 0)
          data[i] = z;
        else if (h == 1)
          weight_sum[i] = z;
        else {
          auto v = data[i], f = weight_sum[i];
          double cc = .5 * (1 + z.x) - f.x * f.x,
                 ss = .5 * (1 - z.x) - f.y * f.y, cs = .5 * z.y - f.x * f.y;
          double det = cc * ss - cs * cs;
          if (det <= 1.e-7 && variance != 0)
            atomicExch(repair, 1);
          powers[size_t(b) * 2000 + col] =
              variance == 0 ? 0
              : det <= 1.e-7
                  ? -1.
                  : (ss * v.x * v.x + cc * v.y * v.y - 2 * cs * v.x * v.y) /
                        (det * variance);
        }
      }
    }
    __syncthreads();
  }
}
