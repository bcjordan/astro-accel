#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#else
#include <cmath>
using namespace std;
#define INLINE inline
#endif

// One model in pixel coordinates. The overloaded device math functions
// keep the single precision stress path entirely in float.
template <class T> struct Lens {
  T b, q, c, s, g, h, sx, sy, f, k;
  INLINE Lens(const T *p)
      : b(p[0]), q(p[1]), c(cos(p[2])), s(sin(p[2])), g(p[3]), h(p[4]),
        sx(p[5]), sy(p[6]) {
    f = sqrt((1 - q) * (1 + q));
    k = f == 0 ? b : b * sqrt(q) / f;
  }
  INLINE T pixel(int i, T offset) const {
    T sum = 0;
    for (int j = 0; j < 4; j++) {
      T x = T(i % 48) - T(23.75) + T(.5) * (j % 2) + offset;
      T y = T(i / 48) - T(23.75) + T(.5) * (j / 2) + offset;
      T u = c * x + s * y, v = c * y - s * x;
      T r = sqrt((q * u) * (q * u) + v * v);
      if (r == 0)
        r = 1;
      T a = f == 0 ? b * u / r : k * atan(f * u / r);
      T d = f == 0 ? b * v / r : k * atanh(f * v / r);
      T dx = x - g * x - h * y - c * a + s * d - sx;
      T dy = (y - h * x + g * y - s * a - c * d - sy) / T(.8);
      sum += exp(-sqrt(dx * dx + dy * dy) / T(.75));
    }
    return sum * T(.25);
  }
};
