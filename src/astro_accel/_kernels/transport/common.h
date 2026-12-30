#ifdef __CUDACC__
#define F __device__ __forceinline__
#else
#include <algorithm>
#include <cmath>
using namespace std;
#define F inline
#endif
using U = unsigned long long;
constexpr double PI = 3.141592653589793;
struct RNG {
  U s;
  F double draw() {
    U x = (s += 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return (double((x ^ (x >> 31)) >> 12) + 0.5) * 2.220446049250313e-16;
  }
};
struct V {
  double x, y, z;
  F V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
  F V operator*(double b) const { return {x * b, y * b, z * b}; }
  F double dot(V b) const { return x * b.x + y * b.y + z * b.z; }
};
F double hg(double u, double g) {
  if (g == 0)
    return 2 * u - 1;
  double q = (1 - g * g) / (1 - g + 2 * g * u);
  return fmax(-1., fmin(1., (1 + g * g - q * q) / (2 * g)));
}
F double radial(double a) { return sqrt(fmax(0., (1 - a) * (1 + a))); }
F V direction(RNG &r) {
  double c = 2 * r.draw() - 1, a = 2 * PI * r.draw(), b = radial(c);
  return {b * cos(a), b * sin(a), c};
}
F V scatter(V d, double c, RNG &r) {
  double a = 2 * PI * r.draw(), s = radial(c), t = sqrt(d.x * d.x + d.y * d.y);
  double x = t ? d.x / t : 1, y = t ? d.y / t : 0;
  double u = s * cos(a), v = s * sin(a);
  return d * c + V{x * d.z * u - y * v, y * d.z * u + x * v, -t * u};
}
