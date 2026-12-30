#include "simd_dispatch.hpp"
// GCC includes OSXSAVE state in __builtin_cpu_supports. Never execute a
// function in a wider translation unit until its complete mask is available.
extern "C" int cpu_flags() {
  int mask = 1;
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    mask |= 2;
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512vbmi") &&
        __builtin_cpu_supports("avx512vnni"))
      mask |= 4;
  }
  return mask;
}
extern "C" int dispatch(int kernel, int isa, int threads, const Job *job) {
  static Entry *const fn[] = {scalar::run, avx2::run, avx512::run};
  if (isa == -1)
    isa = 31 - __builtin_clz(cpu_flags());
  if (isa < 0 || isa > 2 || !(cpu_flags() & (1 << isa)) || kernel < 0 ||
      kernel >= KERNELS || !job || threads < 1 || threads > 256)
    return -1;
  int before = omp_get_max_threads();
  omp_set_num_threads(threads);
  int rc = fn[isa](kernel, *job);
  omp_set_num_threads(before);
  return rc;
}
// Count discrepancies independently of NumPy. Non-finite output always fails.
extern "C" long long compare64(const double *ref, const double *got, size_t n,
                               double tol, double *worst) {
  long long misses = 0;
  *worst = 0;
  for (size_t i = 0; i < n; i++) {
    double d = std::abs(ref[i] - got[i]);
    misses += !(d <= tol);
    *worst = std::max(d, *worst);
  }
  return misses;
}
#include <cpuid.h>
extern "C" const char *brand() {
  static char text[49] = {};
  for (int i = 0; i < 3; i++) {
    unsigned regs[4];
    __cpuid(0x80000002 + i, regs[0], regs[1], regs[2], regs[3]);
    memcpy(text + 16 * i, regs, 16);
  }
  return text;
}
