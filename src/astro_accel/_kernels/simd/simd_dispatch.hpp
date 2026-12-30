#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <numeric>
#include <omp.h>
#include <unordered_map>
#include <vector>

// All buffers owned by the caller. Thread counts apply to one invocation.
struct Job {
  void *p[10];
  int n[6];
  double f[2];
  template <class T> T *at(int k) const { return static_cast<T *>(p[k]); }
};
using Entry = int(int, const Job &);
namespace scalar {
Entry run;
}
namespace avx2 {
Entry run;
}
namespace avx512 {
Entry run;
}
enum Kernel { LAC, SKY, FOF, RADIO, XRAY, GLS, KERNELS };
extern "C" int cpu_flags();
extern "C" int dispatch(int kernel, int isa, int threads, const Job *job);
