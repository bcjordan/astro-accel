#include "simd_dispatch.hpp"
namespace VARIANT {
#include "lacosmic.cpp"
#include "sky.cpp"
#include "fof.cpp"
#include "radio.cpp"
#include "blocks.cpp"
#include "gls.cpp"
int run(int kernel, const Job &j) {
  auto d = [&](int i) { return j.at<double>(i); };
  auto u = [&](int i) { return j.at<uint8_t>(i); };
  auto i = [&](int k) { return j.at<int>(k); };
  auto n = j.n;
  switch (kernel) {
  case LAC:
    return cosmic(d(0), d(1), d(2), d(3), d(4), d(5), u(6), u(7), u(8), n[1],
                  n[0]);
  case SKY:
    sky(j.at<int16_t>(0), n[0], n[1], j.at<int16_t>(1), d(2), u(3));
    return 0;
  case FOF:
    return cpu(d(0), n[0], j.f[0], j.f[1], omp_get_max_threads(), i(1), d(2));
  case RADIO:
    radio(u(0), i(1), i(2), d(3), d(4), n[0], n[1], n[2], n[3], n[4]);
    return 0;
  case XRAY:
    blocks(n[0], n[1], d(0), d(1), d(2), i(3), d(4), i(5));
    return 0;
  case GLS:
    return scan(n[0], d(0), d(1), d(2), n[1], j.f[0], j.f[1],
                omp_get_max_threads(), d(3));
  }
  return -1;
}
} // namespace VARIANT
