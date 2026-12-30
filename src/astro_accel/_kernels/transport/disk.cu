#include "common.h"
#include "tree.h"
#ifdef RT
#include <optix.h>
#include <optix_device.h>
#endif
#ifndef MAP_SIZE
#define MAP_SIZE 128
#endif
constexpr int N = 64, B = 4, M = MAP_SIZE;
constexpr V eye = {0.9743700647852352, 0., 0.22495105434386492};
struct Packet {
  V p, d;
  RNG rng;
  double w;
};
struct Stats {
  double escape, absorb, camera, steps, scatter, invalid;
};
struct Grid {
  double *e, *rho;
  Box *boxes;
  int *bricks;
  U base;
};
struct Params {
  U handle;
  Grid g;
  Packet *pack;
  Stats *stats;
  double *map;
  int *in, *out, *count;
  U wave, n, start;
  double depth;
};
#ifdef RT
extern "C" __constant__ Params params;
#endif
F bool cut(double p, double d, double l, double h, double &a, double &b) {
  if (!d)
    return p >= l && p < h;
  double t = (l - p) / d, u = (h - p) / d;
  a = big(a, small(t, u));
  b = small(b, big(t, u));
  return a < b;
}
F bool clip(V p, V d, Box box, double &a, double &b) {
  return cut(p.x, d.x, box.lo.x, box.hi.x, a, b) &&
         cut(p.y, d.y, box.lo.y, box.hi.y, a, b) &&
         cut(p.z, d.z, box.lo.z, box.hi.z, a, b);
}
struct Axis {
  double p, d, next;
  int i, step, stop;
  double *e;
  F void update() { next = d ? (e[i + (step > 0)] - p) / d : 1.e300; }
  F void init(double x, double u, double *edges, int start, int size,
              double t) {
    p = x;
    d = u;
    e = edges;
    step = d >= 0 ? 1 : -1;
    stop = d >= 0 ? start + size : start - 1;
    double at = x + u * t;
    int lo = start, hi = start + size;
    while (hi - lo > 1) {
      int m = (lo + hi) / 2;
      if (at > e[m] || (at == e[m] && d >= 0))
        lo = m;
      else
        hi = m;
    }
    i = lo;
    update();
  }
  F bool advance(double t) {
    if (next <= t) {
      i += step;
      if (i == stop)
        return false;
      update();
    }
    return true;
  }
};
// Positive-length segments only. All tied exit faces advance together.
// For an interaction, subtract from the remaining optical length in ray order.
template <bool event>
F double walk(Grid g, V p, V d, int brick, double t, double end, double target,
              double &steps) {
  Axis x, y, z;
  int size = brick < 0 ? N : B;
  x.init(p.x, d.x, g.e, brick < 0 ? 0 : brick / (N * N), size, t);
  y.init(p.y, d.y, g.e, brick < 0 ? 0 : brick / N % N, size, t);
  z.init(p.z, d.z, g.e + N + 1, brick < 0 ? 0 : brick % N, size, t);
  double sum = 0;
  for (int k = 0; k < 3 * size; k++) {
    double u = small(end, small(x.next, small(y.next, z.next)));
    if (u > t) {
      double rho = g.rho[(x.i * N + y.i) * N + z.i], dt = rho * (u - t);
      steps++;
      if (event) {
        if (target < dt)
          return t + target / rho;
        target -= dt;
      } else
        sum += dt;
      t = u;
    }
    if (t >= end || !x.advance(t) || !y.advance(t) || !z.advance(t))
      break;
  }
  return event ? -1 : sum;
}
struct Ray {
  V p, d;
  double tau, steps;
};
F void visit(Grid g, int j, Ray &ray) {
  double a = 0, b = 1.e300;
  if (clip(ray.p, ray.d, g.boxes[g.base + j], a, b))
    ray.tau += walk<false>(g, ray.p, ray.d, g.bricks[j], a, b, 0, ray.steps);
}
#ifdef RT
extern "C" __global__ void __miss__none() {}
extern "C" __global__ void __intersection__visit() {
  U ptr = U(optixGetPayload_0()) | (U(optixGetPayload_1()) << 32);
  visit(params.g, optixGetPrimitiveIndex(), *(Ray *)ptr);
}
#endif
template <int mode> F double column(const Params &s, V p, V d, double &steps) {
  if (mode == 0)
    return walk<false>(s.g, p, d, -1, 0, 1.e300, 0, steps);
  Ray ray{p, d, 0, 0};
#ifdef RT
  U ptr = (U)&ray;
  unsigned a = unsigned(ptr), b = unsigned(ptr >> 32);
  optixTrace(s.handle, make_float3(p.x, p.y, p.z), make_float3(d.x, d.y, d.z),
             0.f, 4000.f, 0.f, 255, OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0,
             a, b);
#else
  for (int i = 1; i;) {
    double a = 0, b = 1.e300;
    if (s.g.boxes[i].lo.x <= s.g.boxes[i].hi.x &&
        clip(p, d, s.g.boxes[i], a, b)) {
      if (i < (int)s.g.base) {
        i *= 2;
        continue;
      }
      ray.tau +=
          walk<false>(s.g, p, d, s.g.bricks[i - s.g.base], a, b, 0, ray.steps);
    }
    i = skip(i);
  }
#endif
  steps += ray.steps;
  return ray.tau;
}
template <int mode>
F bool flight(const Params &s, Packet &f, Stats &st, int id, int wave) {
  int band = id % 4;
  double g = band == 0 ? .85 : band == 1 ? .7 : band == 2 ? .4 : 0.;
  double k = s.depth * (band == 0   ? 1.375
                        : band == 1 ? 1.
                        : band == 2 ? .55
                                    : .275);
  double tau;
  if (!wave) {
    f.rng.s = (61002ULL << 40) + U(id);
    f.p = {0, 0, 0};
    f.d = direction(f.rng);
    st = {};
    double total = k * column<mode>(s, f.p, f.d, st.steps);
    f.w = -expm1(-total);
    st.escape = exp(-total);
    if (f.w == 0)
      return false;
    tau = -log1p(-f.rng.draw() * f.w);
  } else
    tau = -log(f.rng.draw());
  double t = walk<true>(s.g, f.p, f.d, -1, 0, 1.e300, tau / k, st.steps);
  if (t < 0) {
    if (!wave)
      st.invalid++;
    else
      st.escape += f.w;
    return false;
  }
  f.p = f.p + f.d * t;
  if (!(fabs(f.p.x) <= 1000 && fabs(f.p.y) <= 1000 && fabs(f.p.z) <= 1000)) {
    st.invalid++;
    return false;
  }
  // Analog absorption. A surviving scatter contributes one HG camera weight.
  if (f.rng.draw() >= .65) {
    st.absorb += f.w;
    return false;
  }
  st.scatter++;
  double u = 1 + g * g - 2 * g * f.d.dot(eye);
  double peel = f.w * (1 - g * g) / (u * sqrt(u)) *
                exp(-k * column<mode>(s, f.p, eye, st.steps));
  st.camera += peel;
  int x = int((f.p.y + 1000) * (M / 2000.)),
      y = int((f.p.z * eye.x - f.p.x * eye.z + 1000) * (M / 2000.));
  if (x >= 0 && y >= 0 && x < M && y < M) {
    double *pixel = s.map + (band * M + y) * M + x;
#ifdef __CUDACC__
    atomicAdd(pixel, peel);
#else
#pragma omp atomic
    *pixel += peel;
#endif
  }
  double c = hg(f.rng.draw(), g);
  f.d = scatter(f.d, c, f.rng);
  return true;
}
#ifdef __CUDACC__
template <int mode> F void step(const Params &s, int i) {
  if (i >= s.n)
    return;
  int j = s.wave ? s.in[i] : i;
  Packet f;
  Stats st;
  if (s.wave) {
    f = s.pack[j];
    st = s.stats[j];
  }
  if (flight<mode>(s, f, st, j + s.start, s.wave)) {
    s.pack[j] = f;
    s.out[atomicAdd(s.count, 1)] = j;
  }
  s.stats[j] = st;
}
#ifdef RT
extern "C" __global__ void __raygen__main() {
  step<2>(params, optixGetLaunchIndex().x);
}
#else
extern "C" __global__ void plain(Params *s) {
  step<0>(*s, blockIdx.x * blockDim.x + threadIdx.x);
}
extern "C" __global__ void __launch_bounds__(128, 8) compact(Params *s) {
  step<0>(*s, blockIdx.x * blockDim.x + threadIdx.x);
}
extern "C" __global__ void __launch_bounds__(128, 8) sparseCompact(Params *s) {
  step<1>(*s, blockIdx.x * blockDim.x + threadIdx.x);
}
extern "C" __global__ void sparse(Params *s) {
  step<1>(*s, blockIdx.x * blockDim.x + threadIdx.x);
}
#endif
#else
extern "C" void cpuRun(double *edges, double *rho, double depth, int n,
                       Stats *stats, double *map) {
  Params s = {};
  s.g.e = edges;
  s.g.rho = rho;
  s.depth = depth;
  s.map = map;
#pragma omp parallel for schedule(dynamic, 1024)
  for (int i = 0; i < n; i++) {
    Packet f;
    Stats st;
    for (int w = 0; w < 128; w++) {
      if (!flight<0>(s, f, st, i, w))
        break;
      if (w == 127)
        st.invalid++;
    }
    stats[i] = st;
  }
}
#endif
#if defined(__CUDACC__) && !defined(RT)
// Identical x-directed, grazing rays at y=1 +/- delta. Float conversion is
// isolated here so that broad-phase quantization can be counted separately.
extern "C" __global__ void grazing(int *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  double delta = ldexp(1. + (i % 1024) / 1024., -26 - (i / 1024) % 16);
  double y = 1 + ((i & 1) ? delta : -delta);
  double a = 0, b = 100;
  Box box = {{0, 0, 0}, {1, 1, 1}};
  bool ref = clip({-1, y, .5}, {1, 0, 0}, box, a, b);
  out[i * 8] = ref != (i % 2 == 0) || (ref && (a != 1 || b != 2));
  float fy = y;
  out[i * 8 + 1] = (fy >= 0 && fy < 1) != (i % 2 == 0);
  // On restart one epsilon inside the next cell, test re-entry into old cell.
  a = 0;
  b = 100;
  out[i * 8 + 2] = clip({1 + delta, .5, .5}, {-1, 0, 0}, box, a, b) && a == 0;
  float origin = 1 + delta;
  out[i * 8 + 3] = (origin - 1.f) == 0.f;
  // The new face belongs to the forward cell. The previous one cannot be hit.
  a = 0;
  b = 100;
  bool self = clip({1, .5, .5}, {1, 0, 0}, box, a, b);
  a = 0;
  b = 100;
  bool next = clip({1, .5, .5}, {1, 0, 0}, {{1, 0, 0}, {2, 1, 1}}, a, b);
  out[i * 8 + 4] = self || !next || a != 0 || b != 1;
  double remaining = (100. + delta) - 100.;
  out[i * 8 + 5] = remaining <= 0;
  float depth = 100. + delta;
  out[i * 8 + 6] = depth - 100.f <= 0;
  out[i * 8 + 7] = -expm1(-delta) <= 0;
}
#endif
