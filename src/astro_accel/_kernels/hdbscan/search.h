#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
#ifdef __CUDACC__
#define FN __device__ __host__ __forceinline__
#else
#include <immintrin.h>
#define FN inline
#endif
using namespace std;
using Clock = chrono::steady_clock;
// Finite inputs only. Ordered comparisons avoid libm calls on the CPU.
FN double larger(double a, double b) { return a > b ? a : b; }
FN double smaller(double a, double b) { return a < b ? a : b; }
struct Edge {
  double w;
  int a, b;
  FN bool operator<(const Edge &t) const {
    return w < t.w || (w == t.w && (a < t.a || (a == t.a && b < t.b)));
  }
};
constexpr int none = 0x7fffffff;
constexpr Edge missing = {INFINITY, none, none};
struct Box {
  double lo[6], hi[6];
  double core;
  int start, end, group, axis;
  double split;
};
struct DSU {
  vector<int> p;
  DSU(int n) : p(n, -1) {}
  int root(int a) {
    while (p[a] >= 0) {
      if (p[p[a]] >= 0)
        p[a] = p[p[a]];
      a = p[a];
    }
    return a;
  }
  bool join(int a, int b) {
    a = root(a);
    b = root(b);
    if (a == b)
      return false;
    if (p[a] > p[b])
      swap(a, b);
    p[a] += p[b];
    p[b] = a;
    return true;
  }
};
// Balanced heap layout. The query and reference trees share geometry.
template <int D> struct Tree {
  int n, L = 1, F;
  vector<int> id, group, seed;
  vector<Box> box;
  vector<double> x, core, limit;
  vector<unsigned> frontier;
  vector<Edge> found;
  Tree(int count, const double *input)
      : n(count), id(n), group(n), seed(n), x(n * D), core(n), limit(n),
        found(n, missing) {
    while ((n + L - 1) / L > 16)
      L *= 2;
    F = min(L, 32);
    box.resize(2 * L);
    frontier.resize(L);
    iota(id.begin(), id.end(), 0);
    build(1, 0, n, input, 0, L);
    for (int d = 0; d < D; d++)
      for (int i = 0; i < n; i++)
        x[d * n + i] = input[D * id[i] + d];
  }
  void build(int j, int a, int b, const double *input, int first, int stop) {
    Box &u = box[j];
    u.start = a;
    u.end = b;
    u.group = -1;
    double width = -1;
    for (int d = 0; d < D; d++) {
      double l = INFINITY, h = -INFINITY;
      for (int i = a; i < b; i++) {
        double v = input[id[i] * D + d];
        l = min(l, v);
        h = max(h, v);
      }
      u.lo[d] = l;
      u.hi[d] = h;
      if (h - l > width) {
        width = h - l;
        u.axis = d;
      }
    }
    if (j >= L)
      return;
    // Exact leaf boundaries must agree with the inverse map in query().
    int mid = (first + stop) / 2;
    int m = int((int64_t(mid) * n) / L), d = u.axis;
    nth_element(id.begin() + a, id.begin() + m, id.begin() + b,
                [=](int s, int t) {
                  double l = input[D * s + d], r = input[D * t + d];
                  return l < r || (l == r && s < t);
                });
    u.split = input[D * id[m] + d];
    build(2 * j, a, m, input, first, mid);
    build(2 * j + 1, m, b, input, mid, stop);
  }
  // Dual-tree traversal down to a 32-bit reference frontier per query leaf.
  // All descendants of a pruned pair are outside the current component caps.
  unsigned pairs(const Box &q, int j, double cap) {
    const Box &r = box[j];
    if ((q.group >= 0 && q.group == r.group) || r.core > cap)
      return 0;
    double d2 = 0;
    for (int d = 0; d < D; d++) {
      double v = max(0., max(q.lo[d] - r.hi[d], r.lo[d] - q.hi[d]));
      d2 += v * v;
    }
    if (sqrt(d2) > cap)
      return 0;
    if (j >= F)
      return 1u << (j - F);
    return pairs(q, 2 * j, cap) | pairs(q, 2 * j + 1, cap);
  }
  void update() {
#pragma omp parallel for schedule(static)
    for (int j = L; j < 2 * L; j++) {
      Box &q = box[j];
      q.core = INFINITY;
      q.group = group[q.start];
      for (int i = q.start; i < q.end; i++) {
        q.core = min(q.core, core[i]);
        if (q.group != group[i])
          q.group = -1;
      }
    }
    for (int j = L - 1; j; j--) {
      auto &a = box[2 * j], &b = box[2 * j + 1];
      box[j].group = a.group == b.group ? a.group : -1;
      box[j].core = min(a.core, b.core);
    }
#pragma omp parallel for schedule(dynamic, 32)
    for (int j = L; j < 2 * L; j++) {
      auto &q = box[j];
      double cap = -1;
      for (int i = q.start; i < q.end; i++)
        if (core[i] <= limit[i])
          cap = max(cap, limit[i]);
      frontier[j - L] = cap < 0 ? 0 : pairs(q, 1, cap);
    }
  }
};
template <int D> struct Search {
  int n, L, F;
  const double *x;
  const int *id, *group;
  const Box *box;
  const unsigned *frontier;
  double *core;
  const double *limit;
  int *seed;
  Edge *found;
  // One point descends only the surviving reference subtrees. The heap permits
  // a register bit stack of deferred siblings, even on the L4.
  template <bool KNN, int K> FN void query(int i, int k) const {
    double a[D], near[K];
    int target = -1;
    double nearest = INFINITY;
    if (KNN) {
      for (int z = 0; z < K; z++)
        near[z] = INFINITY;
    }
    double cap = KNN ? INFINITY : limit[i];
    Edge best = {cap, none, none};
    if (!KNN && core[i] > cap) {
      found[i] = missing;
      return;
    }
    for (int d = 0; d < D; d++)
      a[d] = x[d * n + i];
    int leaf = int(((long long)(i + 1) * L - 1) / n);
    unsigned mask = KNN ? ~0u : frontier[leaf];
    int j = 1;
    unsigned pending = 0;
    while (j) {
      const Box &u = box[j];
      bool skip = !KNN && ((j >= F && j < 2 * F && !(mask & (1u << (j - F)))) ||
                           u.group == group[i] || u.core > cap);
      if (!skip) {
        double d2 = 0;
        for (int d = 0; d < D; d++) {
          double v = larger(0., larger(u.lo[d] - a[d], a[d] - u.hi[d]));
          d2 += v * v;
        }
        skip = KNN ? d2 > cap : sqrt(d2) > cap;
      }
      if (!skip && j < L) {
        pending = (pending << 1) | 1u;
        j = j * 2 + (a[u.axis] >= u.split);
        continue;
      }
      if (!skip) {
        int s = u.start;
#ifdef __CUDACC__
        constexpr int W = 1;
#else
        constexpr int W = 4;
#endif
        for (; s < u.end; s += W) {
          double dist[W];
#ifndef __CUDACC__
          if (s + 4 <= n) {
            __m256d vs = _mm256_setzero_pd();
            for (int d = 0; d < D; d++) {
              __m256d v = _mm256_sub_pd(_mm256_set1_pd(a[d]),
                                        _mm256_loadu_pd(x + d * n + s));
              vs = _mm256_add_pd(vs, _mm256_mul_pd(v, v));
            }
            _mm256_storeu_pd(dist, vs);
          } else
#endif
            for (int t = 0; t < W && s + t < u.end; t++) {
              double v2 = 0;
              for (int d = 0; d < D; d++) {
                double v = a[d] - x[d * n + s + t];
                v2 += v * v;
              }
              dist[t] = v2;
            }
          for (int t = 0; t < W && s + t < u.end; t++) {
            int h = s + t;
            double r = dist[t];
            if (KNN) {
              if (i != h && r < nearest) {
                nearest = r;
                target = h;
              }
              if (r < cap) {
                for (int z = 0; z < K; z++) {
                  double v = near[z];
                  near[z] = smaller(v, r);
                  r = larger(v, r);
                }
                cap = near[k - 1];
              }
            } else if (group[h] != group[i] && core[h] <= cap) {
              double w = larger(larger(core[i], core[h]), sqrt(r));
              int p = id[i], q = id[h];
              Edge e = {w, p < q ? p : q, p < q ? q : p};
              if (e < best) {
                best = e;
                cap = w;
              }
            }
          }
        }
      }
      while (j > 1 && !(pending & 1u)) {
        j >>= 1;
        pending >>= 1;
      }
      if (j == 1)
        break;
      j ^= 1;
      pending ^= 1u;
    }
    if (KNN) {
      core[i] = sqrt(cap);
      seed[i] = target;
    } else
      found[i] = best.a == none ? missing : best;
  }
};
