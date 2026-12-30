#include "node.h"
#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <numeric>
using namespace std;
static_assert(sizeof(Node) == 168);

struct Builder {
  const double *x, *inv, *w;
  int *p, d, leaf, used;
  Node *t;
  void build(int b, int e) {
    Node &a = t[used++];
    a.b = b;
    a.e = e;
    a.leaf = (e - b <= leaf);
    fill_n(a.lo, d, INFINITY);
    fill_n(a.hi, d, -INFINITY);
    a.invmin = INFINITY;
    a.wmax = -INFINITY;
    a.floor = INFINITY;
    for (int j = b; j < e; ++j) {
      int i = p[j];
      for (int k = 0; k < d; ++k) {
        a.lo[k] = min(a.lo[k], x[i * d + k]);
        a.hi[k] = max(a.hi[k], x[i * d + k]);
      }
      a.invmin = min(a.invmin, inv[i]);
      a.wmax = max(a.wmax, w[i]);
      a.floor = min(a.floor, w[i]);
    }
    int axis = 0;
    for (int k = 1; k < d; ++k)
      if (a.hi[k] - a.lo[k] > a.hi[axis] - a.lo[axis])
        axis = k;
    auto less = [&](int i, int j) {
      if (x[i * d + axis] != x[j * d + axis])
        return x[i * d + axis] < x[j * d + axis];
      for (int k = 0; k < d; k++)
        if (x[i * d + k] != x[j * d + k])
          return x[i * d + k] < x[j * d + k];
      return inv[i] < inv[j];
    };
    if (a.leaf)
      sort(p + b, p + e, less);
    else {
      int m = b + ((e - b + leaf - 1) / leaf / 2) * leaf;
      nth_element(p + b, p + m, p + e, less);
      build(b, m);
      build(m, e);
    }
    a.next = used;
  }
};
extern "C" int tree(const double *x, const double *inv, const double *w, int n,
                    int d, int leaf, int *p, Node *t) {
  iota(p, p + n, 0);
  Builder b{x, inv, w, p, d, leaf, 0, t};
  b.build(0, n);
  return b.used;
}
inline bool omit(const Node &q, const Node &s, int d, double cut) {
  double r = 0;
  for (int k = 0; k < d; ++k) {
    double v = max(0., max(q.lo[k] - s.hi[k], s.lo[k] - q.hi[k]));
    r += v * v;
  }
  double u = r * s.invmin * (1. - 1.e-13);
  return u > 18. && s.wmax - u < q.floor + cut;
}

// Vector libm, one query against four consecutive sources per lane group.
extern "C" __m256d _ZGVdN4v_exp(__m256d);
template <int D>
inline double tile(const double *x, const double *q, int n, int m, int i, int b,
                   int e) {
  __m256d v = _mm256_setzero_pd();
  int j = b;
  for (; j + 4 <= e; j += 4) {
    __m256d r = _mm256_setzero_pd();
    for (int k = 0; k < D; ++k) {
      auto z = _mm256_sub_pd(_mm256_loadu_pd(x + k * n + j),
                             _mm256_set1_pd(q[k * m + i]));
      r = _mm256_fmadd_pd(z, z, r);
    }
    auto z = _mm256_fnmadd_pd(r, _mm256_loadu_pd(x + D * n + j),
                              _mm256_loadu_pd(x + (D + 1) * n + j));
    // Half exponent plus squaring avoids exceptional libm lanes while
    // retaining subnormals. exp(-750) is already below FP64 range.
    auto h = _ZGVdN4v_exp(_mm256_max_pd(_mm256_set1_pd(-375.),
                                        _mm256_mul_pd(z, _mm256_set1_pd(.5))));
    v = _mm256_fmadd_pd(h, h, v);
  }
  double tmp[4];
  _mm256_storeu_pd(tmp, v);
  double sum = (tmp[0] + tmp[2]) + (tmp[1] + tmp[3]);
  for (; j < e; j++) {
    double r = 0;
    for (int k = 0; k < D; k++) {
      double z = x[k * n + j] - q[k * m + i];
      r += z * z;
    }
    sum += exp(x[(D + 1) * n + j] - x[D * n + j] * r);
  }
  return sum;
}
struct Eval {
  const double *x, *q;
  const Node *s, *t;
  int n, m, d;
  double cut;
  double *y, *c;
  long long visit(int a, int b) {
    const Node &u = t[a];
    const Node &v = s[b];
    if (omit(u, v, d, cut))
      return 0;
    if (!u.leaf && (v.leaf || u.e - u.b >= v.e - v.b))
      return visit(a + 1, b) + visit(t[a + 1].next, b);
    if (!v.leaf)
      return visit(a, b + 1) + visit(a, s[b + 1].next);
    for (int i = u.b; i < u.e; ++i) {
      double z = 0;
#define CASE(K)                                                                \
  case K:                                                                      \
    z = tile<K>(x, q, n, m, i, v.b, v.e);                                      \
    break
      switch (d) {
        CASE(1);
        CASE(2);
        CASE(3);
        CASE(4);
        CASE(5);
        CASE(6);
        CASE(7);
        CASE(8);
      }
#undef CASE
      double w = z - c[i], r = y[i] + w;
      c[i] = (r - y[i]) - w;
      y[i] = r;
    }
    return (long long)(u.e - u.b) * (v.e - v.b);
  }
  double stable(int i) {
    double high = -INFINITY, total = 0;
    for (int j = 0; j < n; j++) {
      double r = 0;
      for (int k = 0; k < d; k++) {
        double z = x[k * n + j] - q[k * m + i];
        r += z * z;
      }
      double f = x[(d + 1) * n + j] - x[d * n + j] * r;
      if (f > high) {
        total *= exp(high - f);
        high = f;
      }
      total += exp(f - high);
    }
    return high + log(total);
  }
};
extern "C" long long evaluate(const double *x, const double *q, const Node *s,
                              const Node *t, const int *jobs, int count, int n,
                              int m, int d, double cut, double *y, double *c) {
  Eval ev{x, q, s, t, n, m, d, cut, y, c};
  long long pairs = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : pairs)
  for (int a = 0; a < count; a++)
    pairs += ev.visit(jobs[a], 0);
#pragma omp parallel for
  for (int i = 0; i < m; i++)
    y[i] = y[i] < 1.e-150 ? ev.stable(i) : log(y[i]);
  return pairs;
}

// Fixed self-KDE: a leaf pair has one kernel matrix. Accumulate its row
// and column sums in deterministic, independent OpenMP stripes.
extern "C" long long symmetric5(const double *x, const Node *t, const int *jobs,
                                int count, int n, double cut, double *parts,
                                double *y) {
  long long pairs = 0;
  const int stripes = min(count, 32);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : pairs)
  for (int h = 0; h < stripes; ++h) {
    double *local = parts + (long long)h * n;
    for (int job = h; job < count; job += stripes) {
      const Node &u = t[jobs[job]];
      for (int a = 0; a < t[0].next;) {
        const Node &v = t[a];
        if (v.e <= u.b || omit(u, v, 5, cut)) {
          a = v.next;
          continue;
        }
        if (!v.leaf) {
          ++a;
          continue;
        }
        ++a;
        pairs += (long long)(u.e - u.b) * (v.e - v.b) * (u.b == v.b ? 1 : 2);
        alignas(32) double cols[128] = {};
        for (int i = u.b; i < u.e; i++) {
          __m256d row = _mm256_setzero_pd();
          int j = v.b;
          for (; j + 4 <= v.e; j += 4) {
            auto r = _mm256_setzero_pd();
            for (int k = 0; k < 5; k++) {
              auto z = _mm256_sub_pd(_mm256_loadu_pd(x + k * n + j),
                                     _mm256_set1_pd(x[k * n + i]));
              r = _mm256_fmadd_pd(z, z, r);
            }
            auto z = _mm256_mul_pd(r, _mm256_set1_pd(-.5 * u.invmin));
            auto g = _ZGVdN4v_exp(_mm256_max_pd(_mm256_set1_pd(-375.), z));
            auto w = _mm256_mul_pd(g, g);
            row = _mm256_add_pd(row, w);
            double *dst = cols + (j - v.b);
            _mm256_store_pd(dst, _mm256_add_pd(_mm256_load_pd(dst), w));
          }
          double tmp[4];
          _mm256_storeu_pd(tmp, row);
          double sum = (tmp[0] + tmp[2]) + (tmp[1] + tmp[3]);
          for (; j < v.e; j++) {
            double r = 0;
            for (int k = 0; k < 5; k++) {
              double z = x[k * n + i] - x[k * n + j];
              r += z * z;
            }
            double val = exp(-r * u.invmin);
            sum += val;
            cols[j - v.b] += val;
          }
          local[i] += sum;
        }
        if (v.b != u.b)
          for (int j = v.b; j < v.e; j++)
            local[j] += cols[j - v.b];
      }
    }
  }
#pragma omp parallel for
  for (int i = 0; i < n; i++) {
    double sum = 0;
    for (int h = 0; h < stripes; h++)
      sum += parts[(long long)h * n + i];
    y[i] = log(sum);
  }
  return pairs;
}
