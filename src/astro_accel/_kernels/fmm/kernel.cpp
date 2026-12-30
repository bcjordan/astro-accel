#include "common.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <immintrin.h>
#include <numeric>
#include <vector>
using namespace std;
static Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static double sq(Vec d) { return d.x * d.x + d.y * d.y + d.z * d.z; }
struct Cell {
  int lo, hi;
  double radius;
  Vec c;
  vector<int> children, far;
  vector<Range> near;
};
struct Tables {
  int k = 0;
  Term t[K]{};
  int offset[K + 1]{};
  vector<Shift> shift;
  explicit Tables(int p) {
    int id[11][11][11]{}, fac[11] = {1};
    for (int d = 1; d <= p; d++)
      fac[d] = fac[d - 1] * d;
    for (int d = 0; d <= p; d++)
      for (int x = 0; x <= d; x++)
        for (int y = 0; y <= d - x; y++) {
          int z = d - x - y;
          id[x][y][z] = k;
          auto &a = t[k++];
          a.deg = d;
          a.power[0] = x;
          a.power[1] = y;
          a.power[2] = z;
          for (int l = 0; l < 3; l++) {
            auto lower = [&](int h) {
              return a.power[l] < h ? K
                                    : id[x - h * (l == 0)][y - h * (l == 1)]
                                        [z - h * (l == 2)];
            };
            a.lower[l] = lower(1);
            a.lower2[l] = lower(2);
          }
        }
    // Rows are target indices i; columns are source indices j with |i+j| <= p.
    for (int i = 0; i < k; i++) {
      for (int j = 0; j < k && t[j].deg + t[i].deg <= p; j++) {
        int h[3], b = 1;
        for (int l = 0; l < 3; l++) {
          int x = t[i].power[l], y = t[j].power[l];
          h[l] = x + y;
          b *= fac[x + y] / fac[x] / fac[y];
        }
        shift.push_back({id[h[0]][h[1]][h[2]], b});
      }
      offset[i + 1] = int(shift.size());
    }
  }
  template <class T> void powers(Vec d, T *u) const {
    T a[3][11] = {{1}, {1}, {1}};
    for (int j = 1; j <= t[k - 1].deg; j++) {
      a[0][j] = a[0][j - 1] * T(d.x);
      a[1][j] = a[1][j - 1] * T(d.y);
      a[2][j] = a[2][j - 1] * T(d.z);
    }
    for (int i = 0; i < k; i++) {
      auto r = t[i].power;
      u[i] = a[0][r[0]] * a[1][r[1]] * a[2][r[2]];
    }
  }
};
struct Tree {
  const int n;
  const double *x;
  vector<int> permutation, tmp;
  vector<Cell> cells;
  vector<int> levels[31], leaves;
  Tree(int n, const double *x) : n(n), x(x), permutation(n), tmp(n) {
    iota(permutation.begin(), permutation.end(), 0);
    auto [lo, hi] = bounds(0, n);
    Vec d = hi - lo;
    split(0, n, lo, max({d.x, d.y, d.z}), 0);
    visit(0, 0, 1);
  }
  Vec point(int i) const {
    int j = permutation[i];
    return {x[j], x[n + j], x[2 * n + j]};
  }
  pair<Vec, Vec> bounds(int l, int h) const {
    Vec a = point(l), b = a;
    for (int i = l + 1; i < h; i++) {
      auto q = point(i);
      a = {min(a.x, q.x), min(a.y, q.y), min(a.z, q.z)};
      b = {max(b.x, q.x), max(b.y, q.y), max(b.z, q.z)};
    }
    return {a, b};
  }
  // Stable radix partition, one xyz bit triplet per level.
  int split(int l, int h, Vec low, double width, int depth) {
    auto [a, b] = bounds(l, h);
    Vec c = {(a.x + b.x) * .5, (a.y + b.y) * .5, (a.z + b.z) * .5};
    double r = 0;
    for (int i = l; i < h; i++)
      r = max(r, sq(point(i) - c));
    int u = cells.size();
    cells.push_back(Cell{l, h, sqrt(r), c, {}, {}, {}});
    levels[depth].push_back(u);
    if (h - l <= 128 || depth == 30 || r == 0) {
      leaves.push_back(u);
      return u;
    }
    double w = width * .5;
    auto key = [&](Vec v) {
      return (v.x >= low.x + w) + 2 * (v.y >= low.y + w) +
             4 * (v.z >= low.z + w);
    };
    int pos[9] = {l};
    for (int i = l; i < h; i++)
      pos[key(point(i)) + 1]++;
    for (int j = 1; j <= 8; j++)
      pos[j] += pos[j - 1];
    for (int i = l; i < h; i++)
      tmp[pos[key(point(i))]++] = permutation[i];
    copy(tmp.begin() + l, tmp.begin() + h, permutation.begin() + l);
    for (int j = 0; j < 8; j++) {
      int start = j ? pos[j - 1] : l;
      if (start == pos[j])
        continue;
      Vec origin = {low.x + w * (j & 1), low.y + w * ((j >> 1) & 1),
                    low.z + w * (j >> 2)};
      int child = split(start, pos[j], origin, w, depth + 1);
      cells[u].children.push_back(child);
    }
    return u;
  }
  // A directed walk. Source leaves arrive in Morton order, so adjacent
  // near spans can be merged without assigning any extra interactions.
  void visit(int u, int v, int parallel) {
    auto &a = cells[u], &b = cells[v];
    double r = a.radius + b.radius, d2 = sq(a.c - b.c);
    if (d2 > 0 && r * r <= .11 * .11 * d2) {
      a.far.push_back(v);
      return;
    }
    if (!a.children.empty() && (b.children.empty() || a.radius >= b.radius)) {
      if (parallel && a.children.size() > 1) {
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < int(a.children.size()); i++)
          visit(a.children[i], v, 0);
      } else
        for (int i : a.children)
          visit(i, v, parallel);
    } else if (!b.children.empty()) {
      for (int j : b.children)
        visit(u, j, 0);
    } else {
      if (!a.near.empty() && a.near.back().hi == b.lo)
        a.near.back().hi = b.hi;
      else
        a.near.push_back({b.lo, b.hi});
    }
  }
};
// Each raw moment stores m (center - particle)^alpha. No factorial.
void upward(const Tables &tab, const Tree &tree, const double *mass,
            double *moments) {
  for (int depth = 30; depth >= 0; depth--) {
    auto &ids = tree.levels[depth];
    if (ids.empty())
      continue;
#pragma omp parallel for schedule(dynamic, 8)
    for (int h = 0; h < int(ids.size()); h++) {
      int u = ids[h];
      auto &a = tree.cells[u];
      double *m = moments + u * tab.k, z[K];
      if (a.children.empty()) {
        for (int j = a.lo; j < a.hi; j++) {
          tab.powers(a.c - tree.point(j), z);
          double w = mass[tree.permutation[j]];
          for (int i = 0; i < tab.k; i++)
            m[i] += w * z[i];
        }
      } else
        for (int v : a.children) {
          tab.powers(a.c - tree.cells[v].c, z);
          const double *b = moments + v * tab.k;
          for (int i = 0; i < tab.k; i++)
            for (int s = tab.offset[i]; s < tab.offset[i + 1]; s++) {
              auto f = tab.shift[s];
              m[f.sum] += b[i] * f.mult * z[s - tab.offset[i]];
            }
        }
    }
  }
}
// Homogeneous generating-function recurrence for (q+2R.h+h.h)^(-1/2).
template <class T>
void m2l(const Tables &tab, const Tree &tree, double eps2,
         const double *moments, double *locals) {
#pragma omp parallel for schedule(dynamic, 1)
  for (int u = 0; u < int(tree.cells.size()); u++) {
    auto &a = tree.cells[u];
    if (a.far.empty())
      continue;
    T acc[K] = {}, coef[K + 1];
    coef[K] = 0;
    for (int v : a.far) {
      auto d = a.c - tree.cells[v].c;
      T x = d.x, y = d.y, z = d.z, q = T(1) / (x * x + y * y + z * z + T(eps2));
      coef[0] = sqrt(q);
      for (int i = 1; i < tab.k; i++) {
        auto &t = tab.t[i];
        auto b = t.lower, c = t.lower2;
        T linear = x * coef[b[0]] + y * coef[b[1]] + z * coef[b[2]];
        T quad = coef[c[0]] + coef[c[1]] + coef[c[2]];
        coef[i] =
            -q / T(t.deg) * (T(2 * t.deg - 1) * linear + T(t.deg - 1) * quad);
      }
      for (int i = 0; i < tab.k; i++) {
        T value = 0;
        const double *m = moments + v * tab.k;
        for (int s = tab.offset[i]; s < tab.offset[i + 1]; s++) {
          auto f = tab.shift[s];
          value += T(f.mult) * coef[f.sum] * T(m[s - tab.offset[i]]);
        }
        acc[i] += value;
      }
    }
    copy(acc, acc + tab.k, locals + u * tab.k);
  }
}
template <class T>
void downward(const Tables &tab, const Tree &tree, double *locals,
              double *out) {
  for (int depth = 0; depth <= 30; depth++) {
    auto &ids = tree.levels[depth];
    if (ids.empty())
      continue;
#pragma omp parallel for schedule(dynamic, 8)
    for (int h = 0; h < int(ids.size()); h++) {
      int u = ids[h];
      auto &a = tree.cells[u];
      const double *b = locals + u * tab.k;
      for (int v : a.children) {
        double z[K];
        tab.powers(tree.cells[v].c - a.c, z);
        for (int i = 0; i < tab.k; i++) {
          double sum = 0;
          for (int s = tab.offset[i]; s < tab.offset[i + 1]; s++) {
            auto f = tab.shift[s];
            sum += b[f.sum] * f.mult * z[s - tab.offset[i]];
          }
          locals[v * tab.k + i] += sum;
        }
      }
      if (a.children.empty())
        for (int j = a.lo; j < a.hi; j++) {
          T z[K + 1], ax = 0, ay = 0, az = 0, pot = 0;
          z[K] = 0;
          tab.powers(tree.point(j) - a.c, z);
          for (int i = 0; i < tab.k; i++) {
            T w = T(b[i]);
            auto &t = tab.t[i];
            pot -= w * z[i];
            ax += T(t.power[0]) * w * z[t.lower[0]];
            ay += T(t.power[1]) * w * z[t.lower[1]];
            az += T(t.power[2]) * w * z[t.lower[2]];
          }
          out[j] += ax;
          out[tree.n + j] += ay;
          out[2 * tree.n + j] += az;
          out[3 * tree.n + j] += pot;
        }
    }
  }
}
// Source-vectorized FP64 P2P, adapted from astro_accel's gravity sqrt path.
using V = __m256d;
static V splat(double d) { return _mm256_set1_pd(d); }
static double reduce4(V v) {
  auto t = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
  return t[0] + t[1];
}
void near_cpu(const Job &job) {
  int n = job.n;
  const double *x = job.points, *m = x + 3 * n;
#pragma omp parallel for schedule(dynamic, 1)
  for (int h = 0; h < job.ntiles; h++) {
    Tile t = job.tiles[h];
    for (int i = t.lo; i < t.hi; i++) {
      V ax = {}, ay = {}, az = {}, pot = {};
      double a = 0, b = 0, c = 0, p = 0;
      for (int s = t.begin; s < t.end; s++) {
        int j = job.ranges[s].lo, end = job.ranges[s].hi;
        for (; j + 4 <= end; j += 4) {
          V dx = _mm256_loadu_pd(x + j) - splat(x[i]);
          V dy = _mm256_loadu_pd(x + n + j) - splat(x[n + i]);
          V dz = _mm256_loadu_pd(x + 2 * n + j) - splat(x[2 * n + i]);
          V r = splat(1) /
                _mm256_sqrt_pd(dx * dx + dy * dy + dz * dz + splat(job.eps2));
          if (unsigned(i - j) < 4)
            r[i - j] = 0;
          V w = r * _mm256_loadu_pd(m + j), f = w * (r * r);
          ax += dx * f;
          ay += dy * f;
          az += dz * f;
          pot -= w;
        }
        for (; j < end; j++)
          if (i != j) {
            double dx = x[j] - x[i], dy = x[n + j] - x[n + i],
                   dz = x[2 * n + j] - x[2 * n + i];
            double r = 1 / sqrt(dx * dx + dy * dy + dz * dz + job.eps2),
                   w = m[j] * r, f = w * (r * r);
            a += dx * f;
            b += dy * f;
            c += dz * f;
            p -= w;
          }
      }
      job.out[i] = a + reduce4(ax);
      job.out[n + i] = b + reduce4(ay);
      job.out[2 * n + i] = c + reduce4(az);
      job.out[3 * n + i] = p + reduce4(pot);
    }
  }
}
extern "C" int solve(int n, const double *x, const double *mass, double e,
                     int p, int mixed, Device gpu, double *result,
                     long long *stats) try {
  Tree tree(n, x);
  Tables tab(p);
  int nc = tree.cells.size(), k = tab.k;
  vector<double> points(4 * n), out(4 * n), moments(size_t(nc) * k),
      locals(size_t(nc) * k);
  vector<Vec> centers;
  vector<Range> ranges, far;
  vector<Tile> tiles;
  long long pairs = 0, near_pairs = 0;
  for (int u = 0; u < nc; u++) {
    auto &a = tree.cells[u];
    centers.push_back(a.c);
    for (int v : a.far) {
      far.push_back({u, v});
      pairs += 1LL * (a.hi - a.lo) * (tree.cells[v].hi - tree.cells[v].lo);
    }
    if (!a.children.empty())
      continue;
    int begin = ranges.size();
    for (auto r : a.near) {
      ranges.push_back(r);
      near_pairs += 1LL * (a.hi - a.lo) * (r.hi - r.lo);
    }
    for (int j = a.lo; j < a.hi; j += 32)
      tiles.push_back({j, min(j + 32, a.hi), begin, int(ranges.size())});
  }
  if (pairs + near_pairs != 1LL * n * n)
    return -2;
  stats[0] = nc;
  stats[1] = tree.leaves.size();
  stats[2] = far.size();
  stats[3] = near_pairs - n;
  stats[4] = pairs;
  for (int j = 0; j < n; j++) {
    int i = tree.permutation[j];
    for (int l = 0; l < 3; l++)
      points[l * n + j] = x[l * n + i];
    points[3 * n + j] = mass[i];
  }
  upward(tab, tree, mass, moments.data());
  Job job = {n,
             nc,
             k,
             p,
             int(tiles.size()),
             int(ranges.size()),
             int(far.size()),
             int(tab.shift.size()),
             e,
             points.data(),
             moments.data(),
             centers.data(),
             tiles.data(),
             ranges.data(),
             far.data(),
             tab.t,
             tab.offset,
             tab.shift.data(),
             locals.data(),
             out.data()};
  if (gpu) {
    int err = gpu(&job);
    if (err)
      return err;
  } else {
    near_cpu(job);
    (mixed ? m2l<float> : m2l<double>)(tab, tree, e, moments.data(),
                                       locals.data());
  }
  (mixed ? downward<float> : downward<double>)(tab, tree, locals.data(),
                                               out.data());
  for (int j = 0; j < n; j++)
    for (int l = 0; l < 4; l++)
      result[l * n + tree.permutation[j]] = out[l * n + j];
  return 0;
} catch (...) {
  return -1;
}
