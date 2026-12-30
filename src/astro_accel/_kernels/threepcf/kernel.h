#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
constexpr int K = 45, S = 55 * K;
struct Point {
  double x, y, z, w;
};
struct Cell {
  int x, y, z;
};
HD inline Cell cell(Point p) {
  return {(int)floor(p.x / 120.), (int)floor(p.y / 120.),
          (int)floor(p.z / 120.)};
}
HD inline unsigned hashcell(Cell c, unsigned mask) {
  return ((unsigned)c.x * 73856093u ^ (unsigned)c.y * 19349663u ^
          (unsigned)c.z * 83492791u) &
         mask;
}
struct Grid {
  int mask = 1;
  std::vector<int> head, next;
  Grid(int n, const Point *p) : next(n) {
    while (mask < n * 2)
      mask = mask * 2 + 1;
    head.assign(mask + 1, -1);
    for (int i = n - 1; i >= 0; --i) {
      auto h = hashcell(cell(p[i]), mask);
      next[i] = head[h];
      head[h] = i;
    }
  }
};
// Unnormalized associated Legendre recurrence, with the azimuthal factor
// carried by (x - i y)^m on the unit sphere. Normalize only after products.
HD inline void primary(int i, const Point *p, int mask, const int *head,
                       const int *next, double *out, int stride) {
  double re[10][K] = {}, im[10][K] = {}, self[10][K] = {};
  Point a = p[i];
  Cell c = cell(a);
  int used = 0;
  for (int dx = -1; dx <= 1; dx++)
    for (int dy = -1; dy <= 1; dy++)
      for (int dz = -1; dz <= 1; dz++) {
        Cell key = {c.x + dx, c.y + dy, c.z + dz};
        for (int j = head[hashcell(key, mask)]; j >= 0; j = next[j]) {
          Point q = p[j];
          Cell s = cell(q);
          if (s.x != key.x || s.y != key.y || s.z != key.z)
            continue;
          double x = q.x - a.x, y = q.y - a.y, z = q.z - a.z,
                 r2 = x * x + y * y + z * z;
          if (r2 == 0 || r2 >= 14400)
            continue;
          int b = 0;
          while (r2 >= 144. * (b + 1) * (b + 1))
            ++b;
          used |= 1 << b;
          double inv = 1. / sqrt(r2);
          x *= inv;
          y *= inv;
          z *= inv;
          double u = q.w, v = 0;
          for (int m = 0; m <= 8; m++) {
            double prev = 0, cur = 1;
            for (int l = m; l <= 8; l++) {
              int k = l * (l + 1) / 2 + m;
              double r = cur * u, t = cur * v;
              re[b][k] += r;
              im[b][k] += t;
              self[b][k] += r * r + t * t;
              double tmp =
                  ((2 * l + 1) * z * cur - (l + m) * prev) / (l + 1 - m);
              prev = cur;
              cur = tmp;
            }
            double nu = -(2 * m + 1) * (x * u + y * v);
            v = -(2 * m + 1) * (x * v - y * u);
            u = nu;
          }
        }
      }
  for (int b = 0; b < 10; b++)
    if (used & (1 << b))
      for (int d = 0; d <= b; d++)
        if (used & (1 << d)) {
          int base = (b * (b + 1) / 2 + d) * K;
#ifndef __CUDACC__
#pragma omp simd
#endif
          for (int k = 0; k < K; k++)
            out[(base + k) * stride] +=
                a.w * (re[b][k] * re[d][k] + im[b][k] * im[d][k] -
                       (b == d ? self[b][k] : 0.));
        }
}
