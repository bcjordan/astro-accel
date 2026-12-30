#pragma once
// Monomials sorted by total degree. Index K is a zero sentinel.
constexpr int K = 286;
struct Vec {
  double x, y, z;
};
struct Range {
  int lo, hi;
};
struct Tile {
  int lo, hi, begin, end;
};
struct Term {
  int lower[3], lower2[3], power[3], deg;
};
struct Shift {
  int sum, mult;
};
// All pointers are host pointers. Only the near-field result and local
// coefficients are copied back by the optional GPU stage.
struct Job {
  int n, ncells, k, p, ntiles, nranges, nfar, nshift;
  double eps2;
  const double *points, *moments;
  const Vec *centers;
  const Tile *tiles;
  const Range *ranges, *far;
  const Term *terms;
  const int *offset;
  const Shift *shift;
  double *locals, *out;
};
using Device = int (*)(Job *);
