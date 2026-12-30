#pragma once
#include "ellipse.h"
struct Pixel {
  double z;
  int pos, adj[8];
};
struct Node {
  int parent, size, tail, next, bucket, level, start, len;
  double total;
};
struct Item {
  double z;
  int age, i;
};
BOTH bool before(Item a, Item b) {
  return a.z > b.z || (a.z == b.z && a.age < b.age);
}
BOTH void push(Item *heap, int &n, Item x) {
  int i = n++;
  while (i && before(x, heap[(i - 1) / 2])) {
    heap[i] = heap[(i - 1) / 2];
    i = (i - 1) / 2;
  }
  heap[i] = x;
}
BOTH Item pop(Item *heap, int &n) {
  Item top = heap[0], x = heap[--n];
  int i = 0;
  while (2 * i + 1 < n) {
    int j = 2 * i + 1;
    if (j + 1 < n && before(heap[j + 1], heap[j]))
      j++;
    if (!before(heap[j], x))
      break;
    heap[i] = heap[j];
    i = j;
  }
  heap[i] = x;
  return top;
}
BOTH int root(Node *t, int i) {
  while (t[i].parent != i) {
    t[i].parent = t[t[i].parent].parent;
    i = t[i].parent;
  }
  return i;
}
// The pre-merge connected set is a prefix of a linked list. Snapshot it
// just once per level, regardless of how many new pixels touch it.
BOTH void snapshot(Node *t, int i, int lev) {
  Node &u = t[i];
  if (u.level != lev) {
    if (u.start != -2 && u.size >= 12) {
      u.start = i;
      u.len = u.size;
    }
    u.level = lev;
  }
}
BOTH void mark(Node *t, Node &a, int *lab) {
  if (a.start < 0)
    return;
  int j = a.start;
  for (int k = 0; k < a.len; k++) {
    lab[j] = a.start + 1;
    j = t[j].next;
  }
}
BOTH void join(Node *t, int i, int j, int lev, int *lab) {
  i = root(t, i);
  j = root(t, j);
  if (i == j)
    return;
  if (t[i].size < t[j].size) {
    int tmp = i;
    i = j;
    j = tmp;
  }
  snapshot(t, i, lev);
  snapshot(t, j, lev);
  Node &a = t[i], &b = t[j];
  // -1 = below npixels, -2 = branched with its descendants already marked.
  if (a.start != -1 && b.start != -1) {
    mark(t, a, lab);
    mark(t, b, lab);
    a.start = -2;
  } else if (b.start != -1) {
    a.start = b.start;
    a.len = b.len;
  }
  t[a.tail].next = j;
  a.tail = b.tail;
  a.size += b.size;
  b.parent = i;
}
BOTH int split(const Pixel *p, int n, Node *t, Item *heap, int *lab) {
  double lo = p[0].z, hi = lo, flux = 0;
  for (int i = 0; i < n; i++) {
    double v = p[i].z;
    lo = fmin(lo, v);
    hi = fmax(hi, v);
    flux += v;
    lab[i] = 0;
  }
  if (n >= 24 && hi > lo) {
    int head[33];
    double cuts[33];
    head[0] = -1;
    for (int j = 1; j <= 32; j++) {
      head[j] = -1;
      double f = (lo + j * ((hi - lo) / 33) - lo) / (hi - lo);
      cuts[j] = lo * pow(hi / lo, f);
    }
    for (int i = 0; i < n; i++) {
      int l = 0, r = 33;
      while (l + 1 < r) {
        int m = (l + r) / 2;
        if (p[i].z > cuts[m])
          l = m;
        else
          r = m;
      }
      t[i].parent = -1;
      t[i].bucket = head[l];
      head[l] = i;
    }
    for (int l = 32; l >= 0; l--) {
      for (int i = head[l]; i >= 0; i = t[i].bucket) {
        t[i] = {i, 1, i, -1, t[i].bucket, l, -1, 0};
        for (int j : p[i].adj)
          if (j >= 0 && t[j].parent >= 0)
            join(t, i, j, l, lab);
      }
    }
  }
  // Number marker seeds in raster order. Reuse the union-find workspace.
  for (int i = 0; i < n; i++)
    t[i].parent = 0;
  int count = 0;
  for (int i = 0; i < n; i++)
    if (lab[i]) {
      int &id = t[lab[i] - 1].parent;
      if (!id)
        id = ++count;
      lab[i] = id;
    }
  if (count < 2) {
    for (int i = 0; i < n; i++)
      lab[i] = 1;
    return 1;
  }
  // Only a marker touching an unassigned pixel can expand. Keep linked
  // membership lists so a contrast rejection re-floods just that basin.
  int len = 0, age = 0;
  for (int i = 0; i < n; i++) {
    t[i].start = -1;
    t[i].total = 0;
    t[i].level = -1;
    if (lab[i]) {
      for (int j : p[i].adj)
        if (j >= 0 && !lab[j]) {
          push(heap, len, {p[i].z, 0, i});
          break;
        }
    }
  }
  for (int i = 0; i < n; i++)
    if (lab[i]) {
      Node &b = t[lab[i] - 1];
      t[i].next = b.start;
      b.start = i;
      b.total += p[i].z;
    }
  int active = count;
  for (int pass = 0;; pass++) {
    while (len) {
      auto u = pop(heap, len);
      for (int j : p[u.i].adj)
        if (j >= 0 && !lab[j]) {
          lab[j] = lab[u.i];
          Node &b = t[lab[j] - 1];
          t[j].next = b.start;
          b.start = j;
          b.total += p[j].z;
          push(heap, len, {fmin(p[j].z, u.z), ++age, j});
        }
    }
    int faint = -1;
    for (int j = 0; j < count; j++)
      if (t[j].start >= 0 && (faint < 0 || t[j].total < t[faint].total))
        faint = j;
    if (active == 1 || t[faint].total / flux >= .005)
      break;
    int first = t[faint].start;
    t[faint].start = -1;
    for (int i = first; i >= 0; i = t[i].next)
      lab[i] = 0;
    for (int i = first; i >= 0; i = t[i].next)
      for (int j : p[i].adj)
        if (j >= 0 && lab[j] && t[j].level != pass) {
          t[j].level = pass;
          push(heap, len, {p[j].z, 0, j});
        }
    active--;
    age = 0;
  }
  int next = 0;
  for (int i = 0; i < count; i++)
    if (t[i].start >= 0)
      t[i].parent = ++next;
  for (int i = 0; i < n; i++)
    lab[i] = t[lab[i] - 1].parent;
  count = next;
  return count;
}
struct Sample {
  double z;
  int pos;
};
BOTH void moments(const Sample *p, int n, int W, double *c, double *rad) {
  int x0 = p[0].pos % W, y0 = p[0].pos / W;
  Sum f, sx, sy;
  for (int i = 0; i < n; i++) {
    double z = p[i].z;
    f.add(z);
    sx.add(z * (p[i].pos % W - x0));
    sy.add(z * (p[i].pos / W - y0));
  }
  double x = sx.val / f.val, y = sy.val / f.val;
  Sum xx, xy, yy;
  for (int i = 0; i < n; i++) {
    double z = p[i].z, u = p[i].pos % W - x0 - x, v = p[i].pos / W - y0 - y;
    xx.add(z * u * u);
    yy.add(z * v * v);
    xy.add(z * u * v);
  }
  double A = xx.val / f.val + 1. / 12, B = yy.val / f.val + 1. / 12,
         C = xy.val / f.val;
  double half = .5 * (A + B), d = hypot(.5 * (A - B), C);
  double a = sqrt(half + d), b = sqrt(half - d), t = .5 * atan2(2 * C, A - B);
  double cs = cos(t), sn = sin(t);
  for (int i = 0; i < n; i++) {
    double u = p[i].pos % W - x0 - x, v = p[i].pos / W - y0 - y;
    double dx = (cs * u + sn * v) / a, dy = (cs * v - sn * u) / b;
    rad[i] = sqrt(dx * dx + dy * dy);
  }
  double cut = 6, rk = 0;
  for (int it = 0; it < 3; it++) {
    Sum num, den;
    for (int i = 0; i < n; i++)
      if (rad[i] <= cut) {
        num.add(rad[i] * p[i].z);
        den.add(p[i].z);
      }
    rk = den.val ? num.val / den.val : 1.;
    cut = 3 * fmax(1., rk);
  }
  double rp = 1;
  for (; rp < 6; rp += .25) {
    double inner = 0, ring = 0;
    for (int i = 0; i < n; i++) {
      if (rad[i] <= rp)
        inner += p[i].z;
      if (rad[i] > .8 * rp && rad[i] <= 1.25 * rp)
        ring += p[i].z;
    }
    if (inner && ring <= .2 * inner * (1.25 * 1.25 - .8 * .8))
      break;
  }
  c[0] = x + x0;
  c[1] = y + y0;
  c[2] = a;
  c[3] = b;
  c[4] = t;
  c[5] = rk;
  c[6] = rp;
  c[7] = A;
  c[8] = B;
  c[9] = C;
}
