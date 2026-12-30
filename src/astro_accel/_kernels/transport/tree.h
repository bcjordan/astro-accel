struct Box {
  V lo, hi;
};
F double small(double a, double b) { return a < b ? a : b; }
F double big(double a, double b) { return a > b ? a : b; }
F Box mergeBox(Box a, Box b) {
  return {{small(a.lo.x, b.lo.x), small(a.lo.y, b.lo.y), small(a.lo.z, b.lo.z)},
          {big(a.hi.x, b.hi.x), big(a.hi.y, b.hi.y), big(a.hi.z, b.hi.z)}};
}
// Heap order with implicit escape links: ascend over completed right children.
F int skip(int i) {
  while (i & 1)
    i >>= 1;
  return i ? i + 1 : 0;
}
F bool inside(V p, V q, double h) {
  double x = p.x - q.x, y = p.y - q.y, z = p.z - q.z;
  return x * x + y * y + z * z <= h * h;
}
