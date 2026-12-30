// Preorder, half-open ranges. next jumps over a whole subtree.
struct Node {
  double lo[8], hi[8], invmin, wmax, floor;
  int b, e, next, leaf;
};
