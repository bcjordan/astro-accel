// P3. Include node.h first. All 32 lanes must participate.
// s.wmax is the largest source log amplitude and s.invmin the smallest
// inverse twice-variance. q.floor is a shared lower log mass. Both sides
// tighten under subdivision. cut is log(relative budget / source count).
// One warp owns one disjoint query subtree x source subtree. Evaluate
// the shared AABB bound cooperatively before descending either side.
template <int D>
__device__ inline bool p3_omit(const Node &q, const Node &s, double cut,
                               int lane) {
  double z =
      lane < D
          ? fmax(0., fmax(q.lo[lane] - s.hi[lane], s.lo[lane] - q.hi[lane]))
          : 0.;
  double r = z * z;
#pragma unroll
  for (int j = 4; j; j /= 2)
    r += __shfl_down_sync(0xffffffff, r, j);
  double u = __shfl_sync(0xffffffff, r, 0) * s.invmin * (1. - 1.e-13);
  return u > 18. && s.wmax - u < q.floor + cut;
}
