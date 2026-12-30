extern "C" __global__ void dual(const double *__restrict__ x,
                                const double *__restrict__ q, const Node *s,
                                const Node *t, const int *sq, const int *qq,
                                int nj, int n, int m, double cut, double *out,
                                long long *count) {
  int lane = threadIdx.x % 32,
      task = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (task >= nj)
    return;
  int root = qq[task], start = sq[blockIdx.y];
  long long work = 0;
  for (int a = root; a < t[root].next;) {
    const Node &u = t[a];
    if (p3_omit<DIM>(u, s[start], cut, lane)) {
      a = u.next;
      continue;
    }
    if (!u.leaf) {
      ++a;
      continue;
    }
    int i = u.b + lane;
    double v[DIM];
#pragma unroll
    for (int k = 0; k < DIM; k++)
      v[k] = q[k * m + (i < u.e ? i : u.b)];
    double sum = 0., c = 0.;
    for (int b = start; b < s[start].next;) {
      const Node &w = s[b];
      if (b != start && p3_omit<DIM>(u, w, cut, lane)) {
        b = w.next;
        continue;
      }
      if (!w.leaf) {
        ++b;
        continue;
      }
      work += (long long)(u.e - u.b) * (w.e - w.b);
      double p = 0.;
#pragma unroll 4
      for (int j = w.b; j < w.e; j++) {
        double r = 0.;
#pragma unroll
        for (int k = 0; k < DIM; k++) {
          double z = v[k] - x[k * n + j];
          r = fma(z, z, r);
        }
        p += exp(fma(-r, x[DIM * n + j], x[(DIM + 1) * n + j]));
      }
      double inc = p - c, ns = sum + inc;
      c = (ns - sum) - inc;
      sum = ns;
      ++b;
    }
    if (i < u.e)
      out[blockIdx.y * m + i] = sum;
    ++a;
  }
  if (!lane)
    count[blockIdx.y * nj + task] = work;
}
extern "C" __global__ void finish(const double *x, const double *q, int n,
                                  int m, int chunks, const double *parts,
                                  double *y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m)
    return;
  double s = 0., c = 0.;
  for (int a = 0; a < chunks; ++a) {
    double v = parts[a * m + i] - c, z = s + v;
    c = (z - s) - v;
    s = z;
  }
  if (s >= 1.e-150) {
    y[i] = log(s);
    return;
  }
  double high = -__longlong_as_double(0x7ff0000000000000LL), total = 0.;
  for (int j = 0; j < n; j++) {
    double r = 0.;
#pragma unroll
    for (int k = 0; k < DIM; ++k) {
      double z = x[k * n + j] - q[k * m + i];
      r = fma(z, z, r);
    }
    double f = x[(DIM + 1) * n + j] - x[DIM * n + j] * r;
    if (f > high) {
      total *= exp(high - f);
      high = f;
    }
    total += exp(f - high);
  }
  y[i] = high + log(total);
}

// Fixed self-KDE: reuse the transpose of every off-diagonal 32x32 tile.
// A cyclic lane permutation carries each column sum with its source.
// The partial matrix gives deterministic ownership, with no FP atomics.
extern "C" __global__ void sym(const double *x, const Node *t, const int *sq,
                               const int *qq, int nj, int n, double cut,
                               double *parts, long long *count) {
  int lane = threadIdx.x % 32,
      task = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (task >= nj)
    return;
  int root = qq[task], start = sq[blockIdx.y];
  long long work = 0;
  for (int a = root; a < t[root].next;) {
    const Node &u = t[a];
    if (t[start].e <= u.b || p3_omit<DIM>(u, t[start], cut, lane)) {
      a = u.next;
      continue;
    }
    if (!u.leaf) {
      ++a;
      continue;
    }
    int i = u.b + lane;
    double v[DIM];
#pragma unroll
    for (int k = 0; k < DIM; k++)
      v[k] = x[k * n + (i < u.e ? i : u.b)];
    for (int b = start; b < t[start].next;) {
      const Node &w = t[b];
      if (w.e <= u.b || p3_omit<DIM>(u, w, cut, lane)) {
        b = w.next;
        continue;
      }
      if (!w.leaf) {
        ++b;
        continue;
      }
      work += (long long)(u.e - u.b) * (w.e - w.b) * (a == b ? 1 : 2);
      double row = 0., col = 0.;
#pragma unroll 4
      for (int k = 0; k < 32; k++) {
        int j = w.b + ((lane + k) & 31);
        double r = 0.;
#pragma unroll
        for (int l = 0; l < DIM; l++) {
          double z = v[l] - x[l * n + (j < w.e ? j : w.b)];
          r = fma(z, z, r);
        }
        double g = i < u.e && j < w.e ? exp(-r * w.invmin) : 0.;
        row += g;
        col = __shfl_sync(0xffffffff, col + g, (lane + 1) & 31);
      }
      if (i < u.e)
        parts[(w.b / 32) * n + i] = row;
      if (a != b && w.b + lane < w.e)
        parts[(u.b / 32) * n + w.b + lane] = col;
      ++b;
    }
    ++a;
  }
  if (!lane)
    count[blockIdx.y * nj + task] = work;
}
