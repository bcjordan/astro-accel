// One batch is packed as [slit, channel, pixel]. Only span IDs are sorted.
// sort keys include slit number. All sums follow stable detector order.
extern "C" __global__ void prepare(int count, int p, int spans,
                                   const double *data, int *keys, double *basis,
                                   int *bad) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  int s = i / p;
  const double *q = data + 4 * s * p + i;
  if (!(q[0] >= 0 && q[0] < spans && isfinite(q[p]) && isfinite(q[2 * p]) &&
        q[3 * p] >= 0 && isfinite(q[3 * p]) && q[4 * p] > 0 &&
        isfinite(q[4 * p]))) {
    atomicExch(bad, 1);
    return;
  }
  int j = int(q[0]);
  double t = q[0] - j, u = 1 - t, y = q[p];
  keys[i] = q[3 * p] == 0 ? (count / p) * spans : s * spans + j;
  double b[4] = {u * u * u / 6, (4 - 6 * t * t + 3 * t * t * t) / 6,
                 (4 - 6 * u * u + 3 * u * u * u) / 6, t * t * t / 6};
  for (int k = 0; k < 4; k++) {
    basis[i * 8 + 2 * k] = b[k];
    basis[i * 8 + 2 * k + 1] = b[k] * y;
  }
}
// Directly assemble one diagonal/off-diagonal block row of the SPD system.
// 8 coefficients per node, 136 doubles = D, upper off-diagonal R, RHS.
extern "C" __global__ void
assemble(int nodes, int m, int p, int spans, double ridge, const double *data,
         const double *basis, const long long *order, const int *offsets,
         const unsigned char *mask, double *sys, const int *active) {
  int node = blockIdx.x;
  if (node >= nodes || !active[node / m])
    return;
  int s = node / m, base = (node % m) * 8;
  int i = threadIdx.x / 9, j = threadIdx.x % 9;
  int from = (base + i) / 2, to = (base + i + j) / 2;
  if (j == 8)
    to = from;
  int start = s * spans + min(spans, max(0, to - 3)),
      stop = s * spans + min(spans, from + 1);
  double sum = 0;
  // Tile the seven spans touching this block. Stage the irregular gather
  // once per pixel and reuse it for all Gram elements and the RHS.
  __shared__ double tile[96][11];
  const int begin = offsets[s * spans + max(0, base / 2 - 3)];
  const int end = offsets[s * spans + min(spans, base / 2 + 4)];
  int lo = offsets[start], hi = offsets[stop];
  for (int k = begin; k < end; k += 96) {
    int lane = threadIdx.x;
    if (k + lane < end) {
      int z = order[k + lane];
      const double *q = data + z + 4 * s * p;
#pragma unroll
      for (int h = 0; h < 8; h++)
        tile[lane][h] = basis[z * 8 + h];
      tile[lane][8] = q[2 * p];
      tile[lane][9] = mask[z] ? 0. : q[3 * p];
      tile[lane][10] = base - 2 * int(q[0]);
    }
    __syncthreads();
    if (lane < 72) {
      for (int l = max(0, lo - k); l < min(96, hi - k); l++) {
        int a = i + int(tile[l][10]);
        sum += tile[l][a] * tile[l][9] * tile[l][j == 8 ? 8 : a + j];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x >= 72)
    return;
  double *d = sys + 136 * node;
  if (j == 8)
    d[128 + i] = sum;
  else if (i + j < 8) {
    if (j == 0)
      sum += ridge;
    d[i * 8 + i + j] = sum;
    if (j)
      d[(i + j) * 8 + i] = sum;
  } else
    d[64 + 8 * i + i + j - 8] = sum;
}
// Parallel block elimination in even-odd order. One warp per eliminated
// node. Factor D=L L^T and solve L [X,Y,z] = [R_left^T,R,b] in registers.
// Store reciprocal pivots and L below diagonal for the reverse sweep.
extern "C" __global__ void eliminate(int nodes, int m, int step,
                                     const double *sys, double *save,
                                     const int *active) {
  int h = (blockIdx.x * blockDim.x + threadIdx.x) / 32, col = threadIdx.x % 32;
  int width = (m + step) / (2 * step), s = h / width,
      i = (h % width) * 2 * step + step - 1;
  int n = s * m + i;
  if (n >= nodes || !active[s])
    return;
  const double *d = sys + 136 * n;
  double a[8];
#pragma unroll
  for (int r = 0; r < 8; r++) {
    if (col < 8)
      a[r] = d[8 * r + col];
    else if (col < 16)
      a[r] = i >= step ? d[-136 * step + 64 + 8 * (col - 8) + r] : 0.;
    else if (col < 24)
      a[r] = i + step < m ? d[64 + 8 * r + col - 16] : 0.;
    else
      a[r] = d[128 + r];
  }
#pragma unroll
  for (int k = 0; k < 8; k++) {
    double v = __shfl_sync(0xffffffff, a[k], k);
    double inv = 1. / sqrt(v);
    if (col > k)
      a[k] *= inv;
    if (col == k)
      a[k] = inv;
#pragma unroll
    for (int r = k + 1; r < 8; r++) {
      double l = __shfl_sync(0xffffffff, a[r], k) * inv;
      if (col > k)
        a[r] -= l * a[k];
      if (col == k)
        a[r] = l;
    }
  }
  if (col < 25)
    for (int r = 0; r < 8; r++)
      save[200 * n + 25 * r + col] = a[r];
}
// Remaining diagonal blocks receive two Schur updates, each new upper
// off-diagonal block receives one. Each output element has a unique owner.
extern "C" __global__ void reduce_nodes(int nodes, int m, int step, double *sys,
                                        const double *save, const int *active) {
  int width = m / (2 * step);
  int n = blockIdx.x / width * m + (2 * (blockIdx.x % width) + 2) * step - 1;
  int i = n % m, t = threadIdx.x;
  if (n >= nodes || t >= 136 || !active[n / m])
    return;
  double *d = sys + 136 * n;
  int a = t >= 128 ? t - 128 : t % 64 / 8, b = t >= 128 ? 16 : t % 8;
  bool off = t >= 64 && t < 128;
  double z = off ? 0 : d[t];
  const double *left = save + 200 * (n - step);
#pragma unroll
  for (int k = 0; k < 8; k++) {
    if (!off)
      z -= left[25 * k + 16 + a] * left[25 * k + (b == 16 ? 24 : 16 + b)];
    if (i + step < m) {
      const double *right = left + 400 * step;
      z -= right[25 * k + 8 + a] * right[25 * k + (off ? 16 : 8) + b];
    }
  }
  d[t] = z;
}
extern "C" __global__ void reverse_nodes(int nodes, int m, int step,
                                         const double *save, double *sol,
                                         const int *active) {
  int h = (blockIdx.x * blockDim.x + threadIdx.x) / 32, r = threadIdx.x % 32;
  int width = (m + step) / (2 * step), s = h / width,
      i = (h % width) * 2 * step + step - 1;
  int n = s * m + i;
  if (n >= nodes || !active[s])
    return;
  const double *row = save + 200 * n + 25 * (r % 8);
  double z = row[24];
  for (int k = 0; k < 8; k++) {
    if (i >= step)
      z -= row[8 + k] * sol[(n - step) * 8 + k];
    if (i + step < m)
      z -= row[16 + k] * sol[(n + step) * 8 + k];
  }
// Each lane holds one equation of L^T. Read L[k,r] from row k.
#pragma unroll
  for (int k = 7; k >= 0; k--) {
    double x = __shfl_sync(0xffffffff, z, k) * save[200 * n + 25 * k + k];
    if (r < k)
      z -= save[200 * n + 25 * k + r] * x;
    if (r == k)
      sol[n * 8 + k] = x;
  }
}
extern "C" __global__ void evaluate(int count, int p, int m, int pass,
                                    double sigma, const double *data,
                                    const double *basis, const double *sol,
                                    double *sky, unsigned char *mask,
                                    int *changed, const int *active) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  int s = i / p;
  if (!active[s])
    return;
  const double *q = data + i + 4 * s * p;
  int a = 8 * s * m + 2 * int(q[0]);
  double v = 0;
  for (int k = 0; k < 8; k++)
    v += basis[i * 8 + k] * sol[a + k];
  sky[i] = v;
  if (pass && q[3 * p] && !mask[i] && fabs(q[2 * p] - v) > sigma * q[4 * p]) {
    mask[i] = pass;
    atomicExch(changed + s, 1);
  }
}
