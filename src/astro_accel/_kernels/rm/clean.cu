// One block per sightline. Break equal-power ties at the lowest bin.
extern "C" __global__ void clean(int n, int limit, double gain,
                                 const double *cut, const double2 *rms,
                                 const double *beam, const double2 *dirty,
                                 double2 *out, int *counts) {
  extern __shared__ double2 x[];
  __shared__ double power[256];
  __shared__ int pos[256];
  int i = blockIdx.x, h = threadIdx.x, t = 0;
  long long off = (long long)i * n;
  for (int k = h; k < n; k += 256) {
    x[k] = dirty[off + k];
    out[off + k] = make_double2(0, 0);
  }
  for (; t < limit; t++) {
    __syncthreads();
    double m = -1;
    int p = n;
    for (int k = h; k < n; k += 256) {
      auto z = x[k];
      double v = z.x * z.x + z.y * z.y;
      if (v > m) {
        m = v;
        p = k;
      }
    }
    power[h] = m;
    pos[h] = p;
    __syncthreads();
    for (int d = 128; d; d /= 2) {
      if (h < d && (power[h + d] > power[h] ||
                    (power[h + d] == power[h] && pos[h + d] < pos[h]))) {
        power[h] = power[h + d];
        pos[h] = pos[h + d];
      }
      __syncthreads();
    }
    if (power[0] <= cut[i] * cut[i])
      break;
    p = pos[0];
    double a = gain * x[p].x, b = gain * x[p].y;
    __syncthreads();
    for (int k = h; k < n; k += 256) {
      int l = n - 1 - p + k;
      auto z = rms[l];
      x[k].x -= a * z.x - b * z.y;
      x[k].y -= a * z.y + b * z.x;
      out[off + k].x += a * beam[l];
      out[off + k].y += b * beam[l];
    }
  }
  __syncthreads();
  if (!h)
    counts[i] = t;
  for (int k = h; k < n; k += 256) {
    out[off + k].x += x[k].x;
    out[off + k].y += x[k].y;
  }
}
