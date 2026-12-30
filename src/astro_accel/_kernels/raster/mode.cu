__device__ double weight(const double *a, int i) {
  return i == int(a[0]) ? a[2] : i + 1 == int(a[1]) ? a[3] : 1.;
}

// For a large footprint one warp covers all 65536 labels in eight passes.
// One lane owns each label, so every float sum follows source scan order.
// For FIRST ties retain the earliest position attaining the winning score.
template <class T>
__device__ void dense(const T *data, const unsigned char *mask, int masked,
                      const double *ax, const double *ay, int w, int nodata,
                      int tie, int *dst, int *storage) {
  int lane = threadIdx.x, best = -1, first = 0x7fffffff;
  float high = 0;
  bool found = false;
  for (int pass = 0; pass < 8; ++pass) {
    for (int i = lane; i < 8192; i += 32)
      storage[i] = 0;
    for (int j = int(ay[0]); j < int(ay[1]); ++j) {
      double wy = weight(ay, j);
      for (int i = int(ax[0]); i < int(ax[1]); ++i) {
        int pos = j * w + i, v = data[pos], label = v & 65535;
        if ((label >> 13) != pass || (label & 31) != lane || v == nodata ||
            (masked && !mask[pos]))
          continue;
        found = true;
        int bin = label & 8191;
        float score = __int_as_float(storage[bin]) + float(wy * weight(ax, i));
        storage[bin] = __float_as_int(score);
        if (score > high ||
            (score == high && (tie == 0   ? score > 0 && pos < first
                               : tie == 1 ? v < best
                                          : v > best))) {
          high = score;
          best = v;
          first = pos;
        }
      }
    }
  }
  bool any = __any_sync(0xffffffff, found);
  for (int step = 16; step; step >>= 1) {
    float other = __shfl_down_sync(0xffffffff, high, step);
    int value = __shfl_down_sync(0xffffffff, best, step);
    int pos = __shfl_down_sync(0xffffffff, first, step);
    if (other > high || (other == high && (tie == 0   ? pos < first
                                           : tie == 1 ? value < best
                                                      : value > best))) {
      high = other;
      best = value;
      first = pos;
    }
  }
  if (lane == 0)
    *dst = any ? best : 65536;
}

// One independent open-addressed table per lane. Transpose the tables so
// lanes addressing different buckets never contend for the same bank.
template <class T>
__device__ void mode(const T *data, const unsigned char *mask, int masked,
                     const double *xs, const double *ys, int w, int oh, int ow,
                     int nodata, int tie, int bins, int *dst) {
  extern __shared__ int storage[];
  if (!bins) {
    int pixel = blockIdx.x;
    dense(data, mask, masked, xs + 4LL * (pixel % ow), ys + 4LL * (pixel / ow),
          w, nodata, tie, dst + pixel, storage);
    return;
  }
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= oh * ow)
    return;
  const double *ax = xs + 4LL * (id % ow);
  const double *ay = ys + 4LL * (id / ow);
  int *keys = storage + threadIdx.x;
  int *bits = keys + bins * blockDim.x;
  for (int i = 0; i < bins; ++i)
    keys[i * blockDim.x] = 65536;
  float high = 0;
  int best = -1;
  bool found = false;
  for (int j = int(ay[0]); j < int(ay[1]); ++j) {
    double wy = weight(ay, j);
    for (int i = int(ax[0]); i < int(ax[1]); ++i) {
      int pos = j * w + i, value = data[pos];
      if ((masked && !mask[pos]) || value == nodata)
        continue;
      found = true;
      float score = 0;
      unsigned k = (unsigned(value) * 2654435761U) & (bins - 1);
      while (true) {
        int ix = k * blockDim.x;
        if (keys[ix] == 65536 || keys[ix] == value) {
          score = (keys[ix] == 65536 ? 0.f : __int_as_float(bits[ix])) +
                  float(wy * weight(ax, i));
          keys[ix] = value;
          bits[ix] = __float_as_int(score);
          break;
        }
        k = (k + 1) & (bins - 1);
      }
      if (score > high || (score == high && ((tie == 1 && value < best) ||
                                             (tie == 2 && value > best)))) {
        best = value;
        high = score;
      }
    }
  }
  dst[id] = found ? best : 65536;
}
#define ENTRY(name, T)                                                         \
  extern "C" __global__ void name(const T *a, const unsigned char *mask,       \
                                  int masked, const double *xs,                \
                                  const double *ys, int w, int oh, int ow,     \
                                  int nd, int tie, int bins, int *dst) {       \
    mode(a, mask, masked, xs, ys, w, oh, ow, nd, tie, bins, dst);              \
  }
ENTRY(mode_u16, unsigned short)
ENTRY(mode_i16, short)
