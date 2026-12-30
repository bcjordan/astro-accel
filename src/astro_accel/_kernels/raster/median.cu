// A warp owns one horizontal segment. Every lane handles eight consecutive
// bins plus one padding word, avoiding bank conflicts in the prefix scan.
extern "C" __global__ void median_u8(const unsigned char *src, int h, int w,
                                     int size, unsigned char *dst) {
  __shared__ int counts[4][288];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int y = blockIdx.y * 4 + warp, x0 = blockIdx.x * 64;
  if (y >= h)
    return;
  int *bins = counts[warp];
  for (int j = 0; j < 9; ++j)
    bins[lane * 9 + j] = 0;
  __syncwarp();
  int stride = w + size - 1, rank = size * size / 2;
  const unsigned char *p = src + y * stride + x0;
  for (int j = lane; j < size * size; j += 32) {
    int v = p[(j / size) * stride + j % size];
    atomicAdd(bins + v + (v >> 3), 1);
  }
  for (int x = x0; x < min(w, x0 + 64); ++x, ++p) {
    __syncwarp();
    int *group = bins + lane * 9;
    int subtotal = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      subtotal += group[j];
    int sum = subtotal;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
      int other = __shfl_up_sync(0xffffffff, sum, delta);
      if (lane >= delta)
        sum += other;
    }
    if (sum > rank && sum - subtotal <= rank) {
      int k = rank - (sum - subtotal), j = 0;
      while (k >= group[j])
        k -= group[j++];
      dst[y * w + x] = lane * 8 + j;
    }
    if (x + 1 >= min(w, x0 + 64))
      break;
    __syncwarp();
    for (int j = lane; j < size; j += 32) {
      int a = p[j * stride], b = p[j * stride + size];
      if (a != b) {
        atomicAdd(bins + a + (a >> 3), -1);
        atomicAdd(bins + b + (b >> 3), 1);
      }
    }
  }
}
