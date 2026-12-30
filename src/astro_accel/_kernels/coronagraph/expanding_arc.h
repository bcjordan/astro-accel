// Common angular geometry and arithmetic for both precision modes. Each
// backend visits frames, sectors and widths in the same order, without FMA.
#ifdef __CUDACC__
#define ARC_FN __device__ __forceinline__
#else
#include <cmath>
#define ARC_FN inline
#endif

constexpr int sectors = 90, radii = 128;
ARC_FN double root(double x) { return sqrt(x); }
ARC_FN float root(float x) { return sqrtf(x); }

template <typename T> struct Sector {
  T value;
  int valid, positive;
};

template <typename T> struct Arc {
  T snr, fraction;
  int width, start;
};

template <typename T> ARC_FN T sample(const T *row, T x) {
  int i = x < radii - 1 ? int(x) : radii - 2;
  T a = x - T(i);
  return row[i] * (T(1) - a) + row[i + 1] * a;
}

template <typename T>
ARC_FN bool valid_window(const T *dt, int frames, int count) {
  if (count < 1 || count > 65535 || frames < 1 || frames > 14 ||
      dt[frames - 1] != 0 || dt[0] < T(-3.75))
    return false;
  for (int i = 1; i < frames; ++i)
    if (!(dt[i - 1] < dt[i]))
      return false;
  return true;
}

template <typename T>
ARC_FN Sector<T> score_sector(const T *psi, const T *phi, const T *dt,
                              const T *cosine, const T *sine, const T *h,
                              int frames, int th) {
  const T v = h[1], acc = h[2], direction = v < 0 ? T(-1) : T(1);
  const T offset = h[3] * cosine[th] + h[4] * sine[th];
  const T scale = T(1.0 / ((17.6 - 4.0) / 127));
  T sum = 0, weight = 0, largest = 0, largest_weight = 0;
  T first = 0, last = 0;
  int visible = 0, valid = 0, positive = 0;
  bool emerging = false, recent = false;
  for (int i = 0; i < frames; ++i) {
    const T t = dt[i];
    if (direction * (v + acc * t) < T(0.25) * (direction * v))
      continue;
    const T r = h[0] + offset + v * t + T(0.5) * acc * t * t;
    const T x = (r - T(4)) * scale;
    if (!(x >= 0 && x <= radii - 1)) {
      if ((x < 0 && v > 0) || (x > radii - 1 && v < 0))
        emerging = true;
      continue;
    }
    ++visible;
    const int base = (i * sectors + th) * radii;
    const T z = sample(phi + base, x);
    if (z <= T(1e-24))
      continue;
    const T sz = root(z);
    T signal = sample(psi + base, x) / sz;
    // Suppress positive structure ahead of the front in the same frame.
    T ahead = (r + direction * T(2.8) - T(4)) * scale;
    ahead = ahead < 0 ? T(0) : (ahead > radii - 1 ? T(radii - 1) : ahead);
    if (ahead - x >= 3 || x - ahead >= 3) {
      const T w = sample(phi + base, ahead);
      if (w > T(1e-24)) {
        const T other = sample(psi + base, ahead) / root(w);
        if (other > 0)
          signal -= T(0.7) * other;
      }
    }
    const T clipped =
        signal < T(-4.5) ? T(-4.5) : (signal > T(4.5) ? T(4.5) : signal);
    const T u = clipped * sz;
    sum += u;
    weight += z;
    if (!valid)
      first = t;
    last = t;
    if (signal >= T(0.65)) {
      ++positive;
      if (i >= frames - 2)
        recent = true;
    }
    if (!valid || u > largest) {
      largest = u;
      largest_weight = z;
    }
    ++valid;
  }
  const int required = visible == 2 && emerging ? 2 : 3;
  if (valid < required || last - first < T(0.15))
    return {0, 0, 0};
  if (valid >= 4 && weight - largest_weight > T(1e-24)) {
    sum -= largest;
    weight -= largest_weight;
  }
  const T snr = sum / root(weight);
  const T magnitude = snr < 0 ? -snr : snr;
  const T soft =
      (snr < 0 ? T(-3.5) : T(3.5)) * (magnitude / (magnitude + T(3.5)));
  return {T(1.5) * soft, 1, positive >= required && recent && snr >= T(1.15)};
}

template <typename T> ARC_FN Arc<T> best_width(const Sector<T> *s, int start) {
  const int widths[] = {30, 45, 60, 90};
  Arc<T> best = {0, 0, 0, -1};
  for (int width : widths) {
    T sum = 0;
    int valid = 0, positive = 0;
    bool continuous = true;
    for (int third = 0; third < 3; ++third) {
      int n = 0, p = 0;
      for (int j = third * (width / 3); j < (third + 1) * (width / 3); ++j) {
        const Sector<T> x = s[(start + j) % sectors];
        sum += x.value;
        n += x.valid;
        p += x.positive;
      }
      if (n >= 4 && T(p) < T(0.35) * T(n))
        continuous = false;
      valid += n;
      positive += p;
    }
    if (!continuous || T(valid) < T(0.70) * T(width))
      continue;
    const T fraction = T(positive) / T(valid);
    if (fraction < T(0.55))
      continue;
    const T score = sum / root(T(valid));
    if (score > best.snr)
      best = {score, fraction, width, start};
  }
  return best;
}

// Strict comparisons in ascending order preserve the lowest start on a tie.
// best_width has already selected the first winning width at each start.
template <typename T>
ARC_FN void store_best(const Arc<T> *results, int k, T *snr, T *fraction,
                       int *width, int *start) {
  Arc<T> best = results[0];
  for (int i = 1; i < sectors; ++i)
    if (results[i].snr > best.snr)
      best = results[i];
  snr[k] = best.snr;
  fraction[k] = best.fraction;
  width[k] = best.width;
  start[k] = best.start;
}

static_assert(sizeof(int) == 4, "32-bit indices required");
#define ARC_ARGS(T)                                                            \
  const T *psi, const T *phi, const T *dt, const T *cosine, const T *sine,     \
      const T *bank, T *snr, T *fraction, int *width, int *start, int count,   \
      int frames
#define ARC_INPUTS                                                             \
  psi, phi, dt, cosine, sine, bank, snr, fraction, width, start, count, frames
