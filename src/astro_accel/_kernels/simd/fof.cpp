// Adapted from v3 fof_knn_kernel.cpp. Preserve grid, traversal order and union
// rule.
#ifdef __CUDACC__
#define FN __device__ __forceinline__
#else
#define FN inline
#endif
using namespace std;
using Key = uint64_t;
static Key spread(Key x) {
  x &= 0x1fffff;
  x = (x | x << 32) & 0x1f00000000ffff;
  x = (x | x << 16) & 0x1f0000ff0000ff;
  x = (x | x << 8) & 0x100f00f00f00f00f;
  x = (x | x << 4) & 0x10c30c30c30c30c3;
  return (x | x << 2) & 0x1249249249249249;
}
template <class T> struct Node {
  T lo[3], hi[3];
  int start, end, left, right;
};
template <class T> struct Grid {
  vector<Node<T>> nodes;
  vector<int> id;
  vector<T> x;
  int n;
  Grid(const T *a, int count, double width) : x(3 * count), n(count) {
    // Hash buckets are chains, packed in Morton order for traversal.
    // High bit aliases only widen bounds. Pruning uses actual point extrema.
    unordered_map<Key, int> head;
    head.reserve(n / 3);
    id.reserve(n);
    vector<int> next(n), offset;
    vector<Key> keys;
    for (int i = 0; i < n; i++) {
      Key key = 0;
      for (int k = 0; k < 3; k++)
        key |= spread((int64_t)floor(a[3 * i + k] / width)) << k;
      auto it = head.emplace(key, -1);
      if (it.second)
        keys.push_back(key);
      next[i] = it.first->second;
      it.first->second = i;
    }
    sort(keys.begin(), keys.end());
    for (Key key : keys) {
      offset.push_back(id.size());
      for (int i = head[key]; i != -1; i = next[i])
        id.push_back(i);
    }
    offset.push_back(n);
    for (int k = 0; k < 3; k++)
      for (int i = 0; i < n; i++)
        x[k * n + i] = a[3 * id[i] + k];
    nodes.reserve(2 * keys.size());
    build(keys, offset, 0, keys.size());
  }
  int build(const vector<Key> &keys, const vector<int> &off, int l, int r) {
    int i = nodes.size();
    nodes.emplace_back();
    auto &u = nodes[i];
    u.start = off[l];
    u.end = off[r];
    u.left = -1;
    if (r - l == 1 || u.end - u.start <= 24) {
      for (int d = 0; d < 3; d++) {
        auto p = minmax_element(x.begin() + n * d + u.start,
                                x.begin() + n * d + u.end);
        u.lo[d] = *p.first;
        u.hi[d] = *p.second;
      }
    } else {
      // Split on the highest differing Morton bit, preserving spatial prefixes.
      int bit = 63 - __builtin_clzll(keys[l] ^ keys[r - 1]);
      Key boundary = (keys[r - 1] >> bit) << bit;
      int m = lower_bound(keys.begin() + l, keys.begin() + r, boundary) -
              keys.begin();
      u.left = build(keys, off, l, m);
      u.right = build(keys, off, m, r);
      for (int d = 0; d < 3; d++) {
        u.lo[d] = min(nodes[u.left].lo[d], nodes[u.right].lo[d]);
        u.hi[d] = max(nodes[u.left].hi[d], nodes[u.right].hi[d]);
      }
    }
    return i;
  }
};
FN int readparent(int *p) {
#ifdef __CUDA_ARCH__
  return atomicAdd(p, 0);
#else
  return __atomic_load_n(p, __ATOMIC_RELAXED);
#endif
}
FN int cas(int *p, int a, int b) {
#ifdef __CUDA_ARCH__
  return atomicCAS(p, a, b);
#else
  __atomic_compare_exchange_n(p, &a, b, false, __ATOMIC_RELAXED,
                              __ATOMIC_RELAXED);
  return a;
#endif
}
FN int root(int *p, int i) {
  while (true) {
    int a = readparent(p + i);
    if (a == i)
      return i;
    int b = readparent(p + a);
    if (a != b)
      cas(p + i, a, b);
    i = b;
  }
}
FN void join(int *p, int i, int j) {
  for (;;) {
    i = root(p, i);
    j = root(p, j);
    if (i == j)
      return;
    int a = i > j ? i : j;
    if (cas(p + a, a, i < j ? i : j) == a)
      return;
  }
}
template <class T> FN T lower(const Node<T> &u, T *q) {
  T s = 0;
  for (int d = 0; d < 3; d++) {
    T t = q[d] < u.lo[d] ? u.lo[d] - q[d] : q[d] > u.hi[d] ? q[d] - u.hi[d] : 0;
    s += t * t;
  }
  return s;
}
template <class T>
FN void search(int i, int n, const T *x, const int *id, const Node<T> *nodes,
               T b2, int *p, T *core) {
  T q[] = {x[i], x[n + i], x[2 * n + i]}, best[10];
  for (int j = 0; j < 10; j++)
    best[j] = INFINITY;
  int stack[66] = {0}, top = 1;
  while (top) {
    const auto &u = nodes[stack[--top]];
    T limit = best[9] > b2 ? best[9] : b2;
    if (lower(u, q) > limit)
      continue;
    if (u.left >= 0) {
      T a = lower(nodes[u.left], q), b = lower(nodes[u.right], q);
      if (a < b) {
        if (b <= limit)
          stack[top++] = u.right;
        if (a <= limit)
          stack[top++] = u.left;
      } else {
        if (a <= limit)
          stack[top++] = u.left;
        if (b <= limit)
          stack[top++] = u.right;
      }
      continue;
    }
    for (int t = u.start; t < u.end; t += 8) {
      double dist[8];
      int idx[8], count = 0;
      int len = std::min(8, u.end - t);
      double cap = std::max(best[9], b2);
#if SIMD
      if (len == 8) {
#if SIMD == 5
        auto a = _mm512_loadu_pd(x + t) - _mm512_set1_pd(q[0]);
        auto b = _mm512_loadu_pd(x + t + n) - _mm512_set1_pd(q[1]);
        auto c = _mm512_loadu_pd(x + t + 2 * n) - _mm512_set1_pd(q[2]);
        auto d = a * a + b * b + c * c;
        _mm512_storeu_pd(dist, d);
        unsigned mask = _mm512_cmp_pd_mask(d, _mm512_set1_pd(cap), _CMP_LE_OQ);
        _mm256_mask_compressstoreu_epi32(
            idx, mask, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        count = __builtin_popcount(mask);
#else
        for (int off = 0; off < 8; off += 4) {
          auto a = _mm256_loadu_pd(x + t + off) - _mm256_set1_pd(q[0]);
          auto b = _mm256_loadu_pd(x + t + n + off) - _mm256_set1_pd(q[1]);
          auto c = _mm256_loadu_pd(x + t + 2 * n + off) - _mm256_set1_pd(q[2]);
          auto d = a * a + b * b + c * c;
          _mm256_storeu_pd(dist + off, d);
          int mask = _mm256_movemask_pd(
              _mm256_cmp_pd(d, _mm256_set1_pd(cap), _CMP_LE_OQ));
          static constexpr auto table = [] {
            std::array<std::array<unsigned char, 16>, 16> lut{};
            for (int m = 0; m < 16; m++) {
              int w = 0;
              for (int i = 0; i < 4; i++)
                if (m & (1 << i))
                  for (int b = 0; b < 4; b++)
                    lut[m][w++] = 4 * i + b;
            }
            return lut;
          }();
          _mm_storeu_si128(
              (__m128i *)(idx + count),
              _mm_shuffle_epi8(
                  _mm_setr_epi32(off, off + 1, off + 2, off + 3),
                  _mm_loadu_si128((const __m128i *)table[mask].data())));
          count += __builtin_popcount(mask);
        }
#endif
      } else
#endif
        for (int j = 0; j < len; j++) {
          double a = x[t + j] - q[0], b = x[n + t + j] - q[1],
                 c = x[2 * n + t + j] - q[2];
          dist[j] = a * a + b * b + c * c;
          if (dist[j] <= cap)
            idx[count++] = j;
        }
      for (int r = 0; r < count; r++) {
        int j = idx[r], h = t + j;
        if (h == i)
          continue;
        T s = dist[j];
        if (h < i && s <= b2)
          join(p, id[i], id[h]);
        if (s < best[9]) {
#pragma GCC unroll 9
          for (int k = 9; k > 0; k--)
            best[k] =
                s < best[k - 1] ? best[k - 1] : (s < best[k] ? s : best[k]);
          best[0] = s < best[0] ? s : best[0];
        }
      }
    }
  }
  core[id[i]] = sqrt(best[9]);
}
template <class T>
int cpu(const T *a, int n, double b, double w, int threads, int *p, T *c) {
  Grid<T> g(a, n, w);
  iota(p, p + n, 0);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 128)
  for (int i = 0; i < n; i++)
    search(i, n, g.x.data(), g.id.data(), g.nodes.data(), T(b) * T(b), p, c);
  for (int i = 0; i < n; i++)
    p[i] = p[p[i]];
  return 0;
}

#undef FN
