#include "tree.h"
#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <omp.h>
#include <stdexcept>
#include <vector>
using namespace std;
#ifdef __CUDACC__
#include "gpu.cuh"
#include <future>
#endif

// Build an ordered sparse foreground. Only the AVX scan touches every input.
static int catalogue(const double *d, int H, int W, int *p, int *s, double *cat,
                     int *stats, int *device_labels = nullptr) {
  const int N = H * W;
  // Raster runs are compact even for large galaxies. Union only touching
  // runs in consecutive rows, keeping the first raster occurrence as root.
  struct Run {
    int l, r, index;
  };
  vector<vector<Run>> rows(H);
#pragma omp parallel for schedule(static)
  for (int y = 0; y < H; y++) {
    int i = y * W, end = i + W;
    memset(p + i, 0, W * sizeof(int));
    memset(s + i, 0, W * sizeof(int));
    auto &runs = rows[y];
    runs.reserve(16);
    int left = -1;
    for (; i + 4 <= end; i += 4) {
      int mask = _mm256_movemask_pd(_mm256_cmp_pd(
          _mm256_loadu_pd(d + i), _mm256_set1_pd(3.), _CMP_GT_OQ));
      if (mask == 0) {
        if (left >= 0) {
          runs.push_back({left, i, 0});
          left = -1;
        }
        continue;
      }
      if (mask == 15) {
        if (left < 0)
          left = i;
        continue;
      }
      for (int j = 0; j < 4; j++) {
        if (mask & (1 << j)) {
          if (left < 0)
            left = i + j;
        } else if (left >= 0) {
          runs.push_back({left, i + j, 0});
          left = -1;
        }
      }
    }
    for (; i < end; i++) {
      if (d[i] > 3) {
        if (left < 0)
          left = i;
      } else if (left >= 0) {
        runs.push_back({left, i, 0});
        left = -1;
      }
    }
    if (left >= 0)
      runs.push_back({left, end, 0});
  }
  int nr = 0;
  for (auto &row : rows)
    nr += row.size();
  vector<int> up(nr), length(nr), ids(nr);
  auto findroot = [&](int i) {
    while (up[i] != i) {
      up[i] = up[up[i]];
      i = up[i];
    }
    return i;
  };
  int id = 0;
  for (int y = 0; y < H; y++) {
    int b = 0;
    for (auto &r : rows[y]) {
      r.index = id;
      up[id] = id;
      length[id] = r.r - r.l;
      if (y) {
        auto &prev = rows[y - 1];
        while (b < int(prev.size()) && prev[b].r < r.l - W)
          b++;
        for (int k = b; k < int(prev.size()) && prev[k].l <= r.r - W; k++) {
          int u = findroot(prev[k].index), v = findroot(id);
          if (u == v)
            continue;
          if (u > v)
            swap(u, v);
          up[v] = u;
          length[u] += length[v];
        }
      }
      id++;
    }
  }
  vector<int> offset{0};
  for (int i = 0; i < nr; i++) {
    if (up[i] == i && length[i] >= 12) {
      ids[i] = offset.size();
      offset.push_back(offset.back() + length[i]);
    } else
      ids[i] = ids[findroot(i)];
  }
  int m = offset.size() - 1, np = offset.back();
  if (!m)
    return 0;
  // Reuse only uninitialized workspace. Every position, neighbor, value
  // and result is regenerated even when the input pointer is unchanged.
  static thread_local vector<Pixel> pixels;
  static thread_local vector<Sample> packed;
  if (int(pixels.size()) < np)
    pixels.resize(np);
  if (int(packed.size()) < np)
    packed.resize(np);
  Pixel *nodes = pixels.data();
  Sample *samples = packed.data();
  vector<int> order(m);
  for (int k = 0; k < m; k++)
    order[k] = k;
  sort(order.begin(), order.end(), [&](int i, int j) {
    return offset[i + 1] - offset[i] > offset[j + 1] - offset[j];
  });
  vector<int> head(offset), number(m), base(m), lab(np);
  for (auto &row : rows)
    for (auto &r : row) {
      int k = ids[r.index];
      if (k) {
        length[r.index] = head[k - 1];
        head[k - 1] += r.r - r.l;
      }
    }
#pragma omp parallel for schedule(static)
  for (int y = 0; y < H; y++)
    for (auto r : rows[y]) {
      int k = ids[r.index];
      if (!k)
        continue;
      int j = length[r.index];
      for (int i = r.l; i < r.r; i++, j++) {
        nodes[j].pos = i;
        nodes[j].z = d[i];
        s[i] = j + 1;
        p[i] = k;
      }
    }
  int delta[8] = {-W, -1, 1, W, -W - 1, -W + 1, W - 1, W + 1};
  int dx[8] = {0, -1, 1, 0, -1, 1, -1, 1};
#pragma omp parallel for schedule(dynamic, 4)
  for (int k = 0; k < m; k++) {
    for (int i = offset[k]; i < offset[k + 1]; i++) {
      int j = nodes[i].pos, x = j % W;
      if (x > 0 && x < W - 1 && j >= W && j < N - W) {
        // Any detected 8-neighbor necessarily belongs to the same island.
        for (int a = 0; a < 8; a++) {
          int loc = s[j + delta[a]];
          nodes[i].adj[a] = loc ? loc - 1 - offset[k] : -1;
        }
        continue;
      }
      for (int a = 0; a < 8; a++) {
        int q = j + delta[a];
        nodes[i].adj[a] = (unsigned(q) < unsigned(N) &&
                           unsigned(x + dx[a]) < unsigned(W) && p[q] == k + 1)
                              ? s[q] - 1 - offset[k]
                              : -1;
      }
    }
  }
#ifdef __CUDACC__

  auto device_tree = std::async(std::launch::async, [&] {
    tree_gpu(nodes, offset, lab.data(), number.data(), stats);
  });
#endif
#pragma omp parallel
  {
    static thread_local vector<Node> tree;
    static thread_local vector<Item> heap;
#pragma omp for schedule(dynamic, 1)
    for (int task = 0; task < m; task++) {
      int k = order[task];
      int n = offset[k + 1] - offset[k], start = offset[k];
#ifdef __CUDACC__
      if (n <= LIMIT)
        continue;
#endif
      if (int(tree.size()) < n)
        tree.resize(n);
      if (int(heap.size()) < n)
        heap.resize(n);
      number[k] =
          split(nodes + start, n, tree.data(), heap.data(), lab.data() + start);
    }
  }
#ifdef __CUDACC__
  device_tree.get();
#endif
  int tot = 0;
  for (int k = 0; k < m; k++)
    if (number[k] == 1)
      base[k] = tot++;
  for (int k = 0; k < m; k++)
    if (number[k] > 1) {
      base[k] = tot;
      tot += number[k];
    }
  vector<int> start(tot + 1);
#pragma omp parallel for schedule(static)
  for (int k = 0; k < m; k++)
    for (int i = offset[k]; i < offset[k + 1]; i++) {
      int id = base[k] + lab[i];
      s[nodes[i].pos] = id;
      start[id]++;
    }
  for (int i = 1; i <= tot; i++)
    start[i] += start[i - 1];
  head = start;

#pragma omp parallel for schedule(static)
  for (int k = 0; k < m; k++)
    for (int i = offset[k]; i < offset[k + 1]; i++) {
      int j = nodes[i].pos;
      samples[head[s[j] - 1]++] = {nodes[i].z, j};
    }
#ifdef __CUDACC__
  measure_gpu(samples, start, W, cat, device_labels);
#else
  static thread_local vector<double> radius;
  if (int(radius.size()) < np)
    radius.resize(np);
  double *rad = radius.data();
#pragma omp parallel for schedule(dynamic, 4)
  for (int i = 0; i < tot; i++)
    moments(samples + start[i], start[i + 1] - start[i], W, cat + 10 * i,
            rad + start[i]);
#endif
  stats[2] = m;
  stats[3] = np;
  return tot;
}
extern "C" int detect(const double *d, int H, int W, int *p, int *s,
                      double *cat, int *stats) {
  try {
    return catalogue(d, H, W, p, s, cat, stats);
  } catch (const exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return -1;
  }
}
extern "C" int photo(const double *data, const double *var, const int *seg,
                     int H, int W, const double *ap, int n, double *out) {
#ifdef __CUDACC__
  try {
    photo_gpu(data, var, seg, H, W, ap, n, out);
    return 0;
  } catch (const exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return -1;
  }
#else
#pragma omp parallel for schedule(dynamic, 8)
  for (int k = 0; k < n; k++) {
    Ellipse e(ap + k * 6);
    int id = ap[k * 6 + 5];
    int l = max(0, int(ceil(e.x - e.rx - .5))),
        r = min(W - 1, int(floor(e.x + e.rx + .5)));
    int b = max(0, int(ceil(e.y - e.ry - .5))),
        t = min(H - 1, int(floor(e.y + e.ry + .5)));
    Sum f, v, a;
    for (int y = b; y <= t; y++)
      for (int x = l; x <= r; x++) {
        int j = y * W + x;
        if (id && seg[j] && seg[j] != id)
          continue;
        double w = e.area(x - e.x, y - e.y);
        f.add(w * data[j]);
        v.add(w * var[j]);
        a.add(w);
      }
    out[3 * k] = f.val;
    out[3 * k + 1] = v.val;
    out[3 * k + 2] = a.val;
  }
  return 0;
#endif
}
extern "C" int weights(const double *ap, int n, const double *pixels, int m,
                       double *out) {
#ifdef __CUDACC__
  try {
    weights_gpu(ap, n, pixels, m, out);
    return 0;
  } catch (const exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return -1;
  }
#else
#pragma omp parallel for
  for (int i = 0; i < m; i++) {
    Ellipse e(ap + 6 * int(pixels[3 * i + 2]));
    out[i] = e.area(pixels[3 * i] - e.x, pixels[3 * i + 1] - e.y);
  }
  return 0;
#endif
}

#ifdef __CUDACC__
// Overlap independent image transfers with construction of the component tree.
// All planes are copied anew on every call, including repeated benchmarks.
extern "C" int pipeline(const double *data, const double *d, const double *var,
                        int H, int W, int *p, int *s, double *cat, int *stats,
                        double *a, double *z) {
  try {
    Buf<double> image(H * W), variance(H * W);
    Buf<int> labels(H * W);
    check(cudaMemset(labels.d, 0, sizeof(int) * H * W));
    // Publish allocations to the separate upload stream.
    check(cudaStreamSynchronize(cudaStreamPerThread));
    auto upload = std::async(std::launch::async, [&] {
      check(cudaMemcpy(image.d, data, H * W * sizeof(double),
                       cudaMemcpyHostToDevice));
      check(cudaMemcpy(variance.d, var, H * W * sizeof(double),
                       cudaMemcpyHostToDevice));
      check(cudaStreamSynchronize(cudaStreamPerThread));
    });
    int n = catalogue(d, H, W, p, s, cat, stats, labels.d);
    upload.get();
    if (!n)
      return 0;
    for (int k = 0; k < 2 * n; k++) {
      int i = k % n;
      double *c = cat + i * 10, *row = a + 6 * k;
      double scale = k < n ? 3 * fmax(1., c[5]) : 2 * c[6];
      row[0] = c[0];
      row[1] = c[1];
      row[2] = c[2] * scale;
      row[3] = c[3] * scale;
      row[4] = c[4];
      row[5] = i + 1;
    }

    Buf<double> ap(12 * n, a), out(6 * n);
    integrate<<<2 * n, 256>>>(image.d, variance.d, labels.d, H, W, ap.d, out.d);
    check(cudaGetLastError());
    out.get(z, 6 * n);
    return n;
  } catch (const exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return -1;
  }
}
#endif
