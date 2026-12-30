#include <cstdio>
#include "search.h"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <stdexcept>
void check(cudaError_t result) {
  if (result != cudaSuccess)
    throw runtime_error(cudaGetErrorString(result));
}
template <class T> struct Buffer {
  T *p = nullptr;
  Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
  ~Buffer() { cudaFree(p); }
  void upload(const vector<T> &v) {
    check(
        cudaMemcpy(p, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice));
  }
  void download(vector<T> &v) {
    check(
        cudaMemcpy(v.data(), p, sizeof(T) * v.size(), cudaMemcpyDeviceToHost));
  }
};
template <int D, bool KNN, int K> __global__ void kernel(Search<D> s, int k) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < s.n)
    s.template query<KNN, K>(i, k);
}
template <int D> struct Engine {
  Tree<D> &t;
  Buffer<double> x, core, limit;
  Buffer<int> id, group, seed;
  Buffer<Box> box;
  Buffer<unsigned> frontier;
  Buffer<Edge> found;
  Search<D> s;
  Engine(Tree<D> &a)
      : t(a), x(t.n * D), core(t.n), limit(t.n), id(t.n), group(t.n), seed(t.n),
        box(2 * t.L), frontier(t.L), found(t.n),
        s{t.n,   t.L,        t.F,    x.p,     id.p,   group.p,
          box.p, frontier.p, core.p, limit.p, seed.p, found.p} {
    x.upload(t.x);
    id.upload(t.id);
    box.upload(t.box);
  }
  template <bool KNN, int K> void go(int k) {
    if (!KNN) {
      group.upload(t.group);
      limit.upload(t.limit);
      frontier.upload(t.frontier);
      box.upload(t.box);
    }
    kernel<D, KNN, K><<<(t.n + 127) / 128, 128>>>(s, k);
    check(cudaGetLastError());
    if (KNN) {
      core.download(t.core);
      seed.download(t.seed);
    } else
      found.download(t.found);
  }
};
#else
template <int D> struct Engine {
  Search<D> s;
  Engine(Tree<D> &t)
      : s{t.n,           t.L,
          t.F,           t.x.data(),
          t.id.data(),   t.group.data(),
          t.box.data(),  t.frontier.data(),
          t.core.data(), t.limit.data(),
          t.seed.data(), t.found.data()} {}
  template <bool KNN, int K> void go(int k) {
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < s.n; i++)
      s.template query<KNN, K>(i, k);
  }
};
#endif

struct Link {
  double left, right, w, size;
};
struct Arc {
  double parent, child, lambda, size;
};

// Emit n-1 binary links, at most 2n-2 condensed arcs and EOM labels.
// Visit linkage parents before children without recursion on long chains.
int extract(const vector<Edge> &edges, int n, int m, Link *z, Arc *arcs,
            int *labels) {
  DSU u(n);
  vector<int> top(n), branch(2 * n, -1), size(2 * n, 1);
  iota(top.begin(), top.end(), 0);
  int j = 0;
  for (Edge e : edges) {
    int a = top[u.root(e.a)], b = top[u.root(e.b)];
    u.join(e.a, e.b);
    top[u.root(e.a)] = n + j;
    size[n + j] = size[a] + size[b];
    z[j++] = {double(a), double(b), e.w, double(size[a] + size[b])};
  }
  vector<double> fallen(2 * n), birth(2 * n), stability(2 * n);
  vector<int> parent(2 * n, -1), owner(2 * n, -1);
  int last = n, count = 0;
  branch[2 * n - 2] = n;
  auto emit = [&](int p, int c, double lambda, int sz) {
    arcs[count++] = {double(p), double(c), lambda, double(sz)};
    parent[c] = p;
    birth[c] = lambda;
    if (lambda > birth[p])
      stability[p] += (lambda - birth[p]) * sz;
  };
  for (int r = 2 * n - 2; r >= n; r--) {
    int p = branch[r];
    auto row = z[r - n];
    int a = row.left, b = row.right;
    bool split = size[a] >= m && size[b] >= m;
    double lambda = p < 0 ? fallen[r] : row.w > 0 ? 1. / row.w : INFINITY;
    for (int c : {a, b}) {
      if (p < 0 || size[c] < m) {
        // A discarded subtree needs the lambda at which its entire branch fell.
        if (c < n)
          emit(abs(p), c, lambda, 1);
        else {
          branch[c] = -abs(p);
          fallen[c] = lambda;
        }
      } else if (split) {
        branch[c] = ++last;
        emit(p, last, lambda, size[c]);
      } else
        branch[c] = p;
    }
  }
  vector<double> sub(2 * n);
  vector<char> chosen(2 * n);
  for (int c = last; c > n; c--) {
    chosen[c] = stability[c] >= sub[c];
    sub[parent[c]] += max(stability[c], sub[c]);
  }
  for (int c = n + 1; c <= last; c++) {
    owner[c] = owner[parent[c]];
    if (owner[c] < 0 && chosen[c])
      owner[c] = c;
  }
  vector<int> number(2 * n, -1);
  int next = 0;
  for (int i = 0; i < n; i++) {
    int c = owner[parent[i]];
    if (c >= 0 && number[c] < 0)
      number[c] = next++;
    labels[i] = c < 0 ? -1 : number[c];
  }
  return count;
}
template <int D>
int solve(int n, const double *input, int k, int m, int *labels, double *cores,
          Edge *out, Link *z, Arc *arcs, double *stats) {
  auto start = Clock::now();
  Tree<D> t(n, input);
  Engine<D> engine(t);
  if (k == 5)
    engine.template go<true, 5>(k);
  else if (k <= 10)
    engine.template go<true, 10>(k);
  else
    engine.template go<true, 32>(k);
  for (int i = 0; i < n; i++)
    cores[t.id[i]] = t.core[i];
  auto aftercore = Clock::now();
  vector<Edge> edges, best(n);
  vector<double> adj(n), cap(n);
  edges.reserve(n - 1);
  for (int i = 1; i < n; i++) {
    double r = 0;
    for (int d = 0; d < D; d++) {
      double v = t.x[d * n + i] - t.x[d * n + i - 1];
      r += v * v;
    }
    adj[i] = max(sqrt(r), max(t.core[i], t.core[i - 1]));
  }
  DSU u(n);
  int rounds = 0;
  while (int(edges.size()) < n - 1) {
    fill(cap.begin(), cap.end(), INFINITY);
    fill(best.begin(), best.end(), missing);
    for (int i = 0; i < n; i++)
      t.group[i] = u.root(t.id[i]);
    for (int i = 0; i < n; i++) {
      int g = t.group[i];
      // Warm-start component caps using genuine outgoing edges only.
      if (!rounds)
        cap[g] = max(t.core[i], t.core[t.seed[i]]);
      if (i && g != t.group[i - 1]) {
        int h = t.group[i - 1];
        cap[g] = min(cap[g], adj[i]);
        cap[h] = min(cap[h], adj[i]);
      }
      Edge e = t.found[i];
      if (e.a != none && u.root(e.a) != u.root(e.b))
        cap[g] = min(cap[g], e.w);
    }
    for (int i = 0; i < n; i++)
      t.limit[i] = cap[t.group[i]];
    t.update();
    engine.template go<false, 1>(1);
    for (int i = 0; i < n; i++) {
      int g = t.group[i];
      best[g] = min(best[g], t.found[i]);
    }
    auto before = edges.size();
    for (Edge e : best)
      if (e.a != none && u.join(e.a, e.b))
        edges.push_back(e);
    if (before == edges.size())
      return -1;
    rounds++;
  }
  auto aftermst = Clock::now();
  sort(edges.begin(), edges.end());
  copy(edges.begin(), edges.end(), out);
  int count = extract(edges, n, m, z, arcs, labels);
  stats[0] = chrono::duration<double>(aftercore - start).count();
  stats[1] = chrono::duration<double>(aftermst - aftercore).count();
  stats[2] = chrono::duration<double>(Clock::now() - aftermst).count();
  stats[3] = rounds;
  return count;
}
extern "C" int fit(int d, int n, const double *x, int k, int m, int *labels,
                   double *cores, Edge *out, Link *z, Arc *arcs,
                   double *stats) {
  try {
    return (d == 5 ? solve<5> : solve<6>)(n, x, k, m, labels, cores, out, z,
                                          arcs, stats);
  } catch (const exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return -2;
  }
}
