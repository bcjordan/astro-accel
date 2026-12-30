#include "fof_knn_kernel.cpp"
#include <cuda_runtime.h>
__global__ void run(int n, const double *x, const int *id,
                    const Node<double> *nodes, double b2, int *p, double *c) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    search(i, n, x, id, nodes, b2, p, c);
}
__global__ void compress(int n, int *p) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    atomicExch(p + i, root(p, i));
}
template <class T> struct Buffer {
  T *ptr = nullptr;
  ~Buffer() {
    if (ptr)
      cudaFree(ptr);
  }
  void allocate(int n, const T *src = nullptr) {
    auto err = cudaMalloc(&ptr, n * sizeof(T));
    if (err)
      throw err;
    if (src) {
      err = cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice);
      if (err)
        throw err;
    }
  }
  void get(int n, T *dst) {
    auto err = cudaMemcpy(dst, ptr, n * sizeof(T), cudaMemcpyDeviceToHost);
    if (err)
      throw err;
  }
};
extern "C" int gpu(const double *a, int n, double b, double w, int block,
                   int *p, double *c) {
  try {
    Grid<double> g(a, n, w);
    iota(p, p + n, 0);
    Buffer<double> x, core;
    Buffer<int> idx, parent;
    Buffer<Node<double>> tree;
    x.allocate(3 * n, g.x.data());
    idx.allocate(n, g.id.data());
    tree.allocate(g.nodes.size(), g.nodes.data());
    parent.allocate(n, p);
    core.allocate(n);
    int blocks = (n + block - 1) / block;
    run<<<blocks, block>>>(n, x.ptr, idx.ptr, tree.ptr, b * b, parent.ptr,
                           core.ptr);
    compress<<<blocks, block>>>(n, parent.ptr);
    parent.get(n, p);
    core.get(n, c);
    return cudaGetLastError();
  } catch (cudaError_t err) {
    return err;
  }
}
