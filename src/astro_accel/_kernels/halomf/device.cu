#include "common.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>

// A plan may reuse allocation capacity. All inputs are copied every call.
struct Buffer {
  double *p = nullptr;
  ~Buffer() {
    if (p)
      cudaFree(p);
  }
};
#define TRY(call)                                                              \
  do {                                                                         \
    int status = (int)(call);                                                  \
    if (status)                                                                \
      return status;                                                           \
  } while (0)

__global__ void makewindow(int count, const double *x, double *w, double *j) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    window(x[i], w[i], j[i]);
}
extern "C" int windows(int count, const double *x, double *w, double *j) {
  Buffer b;
  size_t bytes = count * sizeof(double);
  TRY(cudaMalloc(&b.p, 3 * bytes));
  TRY(cudaMemcpy(b.p, x, bytes, cudaMemcpyHostToDevice));
  makewindow<<<(count + 255) / 256, 256>>>(count, b.p, b.p + count,
                                           b.p + 2 * count);
  TRY(cudaGetLastError());
  TRY(cudaMemcpy(w, b.p + count, bytes, cudaMemcpyDeviceToHost));
  TRY(cudaMemcpy(j, b.p + 2 * count, bytes, cudaMemcpyDeviceToHost));
  return 0;
}

__global__ void combine(double *p, int step, int slices) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < step) {
    double a = 0.;
    for (int s = 0; s < slices; ++s)
      a += p[s * step + i];
    p[i] = a;
  }
}

__global__ void models(int n, int nz, int na, const double *mom,
                       const double *mass, const double *param,
                       const double *rho, const double *growth,
                       const double *amp, double *out) {
  int r = blockIdx.x, z = r % nz, i = r / (na * nz);
  double scale = growth[i * nz + z] * amp[(r / nz) % na];
  for (int j = threadIdx.x; j < n; j += blockDim.x)
    halo(j, n, mom + 2 * n * i, scale, rho[i], mass[j], param + 7 * z,
         out + (size_t)r * 11 * n);
}

// One warp per reverse cumulative distribution, lanes ordered high to low.
__global__ void integrate(int n, int rows, const double *dl, double *out) {
  int warp = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (warp >= 3 * rows)
    return;
  double *v = out + ((size_t)(warp / 3) * 11 + 2 + warp % 3) * n;
  double carry = 0.;
  for (int end = n - 1; end >= 0; end -= 32) {
    int j = end - lane;
    double a = (j >= 0 && j + 1 < n) ? dl[j] * (v[j] + v[j + 1]) : 0.;
    for (int step = 1; step < 32; step *= 2) {
      double t = __shfl_up_sync(0xffffffff, a, step);
      if (lane >= step)
        a += t;
    }
    if (j >= 0)
      v[6 * n + j] = a + carry;
    carry += __shfl_sync(0xffffffff, a, 31);
  }
}

struct Handle {
  cublasHandle_t h = nullptr;
  ~Handle() {
    if (h)
      cublasDestroy(h);
  }
};
struct Work {
  Handle handle;
  Buffer arena;
  size_t capacity = 0;
};
extern "C" Work *create() { return new Work(); }
extern "C" void destroy(Work *w) { delete w; }
extern "C" int pin(double *p, size_t bytes) {
  return cudaHostRegister(p, bytes, cudaHostRegisterDefault);
}
extern "C" int unpin(double *p) { return cudaHostUnregister(p); }
extern "C" int evaluate(Work *work, int c, int k, int n, int nz, int na,
                        const double *power, const double *bank,
                        const double *mass, const double *dl,
                        const double *param, const double *rho,
                        const double *growth, const double *amplitude,
                        double *out) {
  const int d = 2 * n, rows = c * na * nz;
  int slices = 1;
  while (slices < 64 && k % (2 * slices) == 0 && k / slices > 512)
    slices *= 2;
  size_t np = (size_t)c * k, nb = (size_t)k * d, nm = (size_t)c * d * slices,
         no = (size_t)rows * 11 * n;
  auto &b = work->arena;
  auto &h = work->handle;
  if (!h.h)
    TRY(cublasCreate(&h.h));
  size_t required =
      sizeof(double) * (np + nb + nm + no + 2 * n + 7 * nz + c + c * nz + na);
  if (required > work->capacity) {
    if (b.p)
      TRY(cudaFree(b.p));
    b.p = nullptr;
    work->capacity = 0;
    TRY(cudaMalloc(&b.p, required));
    work->capacity = required;
  }
  double *pos = b.p;
#define COPY(name, num)                                                        \
  double *dev_##name = pos;                                                    \
  TRY(cudaMemcpy(pos, name, (num) * sizeof(double), cudaMemcpyHostToDevice));  \
  pos += (num)
  COPY(power, np);
  COPY(bank, nb);
  COPY(mass, n);
  COPY(dl, n - 1);
  COPY(param, 7 * nz);
  COPY(rho, c);
  COPY(growth, c * nz);
  COPY(amplitude, na);
  double *mom = pos, *result = pos + nm;
  double one = 1., zero = 0.;
  int length = k / slices;
  TRY(cublasDgemmStridedBatched(h.h, CUBLAS_OP_N, CUBLAS_OP_N, d, c, length,
                                &one, dev_bank, d, (long long)length * d,
                                dev_power, k, length, &zero, mom, d,
                                (long long)c * d, slices));
  combine<<<(c * d + 255) / 256, 256>>>(mom, c * d, slices);
  TRY(cudaGetLastError());
  models<<<rows, 128>>>(n, nz, na, mom, dev_mass, dev_param, dev_rho,
                        dev_growth, dev_amplitude, result);
  TRY(cudaGetLastError());
  integrate<<<(3 * rows + 3) / 4, 128>>>(n, rows, dev_dl, result);
  TRY(cudaGetLastError());
  TRY(cudaMemcpy(out, result, no * sizeof(double), cudaMemcpyDeviceToHost));
  return 0;
}
