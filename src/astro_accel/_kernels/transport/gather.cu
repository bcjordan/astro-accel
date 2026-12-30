#include "common.h"
#include "tree.h"
#ifdef RT
#include <optix.h>
#include <optix_device.h>
struct Params {
  U handle;
  V *points, *q;
  double *h;
  int *count, *offset, *out;
};
extern "C" __constant__ Params params;
extern "C" __global__ void __miss__none() {}
extern "C" __global__ void __intersection__visit() {
  int j = optixGetPrimitiveIndex(), i = optixGetLaunchIndex().x;
  if (inside(params.points[i], params.q[j], params.h[j])) {
    int k = atomicAdd(params.count + j, 1);
    if (params.out)
      params.out[params.offset[j] + k] = i;
  }
}
extern "C" __global__ void __raygen__main() {
  V p = params.points[optixGetLaunchIndex().x];
  optixTrace(params.handle, make_float3(p.x, p.y, p.z), make_float3(1, 0, 0),
             0.f, 1.e-7f, 0.f, 255, OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0);
}
#else
F unsigned long long spread(U x) {
  x &= 0x1fffff;
  x = (x | (x << 32)) & 0x1f00000000ffffULL;
  x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
  x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
  x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
  return (x | (x << 2)) & 0x1249249249249249ULL;
}
F int bin(double x, int w) { return min(w - 1, max(0, int((x + .5) * w))); }
extern "C" __global__ void keys(V *p, U *key, int n, int w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  V a = p[i];
  int s = w ? w : 2097152;
  int x = bin(a.x, s), y = bin(a.y, s), z = bin(a.z, s);
  key[i] =
      w ? (x * w + y) * w + z : spread(x) | (spread(y) << 1) | (spread(z) << 2);
}
extern "C" __global__ void level(Box *b, int k) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < k)
    b[k + i] = mergeBox(b[2 * (k + i)], b[2 * (k + i) + 1]);
}
extern "C" __global__ void leaves(V *p, int n, Box *b, int base) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= base)
    return;
  Box a = {{1e30, 1e30, 1e30}, {-1e30, -1e30, -1e30}};
  for (int j = i * 8; j < min(n, i * 8 + 8); j++)
    a = mergeBox(a, {p[j], p[j]});
  b[base + i] = a;
}
F double distance1(double x, double l, double h) {
  return fmax(0., fmax(l - x, x - h));
}
F bool overlap(Box b, V q, double h) {
  double x = distance1(q.x, b.lo.x, b.hi.x), y = distance1(q.y, b.lo.y, b.hi.y),
         z = distance1(q.z, b.lo.z, b.hi.z);
  return x * x + y * y + z * z <= h * h;
}
extern "C" __global__ void search(V *p, int *id, int n, V *query, int *order,
                                  double *radius, int m, Box *boxes, int base,
                                  int *cells, int w, int *count, int *offset,
                                  int *out, int write) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= m)
    return;
  int i = order[tid];
  V q = query[i];
  double h = radius[i];
  int k = 0;
  if (!w) {
    int node = 1;
    while (node) {
      if (overlap(boxes[node], q, h)) {
        if (node < base) {
          node *= 2;
          continue;
        }
        int start = (node - base) * 8;
        for (int j = start; j < min(n, start + 8); j++)
          if (inside(p[j], q, h)) {
            if (write)
              out[offset[i] + k] = id[j];
            k++;
          }
      }
      node = skip(node);
    }
  } else {
    for (int x = bin(q.x - h, w); x <= bin(q.x + h, w); x++)
      for (int y = bin(q.y - h, w); y <= bin(q.y + h, w); y++) {
        int c = (x * w + y) * w;
        int stop = cells[c + bin(q.z + h, w) + 1];
        for (int j = cells[c + bin(q.z - h, w)]; j < stop; j++)
          if (inside(p[j], q, h)) {
            if (write)
              out[offset[i] + k] = id[j];
            k++;
          }
      }
  }
  count[i] = k;
}
#endif
#ifndef RT
// Match the OptiX orientation: query boxes as primitives, particles as origins.
extern "C" __global__ void queryLeaves(V *q, double *h, int *id, int m,
                                       Box *boxes, int base) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= base)
    return;
  Box a = {{1e30, 1e30, 1e30}, {-1e30, -1e30, -1e30}};
  if (i < m) {
    int j = id[i];
    V p = q[j];
    double r = h[j] + 2.e-7;
    a = {p + V{-r, -r, -r}, p + V{r, r, r}};
  }
  boxes[base + i] = a;
}
extern "C" __global__ void reverseQuery(V *p, int n, V *q, double *radius,
                                        int *id, Box *boxes, int base,
                                        int *count, int *offset, int *out,
                                        int write) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  V x = p[i];
  for (int node = 1; node;) {
    Box b = boxes[node];
    if (x.x >= b.lo.x && x.y >= b.lo.y && x.z >= b.lo.z && x.x <= b.hi.x &&
        x.y <= b.hi.y && x.z <= b.hi.z) {
      if (node < base) {
        node *= 2;
        continue;
      }
      int j = id[node - base];
      if (inside(x, q[j], radius[j])) {
        int k = atomicAdd(count + j, 1);
        if (write)
          out[offset[j] + k] = i;
      }
    }
    node = skip(node);
  }
}
#endif
