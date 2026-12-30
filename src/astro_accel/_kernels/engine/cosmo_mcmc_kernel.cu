#include "model.h"
// One block per walker. Each launch is a red/black synchronization boundary.
extern "C" __global__ void cosmo_step(int h, const double *d, double *x,
                                const int *partner, const double *s,
                                const double *jac, const double *u, double *ll,
                                unsigned char *ok, double *trace, double *old) {
  int a = blockIdx.x, t = 64 * h + a, i = h < 0 ? a : 64 * (h % 2) + a,
      n = threadIdx.x;
  __shared__ double q[5], terms[175], v[J], e[J];
  if (n < 5) {
    double y = x[i * 5 + n];
    if (h >= 0) {
      double c = x[(64 * (1 - h % 2) + partner[t]) * 5 + n];
      y = c + s[t] * (y - c);
    }
    q[n] = y;
  }
  __syncthreads();
  bool good = valid(q, d);
  if (good) {
    if (n < 175)
      terms[n] = node(q, d + 5 * n);
    __syncthreads();
    if (n < J) {
      double z = 0;
      for (int r = 0; r < N; r++)
        z += terms[n * 25 + r];
      v[n] = z;
      e[n] = terms[n * 25 + 24];
    }
    __syncthreads();
  }
  if (n == 0) {
    double f = good ? finish(q, d, v, e) : -INFINITY;
    if (h < 0) {
      old[i] = f;
      return;
    }
    ll[t] = f;
    bool yes = jac[t] + (f - old[i]) > u[t];
    ok[t] = yes;
    if (yes)
      old[i] = f;
    for (int j = 0; j < 5; j++) {
      if (yes)
        x[i * 5 + j] = q[j];
      trace[t * 5 + j] = x[i * 5 + j];
    }
  }
}
extern "C" __global__ void cosmo_scores(int n, int prior, const double *d,
                                  const double *p, double *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = eval1(p + i * 5, d, prior);
}
extern "C" int cosmo_launch(int n, const double *d, double *x, const int *partner,
                      const double *s, const double *jac, const double *u,
                      double *ll, unsigned char *ok, double *trace,
                      double *old) {
  for (int h = -1; h < n; h++)
    cosmo_step<<<(h < 0 ? 128 : 64), 192>>>(h, d, x, partner, s, jac, u, ll, ok, trace,
                                    old);
  return cudaDeviceSynchronize();
}
extern "C" int score_batch(int n,int prior,const double*d,const double*p,double*out){
  cosmo_scores<<<(n+63)/64,64>>>(n,prior,d,p,out);
  return cudaDeviceSynchronize();
}
