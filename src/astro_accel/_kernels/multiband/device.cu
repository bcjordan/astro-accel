// normal.h is supplied by the Python wrapper for NVRTC.
template <int D>
__global__ void scan_gpu(int nf, int nb, const int *edges, const double *obs,
                         const double *omega, double lambda, double norm,
                         double *out) {
  const int k = blockDim.x * blockIdx.x + threadIdx.x;
  if (k >= nf)
    return;
  const int n = edges[nb];
  const double w = omega[k];
  Gram<D> total = {};
  for (int b = 0; b < nb; b++) {
    Gram<D> band = {};
    for (int i = edges[b]; i < edges[b + 1]; i++) {
      double s, c, s3 = 0, c3 = 0;
      sincos(w * obs[i], &s, &c);
      if constexpr (D == 7)
        sincos((3. * w) * obs[i], &s3, &c3);
      band.add(s, c, obs[i + n], obs[i + 2 * n], s3, c3);
    }
    band.eliminate(total, lambda);
  }
  double weakest = 0;
  out[k] = total.power(norm, weakest);
  if constexpr (D > 3)
    out[nf + k] = weakest;
}
