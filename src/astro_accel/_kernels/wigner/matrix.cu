extern "C" __global__ void coupling(int n, const double *t, const double *inv,
                                    const double *v, double *M) {
  int a = blockIdx.y * blockDim.y + threadIdx.y,
      b = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= n || b > a)
    return;
  double s = 0;
  for (int r = 0; r <= b; r++)
    s += v[a - b + 2 * r] * t[r] * t[a - b + r] * t[b - r] * inv[a + r];
  M[a * n + b] = s * (2 * b + 1);
  if (a != b)
    M[b * n + a] = s * (2 * a + 1);
}
