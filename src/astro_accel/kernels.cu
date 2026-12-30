// Floating-mean Lomb-Scargle. Preserve the order of scalar double operations.
struct Phase {
  double S = 0, C = 0, S2 = 0, C2 = 0, W = 0;
  __device__ void add(double w, double s, double c) {
    W += w;
    S += w * s;
    C += w * c;
    S2 += 2 * w * s * c;
    C2 += w - 2 * w * s * s;
  }
  __device__ void finish() {
    S /= W;
    C /= W;
    S2 = S2 / W - 2 * S * C;
    C2 = C2 / W - (C * C - S * S);
  }
};
struct Fit {
  double S = 0, C = 0, YS = 0, YC = 0, SS = 0, CC = 0, Y = 0, YY = 0, W = 0;
  __device__ void add(double w, double y, double s, double c) {
    W += w;
    Y += w * y;
    YY += w * y * y;
    S += w * s;
    C += w * c;
    YS += w * y * s;
    YC += w * y * c;
    SS += w * s * s;
    CC += w * c * c;
  }
  __device__ double finish() {
    S /= W;
    C /= W;
    Y /= W;
    YY = YY / W - Y * Y;
    YS = YS / W - Y * S;
    YC = YC / W - Y * C;
    SS = SS / W - S * S;
    CC = CC / W - C * C;
    return (YC * YC / CC + YS * YS / SS) / YY;
  }
};
extern "C" __global__ void period(const double *t, const double *y,
                                  const double *w, const long long *o,
                                  const double *om, int nf, int n,
                                  double *out) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n)
    return;
  int i = k / nf;
  double f = om[k % nf];
  Phase p;
  for (long long j = o[i]; j < o[i + 1]; j++)
    p.add(w[j], sin(f * t[j]), cos(f * t[j]));
  p.finish();
  double tau = .5 * atan2(p.S2, p.C2) / f;
  Fit h;
  for (long long j = o[i]; j < o[i + 1]; j++) {
    double a = f * (t[j] - tau);
    h.add(w[j], y[j], sin(a), cos(a));
  }
  out[k] = h.finish();
}
extern "C" __global__ void phase(const double *y, const double *w, long long n,
                                 int nf, const double *a, double *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nf)
    return;
  Phase p;
  for (long long j = 0; j < n; j++)
    p.add(w[j], a[i * n + j], a[(i + nf) * n + j]);
  p.finish();
  out[i] = p.S2;
  out[i + nf] = p.C2;
}
extern "C" __global__ void power(const double *y, const double *w, long long n,
                                 int nf, const double *a, double *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nf)
    return;
  Fit fit;
  for (long long j = 0; j < n; j++)
    fit.add(w[j], y[j], a[i * n + j], a[(i + nf) * n + j]);
  out[i] = fit.finish();
}
extern "C" __global__ void boxes(const double *t, const double *z,
                                 const double *w, const long long *o,
                                 const double *p, const int *widths, int nw,
                                 int bins, int np, int n, double *out) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n)
    return;
  int i = k / np;
  double W[256] = {}, Z[256] = {};
  for (long long j = o[i]; j < o[i + 1]; j++) {
    double phase = (t[j] - t[o[i]]) / p[k % np];
    int b = min((int)((phase - floor(phase)) * bins), bins - 1);
    W[b] += w[j];
    Z[b] += z[j];
  }
  double total = 0, best = 0;
  for (int j = 0; j < bins; j++)
    total += W[j];
  for (int l = 0; l < nw; l++)
    for (int start = 0; start < bins; start++) {
      double u = 0, v = 0;
      for (int j = 0; j < widths[l]; j++) {
        int h = (start + j) % bins;
        u += W[h];
        v += Z[h];
      }
      if (u <= 0 || total - u <= total * 1e-14 || v >= 0)
        continue;
      double ivar = u * ((total - u) / total);
      double score = -v / sqrt(ivar);
      if (score > best) {
        best = score;
        out[4 * k] = score;
        out[4 * k + 1] = -v / ivar;
        out[4 * k + 2] = start;
        out[4 * k + 3] = widths[l];
      }
    }
}
// One block per curve and width, with deterministic (mode, night) tie-breaking.
extern "C" __global__ void events(const double *prefix, const double *bank,
                                  int days, double *out) {
  int i = blockIdx.x, j = blockIdx.y, l = threadIdx.x;
  const double *p = prefix + 4LL * i * (days + 1);
  const double *tpl = bank + 60 * j;
  int span = days + 1 - int(tpl[1]);
  double best[2] = {-1e300, -1e300};
  int idx[2] = {0, 0};
  for (int x = l; x < span; x += 256) {
    for (int mode = 0; mode < 5; mode++) {
      double q[2];
#pragma unroll
      for (int band = 0; band < 2; band++) {
        const double *r = p + 2 * band * (days + 1) + x, *w = r + days + 1;
        double num = 0, den = 0;
#pragma unroll
        for (int h = 0; h < 3; h++) {
          const double *b = tpl + 12 * mode + 4 * h;
          int a = int(b[0]), z = int(b[1]);
          num += b[2] * (r[z] - r[a]);
          den += b[3] * (w[z] - w[a]);
        }
        q[band] = num / sqrt(fmax(1., den));
      }
      double score[2] = {fmin(q[0], q[1]), -fmax(q[0], q[1])};
      for (int k = 0; k < 2; k++) {
        int id = mode * days + x;
        if (score[k] > best[k] || (score[k] == best[k] && id < idx[k])) {
          best[k] = score[k];
          idx[k] = id;
        }
      }
    }
  }
  __shared__ double scores[256];
  __shared__ int ids[256];
  for (int k = 0; k < 2; k++) {
    scores[l] = best[k];
    ids[l] = idx[k];
    __syncthreads();
    for (int d = 128; d; d /= 2) {
      if (l < d && (scores[l + d] > scores[l] ||
                    (scores[l + d] == scores[l] && ids[l + d] < ids[l]))) {
        scores[l] = scores[l + d];
        ids[l] = ids[l + d];
      }
      __syncthreads();
    }
    if (l == 0) {
      int a = ((i * gridDim.y + j) * 2 + k) * 3;
      out[a] = scores[0];
      out[a + 1] = ids[0] % days;
      out[a + 2] = ids[0] / days;
    }
    __syncthreads();
  }
}
extern "C" __global__ void photometry(double *design, const double *tol, const long long *dof, int m,
                                      int k, int n, double *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m)
    return;
  double *a = design + (long long)i * (k + 1) * n;
  double sigma = 0, coeff = 0;
  for (int j = 0; j < k; j++) {
    double *q = a + j * n;
    double norm = 0;
    for (int x = 0; x < n; x++)
      norm += q[x] * q[x];
    double length = sqrt(norm);
    if (length <= tol[(long long)i * k + j]) {
      out[i] = nan("");
      return;
    }
    sigma = 1 / length;
    for (int x = 0; x < n; x++)
      q[x] /= length;
    for (int l = j + 1; l <= k; l++) {
      double *r = a + l * n;
      coeff = 0;
      for (int x = 0; x < n; x++)
        coeff += q[x] * r[x];
      for (int x = 0; x < n; x++)
        r[x] -= q[x] * coeff;
    }
  }
  double chi = 0;
  for (int x = 0; x < n; x++)
    chi += a[k * n + x] * a[k * n + x];
  out[i] = coeff * sigma;
  out[m + i] = sigma;
  out[2 * m + i] = chi / dof[i];
  out[3 * m + i] = 5 * sigma;
}

// Direct residuals avoid cancellation at large signal-to-noise ratios.
extern "C" __global__ void fit_templates(const double *f, const double *w,
                                         const double *templates, int n,
                                         int bands, int count, int *index,
                                         double *scale, double *chi2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  f += (long long)i * bands;
  w += (long long)i * bands;
  for (int j = 0; j < count; ++j) {
    const double *row = templates + (long long)j * bands;
    double num = 0, den = 0, cost = 0;
    for (int b = 0; b < bands; ++b) {
      num += w[b] * f[b] * row[b];
      den += w[b] * row[b] * row[b];
    }
    double a = den > 0 ? fmax(0., num) / den : 0.;
    for (int b = 0; b < bands; ++b) {
      double d = f[b] - a * row[b];
      cost += w[b] * d * d;
    }
    if (cost < chi2[i]) {
      index[i] = j;
      scale[i] = a;
      chi2[i] = cost;
    }
  }
}
