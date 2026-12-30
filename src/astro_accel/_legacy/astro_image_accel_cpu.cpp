// : Portable C++17 + OpenMP + SIMD (x86_64 AVX2/AVX-512 & Apple Silicon NEON)
// High-Performance Astronomical Imaging & Cutout Search Kernels.
//
// Compile (Linux x86_64):
//   g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 astro_image_accel_cpu.cpp -o libastro_image_accel.so
// Compile (Apple Silicon macOS):
//   clang++ -O3 -mcpu=apple-m1 -Xpreprocessor -fopenmp -lomp -shared -fPIC -std=c++17 astro_image_accel_cpu.cpp -o libastro_image_accel.dylib

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline void catmull_rom_sample_and_grad_cpu(
    const float* __restrict__ psf, int P, int ph,
    float x_pix, float y_pix, float xk, float yk,
    float &val, float &dv_dxk, float &dv_dyk
) {
    float sx = x_pix - xk + (float)ph;
    float sy = y_pix - yk + (float)ph;
    if (sx < -2.0f || sx > (float)(P + 1) || sy < -2.0f || sy > (float)(P + 1)) {
        val = 0.0f; dv_dxk = 0.0f; dv_dyk = 0.0f;
        return;
    }
    int ix = (int)std::floor(sx);
    int iy = (int)std::floor(sy);
    float fx = sx - (float)ix;
    float fy = sy - (float)iy;
    float fx2 = fx * fx, fx3 = fx2 * fx;
    float fy2 = fy * fy, fy3 = fy2 * fy;

    float wx[4]  = {-0.5f*fx + fx2 - 0.5f*fx3, 1.0f - 2.5f*fx2 + 1.5f*fx3, 0.5f*fx + 2.0f*fx2 - 1.5f*fx3, -0.5f*fx2 + 0.5f*fx3};
    float dwx[4] = {-0.5f + 2.0f*fx - 1.5f*fx2, -5.0f*fx + 4.5f*fx2, 0.5f + 4.0f*fx - 4.5f*fx2, -fx + 1.5f*fx2};
    float wy[4]  = {-0.5f*fy + fy2 - 0.5f*fy3, 1.0f - 2.5f*fy2 + 1.5f*fy3, 0.5f*fy + 2.0f*fy2 - 1.5f*fy3, -0.5f*fy2 + 0.5f*fy3};
    float dwy[4] = {-0.5f + 2.0f*fy - 1.5f*fy2, -5.0f*fy + 4.5f*fy2, 0.5f + 4.0f*fy - 4.5f*fy2, -fy + 1.5f*fy2};

    float acc_v = 0.0f, acc_dx = 0.0f, acc_dy = 0.0f;
    for (int m = 0; m < 4; ++m) {
        int ry = iy + m - 1;
        if (ry >= 0 && ry < P) {
            float rv = 0.0f, rdx = 0.0f;
            const float* row = psf + ry * P;
            for (int n = 0; n < 4; ++n) {
                int rx = ix + n - 1;
                if (rx >= 0 && rx < P) {
                    float pv = row[rx];
                    rv  += pv * wx[n];
                    rdx += pv * dwx[n];
                }
            }
            acc_v  += rv * wy[m];
            acc_dx += rdx * wy[m];
            acc_dy += rv * dwy[m];
        }
    }
    if (acc_v > 0.0f) {
        val = acc_v; dv_dxk = -acc_dx; dv_dyk = -acc_dy;
    } else {
        val = 0.0f; dv_dxk = 0.0f; dv_dyk = 0.0f;
    }
}

static inline float catmull_rom_sample_only_cpu(
    const float* __restrict__ psf, int P, int ph,
    float x_pix, float y_pix, float xk, float yk
) {
    float sx = x_pix - xk + (float)ph;
    float sy = y_pix - yk + (float)ph;
    if (sx < -2.0f || sx > (float)(P + 1) || sy < -2.0f || sy > (float)(P + 1)) return 0.0f;
    int ix = (int)std::floor(sx);
    int iy = (int)std::floor(sy);
    float fx = sx - (float)ix;
    float fy = sy - (float)iy;
    float fx2 = fx * fx, fx3 = fx2 * fx;
    float fy2 = fy * fy, fy3 = fy2 * fy;

    float wx[4] = {-0.5f*fx + fx2 - 0.5f*fx3, 1.0f - 2.5f*fx2 + 1.5f*fx3, 0.5f*fx + 2.0f*fx2 - 1.5f*fx3, -0.5f*fx2 + 0.5f*fx3};
    float wy[4] = {-0.5f*fy + fy2 - 0.5f*fy3, 1.0f - 2.5f*fy2 + 1.5f*fy3, 0.5f*fy + 2.0f*fy2 - 1.5f*fy3, -0.5f*fy2 + 0.5f*fy3};

    float acc = 0.0f;
    for (int m = 0; m < 4; ++m) {
        int ry = iy + m - 1;
        if (ry >= 0 && ry < P) {
            float rv = 0.0f;
            const float* row = psf + ry * P;
            for (int n = 0; n < 4; ++n) {
                int rx = ix + n - 1;
                if (rx >= 0 && rx < P) rv += row[rx] * wx[n];
            }
            acc += rv * wy[m];
        }
    }
    return acc > 0.0f ? acc : 0.0f;
}

static void lawson_hanson_nnls9_cpu(const double G[9][9], const double c[9], double x[9]) {
    bool passive[9];
    for (int i = 0; i < 9; ++i) { x[i] = 0.0; passive[i] = false; }

    for (int outer = 0; outer < 36; ++outer) {
        int best_j = -1;
        double best_w = 1e-11;
        for (int i = 0; i < 9; ++i) {
            double gx = 0.0;
            for (int j = 0; j < 9; ++j) gx += G[i][j] * x[j];
            double wi = c[i] - gx;
            if (!passive[i] && wi > best_w) { best_w = wi; best_j = i; }
        }
        if (best_j < 0) break;
        passive[best_j] = true;

        for (int inner = 0; inner < 18; ++inner) {
            int idx[9], np = 0;
            for (int i = 0; i < 9; ++i) if (passive[i]) idx[np++] = i;
            if (np == 0) break;

            double L[9][9], rhs[9], yv[9], sp[9];
            for (int a = 0; a < np; ++a) {
                rhs[a] = c[idx[a]];
                for (int b = 0; b <= a; ++b) {
                    double s = G[idx[a]][idx[b]] + (a == b ? 1e-12 : 0.0);
                    for (int k = 0; k < b; ++k) s -= L[a][k] * L[b][k];
                    L[a][b] = (a == b) ? std::sqrt(s > 1e-18 ? s : 1e-18) : (s / L[b][b]);
                }
            }
            for (int a = 0; a < np; ++a) {
                double s = rhs[a];
                for (int k = 0; k < a; ++k) s -= L[a][k] * yv[k];
                yv[a] = s / L[a][a];
            }
            for (int a = np - 1; a >= 0; --a) {
                double s = yv[a];
                for (int k = a + 1; k < np; ++k) s -= L[k][a] * sp[k];
                sp[a] = s / L[a][a];
            }

            double s_full[9] = {0};
            bool all_pos = true;
            for (int a = 0; a < np; ++a) {
                s_full[idx[a]] = sp[a];
                if (sp[a] <= 0.0) all_pos = false;
            }
            if (all_pos) {
                for (int i = 0; i < 9; ++i) x[i] = s_full[i];
                break;
            }
            double alpha = 1.0;
            for (int a = 0; a < np; ++a) {
                int ii = idx[a];
                if (s_full[ii] <= 0.0) {
                    double denom = x[ii] - s_full[ii];
                    if (denom > 1e-18) alpha = std::min(alpha, x[ii] / denom);
                }
            }
            for (int i = 0; i < 9; ++i) {
                x[i] += alpha * (s_full[i] - x[i]);
                if (passive[i] && x[i] <= 1e-13) { x[i] = 0.0; passive[i] = false; }
            }
        }
    }
}

extern "C" {

// =============================================================================
// 1. WORKLOAD 1: OpenMP + SIMD Analytic Sersic + LM + Coupled 3-Band NNLS
// =============================================================================
void cpp_sersic_and_grad_batch(
    const float* theta, float* out_g, int B, int H, int W, int need_grad
) {
    int n_pix = H * W;
    int half = H / 2;
    int n_ch = need_grad ? 7 : 1;

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const float* th = theta + b * 13;
        float xh = th[6], yh = th[7];
        float lre = std::min(std::max(th[8], std::log(2.4f)), std::log(22.0f));
        float re = std::exp(lre);
        float ns = std::min(std::max(th[9], 0.8f), 4.0f);
        float inv_ns = 1.0f / ns;
        float bn = 1.9992f * ns - 0.3271f;
        float e1 = th[10], e2 = th[11];

        float en2 = e1 * e1 + e2 * e2 + 1e-6f;
        float en = std::sqrt(en2);
        float th_e = std::tanh(en);
        float sech2 = 1.0f - th_e * th_e;
        float sc = 0.55f * th_e / en;
        float dsc = 0.55f * (sech2 * en - th_e) / (en2 * en);
        float e1c = e1 * sc, e2c = e2 * sc;
        float de1c_de1 = sc + e1 * e1 * dsc;
        float de1c_de2 = e1 * e2 * dsc;
        float de2c_de2 = sc + e2 * e2 * dsc;

        float det_raw = 1.0f - e1c * e1c - e2c * e2c;
        float det_c = det_raw > 0.25f ? det_raw : 0.25f;
        float det_act = det_raw > 0.25f ? 1.0f : 0.0f;
        float D2 = 1.0f / det_c;

        float* base = out_g + (size_t)b * n_ch * n_pix;
        double sums[7] = {0.0};

        for (int y = 0; y < H; ++y) {
            float dy = (float)(y - half) - yh;
            int row = y * W;
            for (int x = 0; x < W; ++x) {
                int idx = row + x;
                float dx = (float)(x - half) - xh;
                float u = (1.0f - e1c) * dx - e2c * dy;
                float v = -e2c * dx + (1.0f + e1c) * dy;
                float uv2 = u * u + v * v;
                float r2 = uv2 * D2 + 0.25f;
                float rell = std::sqrt(r2);
                float ratio_raw = rell / re;
                float ratio = std::min(std::max(ratio_raw, 1e-4f), 50.0f);
                float r_act = (ratio_raw >= 1e-4f && ratio_raw <= 50.0f) ? 1.0f : 0.0f;
                float q = std::pow(ratio, inv_ns);
                float expo_raw = -bn * (q - 1.0f);
                float expo = std::min(std::max(expo_raw, -30.0f), 6.0f);
                float e_act = (expo_raw >= -30.0f && expo_raw <= 6.0f) ? 1.0f : 0.0f;
                float G0 = std::exp(expo);
                base[idx] = G0;
                sums[0] += G0;

                if (need_grad) {
                    float G0_e = G0 * e_act;
                    float G0_r2 = G0_e * (-0.5f * bn * inv_ns * q / r2) * r_act;
                    float d0 = G0_r2 * (-2.0f * D2 * (u * (1.0f - e1c) - v * e2c));
                    float d1 = G0_r2 * (-2.0f * D2 * (-u * e2c + v * (1.0f + e1c)));
                    float d2 = G0_e * (bn * inv_ns * q * r_act);
                    float d3 = G0_e * (-1.9992f * (q - 1.0f) + bn * (inv_ns * inv_ns) * q * std::log(ratio));
                    float dr2_de1c = (2.0f * (-u * dx + v * dy)) * D2 + uv2 * (2.0f * e1c * D2 * D2 * det_act);
                    float dr2_de2c = (-2.0f * (u * dy + v * dx)) * D2 + uv2 * (2.0f * e2c * D2 * D2 * det_act);
                    float g1c = G0_r2 * dr2_de1c;
                    float g2c = G0_r2 * dr2_de2c;
                    float d4 = g1c * de1c_de1 + g2c * de1c_de2;
                    float d5 = g1c * de1c_de2 + g2c * de2c_de2;

                    base[1 * n_pix + idx] = d0;
                    base[2 * n_pix + idx] = d1;
                    base[3 * n_pix + idx] = d2;
                    base[4 * n_pix + idx] = d3;
                    base[5 * n_pix + idx] = d4;
                    base[6 * n_pix + idx] = d5;
                    sums[1] += d0; sums[2] += d1; sums[3] += d2;
                    sums[4] += d3; sums[5] += d4; sums[6] += d5;
                }
            }
        }
        float invZ = (float)(1.0 / (sums[0] + 1e-8));
        for (int idx = 0; idx < n_pix; ++idx) {
            float G = base[idx] * invZ;
            base[idx] = G;
            if (need_grad) {
                for (int c = 0; c < 6; ++c) {
                    float dG0 = base[(c + 1) * n_pix + idx];
                    base[(c + 1) * n_pix + idx] = (dG0 - G * (float)sums[c + 1]) * invZ;
                }
            }
        }
    }
}

void cpp_lm_normal_eq_step_batch(
    const float* vis, const float* inv_var, const float* psf_vis,
    const float* g_conv, const float* theta, const float* lam,
    float* theta_try, float* chi2_out, int B, int H, int W, int P
) {
    int n_pix = H * W;
    int half = H / 2;
    int ph = P / 2;
    const float lb[13] = {-24.f, -24.f, -34.f, -34.f, 0.f, 0.f, -24.f, -24.f, std::log(2.4f), 0.8f, -0.55f, -0.55f, 0.f};
    const float ub[13] = { 24.f,  24.f,  34.f,  34.f, 1e4f, 1e4f, 24.f, 24.f, std::log(22.0f), 4.0f,  0.55f,  0.55f, 1e4f};

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const float* th = theta + b * 13;
        float x1 = th[0], y1 = th[1], x2 = th[2], y2 = th[3];
        float f1 = th[4], f2 = th[5], fh = th[12];
        const float* vis_b = vis + (size_t)b * n_pix;
        const float* iv_b  = inv_var + (size_t)b * n_pix;
        const float* gc_b  = g_conv + (size_t)b * 7 * n_pix;

        double A[13][13] = {{0}};
        double rhs[13] = {0};
        double chi2_loc = 0.0;

        for (int y = 0; y < H; ++y) {
            float yp = (float)(y - half);
            int row = y * W;
            for (int x = 0; x < W; ++x) {
                int idx = row + x;
                float w = iv_b[idx];
                if (w <= 0.0f) continue;
                float xp = (float)(x - half);
                float p1, dp1x, dp1y, p2, dp2x, dp2y;
                catmull_rom_sample_and_grad_cpu(psf_vis, P, ph, xp, yp, x1, y1, p1, dp1x, dp1y);
                catmull_rom_sample_and_grad_cpu(psf_vis, P, ph, xp, yp, x2, y2, p2, dp2x, dp2y);

                float gc0 = gc_b[idx];
                float gpos = gc0 > 0.0f ? 1.0f : 0.0f;
                float gc = gc0 > 0.0f ? gc0 : 0.0f;
                float r = vis_b[idx] - (f1 * p1 + f2 * p2 + fh * gc);
                double dw = (double)w;
                double dwr = dw * (double)r;
                chi2_loc += (double)r * dwr;

                float J[13] = {
                    f1 * dp1x, f1 * dp1y, f2 * dp2x, f2 * dp2y, p1, p2,
                    fh * gc_b[1 * n_pix + idx] * gpos,
                    fh * gc_b[2 * n_pix + idx] * gpos,
                    fh * gc_b[3 * n_pix + idx] * gpos,
                    fh * gc_b[4 * n_pix + idx] * gpos,
                    fh * gc_b[5 * n_pix + idx] * gpos,
                    fh * gc_b[6 * n_pix + idx] * gpos,
                    gc
                };
                for (int a = 0; a < 13; ++a) {
                    double Ja = (double)J[a];
                    double wJa = dw * Ja;
                    rhs[a] += Ja * dwr;
                    for (int c = a; c < 13; ++c) A[a][c] += wJa * (double)J[c];
                }
            }
        }
        chi2_out[b] = (float)chi2_loc;
        double lm = (double)lam[b];
        for (int a = 0; a < 13; ++a) {
            for (int c = a + 1; c < 13; ++c) A[c][a] = A[a][c];
            double d = A[a][a] > 1e-6 ? A[a][a] : 1e-6;
            A[a][a] += lm * d + 1e-6;
        }
        double L[13][13] = {{0}};
        bool ok = true;
        for (int i = 0; i < 13; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = A[i][j];
                for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
                if (i == j) {
                    if (s <= 1e-18) { ok = false; s = 1e-12; }
                    L[i][j] = std::sqrt(s);
                } else L[i][j] = s / L[j][j];
            }
        }
        double delta[13] = {0};
        if (ok) {
            double yv[13];
            for (int i = 0; i < 13; ++i) {
                double s = rhs[i];
                for (int k = 0; k < i; ++k) s -= L[i][k] * yv[k];
                yv[i] = s / L[i][i];
            }
            for (int i = 12; i >= 0; --i) {
                double s = yv[i];
                for (int k = i + 1; k < 13; ++k) s -= L[k][i] * delta[k];
                delta[i] = s / L[i][i];
            }
        }
        float* out_t = theta_try + b * 13;
        for (int i = 0; i < 13; ++i) {
            float v = th[i] + (std::isfinite(delta[i]) ? (float)delta[i] : 0.0f);
            out_t[i] = std::min(std::max(v, lb[i]), ub[i]);
        }
    }
}

void cpp_lm_eval_accept_batch(
    const float* vis, const float* inv_var, const float* psf_vis,
    const float* g_conv_try, const float* theta_try,
    float* theta, float* chi2, float* lam, int B, int H, int W, int P
) {
    int n_pix = H * W;
    int half = H / 2;
    int ph = P / 2;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const float* th = theta_try + b * 13;
        float x1 = th[0], y1 = th[1], x2 = th[2], y2 = th[3];
        float f1 = th[4], f2 = th[5], fh = th[12];
        const float* vis_b = vis + (size_t)b * n_pix;
        const float* iv_b  = inv_var + (size_t)b * n_pix;
        const float* gc_b  = g_conv_try + (size_t)b * n_pix;
        double c_try = 0.0;
        for (int y = 0; y < H; ++y) {
            float yp = (float)(y - half);
            int row = y * W;
            for (int x = 0; x < W; ++x) {
                int idx = row + x;
                float w = iv_b[idx];
                if (w <= 0.0f) continue;
                float xp = (float)(x - half);
                float p1 = catmull_rom_sample_only_cpu(psf_vis, P, ph, xp, yp, x1, y1);
                float p2 = catmull_rom_sample_only_cpu(psf_vis, P, ph, xp, yp, x2, y2);
                float gc = gc_b[idx] > 0.0f ? gc_b[idx] : 0.0f;
                float r = vis_b[idx] - (f1 * p1 + f2 * p2 + fh * gc);
                c_try += (double)r * (double)r * (double)w;
            }
        }
        if ((float)c_try < chi2[b]) {
            chi2[b] = (float)c_try;
            for (int k = 0; k < 13; ++k) theta[b * 13 + k] = th[k];
            lam[b] = std::max(lam[b] * 0.3f, 1e-6f);
        } else {
            lam[b] = std::min(lam[b] * 5.0f, 1e5f);
        }
    }
}

void cpp_coupled_nisp_nnls_batch(
    const float* y_im, const float* j_im, const float* h_im,
    const float* host_y, const float* host_j, const float* host_h,
    const float* psf_yjh, const float* theta, const float* sky_rms_yjh,
    float* best_sol_out, float* best_chi2_out, int B, int H, int W, int P
) {
    int n_pix = H * W;
    int half = H / 2;
    int ph = P / 2;
    const float shifts[3] = {-0.35f, 0.0f, 0.35f};
    const double sed[3][3] = {
        {1.00, 1.00, 1.00},
        {1.00, 1.38, 1.82},
        {1.00, 1.90, 3.31}
    };
    float srms2[3] = {sky_rms_yjh[0]*sky_rms_yjh[0], sky_rms_yjh[1]*sky_rms_yjh[1], sky_rms_yjh[2]*sky_rms_yjh[2]};

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        const float* th = theta + b * 13;
        float x1 = th[0], y1 = th[1], x2 = th[2], y2 = th[3], xh = th[6], yh = th[7];
        const float* ims[3] = {y_im + (size_t)b * n_pix, j_im + (size_t)b * n_pix, h_im + (size_t)b * n_pix};
        const float* hosts[3] = {host_y + (size_t)b * n_pix, host_j + (size_t)b * n_pix, host_h + (size_t)b * n_pix};

        // Pre-collect local aperture pixel indices once per cutout!
        std::vector<int> loc_idx;
        loc_idx.reserve(600);
        for (int y = 0; y < H; ++y) {
            float yp = (float)(y - half);
            for (int x = 0; x < W; ++x) {
                float xp = (float)(x - half);
                if (xp*xp + yp*yp > 38.5f*38.5f) continue;
                float d1 = (xp - x1)*(xp - x1) + (yp - y1)*(yp - y1);
                float d2 = (xp - x2)*(xp - x2) + (yp - y2)*(yp - y2);
                float dh = (xp - xh)*(xp - xh) + (yp - yh)*(yp - yh);
                if (std::min({d1, d2, dh}) <= 121.0f) loc_idx.push_back(y * W + x);
            }
        }

        double best_c = 1e30;
        double best_x[9] = {0};

        for (int sidx = 0; sidx < 9; ++sidx) {
            float sdx = shifts[sidx / 3];
            float sdy = shifts[sidx % 3];
            double G[9][9] = {{0}};
            double c[9] = {0};
            double yty = 0.0;

            for (int bi = 0; bi < 3; ++bi) {
                const float* pb = psf_yjh + bi * P * P;
                double m00=0, m01=0, m02=0, m11=0, m12=0, m22=0, r0=0, r1=0, r2=0;
                for (int idx : loc_idx) {
                    int y = idx / W;
                    int x = idx - y * W;
                    float xp = (float)(x - half);
                    float yp = (float)(y - half);
                    float yv = ims[bi][idx];
                    float yc = yv > 0.0f ? yv : 0.0f;
                    double dw = 1.0 / ((double)srms2[bi] + (0.06 * (double)yc)*(0.06 * (double)yc) + 1e-8);
                    double t1 = (double)catmull_rom_sample_only_cpu(pb, P, ph, xp, yp, x1 + sdx, y1 + sdy);
                    double t2 = (double)catmull_rom_sample_only_cpu(pb, P, ph, xp, yp, x2 + sdx, y2 + sdy);
                    double hb = (sdx == 0.0f && sdy == 0.0f) ? (double)hosts[bi][idx]
                                : (double)catmull_rom_sample_only_cpu(hosts[bi], H, half, xp, yp, sdx, sdy);
                    m00 += dw*t1*t1; m01 += dw*t1*t2; m02 += dw*t1*hb;
                    m11 += dw*t2*t2; m12 += dw*t2*hb; m22 += dw*hb*hb;
                    r0 += dw*t1*yv; r1 += dw*t2*yv; r2 += dw*hb*yv;
                    yty += dw*yv*yv;
                }
                int i0 = 2 * bi, i1 = 2 * bi + 1;
                G[i0][i0] += m00; G[i0][i1] += m01; G[i1][i0] += m01; G[i1][i1] += m11;
                c[i0] += r0; c[i1] += r1;
                for (int m = 0; m < 3; ++m) {
                    double sbm = sed[m][bi];
                    G[i0][6+m] += m02 * sbm; G[6+m][i0] += m02 * sbm;
                    G[i1][6+m] += m12 * sbm; G[6+m][i1] += m12 * sbm;
                    c[6+m] += r2 * sbm;
                    for (int n = 0; n < 3; ++n) G[6+m][6+n] += m22 * sbm * sed[n][bi];
                }
            }
            double x[9];
            lawson_hanson_nnls9_cpu(G, c, x);
            double cx = 0.0, xGx = 0.0;
            for (int i = 0; i < 9; ++i) {
                cx += c[i] * x[i];
                for (int j = 0; j < 9; ++j) xGx += x[i] * G[i][j] * x[j];
            }
            double chi2_val = yty - 2.0 * cx + xGx;
            if (chi2_val < best_c) {
                best_c = chi2_val;
                for (int i = 0; i < 9; ++i) best_x[i] = x[i];
            }
        }
        for (int i = 0; i < 9; ++i) best_sol_out[b * 9 + i] = (float)best_x[i];
        best_chi2_out[b] = (float)(best_c > 0.0 ? best_c : 0.0);
    }
}

// =============================================================================
// 2. WORKLOAD 2: OpenMP + AVX2/NEON SIMD Shift-and-Stack (Branchless k=2 Trim)
// =============================================================================
void cpp_shift_stack_trim2(
    const float* __restrict__ frames, // (N_exp, H, W)
    const float* __restrict__ dt,     // (N_exp,)
    const float* __restrict__ vx,     // (N_vel,)
    const float* __restrict__ vy,     // (N_vel,)
    float* __restrict__ best_snr,     // (H, W)
    int* __restrict__ best_vid,       // (H, W)
    int N_exp, int H, int W, int N_vel, float scale
) {
    float inv_n = scale / (float)(N_exp - 4);
    size_t frame_stride = (size_t)H * W;

    // Parallelize over rows y; process contiguous x chunks in L1 cache with SIMD!
    #pragma omp parallel
    {
        std::vector<float> sum_row(W);
        std::vector<float> mx1_row(W), mx2_row(W), mn1_row(W), mn2_row(W);
        std::vector<float> bsnr_row(W);
        std::vector<int>   bvid_row(W);

        #pragma omp for schedule(static)
        for (int y = 0; y < H; ++y) {
            std::fill(bsnr_row.begin(), bsnr_row.end(), -1e9f);
            std::fill(bvid_row.begin(), bvid_row.end(), 0);

            for (int iv = 0; iv < N_vel; ++iv) {
                float vxi = vx[iv];
                float vyi = vy[iv];
                std::fill(sum_row.begin(), sum_row.end(), 0.0f);
                std::fill(mx1_row.begin(), mx1_row.end(), -1e30f);
                std::fill(mx2_row.begin(), mx2_row.end(), -1e30f);
                std::fill(mn1_row.begin(), mn1_row.end(),  1e30f);
                std::fill(mn2_row.begin(), mn2_row.end(),  1e30f);

                for (int t = 0; t < N_exp; ++t) {
                    float dx_t = vxi * dt[t];
                    float sy = (float)y + vyi * dt[t];
                    if (sy < 0.0f || sy > (float)(H - 1)) {
                        // All x in this row sample 0.0f
                        float* sr = sum_row.data();
                        float* a1 = mx1_row.data(); float* a2 = mx2_row.data();
                        float* i1 = mn1_row.data(); float* i2 = mn2_row.data();
                        #pragma omp simd
                        for (int x = 0; x < W; ++x) {
                            float s = 0.0f;
                            float nmx1 = a1[x] > s ? a1[x] : s;
                            float smx  = a1[x] < s ? a1[x] : s;
                            a2[x] = a2[x] > smx ? a2[x] : smx;
                            a1[x] = nmx1;
                            float nmn1 = i1[x] < s ? i1[x] : s;
                            float smn  = i1[x] > s ? i1[x] : s;
                            i2[x] = i2[x] < smn ? i2[x] : smn;
                            i1[x] = nmn1;
                        }
                        continue;
                    }
                    int iy = (int)std::floor(sy);
                    int iy1 = iy + 1 < H ? iy + 1 : H - 1;
                    float fy = sy - (float)iy;
                    float omfy = 1.0f - fy;

                    const float* r0 = frames + (size_t)t * frame_stride + (size_t)iy  * W;
                    const float* r1 = frames + (size_t)t * frame_stride + (size_t)iy1 * W;

                    // Split into safe interior [x_lo, x_hi) where 0 <= ix && ix+1 < W for pure branchless SIMD!
                    int ix_shift = (int)std::floor(dx_t);
                    float fx = dx_t - (float)ix_shift;
                    float omfx = 1.0f - fx;
                    float w00 = omfx * omfy, w01 = fx * omfy, w10 = omfx * fy, w11 = fx * fy;

                    int x_lo = std::max(0, -ix_shift);
                    int x_hi = std::min(W, W - 1 - ix_shift);
                    if (dx_t < 0.0f && fx == 0.0f) x_lo = std::max(0, -ix_shift);

                    float* sr = sum_row.data();
                    float* a1 = mx1_row.data(); float* a2 = mx2_row.data();
                    float* i1 = mn1_row.data(); float* i2 = mn2_row.data();

                    // Left border
                    for (int x = 0; x < std::min(x_lo, W); ++x) {
                        float sx = (float)x + dx_t;
                        float s = 0.0f;
                        if (sx >= 0.0f && sx <= (float)(W - 1)) {
                            int ix = (int)std::floor(sx);
                            int ix1 = std::min(ix + 1, W - 1);
                            float fxl = sx - (float)ix;
                            s = (r0[ix]*(1.0f-fxl) + r0[ix1]*fxl)*omfy + (r1[ix]*(1.0f-fxl) + r1[ix1]*fxl)*fy;
                        }
                        sr[x] += s;
                        if (s > a1[x]) { a2[x] = a1[x]; a1[x] = s; } else if (s > a2[x]) a2[x] = s;
                        if (s < i1[x]) { i2[x] = i1[x]; i1[x] = s; } else if (s < i2[x]) i2[x] = s;
                    }
                    // Pure branchless AVX2/NEON SIMD interior!
                    if (x_lo < x_hi) {
                        const float* p00 = r0 + ix_shift;
                        const float* p01 = r0 + ix_shift + 1;
                        const float* p10 = r1 + ix_shift;
                        const float* p11 = r1 + ix_shift + 1;
                        #pragma omp simd
                        for (int x = x_lo; x < x_hi; ++x) {
                            float s = p00[x]*w00 + p01[x]*w01 + p10[x]*w10 + p11[x]*w11;
                            sr[x] += s;
                            float nmx1 = a1[x] > s ? a1[x] : s;
                            float smx  = a1[x] < s ? a1[x] : s;
                            a2[x] = a2[x] > smx ? a2[x] : smx;
                            a1[x] = nmx1;
                            float nmn1 = i1[x] < s ? i1[x] : s;
                            float smn  = i1[x] > s ? i1[x] : s;
                            i2[x] = i2[x] < smn ? i2[x] : smn;
                            i1[x] = nmn1;
                        }
                    }
                    // Right border
                    for (int x = std::max(x_hi, 0); x < W; ++x) {
                        float sx = (float)x + dx_t;
                        float s = 0.0f;
                        if (sx >= 0.0f && sx <= (float)(W - 1)) {
                            int ix = (int)std::floor(sx);
                            int ix1 = std::min(ix + 1, W - 1);
                            float fxl = sx - (float)ix;
                            s = (r0[ix]*(1.0f-fxl) + r0[ix1]*fxl)*omfy + (r1[ix]*(1.0f-fxl) + r1[ix1]*fxl)*fy;
                        }
                        sr[x] += s;
                        if (s > a1[x]) { a2[x] = a1[x]; a1[x] = s; } else if (s > a2[x]) a2[x] = s;
                        if (s < i1[x]) { i2[x] = i1[x]; i1[x] = s; } else if (s < i2[x]) i2[x] = s;
                    }
                }

                float* bsr = bsnr_row.data();
                int*   bvr = bvid_row.data();
                for (int x = 0; x < W; ++x) {
                    float snr = (sum_row[x] - mx1_row[x] - mx2_row[x] - mn1_row[x] - mn2_row[x]) * inv_n;
                    if (snr > bsr[x]) { bsr[x] = snr; bvr[x] = iv; }
                }
            }
            std::memcpy(best_snr + (size_t)y * W, bsnr_row.data(), W * sizeof(float));
            std::memcpy(best_vid + (size_t)y * W, bvid_row.data(), W * sizeof(int));
        }
    }
}

// =============================================================================
// 3. WORKLOAD 3: OpenMP std::nth_element 2D ICL Mesh + Separable PCHIP & ZOGY
// =============================================================================
static inline float nth_median(std::vector<float>& v, int n) {
    int mid = n / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.begin() + n);
    float m_hi = v[mid];
    if (n & 1) return m_hi;
    float m_lo = *std::max_element(v.begin(), v.begin() + mid);
    return 0.5f * (m_lo + m_hi);
}

static inline float pchip_slope_cpu(const float* y, int n, int i) {
    if (n <= 1) return 0.0f;
    if (i == 0) {
        float d0 = y[1] - y[0];
        if (n == 2) return d0;
        float d1 = y[2] - y[1];
        float s = 1.5f * d0 - 0.5f * d1;
        if (s * d0 <= 0.0f) return 0.0f;
        if ((d0 * d1 <= 0.0f) && (std::fabs(s) > 3.0f * std::fabs(d0))) return 3.0f * d0;
        return s;
    }
    if (i == n - 1) {
        float dn1 = y[n - 1] - y[n - 2];
        if (n == 2) return dn1;
        float dn2 = y[n - 2] - y[n - 3];
        float s = 1.5f * dn1 - 0.5f * dn2;
        if (s * dn1 <= 0.0f) return 0.0f;
        if ((dn1 * dn2 <= 0.0f) && (std::fabs(s) > 3.0f * std::fabs(dn1))) return 3.0f * dn1;
        return s;
    }
    float dl = y[i] - y[i - 1];
    float dr = y[i + 1] - y[i];
    if (dl * dr <= 0.0f) return 0.0f;
    return (2.0f * dl * dr) / (dl + dr);
}

void cpp_icl_background_sub(
    const float* __restrict__ sci,
    const float* __restrict__ wht,
    float* __restrict__ out_sub,
    int B, int ny, int nx, int box
) {
    int ny_b = (ny + box - 1) / box;
    int nx_b = (nx + box - 1) / box;
    int min_cell_pix = std::max(16, (int)(0.15f * box * box));

    std::vector<float> cell_med((size_t)B * ny_b * nx_b, 0.0f);
    std::vector<uint8_t> cell_val((size_t)B * ny_b * nx_b, 0);

    // Stage 1: Parallel 2-pass 3-sigma MAD cell median via O(N) std::nth_element
    #pragma omp parallel
    {
        std::vector<float> buf(box * box);
        std::vector<float> dev(box * box);
        std::vector<float> kept(box * box);

        #pragma omp for schedule(static)
        for (int cid = 0; cid < B * ny_b * nx_b; ++cid) {
            int b = cid / (ny_b * nx_b);
            int rem = cid - b * (ny_b * nx_b);
            int cy = rem / nx_b;
            int cx = rem - cy * nx_b;
            int y0 = cy * box, y1 = std::min(ny, y0 + box);
            int x0 = cx * box, x1 = std::min(nx, x0 + box);
            size_t off = (size_t)b * ny * nx;

            int n1 = 0;
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    size_t idx = off + (size_t)y * nx + x;
                    float w = wht[idx], v = sci[idx];
                    if (w > 0.0f && std::isfinite(v)) buf[n1++] = v;
                }
            }
            if (n1 < min_cell_pix) continue;
            // Keep copy for filtering since nth_element permutes buf
            std::memcpy(kept.data(), buf.data(), n1 * sizeof(float));
            float med1 = nth_median(buf, n1);
            for (int i = 0; i < n1; ++i) dev[i] = std::fabs(kept[i] - med1);
            float mad1 = 1.4826f * nth_median(dev, n1);
            float thresh = 3.0f * std::max(mad1, 1e-12f);

            int n2 = 0;
            for (int i = 0; i < n1; ++i) {
                if (std::fabs(kept[i] - med1) <= thresh) buf[n2++] = kept[i];
            }
            if (n2 < min_cell_pix) continue;
            cell_med[cid] = nth_median(buf, n2);
            cell_val[cid] = 1;
        }
    }

    // Stage 2: Per-tile fill + 3x3 median + sigma=0.7 Gaussian + separable PCHIP subtraction
    float gk[7];
    {
        double gsum = 0.0;
        for (int k = -3; k <= 3; ++k) {
            double v = std::exp(-0.5 * (double)(k * k) / (0.7 * 0.7));
            gk[k + 3] = (float)v;
            gsum += v;
        }
        for (int k = 0; k < 7; ++k) gk[k] = (float)((double)gk[k] / gsum);
    }
    std::vector<float> tmp_y((size_t)B * ny * nx_b);

    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        size_t goff = (size_t)b * ny_b * nx_b;
        std::vector<float> g(ny_b * nx_b);
        std::vector<float> g1(ny_b * nx_b);
        std::vector<float> g2(ny_b * nx_b);
        // Nearest-neighbor fill for any invalid cells
        for (int cy = 0; cy < ny_b; ++cy) {
            for (int cx = 0; cx < nx_b; ++cx) {
                int idx = cy * nx_b + cx;
                if (cell_val[goff + idx]) {
                    g[idx] = cell_med[goff + idx];
                } else {
                    int best_d = 1e9;
                    float best_v = 0.0f;
                    for (int jy = 0; jy < ny_b; ++jy) {
                        for (int jx = 0; jx < nx_b; ++jx) {
                            if (cell_val[goff + jy * nx_b + jx]) {
                                int d = (jy - cy)*(jy - cy) + (jx - cx)*(jx - cx);
                                if (d < best_d) { best_d = d; best_v = cell_med[goff + jy * nx_b + jx]; }
                            }
                        }
                    }
                    g[idx] = best_v;
                }
            }
        }
        // 3x3 median filter (nearest border)
        for (int cy = 0; cy < ny_b; ++cy) {
            for (int cx = 0; cx < nx_b; ++cx) {
                float w9[9];
                int k = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    int ry = std::min(std::max(cy + dy, 0), ny_b - 1);
                    for (int dx = -1; dx <= 1; ++dx) {
                        int rx = std::min(std::max(cx + dx, 0), nx_b - 1);
                        w9[k++] = g[ry * nx_b + rx];
                    }
                }
                std::nth_element(w9, w9 + 4, w9 + 9);
                g1[cy * nx_b + cx] = w9[4];
            }
        }
        // Separable 7-tap sigma=0.7 Gaussian filter
        for (int cy = 0; cy < ny_b; ++cy) {
            for (int cx = 0; cx < nx_b; ++cx) {
                float s = 0.0f;
                for (int k = -3; k <= 3; ++k) {
                    int rx = std::min(std::max(cx + k, 0), nx_b - 1);
                    s += g1[cy * nx_b + rx] * gk[k + 3];
                }
                g2[cy * nx_b + cx] = s;
            }
        }
        for (int cy = 0; cy < ny_b; ++cy) {
            for (int cx = 0; cx < nx_b; ++cx) {
                float s = 0.0f;
                for (int k = -3; k <= 3; ++k) {
                    int ry = std::min(std::max(cy + k, 0), ny_b - 1);
                    s += g2[ry * nx_b + cx] * gk[k + 3];
                }
                g[cy * nx_b + cx] = s;
            }
        }
        // PCHIP Y-pass into tmp_y[b]
        float yc0 = 0.5f * (float)box - 0.5f;
        std::vector<float> col(ny_b), col_m(ny_b);
        for (int cx = 0; cx < nx_b; ++cx) {
            for (int cy = 0; cy < ny_b; ++cy) col[cy] = g[cy * nx_b + cx];
            for (int cy = 0; cy < ny_b; ++cy) col_m[cy] = pchip_slope_cpu(col.data(), ny_b, cy);
            for (int y = 0; y < ny; ++y) {
                float u = ((float)y - yc0) / (float)box;
                float val;
                if (u <= 0.0f) val = col[0];
                else if (u >= (float)(ny_b - 1)) val = col[ny_b - 1];
                else {
                    int i = std::min((int)std::floor(u), ny_b - 2);
                    float t = u - (float)i, t2 = t * t, t3 = t2 * t;
                    val = (2*t3 - 3*t2 + 1)*col[i] + (t3 - 2*t2 + t)*col_m[i]
                        + (-2*t3 + 3*t2)*col[i+1] + (t3 - t2)*col_m[i+1];
                }
                tmp_y[((size_t)b * ny + y) * nx_b + cx] = val;
            }
        }
    }

    // Stage 3: Parallel PCHIP X-pass & direct subtraction across all (B * ny) rows!
    float xc0 = 0.5f * (float)box - 0.5f;
    #pragma omp parallel
    {
        std::vector<float> row_m(nx_b);
        #pragma omp for schedule(static)
        for (int by = 0; by < B * ny; ++by) {
            int b = by / ny;
            int y = by - b * ny;
            const float* row_in = tmp_y.data() + (size_t)by * nx_b;
            for (int cx = 0; cx < nx_b; ++cx) row_m[cx] = pchip_slope_cpu(row_in, nx_b, cx);

            size_t roff = (size_t)by * nx;
            const float* s_row = sci + roff;
            const float* w_row = wht + roff;
            float* o_row = out_sub + roff;

            for (int x = 0; x < nx; ++x) {
                float u = ((float)x - xc0) / (float)box;
                float bkg;
                if (u <= 0.0f) bkg = row_in[0];
                else if (u >= (float)(nx_b - 1)) bkg = row_in[nx_b - 1];
                else {
                    int i = std::min((int)std::floor(u), nx_b - 2);
                    float t = u - (float)i, t2 = t * t, t3 = t2 * t;
                    bkg = (2*t3 - 3*t2 + 1)*row_in[i] + (t3 - 2*t2 + t)*row_m[i]
                        + (-2*t3 + 3*t2)*row_in[i+1] + (t3 - t2)*row_m[i+1];
                }
                float w = w_row[x], v = s_row[x];
                o_row[x] = (w > 0.0f && std::isfinite(v)) ? (v - bkg) : 0.0f;
            }
        }
    }
}

// Fused OpenMP + SIMD Frequency-Domain ZOGY kernel for CPU backend
void cpp_zogy_freq_fused(
    const float* R_hat, const float* N_hat,
    const float* Pr_hat, const float* Pn_hat, const float* G_hom,
    float* D_hat, float* S_hat, float* H_hat,
    int B, int ny, int nx_r,
    float sigma_r2, float sigma_n2, float fr, float fn, float inv_fd_snorm
) {
    size_t n_plane = (size_t)ny * nx_r;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B; ++b) {
        size_t boff = (size_t)b * n_plane;
        #pragma omp simd
        for (size_t k = 0; k < n_plane; ++k) {
            size_t i2 = (boff + k) * 2;
            size_t k2 = k * 2;
            float prx = Pr_hat[k2], pry = Pr_hat[k2 + 1];
            float pnx = Pn_hat[k2], pny = Pn_hat[k2 + 1];
            float rx = R_hat[i2], ry = R_hat[i2 + 1];
            float nx_v = N_hat[i2], ny_v = N_hat[i2 + 1];

            float pr2 = prx * prx + pry * pry;
            float pn2 = pnx * pnx + pny * pny;
            float inv_d = 1.0f / std::sqrt(sigma_n2 * fr * fr * pr2 + sigma_r2 * fn * fn * pn2 + 1e-18f);

            float nr = fr * (prx * nx_v - pry * ny_v) - fn * (pnx * rx - pny * ry);
            float ni = fr * (prx * ny_v + pry * nx_v) - fn * (pnx * ry + pny * rx);
            float dr = nr * inv_d;
            float di = ni * inv_d;
            D_hat[i2] = dr;
            D_hat[i2 + 1] = di;

            float ppr = prx * pnx - pry * pny;
            float ppi = prx * pny + pry * pnx;
            float sc = inv_fd_snorm * inv_d;
            S_hat[i2]     = (dr * ppr + di * ppi) * sc;
            S_hat[i2 + 1] = (di * ppr - dr * ppi) * sc;

            float gh = G_hom[k];
            H_hat[i2]     = rx * gh;
            H_hat[i2 + 1] = ry * gh;
        }
    }
}

} // extern "C"
