// Exact FP64 C++17 / AVX2 / OpenMP Batched 2D PSF-Convolved Sersic Fitter
// Compile with:
//   g++ -O3 -std=c++17 -mavx2 -ffp-contract=off -fopenmp -shared -fPIC sersic_cpu.cpp -o libsersic_cpu.so

#include "sersic_common.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace sersic_batch;

namespace {

inline int clamp_int(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// AVX2 zero-branch 2D convolution of a single row y of a zero-padded plane
// padded has shape (H + 2*ry) x pad_stride, with plane[y, x] stored at padded[(y + ry)*pad_stride + (x + rx)]
// k_flip has shape KH x KW where k_flip[ky*KW + kx] = psf[(KH-1-ky)*KW + (KW-1-kx)]
inline void convolve_row_avx2(
    const double *padded,
    int pad_stride,
    int y,
    int W,
    const double *k_flip,
    int KH,
    int KW,
    double *out_row
) {
    int x = 0;
    for (; x + 7 < W; x += 8) {
        __m256d acc0 = _mm256_setzero_pd();
        __m256d acc1 = _mm256_setzero_pd();
        for (int ky = 0; ky < KH; ++ky) {
            const double *src_row = padded + static_cast<size_t>(y + ky) * pad_stride + x;
            const double *krow = k_flip + ky * KW;
            for (int kx = 0; kx < KW; ++kx) {
                __m256d kv = _mm256_set1_pd(krow[kx]);
                __m256d v0 = _mm256_loadu_pd(src_row + kx);
                __m256d v1 = _mm256_loadu_pd(src_row + kx + 4);
                acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(v0, kv));
                acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(v1, kv));
            }
        }
        _mm256_storeu_pd(out_row + x, acc0);
        _mm256_storeu_pd(out_row + x + 4, acc1);
    }
    for (; x + 3 < W; x += 4) {
        __m256d acc0 = _mm256_setzero_pd();
        for (int ky = 0; ky < KH; ++ky) {
            const double *src_row = padded + static_cast<size_t>(y + ky) * pad_stride + x;
            const double *krow = k_flip + ky * KW;
            for (int kx = 0; kx < KW; ++kx) {
                __m256d kv = _mm256_set1_pd(krow[kx]);
                __m256d v0 = _mm256_loadu_pd(src_row + kx);
                acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(v0, kv));
            }
        }
        _mm256_storeu_pd(out_row + x, acc0);
    }
    for (; x < W; ++x) {
        double acc = 0.0;
        for (int ky = 0; ky < KH; ++ky) {
            const double *src_row = padded + static_cast<size_t>(y + ky) * pad_stride + x;
            const double *krow = k_flip + ky * KW;
            for (int kx = 0; kx < KW; ++kx) {
                acc += src_row[kx] * krow[kx];
            }
        }
        out_row[x] = acc;
    }
}

inline void fill_unconvolved_model_fp64(
    const SersicPrecompFP64 &pr,
    int H, int W, int cx, int cy, int ry, int rx, int pad_stride,
    double *padded_plane0
) {
    for (int y = 0; y < H; ++y) {
        int dy_c = std::abs(y - cy);
        double *dst = padded_plane0 + static_cast<size_t>(y + ry) * pad_stride + rx;
        if (dy_c > 4) {
            double py = static_cast<double>(y);
            for (int x = 0; x < W; ++x) {
                dst[x] = eval_point_model_fp64(static_cast<double>(x), py, pr);
            }
        } else {
            for (int x = 0; x < W; ++x) {
                int d_cheb = std::max(dy_c, std::abs(x - cx));
                int M = oversample_factor_for_dist(d_cheb);
                if (M == 1) {
                    dst[x] = eval_point_model_fp64(static_cast<double>(x), static_cast<double>(y), pr);
                } else {
                    const double inv_M = 1.0 / static_cast<double>(M);
                    const double inv_M2 = inv_M * inv_M;
                    const double x_base = static_cast<double>(x) - 0.5 + 0.5 * inv_M;
                    const double y_base = static_cast<double>(y) - 0.5 + 0.5 * inv_M;
                    double acc = 0.0;
                    for (int sy = 0; sy < M; ++sy) {
                        double py = y_base + static_cast<double>(sy) * inv_M;
                        for (int sx = 0; sx < M; ++sx) {
                            double px = x_base + static_cast<double>(sx) * inv_M;
                            acc += eval_point_model_fp64(px, py, pr);
                        }
                    }
                    dst[x] = acc * inv_M2;
                }
            }
        }
    }
}

inline void fill_unconvolved_derivs_fp64(
    const SersicPrecompFP64 &pr,
    int H, int W, int cx, int cy, int ry, int rx, int pad_stride, size_t plane_elems,
    double *padded_derivs // 7 planes contiguous
) {
    for (int y = 0; y < H; ++y) {
        int dy_c = std::abs(y - cy);
        size_t row_off = static_cast<size_t>(y + ry) * pad_stride + rx;
        if (dy_c > 4) {
            double py = static_cast<double>(y);
            double dval[7];
            for (int x = 0; x < W; ++x) {
                eval_point_derivs_fp64(static_cast<double>(x), py, pr, dval);
                for (int k = 0; k < 7; ++k) {
                    padded_derivs[k * plane_elems + row_off + x] = dval[k];
                }
            }
        } else {
            double dval[7];
            for (int x = 0; x < W; ++x) {
                int d_cheb = std::max(dy_c, std::abs(x - cx));
                int M = oversample_factor_for_dist(d_cheb);
                if (M == 1) {
                    eval_point_derivs_fp64(static_cast<double>(x), static_cast<double>(y), pr, dval);
                    for (int k = 0; k < 7; ++k) {
                        padded_derivs[k * plane_elems + row_off + x] = dval[k];
                    }
                } else {
                    const double inv_M = 1.0 / static_cast<double>(M);
                    const double inv_M2 = inv_M * inv_M;
                    const double x_base = static_cast<double>(x) - 0.5 + 0.5 * inv_M;
                    const double y_base = static_cast<double>(y) - 0.5 + 0.5 * inv_M;
                    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                    for (int sy = 0; sy < M; ++sy) {
                        double py = y_base + static_cast<double>(sy) * inv_M;
                        for (int sx = 0; sx < M; ++sx) {
                            double px = x_base + static_cast<double>(sx) * inv_M;
                            eval_point_derivs_fp64(px, py, pr, dval);
                            for (int k = 0; k < 7; ++k) acc[k] += dval[k];
                        }
                    }
                    for (int k = 0; k < 7; ++k) {
                        padded_derivs[k * plane_elems + row_off + x] = acc[k] * inv_M2;
                    }
                }
            }
        }
    }
}

// AVX2 exact separable rank-R 2D convolution of a zero-padded plane (H+2*ry) x pad_stride -> out[H * W]
inline void convolve_plane_sep_avx2(
    const double *padded,
    int H, int W, int ry, int rx, int pad_stride,
    const double *u, const double *v, int rank, int KH, int KW,
    double *horiz_buf, // (H + 2*ry) * W
    double *out        // H * W
) {
    const int pad_h = H + 2 * ry;
    std::memset(out, 0, sizeof(double) * static_cast<size_t>(H) * W);
    for (int m = 0; m < rank; ++m) {
        const double *vm = v + m * KW;
        const double *um = u + m * KH;
        // 1D horizontal pass over all (H + 2*ry) rows
        for (int py = 0; py < pad_h; ++py) {
            const double *src = padded + static_cast<size_t>(py) * pad_stride;
            double *dst = horiz_buf + static_cast<size_t>(py) * W;
            int x = 0;
            for (; x + 7 < W; x += 8) {
                __m256d a0 = _mm256_setzero_pd();
                __m256d a1 = _mm256_setzero_pd();
                for (int kx = 0; kx < KW; ++kx) {
                    __m256d kv = _mm256_set1_pd(vm[kx]);
                    a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_loadu_pd(src + x + kx), kv));
                    a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_loadu_pd(src + x + kx + 4), kv));
                }
                _mm256_storeu_pd(dst + x, a0);
                _mm256_storeu_pd(dst + x + 4, a1);
            }
            for (; x + 3 < W; x += 4) {
                __m256d a0 = _mm256_setzero_pd();
                for (int kx = 0; kx < KW; ++kx) {
                    __m256d kv = _mm256_set1_pd(vm[kx]);
                    a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_loadu_pd(src + x + kx), kv));
                }
                _mm256_storeu_pd(dst + x, a0);
            }
            for (; x < W; ++x) {
                double acc = 0.0;
                for (int kx = 0; kx < KW; ++kx) acc += src[x + kx] * vm[kx];
                dst[x] = acc;
            }
        }
        // 1D vertical pass accumulating into out[y, x]
        for (int y = 0; y < H; ++y) {
            double *orow = out + static_cast<size_t>(y) * W;
            int x = 0;
            for (; x + 7 < W; x += 8) {
                __m256d a0 = _mm256_loadu_pd(orow + x);
                __m256d a1 = _mm256_loadu_pd(orow + x + 4);
                for (int ky = 0; ky < KH; ++ky) {
                    const double *hrow = horiz_buf + static_cast<size_t>(y + ky) * W + x;
                    __m256d kv = _mm256_set1_pd(um[ky]);
                    a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_loadu_pd(hrow), kv));
                    a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_loadu_pd(hrow + 4), kv));
                }
                _mm256_storeu_pd(orow + x, a0);
                _mm256_storeu_pd(orow + x + 4, a1);
            }
            for (; x + 3 < W; x += 4) {
                __m256d a0 = _mm256_loadu_pd(orow + x);
                for (int ky = 0; ky < KH; ++ky) {
                    const double *hrow = horiz_buf + static_cast<size_t>(y + ky) * W + x;
                    __m256d kv = _mm256_set1_pd(um[ky]);
                    a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_loadu_pd(hrow), kv));
                }
                _mm256_storeu_pd(orow + x, a0);
            }
            for (; x < W; ++x) {
                double acc = orow[x];
                for (int ky = 0; ky < KH; ++ky) acc += horiz_buf[static_cast<size_t>(y + ky) * W + x] * um[ky];
                orow[x] = acc;
            }
        }
    }
}

inline double eval_chi2_and_res_fp64(
    const double *padded_plane0,
    int H, int W, int ry, int rx, int pad_stride,
    const double *k_flip, int KH, int KW,
    const double *psf_u, const double *psf_v, int svd_rank,
    const double *image, const double *inv_var,
    double *res_buf,
    double *horiz_buf,
    double *plane_tmp
) {
    double chi2 = 0.0;
    if (svd_rank > 0) {
        convolve_plane_sep_avx2(padded_plane0, H, W, ry, rx, pad_stride, psf_u, psf_v, svd_rank, KH, KW, horiz_buf, plane_tmp);
        const size_t HW = static_cast<size_t>(H) * W;
        for (size_t i = 0; i < HW; ++i) {
            double r = plane_tmp[i] - image[i];
            res_buf[i] = r;
            double w = inv_var[i];
            if (w > 0.0) chi2 += w * r * r;
        }
        return chi2;
    }
    for (int y = 0; y < H; ++y) {
        convolve_row_avx2(padded_plane0, pad_stride, y, W, k_flip, KH, KW, plane_tmp);
        const double *img_row = image + y * W;
        const double *w_row = inv_var + y * W;
        double *r_row = res_buf + y * W;
        for (int x = 0; x < W; ++x) {
            double r = plane_tmp[x] - img_row[x];
            r_row[x] = r;
            double w = w_row[x];
            if (w > 0.0) chi2 += w * r * r;
        }
    }
    return chi2;
}

inline void accumulate_normal_eqs_fp64(
    const double *padded_derivs,
    int H, int W, int ry, int rx, int pad_stride, size_t plane_elems,
    const double *k_flip, int KH, int KW,
    const double *psf_u, const double *psf_v, int svd_rank,
    const double *inv_var, const double *res_buf,
    double *horiz_buf,
    double *cj_planes, // 7 * H * W
    double g[7],
    double H_flat[28]
) {
    std::memset(g, 0, sizeof(double) * 7);
    std::memset(H_flat, 0, sizeof(double) * 28);
    const size_t HW = static_cast<size_t>(H) * W;

    if (svd_rank > 0) {
        for (int k = 0; k < 7; ++k) {
            convolve_plane_sep_avx2(
                padded_derivs + k * plane_elems,
                H, W, ry, rx, pad_stride,
                psf_u, psf_v, svd_rank, KH, KW,
                horiz_buf, cj_planes + k * HW
            );
        }
        for (size_t i = 0; i < HW; ++i) {
            double w = inv_var[i];
            if (w <= 0.0) continue;
            double r = res_buf[i];
            double jv[7];
            for (int a = 0; a < 7; ++a) jv[a] = cj_planes[a * HW + i];
            int idx = 0;
            for (int a = 0; a < 7; ++a) {
                double wa = w * jv[a];
                g[a] += wa * r;
                for (int b = a; b < 7; ++b) H_flat[idx++] += wa * jv[b];
            }
        }
        return;
    }

    for (int y = 0; y < H; ++y) {
        for (int k = 0; k < 7; ++k) {
            convolve_row_avx2(
                padded_derivs + k * plane_elems,
                pad_stride, y, W, k_flip, KH, KW,
                cj_planes + k * W
            );
        }
        const double *w_row = inv_var + y * W;
        const double *r_row = res_buf + y * W;
        for (int x = 0; x < W; ++x) {
            double w = w_row[x];
            if (w <= 0.0) continue;
            double r = r_row[x];
            double jv[7];
            for (int a = 0; a < 7; ++a) jv[a] = cj_planes[a * W + x];
            int idx = 0;
            for (int a = 0; a < 7; ++a) {
                double wa = w * jv[a];
                g[a] += wa * r;
                for (int b = a; b < 7; ++b) H_flat[idx++] += wa * jv[b];
            }
        }
    }
}

void fit_one_galaxy_fp64(
    const double *image,
    const double *inv_var,
    const double p_init[7],
    int H, int W,
    const double *k_flip, int KH, int KW,
    const double *psf_u, const double *psf_v, int svd_rank,
    int max_iter,
    double ftol, double xtol, double gtol,
    double *padded_model,
    double *padded_derivs,
    double *res_buf,
    double *res_trial,
    double *horiz_buf,
    double *cj_planes,
    int pad_stride,
    size_t plane_elems,
    double p_out[7],
    double &chi2_out,
    int &status_out,
    int &iters_out
) {
    const int ry = KH / 2;
    const int rx = KW / 2;
    const int cx = clamp_int(static_cast<int>(std::llround(p_init[0])), 0, W - 1);
    const int cy = clamp_int(static_cast<int>(std::llround(p_init[1])), 0, H - 1);

    double lo[7], hi[7], p[7];
    set_bounds_fp64(p_init, H, W, lo, hi);
    for (int i = 0; i < 7; ++i) {
        p[i] = std::min(hi[i], std::max(lo[i], p_init[i]));
    }

    SersicPrecompFP64 pr = make_precomp_fp64(p);
    fill_unconvolved_model_fp64(pr, H, W, cx, cy, ry, rx, pad_stride, padded_model);
    double chi2 = eval_chi2_and_res_fp64(
        padded_model, H, W, ry, rx, pad_stride, k_flip, KH, KW, psf_u, psf_v, svd_rank, image, inv_var, res_buf, horiz_buf, cj_planes
    );
    fill_unconvolved_derivs_fp64(pr, H, W, cx, cy, ry, rx, pad_stride, plane_elems, padded_derivs);
    double g[7], H_flat[28];
    accumulate_normal_eqs_fp64(
        padded_derivs, H, W, ry, rx, pad_stride, plane_elems, k_flip, KH, KW, psf_u, psf_v, svd_rank, inv_var, res_buf, horiz_buf, cj_planes, g, H_flat
    );

    double lambda = 1e-3;
    const double lambda_min = 1e-12;
    const double lambda_max = 1e12;
    int status = 0;
    int iter = 0;

    for (; iter < max_iter; ++iter) {
        bool accepted = false;
        for (int inner = 0; inner < 30; ++inner) {
            double dp[7];
            double g_norm = 0.0;
            bool chol_ok = lm_compute_step_fp64(H_flat, g, p, lo, hi, lambda, dp, g_norm);

            const double cos_max = g_norm / sqrt(std::max(chi2, 1e-30));
            if (inner == 0 && cos_max <= gtol) {
                status = 1;
                accepted = false;
                break;
            }
            if (!chol_ok) {
                lambda = std::min(lambda_max, lambda * 4.0);
                if (lambda >= lambda_max) {
                    status = (cos_max <= 1e-7) ? 4 : -1;
                    break;
                }
                continue;
            }

            // Exponential step on positive scale params (Ie, Re, n) + bounded spatial step
            double p_trial[7], actual_dp[7];
            double step_rel = 0.0;
            for (int i = 0; i < 7; ++i) {
                double pt;
                if (i == 2 || i == 3 || i == 4) {
                    double dz = std::max(-3.0, std::min(3.0, dp[i] / p[i]));
                    pt = p[i] * exp(dz);
                } else if (i == 0 || i == 1) {
                    double dxy = std::max(-2.0, std::min(2.0, dp[i]));
                    pt = p[i] + dxy;
                } else {
                    pt = p[i] + dp[i];
                }
                p_trial[i] = std::min(hi[i], std::max(lo[i], pt));
                actual_dp[i] = p_trial[i] - p[i];
                double denom = std::max(std::fabs(p[i]), 1.0);
                double sr = std::fabs(actual_dp[i]) / denom;
                if (sr > step_rel) step_rel = sr;
            }

            if (step_rel == 0.0) {
                status = (cos_max <= 1e-7) ? 4 : -1;
                break;
            }

            SersicPrecompFP64 pr_t = make_precomp_fp64(p_trial);
            fill_unconvolved_model_fp64(pr_t, H, W, cx, cy, ry, rx, pad_stride, padded_model);
            double chi2_trial = eval_chi2_and_res_fp64(
                padded_model, H, W, ry, rx, pad_stride, k_flip, KH, KW, psf_u, psf_v, svd_rank, image, inv_var, res_trial, horiz_buf, cj_planes
            );

            // Quadratic predicted reduction in log-tangent coordinates (equals linear as dz -> 0)
            double eff_dp[7];
            for (int i = 0; i < 7; ++i) {
                eff_dp[i] = (i == 2 || i == 3 || i == 4) ? (p[i] * log(p_trial[i] / p[i])) : actual_dp[i];
            }
            double g_dp = 0.0, dp_H_dp = 0.0;
            int idx = 0;
            for (int a = 0; a < 7; ++a) {
                g_dp += g[a] * eff_dp[a];
                dp_H_dp += H_flat[idx++] * eff_dp[a] * eff_dp[a];
                for (int b = a + 1; b < 7; ++b) {
                    dp_H_dp += 2.0 * H_flat[idx++] * eff_dp[a] * eff_dp[b];
                }
            }
            double pred = -(2.0 * g_dp + dp_H_dp);
            double act = chi2 - chi2_trial;

            if (std::isfinite(chi2_trial) && act > 0.0) {
                for (int i = 0; i < 7; ++i) p[i] = p_trial[i];
                chi2 = chi2_trial;
                std::memcpy(res_buf, res_trial, sizeof(double) * static_cast<size_t>(H) * W);

                double rho = (pred > 1e-30) ? (act / pred) : 1.0;
                if (rho > 0.75) lambda = std::max(lambda_min, lambda * 0.2);
                else if (rho > 0.25) lambda = std::max(lambda_min, lambda / 3.0);
                else if (rho > 0.05) lambda = std::max(lambda_min, lambda * 0.8);
                else lambda = std::min(lambda_max, lambda * 2.0);
                accepted = true;

                if (step_rel <= xtol && lambda < 1e4) {
                    status = 2;
                    break;
                }
                if (act <= ftol * std::max(chi2, 1e-30) && std::fabs(pred) <= ftol * std::max(chi2, 1e-30)
                    && rho > 0.0 && step_rel <= 1e-9) {
                    status = 3;
                    break;
                }
                // Recompute derivatives & normal equations at new accepted state
                fill_unconvolved_derivs_fp64(pr_t, H, W, cx, cy, ry, rx, pad_stride, plane_elems, padded_derivs);
                accumulate_normal_eqs_fp64(
                    padded_derivs, H, W, ry, rx, pad_stride, plane_elems, k_flip, KH, KW, psf_u, psf_v, svd_rank, inv_var, res_buf, horiz_buf, cj_planes, g, H_flat
                );
                break;
            } else {
                lambda = std::min(lambda_max, lambda * 4.0);
                if (lambda >= lambda_max) {
                    status = (cos_max <= 1e-7 || step_rel <= 1e-9) ? 4 : -1;
                    break;
                }
            }
        }
        if (status != 0) break;
        if (!accepted) break;
    }

    p[6] = wrap_pi_fp64(p[6]);
    for (int i = 0; i < 7; ++i) p_out[i] = p[i];
    chi2_out = chi2;
    status_out = status;
    iters_out = iter;
}

// =========================================================================
} // namespace

extern "C" {

void sersic_bn_deriv_cpu(double n, double *b_out, double *db_out) {
    sersic_bn_and_deriv_fp64(n, *b_out, *db_out);
}

// Evaluate unconvolved and PSF-convolved model + 7 Jacobian planes [8, H, W] for exact parity verification
void sersic_eval_planes_cpu(
    const double *p_in,
    int H, int W, int cx, int cy,
    const double *psf, int KH, int KW,
    double *unconv_out, // [8, H, W]
    double *conv_out    // [8, H, W]
) {
    const int ry = KH / 2;
    const int rx = KW / 2;
    const int pad_h = H + 2 * ry;
    const int pad_stride = (W + 2 * rx + 7) & ~7;
    const size_t plane_elems = static_cast<size_t>(pad_h) * pad_stride;

    std::vector<double> k_flip(static_cast<size_t>(KH) * KW);
    for (int ky = 0; ky < KH; ++ky) {
        for (int kx = 0; kx < KW; ++kx) {
            k_flip[ky * KW + kx] = psf[(KH - 1 - ky) * KW + (KW - 1 - kx)];
        }
    }

    std::vector<double> padded_all(8 * plane_elems, 0.0);
    SersicPrecompFP64 pr = make_precomp_fp64(p_in);
    fill_unconvolved_model_fp64(pr, H, W, cx, cy, ry, rx, pad_stride, padded_all.data());
    fill_unconvolved_derivs_fp64(pr, H, W, cx, cy, ry, rx, pad_stride, plane_elems, padded_all.data() + plane_elems);

    for (int k = 0; k < 8; ++k) {
        for (int y = 0; y < H; ++y) {
            const double *src = padded_all.data() + k * plane_elems + static_cast<size_t>(y + ry) * pad_stride + rx;
            std::memcpy(unconv_out + (static_cast<size_t>(k) * H + y) * W, src, sizeof(double) * W);
            convolve_row_avx2(
                padded_all.data() + k * plane_elems,
                pad_stride, y, W, k_flip.data(), KH, KW,
                conv_out + (static_cast<size_t>(k) * H + y) * W
            );
        }
    }
}

void sersic_fit_batch_cpu(
    int N, int H, int W,
    const double *images,   // [N, H, W]
    const double *inv_vars, // [N, H, W]
    const double *p_inits,  // [N, 7]
    const double *psf,      // [KH, KW]
    int KH, int KW,
    int max_iter,
    double ftol, double xtol, double gtol,
    double *p_outs,         // [N, 7]
    double *chi2_outs,      // [N]
    int *status_outs,       // [N]
    int *iters_outs         // [N]
) {
    const int ry = KH / 2;
    const int rx = KW / 2;
    const int pad_h = H + 2 * ry;
    const int pad_stride = (W + 2 * rx + 7) & ~7;
    const size_t plane_elems = static_cast<size_t>(pad_h) * pad_stride;
    const size_t HW = static_cast<size_t>(H) * W;

    std::vector<double> k_flip(static_cast<size_t>(KH) * KW);
    for (int ky = 0; ky < KH; ++ky) {
        for (int kx = 0; kx < KW; ++kx) {
            k_flip[ky * KW + kx] = psf[(KH - 1 - ky) * KW + (KW - 1 - kx)];
        }
    }
    double psf_u[6 * 21], psf_v[6 * 21];
    int svd_rank = psf_exact_svd_host(k_flip.data(), KH, KW, psf_u, psf_v, 6);

    #pragma omp parallel
    {
        std::vector<double> padded_model(plane_elems, 0.0);
        std::vector<double> padded_derivs(7 * plane_elems, 0.0);
        std::vector<double> res_buf(HW, 0.0);
        std::vector<double> res_trial(HW, 0.0);
        std::vector<double> horiz_buf(static_cast<size_t>(pad_h) * W, 0.0);
        std::vector<double> cj_planes(7 * HW, 0.0);

        #pragma omp for schedule(dynamic, 2)
        for (int g = 0; g < N; ++g) {
            fit_one_galaxy_fp64(
                images + g * HW,
                inv_vars + g * HW,
                p_inits + g * 7,
                H, W,
                k_flip.data(), KH, KW,
                psf_u, psf_v, svd_rank,
                max_iter, ftol, xtol, gtol,
                padded_model.data(),
                padded_derivs.data(),
                res_buf.data(),
                res_trial.data(),
                horiz_buf.data(),
                cj_planes.data(),
                pad_stride,
                plane_elems,
                p_outs + g * 7,
                chi2_outs[g],
                status_outs[g],
                iters_outs[g]
            );
        }
    }
}

} // extern "C"
