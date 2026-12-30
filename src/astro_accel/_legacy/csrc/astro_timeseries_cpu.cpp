// Portable High-Performance C++17 OpenMP + SIMD (AVX2 / AVX-512 / ARM64 NEON)
// Astronomical Time-Series Periodicity & 2D Chirp Acceleration Library
//
// Compile (Linux x86_64):
//   g++ -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp -shared -fPIC \
//       astro_timeseries_cpu.cpp -o libastro_timeseries_cpu.so
// Compile (macOS Apple Silicon ARM64):
//   clang++ -O3 -mcpu=native -Xpreprocessor -fopenmp -shared -fPIC \
//       astro_timeseries_cpu.cpp -lomp -o libastro_timeseries_cpu.dylib

#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

// =========================================================================
// 1. Native C++17 OpenMP + SIMD BLS (O(M) Circular Prefix-Sum, Exact FP64 Phase)
// Processes 4 frequencies simultaneously per inner tile or 1 freq in L1 cache.
// For M=128 bins: stack arrays sy[128], sn[128], psy[257], psn[257] = 3 KB (100% L1!).
// =========================================================================
void bls_cpu_openmp(
    const double* __restrict__ t_all,       // (n_stars, N_t), t_rel >= 0
    const float*  __restrict__ y_all,       // (n_stars, N_t), zero-meaned
    const float*  __restrict__ inv_sig_all, // (n_stars,)
    const float*  __restrict__ sum_y_all,   // (n_stars,)
    const double* __restrict__ freqs,       // (n_freqs,)
    const int*    __restrict__ box_widths,  // (n_q,)
    int n_stars,
    int N_t,
    int n_freqs,
    int n_q,
    int n_bins,
    double* __restrict__ out_best_f,        // (n_stars,)
    float*  __restrict__ out_best_snr,      // (n_stars,)
    float*  __restrict__ out_full_snr,      // optional (n_stars, n_freqs) if write_full != 0
    int write_full
) {
    const double M_d = static_cast<double>(n_bins);
    const int M = n_bins;
    const float n_tot = static_cast<float>(N_t);

    // Parallelize over stars when many stars, else parallelize over frequencies per star!
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif

    if (n_stars >= max_threads) {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < n_stars; ++s) {
            const double* __restrict__ t = t_all + static_cast<size_t>(s) * N_t;
            const float*  __restrict__ y = y_all + static_cast<size_t>(s) * N_t;
            const float inv_sig = inv_sig_all[s];
            const float sum_y = sum_y_all[s];

            alignas(64) float sy[256];
            alignas(64) float sn[256];
            alignas(64) float psy[513];
            alignas(64) float psn[513];
            alignas(64) int   bins_buf[256];

            float star_best = -1e9f;
            int star_best_fi = 0;

            for (int fi = 0; fi < n_freqs; ++fi) {
                const double f = freqs[fi];
                std::memset(sy, 0, sizeof(float) * M);
                std::memset(sn, 0, sizeof(float) * M);

                // Tiled SIMD phase-to-bin conversion (vectorizes floor + multiply cleanly on AVX2/NEON!)
                for (int j0 = 0; j0 < N_t; j0 += 256) {
                    const int jlen = (j0 + 256 <= N_t) ? 256 : (N_t - j0);
                    const double* __restrict__ tj = t + j0;
                    #pragma omp simd
                    for (int k = 0; k < jlen; ++k) {
                        double x = f * tj[k];
                        double phi = x - std::floor(x);
                        int b = static_cast<int>(phi * M_d);
                        if (b < 0) b = 0;
                        if (b >= M) b = M - 1;
                        bins_buf[k] = b;
                    }
                    const float* __restrict__ yj = y + j0;
                    for (int k = 0; k < jlen; ++k) {
                        int b = bins_buf[k];
                        sy[b] += yj[k];
                        sn[b] += 1.0f;
                    }
                }

                // O(M) circular prefix-sum in L1 cache
                float ay = 0.0f, an = 0.0f;
                psy[0] = 0.0f;
                psn[0] = 0.0f;
                for (int b = 0; b < M; ++b) {
                    ay += sy[b];
                    an += sn[b];
                    psy[b + 1] = ay;
                    psn[b + 1] = an;
                }
                for (int b = 0; b < M; ++b) {
                    psy[M + 1 + b] = ay + psy[b + 1];
                    psn[M + 1 + b] = an + psn[b + 1];
                }

                // Evaluate all box widths in O(M) via SIMD max reduction
                float f_best = -1e9f;
                for (int qi = 0; qi < n_q; ++qi) {
                    const int bw = box_widths[qi];
                    const float* __restrict__ psy_e = psy + bw;
                    const float* __restrict__ psn_e = psn + bw;
                    float q_best = -1e9f;
                    #pragma omp simd reduction(max:q_best)
                    for (int p = 0; p < M; ++p) {
                        float a = psy_e[p] - psy[p];
                        float b = psn_e[p] - psn[p];
                        float oot = n_tot - b;
                        if (b >= 8.0f && oot >= 20.0f) {
                            float inv_oot = 1.0f / oot;
                            float num = a - b * ((sum_y - a) * inv_oot);
                            float var = b + (b * b) * inv_oot;
                            float snr = num * inv_sig / std::sqrt(var > 1e-6f ? var : 1e-6f);
                            if (snr > q_best) q_best = snr;
                        }
                    }
                    if (q_best > f_best) f_best = q_best;
                }

                if (write_full) {
                    out_full_snr[static_cast<size_t>(s) * n_freqs + fi] = f_best;
                }
                if (f_best > star_best) {
                    star_best = f_best;
                    star_best_fi = fi;
                }
            }
            out_best_f[s] = freqs[star_best_fi];
            out_best_snr[s] = star_best;
        }
    } else {
        // Few stars: parallelize across frequencies using OpenMP across all cores!
        for (int s = 0; s < n_stars; ++s) {
            const double* __restrict__ t = t_all + static_cast<size_t>(s) * N_t;
            const float*  __restrict__ y = y_all + static_cast<size_t>(s) * N_t;
            const float inv_sig = inv_sig_all[s];
            const float sum_y = sum_y_all[s];

            float global_best = -1e9f;
            int global_best_fi = 0;

            #pragma omp parallel
            {
                alignas(64) float sy[256];
                alignas(64) float sn[256];
                alignas(64) float psy[513];
                alignas(64) float psn[513];
                alignas(64) int   bins_buf[256];

                float loc_best = -1e9f;
                int loc_fi = 0;

                #pragma omp for schedule(static)
                for (int fi = 0; fi < n_freqs; ++fi) {
                    const double f = freqs[fi];
                    std::memset(sy, 0, sizeof(float) * M);
                    std::memset(sn, 0, sizeof(float) * M);

                    for (int j0 = 0; j0 < N_t; j0 += 256) {
                        const int jlen = (j0 + 256 <= N_t) ? 256 : (N_t - j0);
                        const double* __restrict__ tj = t + j0;
                        #pragma omp simd
                        for (int k = 0; k < jlen; ++k) {
                            double x = f * tj[k];
                            double phi = x - std::floor(x);
                            int b = static_cast<int>(phi * M_d);
                            if (b < 0) b = 0;
                            if (b >= M) b = M - 1;
                            bins_buf[k] = b;
                        }
                        const float* __restrict__ yj = y + j0;
                        for (int k = 0; k < jlen; ++k) {
                            int b = bins_buf[k];
                            sy[b] += yj[k];
                            sn[b] += 1.0f;
                        }
                    }

                    float ay = 0.0f, an = 0.0f;
                    psy[0] = 0.0f; psn[0] = 0.0f;
                    for (int b = 0; b < M; ++b) {
                        ay += sy[b]; an += sn[b];
                        psy[b + 1] = ay; psn[b + 1] = an;
                    }
                    for (int b = 0; b < M; ++b) {
                        psy[M + 1 + b] = ay + psy[b + 1];
                        psn[M + 1 + b] = an + psn[b + 1];
                    }

                    float f_best = -1e9f;
                    for (int qi = 0; qi < n_q; ++qi) {
                        const int bw = box_widths[qi];
                        const float* __restrict__ psy_e = psy + bw;
                        const float* __restrict__ psn_e = psn + bw;
                        float q_best = -1e9f;
                        #pragma omp simd reduction(max:q_best)
                        for (int p = 0; p < M; ++p) {
                            float a = psy_e[p] - psy[p];
                            float b = psn_e[p] - psn[p];
                            float oot = n_tot - b;
                            if (b >= 8.0f && oot >= 20.0f) {
                                float inv_oot = 1.0f / oot;
                                float num = a - b * ((sum_y - a) * inv_oot);
                                float var = b + (b * b) * inv_oot;
                                float snr = num * inv_sig / std::sqrt(var > 1e-6f ? var : 1e-6f);
                                if (snr > q_best) q_best = snr;
                            }
                        }
                        if (q_best > f_best) f_best = q_best;
                    }
                    if (write_full) {
                        out_full_snr[static_cast<size_t>(s) * n_freqs + fi] = f_best;
                    }
                    if (f_best > loc_best) {
                        loc_best = f_best;
                        loc_fi = fi;
                    }
                }
                #pragma omp critical
                {
                    if (loc_best > global_best) {
                        global_best = loc_best;
                        global_best_fi = loc_fi;
                    }
                }
            }
            out_best_f[s] = freqs[global_best_fi];
            out_best_snr[s] = global_best;
        }
    }
}

// =========================================================================
// 2. Native C++17 OpenMP + SIMD Conditional Entropy with L1 x*log(x) LUT!
// Zero std::log() calls inside the entire frequency sweep!
// =========================================================================
void ce_cpu_openmp(
    const double* __restrict__ t_all,       // (n_stars, N_t)
    const int*    __restrict__ im_all,      // (n_stars, N_t) in [0, n_mag)
    const double* __restrict__ freqs,       // (n_freqs,)
    int n_stars,
    int N_t,
    int n_freqs,
    int n_phi,
    int n_mag,
    double* __restrict__ out_best_f,        // (n_stars,)
    float*  __restrict__ out_min_ce,        // (n_stars,)
    float*  __restrict__ out_full_ce,       // optional (n_stars, n_freqs)
    int write_full
) {
    const int n_cells = n_phi * n_mag;
    const double n_phi_d = static_cast<double>(n_phi);
    const double inv_n = 1.0 / static_cast<double>(N_t);

    // Precompute exact k * log(k) lookup table once (fits in L1 cache!)
    std::vector<double> xlogx(N_t + 1, 0.0);
    for (int k = 1; k <= N_t; ++k) {
        xlogx[k] = static_cast<double>(k) * std::log(static_cast<double>(k));
    }
    const double* __restrict__ lut = xlogx.data();

    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < n_stars; ++s) {
        const double* __restrict__ t = t_all + static_cast<size_t>(s) * N_t;
        const int*    __restrict__ im = im_all + static_cast<size_t>(s) * N_t;

        alignas(64) int cnt[256];
        alignas(64) int cells_buf[256];
        double best_ce = 1e9;
        int best_fi = 0;

        for (int fi = 0; fi < n_freqs; ++fi) {
            const double f = freqs[fi];
            std::memset(cnt, 0, sizeof(int) * n_cells);

            for (int j0 = 0; j0 < N_t; j0 += 256) {
                const int jlen = (j0 + 256 <= N_t) ? 256 : (N_t - j0);
                const double* __restrict__ tj = t + j0;
                const int*    __restrict__ imj = im + j0;
                #pragma omp simd
                for (int k = 0; k < jlen; ++k) {
                    double x = f * tj[k];
                    double phi = x - std::floor(x);
                    int ip = static_cast<int>(phi * n_phi_d);
                    if (ip < 0) ip = 0;
                    if (ip >= n_phi) ip = n_phi - 1;
                    cells_buf[k] = ip * n_mag + imj[k];
                }
                for (int k = 0; k < jlen; ++k) {
                    cnt[cells_buf[k]] += 1;
                }
            }

            double h_acc = 0.0;
            for (int p = 0; p < n_phi; ++p) {
                const int* row = cnt + p * n_mag;
                int csum = 0;
                double cell_xlogx = 0.0;
                for (int m = 0; m < n_mag; ++m) {
                    int c = row[m];
                    csum += c;
                    cell_xlogx += lut[c];
                }
                h_acc += (lut[csum] - cell_xlogx);
            }
            double h = h_acc * inv_n;
            if (write_full) {
                out_full_ce[static_cast<size_t>(s) * n_freqs + fi] = static_cast<float>(h);
            }
            if (h < best_ce) {
                best_ce = h;
                best_fi = fi;
            }
        }
        out_best_f[s] = freqs[best_fi];
        out_min_ce[s] = static_cast<float>(best_ce);
    }
}

// =========================================================================
// 3. Native C++17 OpenMP + SIMD Fused LS1 + H4 Scorer from FINUFFT Complex Output
// Eliminates Python/NumPy intermediate array allocations & runs in 1 memory pass!
// =========================================================================
void score_packed_nufft_cpu_f64(
    const double* __restrict__ Z_ri,  // interleaved complex128 (2 * n_modes)
    int half_m,
    int k_min,
    int k_max,
    double yy,
    int*    __restrict__ out_k_ls1,
    double* __restrict__ out_p_ls1,
    int*    __restrict__ out_k_h4,
    double* __restrict__ out_p_h4
) {
    const double inv_yy = 1.0 / (yy > 1e-18 ? yy : 1e-18);
    double best_ls1 = -1.0, best_h4 = -1.0;
    int bk1 = k_min, bk4 = k_min;

    for (int k = k_min; k < k_max; ++k) {
        const size_t ip1 = static_cast<size_t>(half_m + k) * 2;
        const size_t im1 = static_cast<size_t>(half_m - k) * 2;
        const double zp1r = Z_ri[ip1], zp1i = Z_ri[ip1 + 1];
        const double zm1r = Z_ri[im1], zm1i = Z_ri[im1 + 1];
        const double YC = 0.5 * (zp1r + zm1r);
        const double YS = -0.5 * (zp1i - zm1i);
        const double C  = 0.5 * (zp1i + zm1i);
        const double S  = 0.5 * (zp1r - zm1r);

        const size_t ip2 = static_cast<size_t>(half_m + 2 * k) * 2;
        const size_t im2 = static_cast<size_t>(half_m - 2 * k) * 2;
        const double zp2r = Z_ri[ip2], zp2i = Z_ri[ip2 + 1];
        const double zm2r = Z_ri[im2], zm2i = Z_ri[im2 + 1];
        const double Y2r = 0.5 * (zp2r + zm2r);
        const double Y2i = 0.5 * (zp2i - zm2i);
        const double C2  = 0.5 * (zp2i + zm2i);
        const double S2  = 0.5 * (zp2r - zm2r);

        const double CC = 0.5 * (1.0 + C2) - C * C;
        const double SS = 0.5 * (1.0 - C2) - S * S;
        const double CS = 0.5 * S2 - C * S;
        double D = CC * SS - CS * CS;
        if (D < 1e-18) D = 1e-18;
        const double p_ls1 = (SS * YC * YC + CC * YS * YS - 2.0 * CS * YC * YS) * inv_yy / D;

        const size_t ip3 = static_cast<size_t>(half_m + 3 * k) * 2;
        const size_t im3 = static_cast<size_t>(half_m - 3 * k) * 2;
        const double Y3r = 0.5 * (Z_ri[ip3] + Z_ri[im3]);
        const double Y3i = 0.5 * (Z_ri[ip3 + 1] - Z_ri[im3 + 1]);

        const size_t ip4 = static_cast<size_t>(half_m + 4 * k) * 2;
        const size_t im4 = static_cast<size_t>(half_m - 4 * k) * 2;
        const double Y4r = 0.5 * (Z_ri[ip4] + Z_ri[im4]);
        const double Y4i = 0.5 * (Z_ri[ip4 + 1] - Z_ri[im4 + 1]);

        const double p1 = YC * YC + YS * YS;
        const double p2 = Y2r * Y2r + Y2i * Y2i;
        const double p3 = Y3r * Y3r + Y3i * Y3i;
        const double p4 = Y4r * Y4r + Y4i * Y4i;
        const double p_h4 = (p1 + p2 + 0.85 * p3 + 0.70 * p4) * inv_yy;

        if (p_ls1 > best_ls1) { best_ls1 = p_ls1; bk1 = k; }
        if (p_h4  > best_h4)  { best_h4  = p_h4;  bk4 = k; }
    }
    *out_k_ls1 = bk1;
    *out_p_ls1 = best_ls1;
    *out_k_h4  = bk4;
    *out_p_h4  = best_h4;
}

// =========================================================================
// 4. Native C++17 OpenMP + SIMD 2D (f, f_dot) Chirp Zoom with Complex Recurrence
// ZERO cos/sin inside the inner frequency sweep!
// Uses complex phasor stepping z_{r+1} = z_r * dz_j along frequency axis!
// =========================================================================
void chirp_2d_refine_cpu_openmp(
    const double* __restrict__ dt_all,     // (n_stars, N_t)
    const double* __restrict__ wy_all,     // (n_stars, N_t)
    const double* __restrict__ yy_all,     // (n_stars,)
    const double* __restrict__ cand_f,     // (n_stars, K)
    const double* __restrict__ cand_fd,    // (n_stars, K)
    int n_stars,
    int K,
    int N_t,
    double df_fine,
    double dfd_fine,
    int n_fd_half,
    int n_f_half,
    double* __restrict__ out_best_f,       // (n_stars,)
    double* __restrict__ out_best_fd,      // (n_stars,)
    double* __restrict__ out_best_p        // (n_stars,)
) {
    const double twopi = 6.28318530717958647692;
    const int n_f = 2 * n_f_half + 1;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < n_stars; ++s) {
        const double* __restrict__ dt = dt_all + static_cast<size_t>(s) * N_t;
        const double* __restrict__ wy = wy_all + static_cast<size_t>(s) * N_t;
        const double inv_yy = 1.0 / (yy_all[s] > 1e-18 ? yy_all[s] : 1e-18);

        // Precompute step phasors dc_j = cos(2*pi*df_fine*dt_j), ds_j = sin(2*pi*df_fine*dt_j) ONCE per star!
        std::vector<double> dc(N_t), ds(N_t), dt2(N_t), cr(N_t), sr(N_t);
        for (int j = 0; j < N_t; ++j) {
            double ang = twopi * df_fine * dt[j];
            dc[j] = std::cos(ang);
            ds[j] = std::sin(ang);
            dt2[j] = 0.5 * dt[j] * dt[j];
        }

        double best_p = -1.0;
        double best_f = cand_f[s * K];
        double best_fd = cand_fd[s * K];

        for (int ki = 0; ki < K; ++ki) {
            const double f0 = cand_f[s * K + ki] - n_f_half * df_fine;
            const double fd_ctr = cand_fd[s * K + ki];

            for (int ifd = -n_fd_half; ifd <= n_fd_half; ++ifd) {
                const double fd_try = fd_ctr + ifd * dfd_fine;

                // Initialize starting phasor at f0 for this f_dot slice
                for (int j = 0; j < N_t; ++j) {
                    double cyc = f0 * dt[j] + fd_try * dt2[j];
                    cyc -= std::floor(cyc);
                    double ang = twopi * cyc;
                    cr[j] = std::cos(ang);
                    sr[j] = std::sin(ang);
                }

                // Sweep all n_f frequencies with ZERO cos/sin calls via SIMD complex recurrence!
                for (int ifr = 0; ifr < n_f; ++ifr) {
                    double c1_sum = 0.0, s1_sum = 0.0;
                    double c2_sum = 0.0, s2_sum = 0.0;
                    double* __restrict__ crp = cr.data();
                    double* __restrict__ srp = sr.data();
                    const double* __restrict__ dcp = dc.data();
                    const double* __restrict__ dsp = ds.data();

                    #pragma omp simd reduction(+:c1_sum,s1_sum,c2_sum,s2_sum)
                    for (int j = 0; j < N_t; ++j) {
                        double c1 = crp[j];
                        double s1 = srp[j];
                        double w = wy[j];
                        c1_sum += w * c1;
                        s1_sum += w * s1;
                        double c2 = 2.0 * c1 * c1 - 1.0;
                        double s2 = 2.0 * s1 * c1;
                        c2_sum += w * c2;
                        s2_sum += w * s2;
                        // Advance phasor by +df_fine
                        double cn = c1 * dcp[j] - s1 * dsp[j];
                        double sn = s1 * dcp[j] + c1 * dsp[j];
                        crp[j] = cn;
                        srp[j] = sn;
                    }
                    double sc = (c1_sum * c1_sum + s1_sum * s1_sum + 0.85 * (c2_sum * c2_sum + s2_sum * s2_sum)) * inv_yy;
                    if (sc > best_p) {
                        best_p = sc;
                        best_f = f0 + ifr * df_fine;
                        best_fd = fd_try;
                    }
                }
            }
        }
        out_best_f[s] = best_f;
        out_best_fd[s] = best_fd;
        out_best_p[s] = best_p;
    }
}

} // extern "C"
