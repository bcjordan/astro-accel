// NVIDIA CUDA C++ kernels for  (optimized for NVIDIA L40S Ada Lovelace sm_89 & Ampere/Hopper):
//   1. Exact O(N) Semi-Separable DRW / SHO GP & Two-Band Reverberation-Lag Likelihood
//      - : Merged-time 1D Kalman filter (shared-memory optical+IR per star, threads across lags)
//      - : Optical RTS Smoother + O(N_ir) Conditional Markov-Bridge (beta, s, a) Profiler
//   2. Branchless FP64 Markley+Danby Kepler Solver & VarPro Joint (P, T0, K1, gamma) RV Refitter
//   3. Rao-Blackwellized 2D (gamma_g, f_triple) Wide-Binary MC Projection Likelihood
//      - : Full FP64 kernel with shared-memory weighted histograms
//      - : Mixed FP32 Philox/Kepler/trig (91.6 TFLOPs on L40S!) + FP64 histogram & log-likelihood

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double TWO_PI = 6.283185307179586476925286766559005768;
constexpr double INV_TWO_PI = 1.0 / TWO_PI;
constexpr double LOG_TWO_PI = 1.837877066409345483560659472811235279;

constexpr float PI_F = 3.14159265358979323846f;
constexpr float TWO_PI_F = 6.28318530717958647692f;
constexpr float INV_TWO_PI_F = 1.0f / TWO_PI_F;

constexpr double V_CIRC_1KAU_1MSUN = 0.9418746552204810;
constexpr double A_N_1KAU_1MSUN = 5.930083e-9;
constexpr double A0_MOND = 1.2e-10;

__constant__ double d_GL32_X[16] = {
    0.04830766568773831623, 0.14447196158279649349, 0.23928736225213707454, 0.33186860228212764978,
    0.42135127613063534536, 0.50689990893222939002, 0.58771575724076232904, 0.66304426693021520098,
    0.73218211874028968039, 0.79448379596794240696, 0.84936761373256997013, 0.89632115576605212397,
    0.93490607593773968917, 0.96476225558750643077, 0.98561151154526833540, 0.99726386184948156354
};
__constant__ double d_GL32_W[16] = {
    0.09654008851472780057, 0.09563872007927485942, 0.09384439908080456564, 0.09117387869576388471,
    0.08765209300440381114, 0.08331192422694675522, 0.07819389578707030647, 0.07234579410884850623,
    0.06582222277636184684, 0.05868409347853554714, 0.05099805926237617620, 0.04283589802222668066,
    0.03427386291302143310, 0.02539206530926205945, 0.01627439473090567061, 0.00701861000947009660
};

__constant__ float d_GL16_X_F[8] = {
    0.09501250983763744f, 0.28160355077925891f, 0.45801677765722739f, 0.61787624440264375f,
    0.75540440835500303f, 0.86563120238783174f, 0.94457502307323258f, 0.98940093499164993f
};
__constant__ float d_GL16_W_F[8] = {
    0.18945061045506850f, 0.18260341504492359f, 0.16915651939500254f, 0.14959598881657673f,
    0.12462897125553387f, 0.09515851168249278f, 0.06225352393864789f, 0.02715245941175409f
};

struct Philox4 { uint32_t v[4]; };

__device__ __forceinline__ Philox4 philox4x32_10(uint64_t ctr_lo, uint64_t ctr_hi, uint64_t key) {
    uint32_t c0 = static_cast<uint32_t>(ctr_lo);
    uint32_t c1 = static_cast<uint32_t>(ctr_lo >> 32);
    uint32_t c2 = static_cast<uint32_t>(ctr_hi);
    uint32_t c3 = static_cast<uint32_t>(ctr_hi >> 32);
    uint32_t k0 = static_cast<uint32_t>(key);
    uint32_t k1 = static_cast<uint32_t>(key >> 32);

    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

#pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(M0, c0);
        uint32_t lo0 = M0 * c0;
        uint32_t hi1 = __umulhi(M1, c2);
        uint32_t lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return {{c0, c1, c2, c3}};
}

__device__ __forceinline__ double u32_to_unit_d(uint32_t u) {
    return (static_cast<double>(u) + 0.5) * (1.0 / 4294967296.0);
}
__device__ __forceinline__ float u32_to_unit_f(uint32_t u) {
    return (static_cast<float>(u) + 0.5f) * (1.0f / 4294967296.0f);
}

__device__ __forceinline__ void box_muller_d(uint32_t u0, uint32_t u1, double& z0, double& z1) {
    double r = sqrt(-2.0 * log(u32_to_unit_d(u0)));
    double s, c;
    sincos(TWO_PI * u32_to_unit_d(u1), &s, &c);
    z0 = r * c;
    z1 = r * s;
}
__device__ __forceinline__ void box_muller_f(uint32_t u0, uint32_t u1, float& z0, float& z1) {
    float r = sqrtf(-2.0f * __logf(u32_to_unit_f(u0)));
    float s, c;
    __sincosf(TWO_PI_F * u32_to_unit_f(u1), &s, &c);
    z0 = r * c;
    z1 = r * s;
}

__device__ __forceinline__ double solve_kepler_markley_danby_d(double M_in, double e, int n_iter) {
    double M = M_in - TWO_PI * floor((M_in + PI) * INV_TWO_PI);
    double sgn = (M < 0.0) ? -1.0 : 1.0;
    double Ma = fabs(M);
    if (Ma < 1e-15) return 0.0;

    constexpr double PI2 = PI * PI;
    constexpr double INV_PI2_M6 = 1.0 / (PI2 - 6.0);
    double alpha = (3.0 * PI2 + 1.6 * PI * (PI - Ma) / (1.0 + e)) * INV_PI2_M6;
    double d = 3.0 * (1.0 - e) + alpha * e;
    double q = 2.0 * alpha * d * (1.0 - e) - Ma * Ma;
    double r = 3.0 * alpha * d * (d - 1.0 + e) * Ma + Ma * Ma * Ma;
    double w_base = cbrt(fabs(r) + sqrt(q * q * q + r * r));
    double w = w_base * w_base;
    double E = (2.0 * r * w / (w * w + w * q + q * q) + Ma) / d;

    for (int it = 0; it < n_iter; ++it) {
        double sE, cE;
        sincos(E, &sE, &cE);
        double f = E - e * sE - Ma;
        double fp = 1.0 - e * cE;
        double fpp = e * sE;
        double fppp = e * cE;
        double d1 = -f / fp;
        double d2 = -f / (fp + 0.5 * d1 * fpp);
        double d3 = -f / (fp + 0.5 * d2 * fpp + (1.0 / 6.0) * d2 * d2 * fppp);
        E += d3;
    }
    return sgn * E;
}

__device__ __forceinline__ float solve_kepler_markley_danby_f(float M_in, float e) {
    float M = M_in - TWO_PI_F * floorf((M_in + PI_F) * INV_TWO_PI_F);
    float sgn = (M < 0.0f) ? -1.0f : 1.0f;
    float Ma = fabsf(M);
    if (Ma < 1e-7f) return 0.0f;

    constexpr float PI2 = PI_F * PI_F;
    constexpr float INV_PI2_M6 = 1.0f / (PI2 - 6.0f);
    float alpha = (3.0f * PI2 + 1.6f * PI_F * (PI_F - Ma) / (1.0f + e)) * INV_PI2_M6;
    float d = 3.0f * (1.0f - e) + alpha * e;
    float q = 2.0f * alpha * d * (1.0f - e) - Ma * Ma;
    float r = 3.0f * alpha * d * (d - 1.0f + e) * Ma + Ma * Ma * Ma;
    float w_base = cbrtf(fabsf(r) + sqrtf(fmaxf(q * q * q + r * r, 0.0f)));
    float w = w_base * w_base;
    float denom = w * w + w * q + q * q;
    float E = (denom > 1e-20f) ? ((2.0f * r * w / denom + Ma) / d) : (Ma + 0.85f * e);

    float sE, cE;
    __sincosf(E, &sE, &cE);
    float f = E - e * sE - Ma;
    float fp = 1.0f - e * cE;
    float fpp = e * sE;
    float fppp = e * cE;
    float d1 = -f / fp;
    float d2 = -f / (fp + 0.5f * d1 * fpp);
    float d3 = -f / (fp + 0.5f * d2 * fpp + (1.0f / 6.0f) * d2 * d2 * fppp);
    E += d3;
    return sgn * E;
}

__device__ __forceinline__ int fast_vt_bin_d(double vt) {
    if (vt < 0.0 || vt >= 2.50) return -1;
    if (vt < 1.80) {
        int b = static_cast<int>(vt * (1.0 / 0.06));
        return (b < 30) ? b : 29;
    }
    if (vt < 2.00) return 30;
    if (vt < 2.25) return 31;
    return 32;
}

__device__ __forceinline__ int fast_vt_bin_f(float vt) {
    if (vt < 0.0f || vt >= 2.50f) return -1;
    if (vt < 1.80f) {
        int b = static_cast<int>(vt * (1.0f / 0.06f));
        return (b < 30) ? b : 29;
    }
    if (vt < 2.00f) return 30;
    if (vt < 2.25f) return 31;
    return 32;
}

// ============================================================================
// CUDA KERNEL 1A: Batched Exact O(N) 1D DRW GP Marginal Log-Likelihood
// ============================================================================
__global__ void k_drw_loglik_batch(
    const double* __restrict__ t, const double* __restrict__ x, const double* __restrict__ ex2,
    int B, int n, int shared_data,
    const double* __restrict__ sig2_arr, const double* __restrict__ tau_arr,
    const double* __restrict__ jit2_arr, double* __restrict__ ll_out) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const double* tb = shared_data ? t : (t + static_cast<size_t>(b) * n);
    const double* xb = shared_data ? x : (x + static_cast<size_t>(b) * n);
    const double* eb = shared_data ? ex2 : (ex2 + static_cast<size_t>(b) * n);
    double sig2 = sig2_arr[b];
    double inv_tau = 1.0 / tau_arr[b];
    double jit2 = jit2_arr[b];

    double m = 0.0, P = sig2, quad = 0.0, logdet = 0.0;
    for (int k = 0; k < n; ++k) {
        if (k > 0) {
            double dt = tb[k] - tb[k - 1];
            if (dt > 0.0) {
                double phi = exp(-dt * inv_tau);
                m *= phi;
                P = sig2 + phi * phi * (P - sig2);
            }
        }
        double v = eb[k] + jit2;
        double nu = xb[k] - m;
        double S = P + v;
        double inv_S = 1.0 / S;
        quad += nu * nu * inv_S;
        logdet += log(S);
        double G = P * inv_S;
        m += G * nu;
        P = (P * v) * inv_S;
    }
    ll_out[b] = -0.5 * (quad + logdet + static_cast<double>(n) * LOG_TWO_PI);
}

// ============================================================================
// CUDA KERNEL 1B: Batched Exact O(N) 2-State SHO GP Marginal Log-Likelihood
// ============================================================================
__global__ void k_sho_loglik_batch(
    const double* __restrict__ t, const double* __restrict__ x, const double* __restrict__ ex2,
    int B, int n, int shared_data,
    const double* __restrict__ S0_arr, const double* __restrict__ w0_arr,
    const double* __restrict__ Q_arr, const double* __restrict__ jit2_arr,
    double* __restrict__ ll_out) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const double* tb = shared_data ? t : (t + static_cast<size_t>(b) * n);
    const double* xb = shared_data ? x : (x + static_cast<size_t>(b) * n);
    const double* eb = shared_data ? ex2 : (ex2 + static_cast<size_t>(b) * n);

    double S0 = S0_arr[b], w0 = w0_arr[b], Q = Q_arr[b], jit2 = jit2_arr[b];
    double p00_inf = S0 * w0 * Q;
    double p11_inf = p00_inf * w0 * w0;
    double gamma = w0 / (2.0 * Q);
    bool under = (Q > 0.5);
    double eta = under ? sqrt(fabs(1.0 - 1.0 / (4.0 * Q * Q)))
                       : sqrt(fabs(1.0 / (4.0 * Q * Q) - 1.0));
    double wd = fmax(eta * w0, 1e-12);
    double inv_wd = 1.0 / wd;
    double g_over_wd = gamma * inv_wd;
    double w02_over_wd = (w0 * w0) * inv_wd;

    double m0 = 0.0, m1 = 0.0;
    double P00 = p00_inf, P01 = 0.0, P11 = p11_inf;
    double quad = 0.0, logdet = 0.0;

    for (int k = 0; k < n; ++k) {
        if (k > 0) {
            double dt = tb[k] - tb[k - 1];
            if (dt > 0.0) {
                double e = exp(-gamma * dt);
                double c, s;
                if (under) { sincos(wd * dt, &s, &c); }
                else { c = cosh(wd * dt); s = sinh(wd * dt); }
                double F00 = e * (c + g_over_wd * s);
                double F01 = e * (s * inv_wd);
                double F10 = -e * (w02_over_wd * s);
                double F11 = e * (c - g_over_wd * s);
                double nm0 = F00 * m0 + F01 * m1;
                double nm1 = F10 * m0 + F11 * m1;
                double d00 = P00 - p00_inf, d01 = P01, d11 = P11 - p11_inf;
                double a00 = F00 * d00 + F01 * d01;
                double a01 = F00 * d01 + F01 * d11;
                double a10 = F10 * d00 + F11 * d01;
                double a11 = F10 * d01 + F11 * d11;
                P00 = p00_inf + a00 * F00 + a01 * F01;
                P01 = a00 * F10 + a01 * F11;
                P11 = p11_inf + a10 * F10 + a11 * F11;
                m0 = nm0; m1 = nm1;
            }
        }
        double v = eb[k] + jit2;
        double nu = xb[k] - m0;
        double S = P00 + v;
        double inv_S = 1.0 / S;
        quad += nu * nu * inv_S;
        logdet += log(S);
        double g0 = P00 * inv_S;
        double g1 = P01 * inv_S;
        m0 += g0 * nu; m1 += g1 * nu;
        P11 -= g1 * P01;
        P01 = (P01 * v) * inv_S;
        P00 = (P00 * v) * inv_S;
    }
    ll_out[b] = -0.5 * (quad + logdet + static_cast<double>(n) * LOG_TWO_PI);
}

// ============================================================================
// CUDA KERNEL 1C (): Two-Band Merged-Time DRW Lag Likelihood
//   1 CUDA block per star! Shared memory holds optical+IR arrays when they fit;
//   all threads in the block evaluate different trial lags in parallel!
// ============================================================================
__global__ void k_drw_twoband_lag_merged(
    const double* __restrict__ tx_all, const double* __restrict__ x_all, const double* __restrict__ vx_all, int nx,
    const double* __restrict__ tnw_all, const double* __restrict__ y_all, const double* __restrict__ vy_all, int ny,
    const double* __restrict__ sig2_arr, const double* __restrict__ tau_arr,
    const double* __restrict__ beta_arr, const double* __restrict__ s_arr,
    const double* __restrict__ lag_grid, int n_lags,
    double* __restrict__ ll_out, int use_smem) {
    extern __shared__ double smem[];
    int b = blockIdx.x;
    const double* tx_g  = tx_all  + static_cast<size_t>(b) * nx;
    const double* x_g   = x_all   + static_cast<size_t>(b) * nx;
    const double* vx_g  = vx_all  + static_cast<size_t>(b) * nx;
    const double* tnw_g = tnw_all + static_cast<size_t>(b) * ny;
    const double* y_g   = y_all   + static_cast<size_t>(b) * ny;
    const double* vy_g  = vy_all  + static_cast<size_t>(b) * ny;

    const double* tx = tx_g;
    const double* x  = x_g;
    const double* vx = vx_g;
    const double* tnw = tnw_g;
    const double* y  = y_g;
    const double* vy = vy_g;

    __shared__ double s_ll_x;
    double sig2 = sig2_arr[b];
    double inv_tau = 1.0 / tau_arr[b];
    double beta = beta_arr[b];
    double s2 = s_arr[b] * s_arr[b];

    if (use_smem) {
        double* s_tx  = smem;
        double* s_x   = s_tx  + nx;
        double* s_vx  = s_x   + nx;
        double* s_tnw = s_vx  + nx;
        double* s_y   = s_tnw + ny;
        double* s_vy  = s_y   + ny;
        for (int k = threadIdx.x; k < nx; k += blockDim.x) {
            s_tx[k] = tx_g[k]; s_x[k] = x_g[k]; s_vx[k] = vx_g[k];
        }
        for (int k = threadIdx.x; k < ny; k += blockDim.x) {
            s_tnw[k] = tnw_g[k]; s_y[k] = y_g[k]; s_vy[k] = vy_g[k];
        }
        __syncthreads();
        tx = s_tx; x = s_x; vx = s_vx; tnw = s_tnw; y = s_y; vy = s_vy;
    }

    if (threadIdx.x == 0) {
        double m = 0.0, P = sig2, quad = 0.0, logdet = 0.0;
        for (int k = 0; k < nx; ++k) {
            if (k > 0) {
                double dt = tx[k] - tx[k - 1];
                if (dt > 0.0) {
                    double phi = exp(-dt * inv_tau);
                    m *= phi; P = sig2 + phi * phi * (P - sig2);
                }
            }
            double v = vx[k];
            double nu = x[k] - m;
            double S = P + v;
            double inv_S = 1.0 / S;
            quad += nu * nu * inv_S;
            logdet += log(S);
            m += (P * inv_S) * nu;
            P = (P * v) * inv_S;
        }
        s_ll_x = -0.5 * (quad + logdet + static_cast<double>(nx) * LOG_TWO_PI);
    }
    __syncthreads();
    double ll_x_only = s_ll_x;

    for (int il = threadIdx.x; il < n_lags; il += blockDim.x) {
        double lag = lag_grid[il];
        int i = 0, j = 0;
        bool first = true;
        double t_prev = 0.0, m_z = 0.0, m_h = 0.0, P = sig2;
        double q_zz = 0.0, q_hz = 0.0, q_hh = 0.0, logdet = 0.0;

        while (i < nx || j < ny) {
            double t_cur, z_cur, h_cur, c_cur, r_cur;
            double tj = (j < ny) ? (tnw[j] - lag) : 0.0;
            if (j >= ny || (i < nx && tx[i] <= tj)) {
                t_cur = tx[i]; z_cur = x[i]; h_cur = 0.0; c_cur = 1.0; r_cur = vx[i]; ++i;
            } else {
                t_cur = tj; z_cur = y[j]; h_cur = 1.0; c_cur = beta; r_cur = vy[j] + s2; ++j;
            }
            if (!first) {
                double dt = t_cur - t_prev;
                if (dt > 0.0) {
                    double phi = exp(-dt * inv_tau);
                    m_z *= phi; m_h *= phi;
                    P = sig2 + phi * phi * (P - sig2);
                }
            }
            first = false;
            t_prev = t_cur;
            double nu_z = z_cur - c_cur * m_z;
            double nu_h = h_cur - c_cur * m_h;
            double S = c_cur * c_cur * P + r_cur;
            double inv_S = 1.0 / S;
            q_zz += nu_z * nu_z * inv_S;
            q_hz += nu_h * nu_z * inv_S;
            q_hh += nu_h * nu_h * inv_S;
            logdet += log(S);
            double G = (P * c_cur) * inv_S;
            m_z += G * nu_z; m_h += G * nu_h;
            P = (P * r_cur) * inv_S;
        }
        double quad_prof = q_zz - (q_hz * q_hz) / q_hh;
        double ll_joint = -0.5 * (quad_prof + logdet + static_cast<double>(nx + ny) * LOG_TWO_PI);
        ll_out[static_cast<size_t>(b) * n_lags + il] = ll_joint - ll_x_only;
    }
}

// ============================================================================
// CUDA KERNEL 1D (): Optical RTS Smoother + O(N_ir) Conditional Markov-Bridge Profiler
//   Step 1: k_rts_prepare_stars computes (m_sm, P_sm, J, ll_null, s_null) for all B stars (1 thread/star)
//   Step 2: k_rts_profile_lags launches B blocks x 256 threads (1 thread per lag!)
//           loading (tx, m_sm, P_sm, J, tnw, y, vy) into shared memory when nx <= 1200!
// ============================================================================
__global__ void k_rts_prepare_stars(
    const double* __restrict__ tx_all, const double* __restrict__ x_all, const double* __restrict__ vx_all, int nx,
    const double* __restrict__ y_all, const double* __restrict__ vy_all, int ny,
    int B, const double* __restrict__ sig2_arr, const double* __restrict__ tau_arr,
    double* __restrict__ m_sm_all, double* __restrict__ P_sm_all, double* __restrict__ J_all,
    double* __restrict__ work_buf, // 4 * B * nx doubles: m_pred, P_pred, m_filt, P_filt
    double* __restrict__ ll_null_out, double* __restrict__ s_null_out) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    size_t off = static_cast<size_t>(b) * nx;
    const double* tx = tx_all + off;
    const double* x  = x_all  + off;
    const double* vx = vx_all + off;
    double* m_sm = m_sm_all + off;
    double* P_sm = P_sm_all + off;
    double* J    = J_all    + off;
    double* m_pred = work_buf + (static_cast<size_t>(b) * 4 + 0) * nx;
    double* P_pred = work_buf + (static_cast<size_t>(b) * 4 + 1) * nx;
    double* m_filt = work_buf + (static_cast<size_t>(b) * 4 + 2) * nx;
    double* P_filt = work_buf + (static_cast<size_t>(b) * 4 + 3) * nx;

    double sig2 = sig2_arr[b];
    double inv_tau = 1.0 / tau_arr[b];

    double m = 0.0, P = sig2;
    for (int k = 0; k < nx; ++k) {
        if (k > 0) {
            double phi = exp(-(tx[k] - tx[k - 1]) * inv_tau);
            m *= phi;
            P = sig2 + phi * phi * (P - sig2);
        }
        m_pred[k] = m; P_pred[k] = P;
        double S = P + vx[k];
        double inv_S = 1.0 / S;
        m = m + (P * inv_S) * (x[k] - m);
        P = (P * vx[k]) * inv_S;
        m_filt[k] = m; P_filt[k] = P;
    }
    m_sm[nx - 1] = m_filt[nx - 1];
    P_sm[nx - 1] = P_filt[nx - 1];
    J[nx - 1] = 0.0;
    for (int k = nx - 2; k >= 0; --k) {
        double phi = exp(-(tx[k + 1] - tx[k]) * inv_tau);
        double Jk = phi * P_filt[k] / P_pred[k + 1];
        J[k] = Jk;
        m_sm[k] = m_filt[k] + Jk * (m_sm[k + 1] - m_pred[k + 1]);
        P_sm[k] = P_filt[k] + Jk * Jk * (P_sm[k + 1] - P_pred[k + 1]);
    }

    // Null likelihood (beta = 0)
    const double* y  = y_all  + static_cast<size_t>(b) * ny;
    const double* vy = vy_all + static_cast<size_t>(b) * ny;
    auto eval_null = [&](double log_s) -> double {
        double s2 = exp(2.0 * log_s);
        double q_zz = 0.0, q_hz = 0.0, q_hh = 0.0, logdet = 0.0;
        for (int j = 0; j < ny; ++j) {
            double S = vy[j] + s2;
            double inv_S = 1.0 / S;
            q_zz += y[j] * y[j] * inv_S;
            q_hz += y[j] * inv_S;
            q_hh += inv_S;
            logdet += log(S);
        }
        double quad = q_zz - (q_hz * q_hz) / q_hh;
        return -0.5 * (quad + logdet + static_cast<double>(ny) * LOG_TWO_PI);
    };
    double lo = log(0.005), hi = log(2.5);
    double best_ls = log(0.2), best_ll = -1e30;
    for (int k = 0; k < 20; ++k) {
        double ls = log(0.01) + (log(1.5) - log(0.01)) * (k / 19.0);
        double ll = eval_null(ls);
        if (ll > best_ll) { best_ll = ll; best_ls = ls; }
    }
    double a = fmax(lo, best_ls - 0.35), bb = fmin(hi, best_ls + 0.35);
    constexpr double GR = 0.6180339887498949;
    double c = bb - GR * (bb - a), d = a + GR * (bb - a);
    double fc = eval_null(c), fd = eval_null(d);
    for (int it = 0; it < 28; ++it) {
        if (fc > fd) { bb = d; d = c; fd = fc; c = bb - GR * (bb - a); fc = eval_null(c); }
        else { a = c; c = d; fc = fd; d = a + GR * (bb - a); fd = eval_null(d); }
    }
    double ls_opt = 0.5 * (a + bb);
    double ll_opt = eval_null(ls_opt);
    if (ll_opt > best_ll) { best_ll = ll_opt; best_ls = ls_opt; }
    ll_null_out[b] = best_ll;
    s_null_out[b] = exp(best_ls);
}

__device__ __forceinline__ double dev_rts_eval_bs(
    const double* y, const double* vy, const double* mu,
    const double* V, const double* alpha, const double* Q,
    int ny, double beta, double s_jit) {
    double b2 = beta * beta;
    double s2 = s_jit * s_jit;
    double m_z = 0.0, m_h = 0.0, P = V[0];
    double q_zz = 0.0, q_hz = 0.0, q_hh = 0.0, logdet = 0.0;
    for (int j = 0; j < ny; ++j) {
        if (j > 0) {
            double aj = alpha[j];
            m_z *= aj; m_h *= aj;
            P = aj * aj * P + Q[j];
        }
        double z_cur = y[j] - beta * mu[j];
        double nu_z = z_cur - beta * m_z;
        double nu_h = 1.0 - beta * m_h;
        double r_cur = vy[j] + s2;
        double S = b2 * P + r_cur;
        double inv_S = 1.0 / S;
        q_zz += nu_z * nu_z * inv_S;
        q_hz += nu_h * nu_z * inv_S;
        q_hh += nu_h * nu_h * inv_S;
        logdet += log(S);
        double G = (P * beta) * inv_S;
        m_z += G * nu_z; m_h += G * nu_h;
        P = (P * r_cur) * inv_S;
    }
    double quad = q_zz - (q_hz * q_hz) / q_hh;
    return -0.5 * (quad + logdet + static_cast<double>(ny) * LOG_TWO_PI);
}

__global__ void k_rts_profile_lags(
    const double* __restrict__ tx_all, const double* __restrict__ m_sm_all,
    const double* __restrict__ P_sm_all, const double* __restrict__ J_all, int nx,
    const double* __restrict__ tnw_all, const double* __restrict__ y_all,
    const double* __restrict__ vy_all, int ny,
    const double* __restrict__ sig2_arr, const double* __restrict__ tau_arr,
    const double* __restrict__ ll_null_arr, const double* __restrict__ s_null_arr,
    const double* __restrict__ lag_grid, int n_lags, int beta_nonneg, int use_smem,
    double* __restrict__ ll_out, double* __restrict__ beta_out, double* __restrict__ fcov_out) {
    extern __shared__ double smem[];
    int b = blockIdx.x;
    size_t off_x = static_cast<size_t>(b) * nx;
    size_t off_y = static_cast<size_t>(b) * ny;

    const double* tx = tx_all + off_x;
    const double* m_sm = m_sm_all + off_x;
    const double* P_sm = P_sm_all + off_x;
    const double* J = J_all + off_x;
    const double* tnw = tnw_all + off_y;
    const double* y = y_all + off_y;
    const double* vy = vy_all + off_y;

    if (use_smem) {
        double* s_tx   = smem;
        double* s_msm  = s_tx + nx;
        double* s_Psm  = s_msm + nx;
        double* s_J    = s_Psm + nx;
        double* s_tnw  = s_J + nx;
        double* s_y    = s_tnw + ny;
        double* s_vy   = s_y + ny;
        for (int k = threadIdx.x; k < nx; k += blockDim.x) {
            s_tx[k] = tx[k]; s_msm[k] = m_sm[k]; s_Psm[k] = P_sm[k]; s_J[k] = J[k];
        }
        for (int k = threadIdx.x; k < ny; k += blockDim.x) {
            s_tnw[k] = tnw[k]; s_y[k] = y[k]; s_vy[k] = vy[k];
        }
        __syncthreads();
        tx = s_tx; m_sm = s_msm; P_sm = s_Psm; J = s_J;
        tnw = s_tnw; y = s_y; vy = s_vy;
    }

    double sig2 = sig2_arr[b];
    double inv_tau = 1.0 / tau_arr[b];
    double ll_null = ll_null_arr[b];
    double s_null = s_null_arr[b];

    // Supports ny <= 256 in fast thread-local arrays (covers  N_ir=15..256!)
    constexpr int MAX_NY = 256;
    double mu[MAX_NY], V[MAX_NY], alpha[MAX_NY], Q[MAX_NY];
    if (ny > MAX_NY) return;

    for (int il = threadIdx.x; il < n_lags; il += blockDim.x) {
        double lag = lag_grid[il];
        int prev_k = -2;
        double prev_t = 0.0, prev_aL = 0.0, prev_aR = 0.0;
        int k_ptr = -1;
        double fcov_sum = 0.0;

        for (int j = 0; j < ny; ++j) {
            double ts = tnw[j] - lag;
            while (k_ptr + 1 < nx && tx[k_ptr + 1] <= ts) ++k_ptr;
            int k = k_ptr;
            double aL = 0.0, aR = 0.0;
            if (k < 0) {
                double phiR = exp(-(tx[0] - ts) * inv_tau);
                aR = phiR;
                mu[j] = phiR * m_sm[0];
                V[j] = phiR * phiR * P_sm[0] + sig2 * (1.0 - phiR * phiR);
            } else if (k >= nx - 1) {
                double phiL = exp(-(ts - tx[nx - 1]) * inv_tau);
                aL = phiL;
                mu[j] = phiL * m_sm[nx - 1];
                V[j] = phiL * phiL * P_sm[nx - 1] + sig2 * (1.0 - phiL * phiL);
            } else {
                double phiL = exp(-(ts - tx[k]) * inv_tau);
                double phiR = exp(-(tx[k + 1] - ts) * inv_tau);
                double phi = phiL * phiR;
                double denom = 1.0 - phi * phi;
                double v_br = 0.0;
                if (denom < 1e-14) { aL = 1.0; aR = 0.0; v_br = 0.0; }
                else {
                    double inv_d = 1.0 / denom;
                    aL = phiL * (1.0 - phiR * phiR) * inv_d;
                    aR = phiR * (1.0 - phiL * phiL) * inv_d;
                    v_br = sig2 * (1.0 - phiL * phiL) * (1.0 - phiR * phiR) * inv_d;
                }
                mu[j] = aL * m_sm[k] + aR * m_sm[k + 1];
                V[j] = aL * aL * P_sm[k] + aR * aR * P_sm[k + 1]
                       + 2.0 * aL * aR * J[k] * P_sm[k + 1] + v_br;
            }
            double v_clamped = fmax(V[j], 1e-6);
            double fj = 1.0 - v_clamped / sig2;
            fcov_sum += fmin(1.0, fmax(0.0, fj));

            if (j == 0) {
                alpha[0] = 0.0; Q[0] = v_clamped; V[0] = v_clamped;
            } else {
                double cov = 0.0;
                if (prev_k == k) {
                    if (k < 0) {
                        double phi_ab = exp(-(ts - prev_t) * inv_tau);
                        double phi_b0 = exp(-(tx[0] - ts) * inv_tau);
                        cov = prev_aR * aR * P_sm[0] + sig2 * phi_ab * (1.0 - phi_b0 * phi_b0);
                    } else if (k >= nx - 1) {
                        double phi_ab = exp(-(ts - prev_t) * inv_tau);
                        double phi_na = exp(-(prev_t - tx[nx - 1]) * inv_tau);
                        cov = prev_aL * aL * P_sm[nx - 1] + sig2 * phi_ab * (1.0 - phi_na * phi_na);
                    } else {
                        double phi_ka = exp(-(prev_t - tx[k]) * inv_tau);
                        double phi_ab = exp(-(ts - prev_t) * inv_tau);
                        double phi_bk1 = exp(-(tx[k + 1] - ts) * inv_tau);
                        double phi = exp(-(tx[k + 1] - tx[k]) * inv_tau);
                        double denom = 1.0 - phi * phi;
                        double v_br_ab = (denom >= 1e-14)
                            ? sig2 * (1.0 - phi_ka * phi_ka) * phi_ab * (1.0 - phi_bk1 * phi_bk1) / denom : 0.0;
                        cov = prev_aL * aL * P_sm[k]
                              + (prev_aL * aR + prev_aR * aL) * J[k] * P_sm[k + 1]
                              + prev_aR * aR * P_sm[k + 1] + v_br_ab;
                    }
                } else {
                    double left_fac = (prev_k < 0) ? prev_aR : (prev_aL * J[prev_k] + prev_aR);
                    int r_start = (prev_k < 0) ? 0 : (prev_k + 1);
                    int r_end = (k < nx - 1) ? k : (nx - 1);
                    double R_prod = 1.0;
                    for (int r = r_start; r < r_end; ++r) R_prod *= J[r];
                    double right_val = (k >= nx - 1) ? (aL * P_sm[nx - 1])
                                                     : (aL * P_sm[k] + aR * J[k] * P_sm[k + 1]);
                    cov = left_fac * R_prod * right_val;
                }
                double aj = cov / fmax(V[j - 1], 1e-30);
                alpha[j] = aj;
                V[j] = v_clamped;
                Q[j] = fmax(0.0, v_clamped - aj * cov);
            }
            prev_k = k; prev_t = ts; prev_aL = aL; prev_aR = aR;
        }

        // Grid search + 2D coordinate/diagonal pattern refinement for (beta, log_s)
        double b_lo = beta_nonneg ? 0.0 : -2.5;
        double b_hi = 2.5;
        double ls_lo = log(0.005), ls_hi = log(2.5);
        const double b_grid_pos[6] = {0.0, 0.25, 0.55, 0.85, 1.2, 1.6};
        const double b_grid_any[5] = {-1.3, -0.7, 0.0, 0.7, 1.3};
        const double s_grid[4] = {0.05, 0.2, 0.5, 0.95};
        double cur_ll = ll_null, cur_b = 0.0, cur_ls = log(fmax(s_null, 0.01));
        int nb = beta_nonneg ? 6 : 5;
        const double* bg = beta_nonneg ? b_grid_pos : b_grid_any;
        for (int ib = 0; ib < nb; ++ib) {
            for (int is = 0; is < 4; ++is) {
                double ll = dev_rts_eval_bs(y, vy, mu, V, alpha, Q, ny, bg[ib], s_grid[is]);
                if (ll > cur_ll) { cur_ll = ll; cur_b = bg[ib]; cur_ls = log(s_grid[is]); }
            }
        }
        double db = 0.20, dls = 0.35;
        for (int it = 0; it < 22; ++it) {
            bool improved = false;
            double bp = fmin(b_hi, cur_b + db), bm = fmax(b_lo, cur_b - db);
            double s_cur = exp(cur_ls);
            double lp = (bp != cur_b) ? dev_rts_eval_bs(y, vy, mu, V, alpha, Q, ny, bp, s_cur) : -1e30;
            double lm = (bm != cur_b) ? dev_rts_eval_bs(y, vy, mu, V, alpha, Q, ny, bm, s_cur) : -1e30;
            if (lp > cur_ll && lp >= lm) { cur_b = bp; cur_ll = lp; improved = true; }
            else if (lm > cur_ll) { cur_b = bm; cur_ll = lm; improved = true; }

            double lsp = fmin(ls_hi, cur_ls + dls), lsm = fmax(ls_lo, cur_ls - dls);
            double llp = (lsp != cur_ls) ? dev_rts_eval_bs(y, vy, mu, V, alpha, Q, ny, cur_b, exp(lsp)) : -1e30;
            double llm = (lsm != cur_ls) ? dev_rts_eval_bs(y, vy, mu, V, alpha, Q, ny, cur_b, exp(lsm)) : -1e30;
            if (llp > cur_ll && llp >= llm) { cur_ls = lsp; cur_ll = llp; improved = true; }
            else if (llm > cur_ll) { cur_ls = lsm; cur_ll = llm; improved = true; }

            if (!improved) {
                const double dirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
                for (int d = 0; d < 4; ++d) {
                    double tb = fmin(b_hi, fmax(b_lo, cur_b + dirs[d][0] * db));
                    double tls = fmin(ls_hi, fmax(ls_lo, cur_ls + dirs[d][1] * dls));
                    double tll = dev_rts_eval_bs(y, vy, mu, V, alpha, Q, ny, tb, exp(tls));
                    if (tll > cur_ll) { cur_b = tb; cur_ls = tls; cur_ll = tll; improved = true; break; }
                }
            }
            if (!improved) {
                db *= 0.45; dls *= 0.45;
                if (db < 1e-6 && dls < 1e-6) break;
            }
        }
        size_t oidx = static_cast<size_t>(b) * n_lags + il;
        ll_out[oidx] = (ll_null >= cur_ll) ? ll_null : cur_ll;
        beta_out[oidx] = (ll_null >= cur_ll) ? 0.0 : cur_b;
        fcov_out[oidx] = fcov_sum / static_cast<double>(ny);
    }
}

// ============================================================================
// CUDA KERNEL 2A: Batched FP64 Markley+Danby Kepler Solver
// ============================================================================
__global__ void k_kepler_solve_fp64(
    const double* __restrict__ M_arr, const double* __restrict__ e_arr,
    int N, int n_iter, double* __restrict__ E_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        E_out[i] = solve_kepler_markley_danby_d(M_arr[i], e_arr[i], n_iter);
    }
}

// ============================================================================
// CUDA KERNEL 2B: Batched VarPro Joint (z_P, z_T0, K1, gamma_s) RV Refitter
//   1 thread per star (supports up to 64 epochs & 4 surveys per star in registers!)
// ============================================================================
__global__ void k_kepler_rv_varpro_refit(
    int n_stars,
    const int* __restrict__ offsets,
    const double* __restrict__ mjds,
    const double* __restrict__ vrs,
    const double* __restrict__ errs,
    const int* __restrict__ surv_idx,
    const int* __restrict__ n_surv_arr,
    const double* __restrict__ P0_arr,
    const double* __restrict__ sP_arr,
    const double* __restrict__ t0_arr,
    const double* __restrict__ st0_arr,
    const double* __restrict__ ecc_arr,
    const double* __restrict__ om_rad_arr,
    double* __restrict__ K1_signed_out,
    double* __restrict__ K1_err_out,
    double* __restrict__ chi2_tot_out,
    double* __restrict__ chi2_rv_out,
    double* __restrict__ dP_sigma_out,
    double* __restrict__ dt0_sigma_out) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_stars) return;

    constexpr int MAX_SURV = 4;
    constexpr int MAX_EP = 64;
    int i0 = offsets[b];
    int i1 = offsets[b + 1];
    int na = i1 - i0;
    if (na <= 0 || na > MAX_EP) return;
    int ms = n_surv_arr[b];
    if (ms > MAX_SURV) ms = MAX_SURV;

    double P0 = P0_arr[b];
    double sP = fmax(sP_arr[b], 1e-6 * P0);
    double t0_0 = t0_arr[b];
    double st0 = fmax(st0_arr[b], 1e-4);
    double ecc = ecc_arr[b];
    double om = om_rad_arr[b];
    double s_om, c_om;
    sincos(om, &s_om, &c_om);
    double c1 = (1.0 - ecc * ecc) * c_om;
    double c2 = sqrt(fmax(1e-12, 1.0 - ecc * ecc)) * s_om;

    // Load star epochs into registers/local memory once
    double l_mjd[MAX_EP], l_vr[MAX_EP], l_inve[MAX_EP], l_w[MAX_EP];
    int l_s[MAX_EP];
    double W_s[MAX_SURV] = {0.0}, vbar_s[MAX_SURV] = {0.0};
    for (int k = 0; k < na; ++k) {
        int i = i0 + k;
        l_mjd[k] = mjds[i];
        l_vr[k] = vrs[i];
        double ie = 1.0 / errs[i];
        l_inve[k] = ie;
        double w = ie * ie;
        l_w[k] = w;
        int s = surv_idx[i];
        l_s[k] = s;
        W_s[s] += w;
        vbar_s[s] += w * l_vr[k];
    }
    for (int s = 0; s < ms; ++s) {
        if (W_s[s] > 0.0) vbar_s[s] /= W_s[s];
    }

    auto eval_varpro = [&](double zP, double zt0, double& K1_hat, double& chi2_rv, double gam_hat[MAX_SURV]) -> double {
        double P_try = fmax(0.5, P0 + zP * sP);
        double inv_P = 1.0 / P_try;
        double t0_try = t0_0 + zt0 * st0;
        double ubar_s[MAX_SURV] = {0.0};
        double u_arr[MAX_EP];
        for (int k = 0; k < na; ++k) {
            double M = TWO_PI * ((l_mjd[k] - t0_try) * inv_P);
            double E = solve_kepler_markley_danby_d(M, ecc, 2);
            double sE, cE;
            sincos(E, &sE, &cE);
            double uk = (c1 * cE - c2 * sE) / fmax(1.0 - ecc * cE, 1e-12);
            u_arr[k] = uk;
            ubar_s[l_s[k]] += l_w[k] * uk;
        }
        for (int s = 0; s < ms; ++s) {
            if (W_s[s] > 0.0) ubar_s[s] /= W_s[s];
        }
        double num = 0.0, den = 0.0;
        for (int k = 0; k < na; ++k) {
            int s = l_s[k];
            double du = u_arr[k] - ubar_s[s];
            double dv = l_vr[k] - vbar_s[s];
            num += l_w[k] * du * dv;
            den += l_w[k] * du * du;
        }
        K1_hat = (den > 1e-18) ? fmin(500.0, fmax(-500.0, num / den)) : 0.0;
        for (int s = 0; s < ms; ++s)
            gam_hat[s] = fmin(2000.0, fmax(-2000.0, vbar_s[s] - K1_hat * ubar_s[s]));
        chi2_rv = 0.0;
        for (int k = 0; k < na; ++k) {
            double r = (l_vr[k] - gam_hat[l_s[k]] - K1_hat * u_arr[k]) * l_inve[k];
            chi2_rv += r * r;
        }
        return chi2_rv + zP * zP + zt0 * zt0;
    };

    // 7x7 coarse grid
    double best1_c = 1e30, best1_zP = 0.0, best1_zt0 = 0.0;
    double best2_c = 1e30, best2_zP = 0.0, best2_zt0 = 0.0;
    double K1_t = 0.0, crv_t = 0.0, g_t[MAX_SURV];
    for (int ip = 0; ip < 7; ++ip) {
        double zP = -3.0 + ip * 1.0;
        for (int it = 0; it < 7; ++it) {
            double zt0 = -3.0 + it * 1.0;
            double ct = eval_varpro(zP, zt0, K1_t, crv_t, g_t);
            if (ct < best1_c) {
                best2_c = best1_c; best2_zP = best1_zP; best2_zt0 = best1_zt0;
                best1_c = ct; best1_zP = zP; best1_zt0 = zt0;
            } else if (ct < best2_c) {
                best2_c = ct; best2_zP = zP; best2_zt0 = zt0;
            }
        }
    }

    auto refine_lm = [&](double zP_i, double zt0_i,
                         double& zP_o, double& zt0_o, double& K1_o,
                         double& ct_o, double& crv_o, double gam_o[MAX_SURV]) {
        double zP = zP_i, zt0 = zt0_i, K1 = 0.0, crv = 0.0;
        double c_tot = eval_varpro(zP, zt0, K1, crv, gam_o);
        double lam = 1e-2;
        for (int iter = 0; iter < 30; ++iter) {
            double P_try = fmax(0.5, P0 + zP * sP);
            double inv_P = 1.0 / P_try;
            double t0_try = t0_0 + zt0 * st0;
            double u_m[MAX_SURV] = {0.0}, up_m[MAX_SURV] = {0.0}, ut_m[MAX_SURV] = {0.0};
            double u_p[MAX_EP], up_p[MAX_EP], ut_p[MAX_EP];
            for (int k = 0; k < na; ++k) {
                double dt = l_mjd[k] - t0_try;
                double M = TWO_PI * (dt * inv_P);
                double E = solve_kepler_markley_danby_d(M, ecc, 2);
                double sE, cE;
                sincos(E, &sE, &cE);
                double inv_om = 1.0 / fmax(1.0 - ecc * cE, 1e-12);
                double uk = (c1 * cE - c2 * sE) * inv_om;
                double du_dM = (-c1 * sE - c2 * (cE - ecc)) * (inv_om * inv_om * inv_om);
                double dM_dzP = (P0 + zP * sP > 0.5) ? (-TWO_PI * dt * inv_P * inv_P * sP) : 0.0;
                double dM_dzt0 = -TWO_PI * inv_P * st0;
                double dup = du_dM * dM_dzP, dut = du_dM * dM_dzt0;
                u_p[k] = uk; up_p[k] = dup; ut_p[k] = dut;
                int s = l_s[k];
                u_m[s] += l_w[k] * uk; up_m[s] += l_w[k] * dup; ut_m[s] += l_w[k] * dut;
            }
            for (int s = 0; s < ms; ++s) {
                if (W_s[s] > 0.0) { u_m[s] /= W_s[s]; up_m[s] /= W_s[s]; ut_m[s] /= W_s[s]; }
            }
            double uu = 0.0, u_up = 0.0, u_ut = 0.0;
            for (int k = 0; k < na; ++k) {
                int s = l_s[k];
                double uc = u_p[k] - u_m[s], upc = up_p[k] - up_m[s], utc = ut_p[k] - ut_m[s];
                uu += l_w[k] * uc * uc; u_up += l_w[k] * uc * upc; u_ut += l_w[k] * uc * utc;
            }
            double inv_uu = (uu > 1e-18) ? (1.0 / uu) : 0.0;
            double h00 = 1.0, h01 = 0.0, h11 = 1.0, g0 = zP, g1 = zt0;
            for (int k = 0; k < na; ++k) {
                int s = l_s[k];
                double uc = u_p[k] - u_m[s], upc = up_p[k] - up_m[s], utc = ut_p[k] - ut_m[s];
                double j0 = -K1 * (upc - uc * (u_up * inv_uu)) * l_inve[k];
                double j1 = -K1 * (utc - uc * (u_ut * inv_uu)) * l_inve[k];
                double ri = (l_vr[k] - gam_o[s] - K1 * u_p[k]) * l_inve[k];
                h00 += j0 * j0; h01 += j0 * j1; h11 += j1 * j1;
                g0 += j0 * ri; g1 += j1 * ri;
            }
            double d00 = h00 + lam * (h00 + 1e-6), d11 = h11 + lam * (h11 + 1e-6);
            bool fix0 = ((zP <= -3.0 + 1e-12 && g0 > 0.0) || (zP >= 3.0 - 1e-12 && g0 < 0.0));
            bool fix1 = ((zt0 <= -3.0 + 1e-12 && g1 > 0.0) || (zt0 >= 3.0 - 1e-12 && g1 < 0.0));
            double dzP = 0.0, dzt0 = 0.0;
            if (fix0 && fix1) {
                break;
            } else if (fix0) {
                dzt0 = -g1 / d11;
            } else if (fix1) {
                dzP = -g0 / d00;
            } else {
                double det = d00 * d11 - h01 * h01;
                if (det < 1e-24) { lam *= 10.0; continue; }
                dzP = -(d11 * g0 - h01 * g1) / det;
                dzt0 = -(-h01 * g0 + d00 * g1) / det;
            }
            double nzP = fmin(3.0, fmax(-3.0, zP + dzP));
            double nzt0 = fmin(3.0, fmax(-3.0, zt0 + dzt0));
            double nK1 = 0.0, ncrv = 0.0, ngam[MAX_SURV];
            double nc = eval_varpro(nzP, nzt0, nK1, ncrv, ngam);
            if (nc < c_tot) {
                double step = fabs(nzP - zP) + fabs(nzt0 - zt0);
                zP = nzP; zt0 = nzt0; K1 = nK1; crv = ncrv; c_tot = nc;
                for (int s = 0; s < ms; ++s) gam_o[s] = ngam[s];
                lam = fmax(lam * 0.3, 1e-7);
                if (step < 1e-9) break;
            } else {
                lam = fmin(lam * 5.0, 1e8);
                if (lam >= 1e7) break;
            }
        }
        zP_o = zP; zt0_o = zt0; K1_o = K1; ct_o = c_tot; crv_o = crv;
    };

    double zP_b = 0.0, zt0_b = 0.0, K1_b = 0.0, ct_b = 1e30, crv_b = 1e30, gam_b[MAX_SURV];
    refine_lm(best1_zP, best1_zt0, zP_b, zt0_b, K1_b, ct_b, crv_b, gam_b);
    if (best2_c < 1e29) {
        double zP2, zt02, K12, ct2, crv2, gam2[MAX_SURV];
        refine_lm(best2_zP, best2_zt0, zP2, zt02, K12, ct2, crv2, gam2);
        if (ct2 < ct_b) { zP_b = zP2; zt0_b = zt02; K1_b = K12; ct_b = ct2; crv_b = crv2; }
    }

    // Exact (3+ms)x(3+ms) Fisher covariance
    int dim = 3 + ms;
    double A[7][7] = {{0.0}};
    A[0][0] = 1.0; A[1][1] = 1.0;
    double P_opt = fmax(0.5, P0 + zP_b * sP), inv_P = 1.0 / P_opt;
    double t0_opt = t0_0 + zt0_b * st0;
    for (int k = 0; k < na; ++k) {
        double dt = l_mjd[k] - t0_opt;
        double M = TWO_PI * (dt * inv_P);
        double E = solve_kepler_markley_danby_d(M, ecc, 2);
        double sE, cE;
        sincos(E, &sE, &cE);
        double inv_om = 1.0 / fmax(1.0 - ecc * cE, 1e-12);
        double uk = (c1 * cE - c2 * sE) * inv_om;
        double du_dM = (-c1 * sE - c2 * (cE - ecc)) * (inv_om * inv_om * inv_om);
        double dM_dzP = (P0 + zP_b * sP > 0.5) ? (-TWO_PI * dt * inv_P * inv_P * sP) : 0.0;
        double dM_dzt0 = -TWO_PI * inv_P * st0;
        double row[7] = {0.0};
        row[0] = -K1_b * du_dM * dM_dzP * l_inve[k];
        row[1] = -K1_b * du_dM * dM_dzt0 * l_inve[k];
        row[2] = -uk * l_inve[k];
        row[3 + l_s[k]] = -l_inve[k];
        for (int r = 0; r < dim; ++r)
            for (int c = r; c < dim; ++c)
                A[r][c] += row[r] * row[c];
    }
    for (int r = 0; r < dim; ++r) {
        for (int c = 0; c < r; ++c) A[r][c] = A[c][r];
        A[r][r] += 1e-12;
    }
    double rhs[7] = {0.0}; rhs[2] = 1.0;
    bool ok = true;
    for (int col = 0; col < dim; ++col) {
        int piv = col;
        double mv = fabs(A[col][col]);
        for (int r = col + 1; r < dim; ++r) {
            double v = fabs(A[r][col]);
            if (v > mv) { mv = v; piv = r; }
        }
        if (mv < 1e-18) { ok = false; break; }
        if (piv != col) {
            for (int c = col; c < dim; ++c) { double t = A[col][c]; A[col][c] = A[piv][c]; A[piv][c] = t; }
            double t = rhs[col]; rhs[col] = rhs[piv]; rhs[piv] = t;
        }
        double ip = 1.0 / A[col][col];
        for (int c = col; c < dim; ++c) A[col][c] *= ip;
        rhs[col] *= ip;
        for (int r = 0; r < dim; ++r) {
            if (r == col) continue;
            double f = A[r][col];
            if (f != 0.0) {
                for (int c = col; c < dim; ++c) A[r][c] -= f * A[col][c];
                rhs[r] -= f * rhs[col];
            }
        }
    }
    K1_signed_out[b] = K1_b;
    K1_err_out[b] = ok ? sqrt(fmax(1e-12, rhs[2])) : nan("");
    chi2_tot_out[b] = ct_b;
    chi2_rv_out[b] = crv_b;
    dP_sigma_out[b] = zP_b;
    dt0_sigma_out[b] = zt0_b;
}

// ============================================================================
// CUDA KERNEL 3A (): Rao-Blackwellized Wide-Binary MC Projection (FP64)
//   Shared-memory histogram accumulation [n_ag x 33] for binary & triple!
// ============================================================================
__device__ __forceinline__ double dev_qumond_gm1_d(double a_n_ms2, double y_ext, double nu_ext) {
    double yn = fmax(a_n_ms2 / A0_MOND, 1e-9);
    double inv_yn = y_ext / yn;
    double yn2_ye2 = yn * yn + y_ext * y_ext;
    double two_yn_ye = 2.0 * yn * y_ext;
    double acc = 0.0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        double mu = d_GL32_X[k];
        double w = d_GL32_W[k];
        double d = two_yn_ye * mu;
        double yt_p = fmax(sqrt(yn2_ye2 + d), 1e-12);
        double nu_p = 0.5 + sqrt(0.25 + 1.0 / yt_p);
        double f_p = nu_p + (nu_p - nu_ext) * inv_yn * mu;
        double yt_m = fmax(sqrt(fmax(yn2_ye2 - d, 0.0)), 1e-12);
        double nu_m = 0.5 + sqrt(0.25 + 1.0 / yt_m);
        double f_m = nu_m - (nu_m - nu_ext) * inv_yn * mu;
        acc += w * (f_p + f_m);
    }
    return 0.5 * acc - 1.0;
}

__device__ __forceinline__ float dev_qumond_gm1_f(float a_n_over_a0, float y_ext, float nu_ext) {
    float yn = fmaxf(a_n_over_a0, 1e-9f);
    float inv_yn = y_ext / yn;
    float yn2_ye2 = yn * yn + y_ext * y_ext;
    float two_yn_ye = 2.0f * yn * y_ext;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float mu = d_GL16_X_F[k];
        float w = d_GL16_W_F[k];
        float d = two_yn_ye * mu;
        float yt_p = fmaxf(sqrtf(yn2_ye2 + d), 1e-12f);
        float nu_p = 0.5f + sqrtf(0.25f + 1.0f / yt_p);
        float f_p = nu_p + (nu_p - nu_ext) * inv_yn * mu;
        float yt_m = fmaxf(sqrtf(fmaxf(yn2_ye2 - d, 0.0f)), 1e-12f);
        float nu_m = 0.5f + sqrtf(0.25f + 1.0f / yt_m);
        float f_m = nu_m - (nu_m - nu_ext) * inv_yn * mu;
        acc += w * (f_p + f_m);
    }
    return 0.5f * acc - 1.0f;
}

__global__ void k_wb_mc_hist_fp64(
    int n_pairs,
    const double* __restrict__ s_kau, const double* __restrict__ m_tot,
    const double* __restrict__ sra, const double* __restrict__ sdec,
    const double* __restrict__ rho, const double* __restrict__ splx,
    const double* __restrict__ ag_arr, int n_ag,
    double alpha_e, double alpha_e_slope, double beta_a,
    double triple_kick_scale, double triple_mass_boost,
    double mass_scatter_frac, double y_ext, double nu_ext,
    int n_rep, uint64_t seed,
    double* __restrict__ g_hist_bin, double* __restrict__ g_hist_trip) {
    extern __shared__ double smem[];
    constexpr int NBINS = 33;
    int hsz = n_ag * NBINS;
    double* s_bin = smem;
    double* s_trip = smem + hsz;

    for (int i = threadIdx.x; i < hsz; i += blockDim.x) {
        s_bin[i] = 0.0;
        s_trip[i] = 0.0;
    }
    __syncthreads();

    uint64_t n_tot = static_cast<uint64_t>(n_pairs) * static_cast<uint64_t>(n_rep);
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    bool has_beta = (fabs(beta_a - 1.0) >= 1e-6);

    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n_tot; idx += stride) {
        int p = static_cast<int>(idx / static_cast<uint64_t>(n_rep));
        double sp = s_kau[p], mp = m_tot[p];
        double sra_p = sra[p], sdec_p = sdec[p];
        double rho_p = fmin(0.98, fmax(-0.98, rho[p]));
        double rho_c = sqrt(1.0 - rho_p * rho_p);
        double splx_p = splx[p];
        double inv_vc_est = 1.0 / (V_CIRC_1KAU_1MSUN * sqrt(mp / sp));
        double ae_p = (fabs(alpha_e_slope) < 1e-9)
                          ? alpha_e
                          : fmin(2.5, fmax(0.1, alpha_e + alpha_e_slope * log10(fmax(sp, 0.1))));

        Philox4 r0 = philox4x32_10(idx, 0ULL, seed);
        Philox4 r1 = philox4x32_10(idx, 1ULL, seed);
        Philox4 r2 = philox4x32_10(idx, 2ULL, seed);
        Philox4 r3 = philox4x32_10(idx, 3ULL, seed);

        double ecc = 0.995 * pow(u32_to_unit_d(r0.v[0]), 1.0 / (ae_p + 1.0));
        double M = TWO_PI * u32_to_unit_d(r0.v[1]);
        double E = solve_kepler_markley_danby_d(M, ecc, 1);
        double sE, cE;
        sincos(E, &sE, &cE);
        double r_over_a = 1.0 - ecc * cE;
        double sq1me2 = sqrt(1.0 - ecc * ecc);
        double xo = cE - ecc, yo = sq1me2 * sE;
        double inv_ra = 1.0 / r_over_a;
        double vxo = -sE * inv_ra, vyo = sq1me2 * cE * inv_ra;

        double sw, cw, so, co;
        sincos(TWO_PI * u32_to_unit_d(r0.v[2]), &sw, &cw);
        double cos_i = 2.0 * u32_to_unit_d(r0.v[3]) - 1.0;
        sincos(TWO_PI * u32_to_unit_d(r1.v[0]), &so, &co);

        double x1 = cw * xo - sw * yo, y1 = sw * xo + cw * yo;
        double vx1 = cw * vxo - sw * vyo, vy1 = sw * vxo + cw * vyo;
        double s_over_a = fmax(hypot(x1, y1 * cos_i), 1e-6);
        double vxs = co * vx1 - so * (vy1 * cos_i);
        double vys = so * vx1 + co * (vy1 * cos_i);
        double r3d_over_s = fmax(r_over_a / s_over_a, 1.0);
        double sc = sqrt(s_over_a);
        double vxt = vxs * sc, vyt = vys * sc;
        double wt = has_beta ? pow(s_over_a, beta_a - 1.0) : 1.0;

        double z_m, z_plx, z1, z2, z_k, z_un;
        box_muller_d(r1.v[1], r1.v[2], z_m, z_plx);
        box_muller_d(r2.v[0], r2.v[1], z1, z2);
        box_muller_d(r2.v[2], r2.v[3], z_k, z_un);

        double m_bin = (mass_scatter_frac > 0.0) ? (mp * exp(mass_scatter_frac * z_m)) : mp;
        double d_fac15 = 1.0;
        if (splx_p > 0.0) {
            double df = fmax(0.5, 1.0 + splx_p * z_plx);
            d_fac15 = df * sqrt(df);
        }
        double inv_vc_df = d_fac15 * inv_vc_est;
        double ex = sra_p * z1;
        double ey = sdec_p * (rho_p * z1 + rho_c * z2);

        double r3d = sp * r3d_over_s;
        double inv_r3d2 = 1.0 / (r3d * r3d);
        double gm1_bin = dev_qumond_gm1_d(A_N_1KAU_1MSUN * m_bin * inv_r3d2, y_ext, nu_ext);
        double vc_bin = V_CIRC_1KAU_1MSUN * sqrt(m_bin / sp);
        double vxb = vxt * vc_bin, vyb = vyt * vc_bin;

        double m_trip = m_bin * (1.0 + 0.05 + (2.0 * triple_mass_boost - 0.05) * u32_to_unit_d(r1.v[3]));
        double gm1_trip = dev_qumond_gm1_d(A_N_1KAU_1MSUN * m_trip * inv_r3d2, y_ext, nu_ext);
        double vc_trip = V_CIRC_1KAU_1MSUN * sqrt(m_trip / sp);
        double vxt_tr = vxt * vc_trip, vyt_tr = vyt * vc_trip;
        double v_kick = fmin(5.0, fmax(0.03, triple_kick_scale * exp(0.85 * z_k)));
        double sk, ck;
        sincos(TWO_PI * u32_to_unit_d(r3.v[0]), &sk, &ck);
        double ex_tr = ex + v_kick * ck, ey_tr = ey + v_kick * sk;

        for (int ka = 0; ka < n_ag; ++ka) {
            double ag = ag_arr[ka];
            double sg_b = sqrt(fmax(0.2, 1.0 + ag * gm1_bin));
            double vt_b = hypot(vxb * sg_b + ex, vyb * sg_b + ey) * inv_vc_df;
            int bb = fast_vt_bin_d(vt_b);
            if (bb >= 0) atomicAdd(&s_bin[ka * NBINS + bb], wt);

            double sg_t = sqrt(fmax(0.2, 1.0 + ag * gm1_trip));
            double vt_t = hypot(vxt_tr * sg_t + ex_tr, vyt_tr * sg_t + ey_tr) * inv_vc_df;
            int bt = fast_vt_bin_d(vt_t);
            if (bt >= 0) atomicAdd(&s_trip[ka * NBINS + bt], wt);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < hsz; i += blockDim.x) {
        if (s_bin[i] != 0.0) atomicAdd(&g_hist_bin[i], s_bin[i]);
        if (s_trip[i] != 0.0) atomicAdd(&g_hist_trip[i], s_trip[i]);
    }
}

// ============================================================================
// CUDA KERNEL 3B (): Mixed FP32 Philox/Kepler/Trig (91.6 TFLOPs on L40S!)
//   + FP64 weighted shared-memory histograms & FP64 log-likelihood!
// ============================================================================
__global__ void k_wb_mc_hist_mixed(
    int n_pairs,
    const float* __restrict__ s_kau, const float* __restrict__ m_tot,
    const float* __restrict__ sra, const float* __restrict__ sdec,
    const float* __restrict__ rho, const float* __restrict__ splx,
    const float* __restrict__ ag_arr, int n_ag,
    float alpha_e, float alpha_e_slope, float beta_a,
    float triple_kick_scale, float triple_mass_boost,
    float mass_scatter_frac, float y_ext, float nu_ext,
    int n_rep, uint64_t seed,
    double* __restrict__ g_hist_bin, double* __restrict__ g_hist_trip) {
    extern __shared__ float smem_f[];
    constexpr int NBINS = 33;
    int hsz = n_ag * NBINS;
    float* s_bin = smem_f;
    float* s_trip = smem_f + hsz;

    for (int i = threadIdx.x; i < hsz; i += blockDim.x) {
        s_bin[i] = 0.0f;
        s_trip[i] = 0.0f;
    }
    __syncthreads();

    constexpr float VC1_F = 0.941874655f;
    constexpr float AN_OVER_A0_F = 49.41735833f; // 5.930083e-9 / 1.2e-10
    uint64_t n_tot = static_cast<uint64_t>(n_pairs) * static_cast<uint64_t>(n_rep);
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    bool has_beta = (fabsf(beta_a - 1.0f) >= 1e-5f);

    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n_tot; idx += stride) {
        int p = static_cast<int>(idx / static_cast<uint64_t>(n_rep));
        float sp = s_kau[p], mp = m_tot[p];
        float sra_p = sra[p], sdec_p = sdec[p];
        float rho_p = fminf(0.98f, fmaxf(-0.98f, rho[p]));
        float rho_c = sqrtf(1.0f - rho_p * rho_p);
        float splx_p = splx[p];
        float inv_vc_est = rsqrtf(mp / sp) * (1.0f / VC1_F);
        float ae_p = (fabsf(alpha_e_slope) < 1e-7f)
                         ? alpha_e
                         : fminf(2.5f, fmaxf(0.1f, alpha_e + alpha_e_slope * log10f(fmaxf(sp, 0.1f))));

        Philox4 r0 = philox4x32_10(idx, 0ULL, seed);
        Philox4 r1 = philox4x32_10(idx, 1ULL, seed);
        Philox4 r2 = philox4x32_10(idx, 2ULL, seed);
        Philox4 r3 = philox4x32_10(idx, 3ULL, seed);

        float ecc = 0.995f * __powf(u32_to_unit_f(r0.v[0]), 1.0f / (ae_p + 1.0f));
        float M = TWO_PI_F * u32_to_unit_f(r0.v[1]);
        float E = solve_kepler_markley_danby_f(M, ecc);
        float sE, cE;
        __sincosf(E, &sE, &cE);
        float r_over_a = 1.0f - ecc * cE;
        float sq1me2 = sqrtf(fmaxf(1.0f - ecc * ecc, 1e-12f));
        float xo = cE - ecc, yo = sq1me2 * sE;
        float inv_ra = 1.0f / r_over_a;
        float vxo = -sE * inv_ra, vyo = sq1me2 * cE * inv_ra;

        float sw, cw, so, co;
        __sincosf(TWO_PI_F * u32_to_unit_f(r0.v[2]), &sw, &cw);
        float cos_i = 2.0f * u32_to_unit_f(r0.v[3]) - 1.0f;
        __sincosf(TWO_PI_F * u32_to_unit_f(r1.v[0]), &so, &co);

        float x1 = cw * xo - sw * yo, y1 = sw * xo + cw * yo;
        float vx1 = cw * vxo - sw * vyo, vy1 = sw * vxo + cw * vyo;
        float y1c = y1 * cos_i;
        float s_over_a = fmaxf(sqrtf(x1 * x1 + y1c * y1c), 1e-6f);
        float vy1c = vy1 * cos_i;
        float vxs = co * vx1 - so * vy1c;
        float vys = so * vx1 + co * vy1c;
        float r3d_over_s = fmaxf(r_over_a / s_over_a, 1.0f);
        float sc = sqrtf(s_over_a);
        float vxt = vxs * sc, vyt = vys * sc;
        float wt = has_beta ? __powf(s_over_a, beta_a - 1.0f) : 1.0f;

        float z_m, z_plx, z1, z2, z_k, z_un;
        box_muller_f(r1.v[1], r1.v[2], z_m, z_plx);
        box_muller_f(r2.v[0], r2.v[1], z1, z2);
        box_muller_f(r2.v[2], r2.v[3], z_k, z_un);

        float m_bin = (mass_scatter_frac > 0.0f) ? (mp * __expf(mass_scatter_frac * z_m)) : mp;
        float d_fac15 = 1.0f;
        if (splx_p > 0.0f) {
            float df = fmaxf(0.5f, 1.0f + splx_p * z_plx);
            d_fac15 = df * sqrtf(df);
        }
        float inv_vc_df = d_fac15 * inv_vc_est;
        float ex = sra_p * z1;
        float ey = sdec_p * (rho_p * z1 + rho_c * z2);

        float r3d = sp * r3d_over_s;
        float inv_r3d2 = 1.0f / (r3d * r3d);
        float gm1_bin = dev_qumond_gm1_f(AN_OVER_A0_F * m_bin * inv_r3d2, y_ext, nu_ext);
        float vc_bin = VC1_F * sqrtf(m_bin / sp);
        float vxb = vxt * vc_bin, vyb = vyt * vc_bin;

        float m_trip = m_bin * (1.0f + 0.05f + (2.0f * triple_mass_boost - 0.05f) * u32_to_unit_f(r1.v[3]));
        float gm1_trip = dev_qumond_gm1_f(AN_OVER_A0_F * m_trip * inv_r3d2, y_ext, nu_ext);
        float vc_trip = VC1_F * sqrtf(m_trip / sp);
        float vxt_tr = vxt * vc_trip, vyt_tr = vyt * vc_trip;
        float v_kick = fminf(5.0f, fmaxf(0.03f, triple_kick_scale * __expf(0.85f * z_k)));
        float sk, ck;
        __sincosf(TWO_PI_F * u32_to_unit_f(r3.v[0]), &sk, &ck);
        float ex_tr = ex + v_kick * ck, ey_tr = ey + v_kick * sk;

        for (int ka = 0; ka < n_ag; ++ka) {
            float ag = ag_arr[ka];
            float sg_b = sqrtf(fmaxf(0.2f, 1.0f + ag * gm1_bin));
            float xb = vxb * sg_b + ex, yb = vyb * sg_b + ey;
            float vt_b = sqrtf(xb * xb + yb * yb) * inv_vc_df;
            int bb = fast_vt_bin_f(vt_b);
            if (bb >= 0) atomicAdd(&s_bin[ka * NBINS + bb], wt);

            float sg_t = sqrtf(fmaxf(0.2f, 1.0f + ag * gm1_trip));
            float xt = vxt_tr * sg_t + ex_tr, yt = vyt_tr * sg_t + ey_tr;
            float vt_t = sqrtf(xt * xt + yt * yt) * inv_vc_df;
            int bt = fast_vt_bin_f(vt_t);
            if (bt >= 0) atomicAdd(&s_trip[ka * NBINS + bt], wt);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < hsz; i += blockDim.x) {
        if (s_bin[i] != 0.0f) atomicAdd(&g_hist_bin[i], static_cast<double>(s_bin[i]));
        if (s_trip[i] != 0.0f) atomicAdd(&g_hist_trip[i], static_cast<double>(s_trip[i]));
    }
}

} // namespace

// ============================================================================
// Host C API wrappers (identical signatures to CPU C++17 library!)
// ============================================================================
extern "C" {

int cuda_device_info(char* name_buf, int buf_len, int* sm_count, int* cc_major, int* cc_minor) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 0;
    if (name_buf && buf_len > 0) snprintf(name_buf, buf_len, "%s", prop.name);
    if (sm_count) *sm_count = prop.multiProcessorCount;
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    return count;
}

void drw_loglik_batch_cuda(
    const double* t, const double* x, const double* ex2,
    int B, int n, int shared_data,
    const double* sig2_arr, const double* tau_arr, const double* jit2_arr,
    double* ll_out, double* kernel_ms_out) {
    size_t d_sz = static_cast<size_t>(shared_data ? n : (B * n)) * sizeof(double);
    size_t b_sz = static_cast<size_t>(B) * sizeof(double);
    double *dt, *dx, *de, *dsig, *dtau, *djit, *dll;
    cudaMalloc(&dt, d_sz); cudaMalloc(&dx, d_sz); cudaMalloc(&de, d_sz);
    cudaMalloc(&dsig, b_sz); cudaMalloc(&dtau, b_sz); cudaMalloc(&djit, b_sz); cudaMalloc(&dll, b_sz);
    cudaMemcpy(dt, t, d_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x, d_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(de, ex2, d_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dsig, sig2_arr, b_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dtau, tau_arr, b_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(djit, jit2_arr, b_sz, cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    int threads = 256;
    int blocks = (B + threads - 1) / threads;
    cudaEventRecord(ev0);
    k_drw_loglik_batch<<<blocks, threads>>>(dt, dx, de, B, n, shared_data, dsig, dtau, djit, dll);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    if (kernel_ms_out) *kernel_ms_out = static_cast<double>(ms);

    cudaMemcpy(ll_out, dll, b_sz, cudaMemcpyDeviceToHost);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dt); cudaFree(dx); cudaFree(de); cudaFree(dsig); cudaFree(dtau); cudaFree(djit); cudaFree(dll);
}

void sho_loglik_batch_cuda(
    const double* t, const double* x, const double* ex2,
    int B, int n, int shared_data,
    const double* S0_arr, const double* w0_arr, const double* Q_arr, const double* jit2_arr,
    double* ll_out, double* kernel_ms_out) {
    size_t d_sz = static_cast<size_t>(shared_data ? n : (B * n)) * sizeof(double);
    size_t b_sz = static_cast<size_t>(B) * sizeof(double);
    double *dt, *dx, *de, *dS0, *dw0, *dQ, *djit, *dll;
    cudaMalloc(&dt, d_sz); cudaMalloc(&dx, d_sz); cudaMalloc(&de, d_sz);
    cudaMalloc(&dS0, b_sz); cudaMalloc(&dw0, b_sz); cudaMalloc(&dQ, b_sz); cudaMalloc(&djit, b_sz); cudaMalloc(&dll, b_sz);
    cudaMemcpy(dt, t, d_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x, d_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(de, ex2, d_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dS0, S0_arr, b_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dw0, w0_arr, b_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dQ, Q_arr, b_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(djit, jit2_arr, b_sz, cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    int threads = 256;
    int blocks = (B + threads - 1) / threads;
    cudaEventRecord(ev0);
    k_sho_loglik_batch<<<blocks, threads>>>(dt, dx, de, B, n, shared_data, dS0, dw0, dQ, djit, dll);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    if (kernel_ms_out) *kernel_ms_out = static_cast<double>(ms);

    cudaMemcpy(ll_out, dll, b_sz, cudaMemcpyDeviceToHost);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dt); cudaFree(dx); cudaFree(de); cudaFree(dS0); cudaFree(dw0); cudaFree(dQ); cudaFree(djit); cudaFree(dll);
}

void drw_twoband_lag_merged_batch_cuda(
    const double* tx_all, const double* x_all, const double* vx_all, int nx,
    const double* tnw_all, const double* y_all, const double* vy_all, int ny,
    int B, const double* sig2_arr, const double* tau_arr,
    const double* beta_arr, const double* s_arr,
    const double* lag_grid, int n_lags,
    double* ll_out, double* kernel_ms_out) {
    size_t x_sz = static_cast<size_t>(B) * nx * sizeof(double);
    size_t y_sz = static_cast<size_t>(B) * ny * sizeof(double);
    size_t b_sz = static_cast<size_t>(B) * sizeof(double);
    size_t l_sz = static_cast<size_t>(n_lags) * sizeof(double);
    size_t o_sz = static_cast<size_t>(B) * n_lags * sizeof(double);

    double *dtx, *dx, *dvx, *dtnw, *dy, *dvy, *dsig, *dtau, *dbeta, *ds, *dlag, *dll;
    cudaMalloc(&dtx, x_sz); cudaMalloc(&dx, x_sz); cudaMalloc(&dvx, x_sz);
    cudaMalloc(&dtnw, y_sz); cudaMalloc(&dy, y_sz); cudaMalloc(&dvy, y_sz);
    cudaMalloc(&dsig, b_sz); cudaMalloc(&dtau, b_sz); cudaMalloc(&dbeta, b_sz); cudaMalloc(&ds, b_sz);
    cudaMalloc(&dlag, l_sz); cudaMalloc(&dll, o_sz);

    cudaMemcpy(dtx, tx_all, x_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x_all, x_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dvx, vx_all, x_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dtnw, tnw_all, y_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y_all, y_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dvy, vy_all, y_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dsig, sig2_arr, b_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dtau, tau_arr, b_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dbeta, beta_arr, b_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, s_arr, b_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dlag, lag_grid, l_sz, cudaMemcpyHostToDevice);

    size_t smem_bytes = static_cast<size_t>(3 * nx + 3 * ny) * sizeof(double);
    int use_smem = (smem_bytes <= 45000) ? 1 : 0;
    if (!use_smem) smem_bytes = 0;

    int threads = (n_lags <= 256) ? 256 : 320;
    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    k_drw_twoband_lag_merged<<<B, threads, smem_bytes>>>(
        dtx, dx, dvx, nx, dtnw, dy, dvy, ny, dsig, dtau, dbeta, ds, dlag, n_lags, dll, use_smem);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    if (kernel_ms_out) *kernel_ms_out = static_cast<double>(ms);

    cudaMemcpy(ll_out, dll, o_sz, cudaMemcpyDeviceToHost);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dtx); cudaFree(dx); cudaFree(dvx); cudaFree(dtnw); cudaFree(dy); cudaFree(dvy);
    cudaFree(dsig); cudaFree(dtau); cudaFree(dbeta); cudaFree(ds); cudaFree(dlag); cudaFree(dll);
}

void drw_twoband_lag_profile_rts_batch_cuda(
    const double* tx_all, const double* x_all, const double* vx_all, int nx,
    const double* tnw_all, const double* y_all, const double* vy_all, int ny,
    int B, const double* sig2_arr, const double* tau_arr,
    const double* lag_grid, int n_lags, int beta_nonneg,
    double* ll_out, double* beta_out, double* fcov_out, double* ll_null_out,
    double* kernel_ms_out) {
    size_t x_sz = static_cast<size_t>(B) * nx * sizeof(double);
    size_t y_sz = static_cast<size_t>(B) * ny * sizeof(double);
    size_t b_sz = static_cast<size_t>(B) * sizeof(double);
    size_t l_sz = static_cast<size_t>(n_lags) * sizeof(double);
    size_t o_sz = static_cast<size_t>(B) * n_lags * sizeof(double);

    double *dtx, *dx, *dvx, *dtnw, *dy, *dvy, *dsig, *dtau, *dlag;
    double *dmsm, *dPsm, *dJ, *dwork, *dlln, *dsn, *dll, *dbeta, *dfcov;
    cudaMalloc(&dtx, x_sz); cudaMalloc(&dx, x_sz); cudaMalloc(&dvx, x_sz);
    cudaMalloc(&dtnw, y_sz); cudaMalloc(&dy, y_sz); cudaMalloc(&dvy, y_sz);
    cudaMalloc(&dsig, b_sz); cudaMalloc(&dtau, b_sz); cudaMalloc(&dlag, l_sz);
    cudaMalloc(&dmsm, x_sz); cudaMalloc(&dPsm, x_sz); cudaMalloc(&dJ, x_sz);
    cudaMalloc(&dwork, 4 * x_sz);
    cudaMalloc(&dlln, b_sz); cudaMalloc(&dsn, b_sz);
    cudaMalloc(&dll, o_sz); cudaMalloc(&dbeta, o_sz); cudaMalloc(&dfcov, o_sz);

    cudaMemcpy(dtx, tx_all, x_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x_all, x_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dvx, vx_all, x_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dtnw, tnw_all, y_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y_all, y_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dvy, vy_all, y_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dsig, sig2_arr, b_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dtau, tau_arr, b_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dlag, lag_grid, l_sz, cudaMemcpyHostToDevice);

    size_t smem_bytes = static_cast<size_t>(4 * nx + 3 * ny) * sizeof(double);
    int use_smem = (smem_bytes <= 45000) ? 1 : 0;
    if (!use_smem) smem_bytes = 0;

    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    int prep_threads = 128;
    int prep_blocks = (B + prep_threads - 1) / prep_threads;
    k_rts_prepare_stars<<<prep_blocks, prep_threads>>>(
        dtx, dx, dvx, nx, dy, dvy, ny, B, dsig, dtau, dmsm, dPsm, dJ, dwork, dlln, dsn);
    int lag_threads = (n_lags <= 256) ? 256 : 320;
    k_rts_profile_lags<<<B, lag_threads, smem_bytes>>>(
        dtx, dmsm, dPsm, dJ, nx, dtnw, dy, dvy, ny, dsig, dtau, dlln, dsn,
        dlag, n_lags, beta_nonneg, use_smem, dll, dbeta, dfcov);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    if (kernel_ms_out) *kernel_ms_out = static_cast<double>(ms);

    cudaMemcpy(ll_out, dll, o_sz, cudaMemcpyDeviceToHost);
    cudaMemcpy(beta_out, dbeta, o_sz, cudaMemcpyDeviceToHost);
    cudaMemcpy(fcov_out, dfcov, o_sz, cudaMemcpyDeviceToHost);
    cudaMemcpy(ll_null_out, dlln, b_sz, cudaMemcpyDeviceToHost);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dtx); cudaFree(dx); cudaFree(dvx); cudaFree(dtnw); cudaFree(dy); cudaFree(dvy);
    cudaFree(dsig); cudaFree(dtau); cudaFree(dlag); cudaFree(dmsm); cudaFree(dPsm); cudaFree(dJ);
    cudaFree(dwork); cudaFree(dlln); cudaFree(dsn); cudaFree(dll); cudaFree(dbeta); cudaFree(dfcov);
}

void kepler_solve_fp64_cuda(
    const double* M_arr, const double* e_arr, int N, int n_iter,
    double* E_out, double* kernel_ms_out) {
    size_t sz = static_cast<size_t>(N) * sizeof(double);
    double *dM, *de, *dE;
    cudaMalloc(&dM, sz); cudaMalloc(&de, sz); cudaMalloc(&dE, sz);
    cudaMemcpy(dM, M_arr, sz, cudaMemcpyHostToDevice);
    cudaMemcpy(de, e_arr, sz, cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaEventRecord(ev0);
    k_kepler_solve_fp64<<<blocks, threads>>>(dM, de, N, n_iter, dE);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    if (kernel_ms_out) *kernel_ms_out = static_cast<double>(ms);

    cudaMemcpy(E_out, dE, sz, cudaMemcpyDeviceToHost);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dM); cudaFree(de); cudaFree(dE);
}

void kepler_rv_varpro_refit_batch_cuda(
    int n_stars, int n_tot_ep,
    const int* offsets, const double* mjds, const double* vrs, const double* errs,
    const int* surv_idx, const int* n_surv_arr,
    const double* P0_arr, const double* sP_arr, const double* t0_arr, const double* st0_arr,
    const double* ecc_arr, const double* om_rad_arr,
    double* K1_signed_out, double* K1_err_out, double* chi2_tot_out, double* chi2_rv_out,
    double* dP_sigma_out, double* dt0_sigma_out, double* kernel_ms_out) {
    size_t s_sz = static_cast<size_t>(n_stars) * sizeof(double);
    size_t e_sz = static_cast<size_t>(n_tot_ep) * sizeof(double);
    int *doff, *dsidx, *dns;
    double *dmjd, *dvr, *derr, *dP0, *dsP, *dt0, *dst0, *decc, *dom;
    double *dK1, *dK1e, *dct, *dcrv, *ddP, *ddt0;

    cudaMalloc(&doff, (n_stars + 1) * sizeof(int));
    cudaMalloc(&dsidx, n_tot_ep * sizeof(int));
    cudaMalloc(&dns, n_stars * sizeof(int));
    cudaMalloc(&dmjd, e_sz); cudaMalloc(&dvr, e_sz); cudaMalloc(&derr, e_sz);
    cudaMalloc(&dP0, s_sz); cudaMalloc(&dsP, s_sz); cudaMalloc(&dt0, s_sz);
    cudaMalloc(&dst0, s_sz); cudaMalloc(&decc, s_sz); cudaMalloc(&dom, s_sz);
    cudaMalloc(&dK1, s_sz); cudaMalloc(&dK1e, s_sz); cudaMalloc(&dct, s_sz);
    cudaMalloc(&dcrv, s_sz); cudaMalloc(&ddP, s_sz); cudaMalloc(&ddt0, s_sz);

    cudaMemcpy(doff, offsets, (n_stars + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dsidx, surv_idx, n_tot_ep * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dns, n_surv_arr, n_stars * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dmjd, mjds, e_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dvr, vrs, e_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(derr, errs, e_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dP0, P0_arr, s_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dsP, sP_arr, s_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dt0, t0_arr, s_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dst0, st0_arr, s_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(decc, ecc_arr, s_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dom, om_rad_arr, s_sz, cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    int threads = 128;
    int blocks = (n_stars + threads - 1) / threads;
    cudaEventRecord(ev0);
    k_kepler_rv_varpro_refit<<<blocks, threads>>>(
        n_stars, doff, dmjd, dvr, derr, dsidx, dns, dP0, dsP, dt0, dst0, decc, dom,
        dK1, dK1e, dct, dcrv, ddP, ddt0);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    if (kernel_ms_out) *kernel_ms_out = static_cast<double>(ms);

    cudaMemcpy(K1_signed_out, dK1, s_sz, cudaMemcpyDeviceToHost);
    cudaMemcpy(K1_err_out, dK1e, s_sz, cudaMemcpyDeviceToHost);
    cudaMemcpy(chi2_tot_out, dct, s_sz, cudaMemcpyDeviceToHost);
    cudaMemcpy(chi2_rv_out, dcrv, s_sz, cudaMemcpyDeviceToHost);
    cudaMemcpy(dP_sigma_out, ddP, s_sz, cudaMemcpyDeviceToHost);
    cudaMemcpy(dt0_sigma_out, ddt0, s_sz, cudaMemcpyDeviceToHost);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(doff); cudaFree(dsidx); cudaFree(dns);
    cudaFree(dmjd); cudaFree(dvr); cudaFree(derr);
    cudaFree(dP0); cudaFree(dsP); cudaFree(dt0); cudaFree(dst0); cudaFree(decc); cudaFree(dom);
    cudaFree(dK1); cudaFree(dK1e); cudaFree(dct); cudaFree(dcrv); cudaFree(ddP); cudaFree(ddt0);
}

void wb_mc_2d_loglik_cuda(
    int n_pairs,
    const double* c_obs,
    const double* s_kau, const double* m_tot,
    const double* sra, const double* sdec,
    const double* rho, const double* splx,
    const double* ag_arr, int n_ag,
    const double* ft_arr, int n_ft,
    double alpha_e, double alpha_e_slope, double beta_a,
    double triple_kick_scale, double triple_mass_boost,
    double mass_scatter_frac, double g_ext_over_a0,
    int n_rep, uint64_t seed, int mixed_precision,
    double* ll_2d_out, double* hist_bin_out, double* hist_trip_out,
    double* kernel_ms_out) {
    constexpr int NBINS = 33;
    int hsz = n_ag * NBINS;
    double x_ext = g_ext_over_a0;
    double y_ext = (x_ext * x_ext) / (1.0 + x_ext);
    double nu_ext = 0.5 + sqrt(0.25 + 1.0 / fmax(y_ext, 1e-12));

    double *dhb, *dht;
    cudaMalloc(&dhb, hsz * sizeof(double));
    cudaMalloc(&dht, hsz * sizeof(double));
    cudaMemset(dhb, 0, hsz * sizeof(double));
    cudaMemset(dht, 0, hsz * sizeof(double));

    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    int threads = 256;
    int blocks = 284; // 2x 142 SMs on L40S

    if (!mixed_precision) {
        size_t p_sz = static_cast<size_t>(n_pairs) * sizeof(double);
        size_t a_sz = static_cast<size_t>(n_ag) * sizeof(double);
        double *ds, *dm, *dsra, *dsdec, *drho, *dsplx, *dag;
        cudaMalloc(&ds, p_sz); cudaMalloc(&dm, p_sz); cudaMalloc(&dsra, p_sz);
        cudaMalloc(&dsdec, p_sz); cudaMalloc(&drho, p_sz); cudaMalloc(&dsplx, p_sz); cudaMalloc(&dag, a_sz);
        cudaMemcpy(ds, s_kau, p_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(dm, m_tot, p_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(dsra, sra, p_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(dsdec, sdec, p_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(drho, rho, p_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(dsplx, splx, p_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(dag, ag_arr, a_sz, cudaMemcpyHostToDevice);

        size_t smem_bytes = static_cast<size_t>(2 * hsz) * sizeof(double);
        cudaEventRecord(ev0);
        k_wb_mc_hist_fp64<<<blocks, threads, smem_bytes>>>(
            n_pairs, ds, dm, dsra, dsdec, drho, dsplx, dag, n_ag,
            alpha_e, alpha_e_slope, beta_a, triple_kick_scale, triple_mass_boost,
            mass_scatter_frac, y_ext, nu_ext, n_rep, seed, dhb, dht);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        cudaFree(ds); cudaFree(dm); cudaFree(dsra); cudaFree(dsdec); cudaFree(drho); cudaFree(dsplx); cudaFree(dag);
    } else {
        std::vector<float> fs(n_pairs), fm(n_pairs), fsra(n_pairs), fsdec(n_pairs), frho(n_pairs), fsplx(n_pairs), fag(n_ag);
        for (int i = 0; i < n_pairs; ++i) {
            fs[i] = static_cast<float>(s_kau[i]); fm[i] = static_cast<float>(m_tot[i]);
            fsra[i] = static_cast<float>(sra[i]); fsdec[i] = static_cast<float>(sdec[i]);
            frho[i] = static_cast<float>(rho[i]); fsplx[i] = static_cast<float>(splx[i]);
        }
        for (int i = 0; i < n_ag; ++i) fag[i] = static_cast<float>(ag_arr[i]);
        size_t p_sz = static_cast<size_t>(n_pairs) * sizeof(float);
        size_t a_sz = static_cast<size_t>(n_ag) * sizeof(float);
        float *ds, *dm, *dsra, *dsdec, *drho, *dsplx, *dag;
        cudaMalloc(&ds, p_sz); cudaMalloc(&dm, p_sz); cudaMalloc(&dsra, p_sz);
        cudaMalloc(&dsdec, p_sz); cudaMalloc(&drho, p_sz); cudaMalloc(&dsplx, p_sz); cudaMalloc(&dag, a_sz);
        cudaMemcpy(ds, fs.data(), p_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(dm, fm.data(), p_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(dsra, fsra.data(), p_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(dsdec, fsdec.data(), p_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(drho, frho.data(), p_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(dsplx, fsplx.data(), p_sz, cudaMemcpyHostToDevice);
        cudaMemcpy(dag, fag.data(), a_sz, cudaMemcpyHostToDevice);

        size_t smem_bytes = static_cast<size_t>(2 * hsz) * sizeof(float);
        cudaEventRecord(ev0);
        k_wb_mc_hist_mixed<<<blocks, threads, smem_bytes>>>(
            n_pairs, ds, dm, dsra, dsdec, drho, dsplx, dag, n_ag,
            static_cast<float>(alpha_e), static_cast<float>(alpha_e_slope), static_cast<float>(beta_a),
            static_cast<float>(triple_kick_scale), static_cast<float>(triple_mass_boost),
            static_cast<float>(mass_scatter_frac), static_cast<float>(y_ext), static_cast<float>(nu_ext),
            n_rep, seed, dhb, dht);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        cudaFree(ds); cudaFree(dm); cudaFree(dsra); cudaFree(dsdec); cudaFree(drho); cudaFree(dsplx); cudaFree(dag);
    }

    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
    if (kernel_ms_out) *kernel_ms_out = static_cast<double>(ms);

    std::vector<double> H_bin(hsz), H_trip(hsz);
    cudaMemcpy(H_bin.data(), dhb, hsz * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(H_trip.data(), dht, hsz * sizeof(double), cudaMemcpyDeviceToHost);

    double n_eff_tot = static_cast<double>(n_pairs) * static_cast<double>(n_rep);
    for (int ka = 0; ka < n_ag; ++ka) {
        const double* hb = H_bin.data() + static_cast<size_t>(ka) * NBINS;
        const double* ht = H_trip.data() + static_cast<size_t>(ka) * NBINS;
        double sum_b = 0.0, sum_t = 0.0;
        for (int b = 0; b < NBINS; ++b) { sum_b += hb[b]; sum_t += ht[b]; }
        double inv_sb = (sum_b > 0.0) ? (1.0 / sum_b) : 0.0;
        double inv_st = (sum_t > 0.0) ? (1.0 / sum_t) : 0.0;
        if (hist_bin_out) for (int b = 0; b < NBINS; ++b) hist_bin_out[ka * NBINS + b] = hb[b] * inv_sb;
        if (hist_trip_out) for (int b = 0; b < NBINS; ++b) hist_trip_out[ka * NBINS + b] = ht[b] * inv_st;
        double scale_cnt = n_eff_tot / fmax(sum_b, 1e-12);
        for (int kf = 0; kf < n_ft; ++kf) {
            double ft = ft_arr[kf], om_ft = 1.0 - ft;
            double denom = (om_ft * sum_b + ft * sum_t) * scale_cnt + 0.5 * NBINS;
            double inv_denom = 1.0 / denom;
            double ll = 0.0;
            for (int b = 0; b < NBINS; ++b) {
                double p = ((om_ft * hb[b] + ft * ht[b]) * scale_cnt + 0.5) * inv_denom;
                ll += c_obs[b] * log(p);
            }
            ll_2d_out[static_cast<size_t>(ka) * n_ft + kf] = ll;
        }
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dhb); cudaFree(dht);
}

} // extern "C"
