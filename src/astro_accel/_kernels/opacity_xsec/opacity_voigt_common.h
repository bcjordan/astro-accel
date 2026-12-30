#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define OPACITY_HD __device__ __forceinline__
#define OPACITY_CONST_ARR __device__ __constant__ static const
#else
#define OPACITY_HD inline
#define OPACITY_CONST_ARR static constexpr
#endif

namespace opacity_xsec {

// Exact CODATA 2018/2022 physical constants (CGS / spectroscopic cm^-1 units)
static constexpr double PI              = 3.14159265358979323846264338327950288;
static constexpr double INV_PI          = 0.318309886183790671537767526745028724;
static constexpr double INV_SQRT_PI     = 0.564189583547756286948079451560772586;
static constexpr double C_LIGHT_CGS     = 2.99792458e10;            // cm / s
static constexpr double C2_CM_K         = 1.4387768775039338;       // hc / k_B (cm * K)
static constexpr double K_B_CGS         = 1.380649e-16;             // erg / K
static constexpr double AMU_CGS         = 1.66053906660e-24;        // g
static constexpr double T_REF_K         = 296.0;                    // K
static constexpr double P_REF_BAR       = 1.0;                      // bar

// Multipole & Chebyshev parameters (certified max rel err <= 3e-13)
static constexpr int P_ORD  = 28;
static constexpr int Q_CHEB = 26;

// Weideman (1994) N=36 rational approximation constants (r < 8, y >= 0.8 -> <= 6.5e-15)
static constexpr double WEIDEMAN_L = 5.04537849152228723e+00;
OPACITY_CONST_ARR double WEIDEMAN_A[36] = {
    5.35272058158990165e-14, -8.06053719141589932e-14, -3.24071022958582405e-13, 4.42989160255822632e-13,
    2.09794730416171249e-12, -2.11719301325380459e-12, -1.43126337348639942e-11, 6.34625860869693057e-12,
    9.93932702713548351e-11, 3.19720512292873397e-11, -6.63484660019893326e-10, -9.09223821988081502e-10,
    3.77344310101864801e-09, 1.18838872586309303e-08, -1.09622778755741176e-08, -1.13031571964266789e-07,
    -1.28948429215245728e-07, 6.74165566319548437e-07, 2.76540866565420612e-06, 1.41870584794230425e-06,
    -2.17411865654944552e-05, -8.81779714185299592e-05, -1.13966306444600475e-04, 4.62903169399872842e-04,
    3.54844470869965060e-03, 1.38982537632513659e-02, 4.10510430165768325e-02, 1.00842933718479466e-01,
    2.15016363201073896e-01, 4.07342418950334073e-01, 6.95662191897100102e-01, 1.08135803717658874e+00,
    1.54016257881536522e+00, 2.01939764361135055e+00, 2.44537849285192088e+00, 2.74074502740986015e+00,
};

// Symmetric 12-point (6-term) Gauss-Hermite nodes^2 & weights*(2/pi) (8 <= r < 15 -> <= 1.2e-14)
OPACITY_CONST_ARR double GH12_T2[6] = {
    9.87470140684812009e-02, 8.98302834569617792e-01, 2.55258980266817126e+00,
    5.19615253005446487e+00, 9.12424803753117786e+00, 1.51299597811080844e+01
};
OPACITY_CONST_ARR double GH12_W[6] = {
    3.62959364328156953e-01, 1.65834555263875610e-01, 3.28546640551334729e-02,
    2.48624886499304761e-03, 5.45817869403979007e-05, 1.69248656812236045e-07
};

// Symmetric 8-point (4-term) Gauss-Hermite nodes^2 & weights*(2/pi) (15 <= r < 300 -> <= 6.0e-15)
OPACITY_CONST_ARR double GH8_T2[4] = {
    1.45303521503317074e-01, 1.33909728812636142e+00,
    3.92696350135828753e+00, 8.58863568901203500e+00
};
OPACITY_CONST_ARR double GH8_W[4] = {
    4.20899260636334149e-01, 1.32291069357730412e-01,
    1.08721816546769844e-02, 1.27071899014843259e-04
};

// Zaghloul & Ali (2011, TOMS 916) constants for a = 0.5, N = 28 (r < 8, y < 0.8 -> <= 3.0e-14)
static constexpr double TOMS916_A = 0.5;
static constexpr int TOMS916_N = 28;
OPACITY_CONST_ARR double TOMS916_AN2[28] = {
    2.50000000000000000e-01, 1.00000000000000000e+00, 2.25000000000000000e+00, 4.00000000000000000e+00,
    6.25000000000000000e+00, 9.00000000000000000e+00, 1.22500000000000000e+01, 1.60000000000000000e+01,
    2.02500000000000000e+01, 2.50000000000000000e+01, 3.02500000000000000e+01, 3.60000000000000000e+01,
    4.22500000000000000e+01, 4.90000000000000000e+01, 5.62500000000000000e+01, 6.40000000000000000e+01,
    7.22500000000000000e+01, 8.10000000000000000e+01, 9.02500000000000000e+01, 1.00000000000000000e+02,
    1.10250000000000000e+02, 1.21000000000000000e+02, 1.32250000000000000e+02, 1.44000000000000000e+02,
    1.56250000000000000e+02, 1.69000000000000000e+02, 1.82250000000000000e+02, 1.96000000000000000e+02,
};
OPACITY_CONST_ARR double TOMS916_EXP_AN2[28] = {
    7.78800783071404878e-01, 3.67879441171442334e-01, 1.05399224561864333e-01, 1.83156388887341787e-02,
    1.93045413622770930e-03, 1.23409804086679561e-04, 4.78511739212900875e-06, 1.12535174719259116e-07,
    1.60522805518561165e-09, 1.38879438649640209e-11, 7.28772409581969219e-14, 2.31952283024356963e-16,
    4.47773244171830150e-19, 5.24288566336346390e-22, 3.72336312175051061e-25, 1.60381089054863793e-28,
    4.19009319449439736e-32, 6.63967719958073481e-36, 6.38150344806079078e-40, 3.72007597602083612e-44,
    1.31532589485746445e-48, 2.82077008846013520e-53, 3.66905961542916342e-58, 2.89464031164830029e-63,
    1.38511936992260166e-68, 4.02006021574335523e-74, 7.07669817542954913e-80, 7.55581901971196089e-86,
};

// Chebyshev nodes of the first kind on [-1, 1], Q = 26
OPACITY_CONST_ARR double CHEB_XI[26] = {
    9.98175554223317496e-01, 9.83619906947143630e-01, 9.54720866508545596e-01, 9.11899845992090063e-01,
    8.55781272301447515e-01, 7.87183480609050301e-01, 7.07106781186547462e-01, 6.16718872628543191e-01,
    5.17337814177656785e-01, 4.10412805452756935e-01, 2.97503053855202981e-01, 1.80255037813905866e-01,
    6.03784974222860635e-02, -6.03784974222859386e-02, -1.80255037813905727e-01, -2.97503053855202870e-01,
    -4.10412805452756824e-01, -5.17337814177656452e-01, -6.16718872628543080e-01, -7.07106781186547462e-01,
    -7.87183480609050079e-01, -8.55781272301447404e-01, -9.11899845992090063e-01, -9.54720866508545596e-01,
    -9.83619906947143519e-01, -9.98175554223317496e-01,
};

// Fast exact asymptotic 3-term polynomial for r^2 >= 90000 (r >= 300) -> max_rel_err <= 2e-14
OPACITY_HD double voigt_re_poly3(double x2, double y, double y2, double r2) {
    double u = 1.0 / r2;
    double u2 = u * u;
    double t1 = 0.5 * (3.0 * x2 - y2) * u2;
    double t2 = 0.75 * (5.0 * x2 * x2 - 10.0 * x2 * y2 + y2 * y2) * (u2 * u2);
    return INV_SQRT_PI * y * u * (1.0 + t1 + t2);
}

// Fast exact 4-term Gauss-Hermite for r^2 >= 225 (r >= 15) -> max_rel_err <= 6e-15
OPACITY_HD double voigt_re_gh8(double x2, double y, double y2, double r2) {
    double a = x2 - y2;
    double b2 = 4.0 * x2 * y2;
    double acc = 0.0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        double tk2 = GH8_T2[k];
        double d = a - tk2;
        acc += GH8_W[k] * (r2 + tk2) / (d * d + b2);
    }
    return y * acc;
}

// Fast exact 6-term Gauss-Hermite for r^2 >= 64 (r >= 8) -> max_rel_err <= 1.2e-14
OPACITY_HD double voigt_re_gh12(double x2, double y, double y2, double r2) {
    double a = x2 - y2;
    double b2 = 4.0 * x2 * y2;
    double acc = 0.0;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        double tk2 = GH12_T2[k];
        double d = a - tk2;
        acc += GH12_W[k] * (r2 + tk2) / (d * d + b2);
    }
    return y * acc;
}

// Exact FP64 Re[w(x + i*y)] across x in (-inf, inf), y >= 0; certified <= 3e-14
OPACITY_HD double voigt_re_wofz_exact(double x, double y) {
    x = fabs(x);
    if (y <= 0.0) {
        return exp(-(x * x));
    }
    double x2 = x * x;
    double y2 = y * y;
    double r2 = x2 + y2;

    if (r2 >= 90000.0) {
        return voigt_re_poly3(x2, y, y2, r2);
    }
    if (r2 >= 225.0) {
        return voigt_re_gh8(x2, y, y2, r2);
    }
    if (r2 >= 64.0) {
        return voigt_re_gh12(x2, y, y2, r2);
    }

    if (y >= 0.8) {
        // Weideman N=36 rational approximation: Z = (L + i*z) / (L - i*z), z = x + i*y
        // L - i*z = (L + y) - i*x ;  L + i*z = (L - y) + i*x
        double dr = WEIDEMAN_L + y;
        double di = -x;
        double inv_d2 = 1.0 / (dr * dr + di * di);
        double nr = WEIDEMAN_L - y;
        double ni = x;
        // Z = (nr + i*ni) * (dr - i*di) * inv_d2
        double zr = (nr * dr + ni * di) * inv_d2;
        double zi = (ni * dr - nr * di) * inv_d2;

        double pr = WEIDEMAN_A[0];
        double pi = 0.0;
        #pragma unroll
        for (int k = 1; k < 36; ++k) {
            double npr = pr * zr - pi * zi + WEIDEMAN_A[k];
            double npi = pr * zi + pi * zr;
            pr = npr;
            pi = npi;
        }
        // 1 / denom = (dr - i*di) * inv_d2
        double idr = dr * inv_d2;
        double idi = -di * inv_d2;
        // 1 / denom^2
        double id2r = idr * idr - idi * idi;
        double id2i = 2.0 * idr * idi;
        // Re[2 * p / denom^2 + INV_SQRT_PI / denom]
        return 2.0 * (pr * id2r - pi * id2i) + INV_SQRT_PI * idr;
    }

    // Core thin-strip: r < 8, 0 < y < 0.8 -> Zaghloul-Ali TOMS 916 recurrence
    if (x == 0.0) {
        return exp(y2) * erfc(y);
    }
    double ex2 = exp(-x2);
    double ep = exp(x);
    double eq = 1.0 / ep;
    double xy = x * y;
    double sxy = sin(xy);
    double c2xy = 1.0 - 2.0 * sxy * sxy;

    double term0;
    if (xy < 1.0e-6) {
        term0 = INV_PI * ex2 * (x2 * y * (1.0 - (xy * xy) * (1.0 / 3.0)));
    } else {
        term0 = INV_PI * ex2 * ((sxy / y) * sxy);
    }

    double pk = ex2 * ep;
    double qk = ex2 * eq;
    double two_ex2_c2xy = 2.0 * ex2 * c2xy;
    double s_acc = 0.0;
    #pragma unroll
    for (int k = 0; k < TOMS916_N; ++k) {
        double denom = TOMS916_AN2[k] + y2;
        s_acc += TOMS916_EXP_AN2[k] * (pk + qk - two_ex2_c2xy) / denom;
        pk *= ep;
        qk *= eq;
    }
    double erfcx_y = exp(y2) * erfc(y);
    return ex2 * c2xy * erfcx_y + term0 + (TOMS916_A * INV_PI * y) * s_acc;
}

}  // namespace opacity_xsec
