// teukolsky_grid_cpu.cpp — Compiled C++17 AVX2/OpenMP Kerr BHPT Solver
// Uses the exact same Carlson elliptic geodesics, symmetric spectral QL SWSH,
// Sasaki-Nakamura DOPRI5 radial solver, Darwin-anomaly quadrature, and automatic
// Double-Double (DD) replay from teukolsky_common.h, parallelized with OpenMP.
//
// Compile:
//   g++ -O3 -std=c++17 -march=native -fopenmp -shared -fPIC teukolsky_grid_cpu.cpp -o libteukolsky_cpu.so

#include <chrono>
#include <vector>
#include <cstring>
#include <omp.h>
#include "teukolsky_common.h"

struct ModeTaskCPU {
    int orbit_idx;
    int l;
    int m;
    int n_harm;
    double sym_weight;
};

extern "C" {

int cpu_kerr_geodesics_batch(
    const double* a_in, const double* p_in, const double* e_in, int N,
    double* E_out, double* Lz_out, double* Ur_out, double* Uphi_out,
    double* Gamma_out, double* Or_out, double* Ophi_out, double* psep_out,
    int n_threads, double* out_ms
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        KerrOrbit o = solve_kerr_geodesic(a_in[i], p_in[i], e_in[i]);
        E_out[i]     = o.E;
        Lz_out[i]    = o.Lz;
        Ur_out[i]    = o.Upsilon_r;
        Uphi_out[i]  = o.Upsilon_phi;
        Gamma_out[i] = o.Gamma;
        Or_out[i]    = o.Omega_r;
        Ophi_out[i]  = o.Omega_phi;
        psep_out[i]  = o.p_sep;
    }
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

int cpu_swsh_batch(
    const int* l_in, const int* m_in, const double* c_in, int N,
    double* lam_out, double* S_out, double* dS_out, double* d2S_out,
    int n_threads, double* out_ms
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        SWSHResult r = solve_swsh_m2(l_in[i], m_in[i], c_in[i]);
        lam_out[i] = r.lambda;
        S_out[i]   = r.S;
        dS_out[i]  = r.dS;
        d2S_out[i] = r.d2S;
    }
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

int cpu_teukolsky_flux_grid(
    const double* a_in, const double* p_in, const double* e_in, int n_orbits,
    int l_max, int n_max_ecc, double wronskian_thresh,
    double* Finf_out, double* Jinf_out, double* Fh_out, double* Jh_out, double* max_werr_out,
    int* out_total_modes, int* out_n_dd_replays, int n_threads, double* out_ms
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    auto t0 = std::chrono::steady_clock::now();

    std::vector<DarwinTraj> trajs(n_orbits);
    #pragma omp parallel for schedule(static)
    for (int oi = 0; oi < n_orbits; ++oi) {
        build_darwin_trajectory(a_in[oi], p_in[oi], e_in[oi], trajs[oi]);
    }

    std::vector<ModeTaskCPU> tasks;
    tasks.reserve(static_cast<size_t>(n_orbits) * 64);
    for (int oi = 0; oi < n_orbits; ++oi) {
        int n_lim = (e_in[oi] < 1e-12) ? 0 : n_max_ecc;
        for (int l = 2; l <= l_max; ++l) {
            for (int m = 0; m <= l; ++m) {
                if (m == 0) {
                    for (int n = 1; n <= n_lim; ++n) tasks.push_back({oi, l, 0, n, 2.0});
                } else {
                    for (int n = -n_lim; n <= n_lim; ++n) tasks.push_back({oi, l, m, n, 2.0});
                }
            }
        }
    }
    int n_modes = static_cast<int>(tasks.size());
    if (out_total_modes) *out_total_modes = n_modes;

    std::vector<ModeResult> res(n_modes);
    int n_replays = 0;

    #pragma omp parallel for schedule(dynamic, 16) reduction(+:n_replays)
    for (int tid = 0; tid < n_modes; ++tid) {
        ModeTaskCPU t = tasks[tid];
        const DarwinTraj& tr = trajs[t.orbit_idx];
        double omega = t.m * tr.orb.Omega_phi + t.n_harm * tr.orb.Omega_r;
        if (fabs(omega) < 1e-12) {
            res[tid] = ModeResult{};
            continue;
        }
        SWSHResult sh = solve_swsh_m2(t.l, t.m, tr.orb.a * omega);
        ModeResult r = solve_mode_fp64(tr, t.l, t.m, t.n_harm, sh);
        if (r.wronskian_err > wronskian_thresh || !std::isfinite(r.dE_inf) || !std::isfinite(r.dE_H)) {
            r = solve_mode_dd(tr, t.l, t.m, t.n_harm, sh);
            n_replays += 1;
        }
        res[tid] = r;
    }

    std::memset(Finf_out, 0, n_orbits * sizeof(double));
    std::memset(Jinf_out, 0, n_orbits * sizeof(double));
    std::memset(Fh_out, 0, n_orbits * sizeof(double));
    std::memset(Jh_out, 0, n_orbits * sizeof(double));
    std::memset(max_werr_out, 0, n_orbits * sizeof(double));
    for (int tid = 0; tid < n_modes; ++tid) {
        int oi = tasks[tid].orbit_idx;
        double w = tasks[tid].sym_weight;
        Finf_out[oi] += w * res[tid].dE_inf;
        Jinf_out[oi] += w * res[tid].dL_inf;
        Fh_out[oi]   += w * res[tid].dE_H;
        Jh_out[oi]   += w * res[tid].dL_H;
        if (res[tid].wronskian_err > max_werr_out[oi]) max_werr_out[oi] = res[tid].wronskian_err;
    }

    auto t1 = std::chrono::steady_clock::now();
    if (out_n_dd_replays) *out_n_dd_replays = n_replays;
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

} // extern "C"
