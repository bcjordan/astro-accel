// teukolsky_grid_gpu.cu — Warp-Batched CUDA Kerr Geodesics + SWSH +
// Sasaki-Nakamura Radial Flux Grid Solver with Automatic Double-Double (DD) Replay
//
// Build (L4 sm_89 or A100 sm_80):
//   nvcc -O3 -std=c++17 -arch=sm_89 --shared -Xcompiler -fPIC teukolsky_grid_gpu.cu -o libteukolsky_gpu.so

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "teukolsky_common.h"

struct ModeTask {
    int orbit_idx;
    int l;
    int m;
    int n_harm;
    double sym_weight; // 2.0 for m>0 or (m==0,n>0) via exact equatorial conjugate symmetry, 1.0 otherwise
};

// ============================================================================
// Kernel 1: Register-Resident CUDA FP64 Kerr Geodesic Batch Solver
// ============================================================================
__global__ void kernel_kerr_geodesics(
    const double* __restrict__ a_in,
    const double* __restrict__ p_in,
    const double* __restrict__ e_in,
    int N,
    double* __restrict__ E_out,
    double* __restrict__ Lz_out,
    double* __restrict__ Ur_out,
    double* __restrict__ Uphi_out,
    double* __restrict__ Gamma_out,
    double* __restrict__ Or_out,
    double* __restrict__ Ophi_out,
    double* __restrict__ psep_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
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

// ============================================================================
// Kernel 2: Batched CUDA FP64 Spin-Weighted Spheroidal Harmonics (s = -2)
// ============================================================================
__global__ void kernel_swsh_batch(
    const int* __restrict__ l_in,
    const int* __restrict__ m_in,
    const double* __restrict__ c_in,
    int N,
    double* __restrict__ lam_out,
    double* __restrict__ S_out,
    double* __restrict__ dS_out,
    double* __restrict__ d2S_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    SWSHResult r = solve_swsh_m2(l_in[i], m_in[i], c_in[i]);
    lam_out[i] = r.lambda;
    S_out[i]   = r.S;
    dS_out[i]  = r.dS;
    d2S_out[i] = r.d2S;
}

// ============================================================================
// Kernel 3: Build Darwin-Anomaly Trajectories for All Orbits on GPU
// ============================================================================
__global__ void kernel_build_trajectories(
    const double* __restrict__ a_in,
    const double* __restrict__ p_in,
    const double* __restrict__ e_in,
    int n_orbits,
    DarwinTraj* __restrict__ trajs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_orbits) return;
    build_darwin_trajectory(a_in[i], p_in[i], e_in[i], trajs[i]);
}

// ============================================================================
// Kernel 4: Coalesced FP64 SWSH + Sasaki-Nakamura ODE + Darwin Quadrature
//           Flags any mode with Wronskian error > 1e-11 for automatic DD replay!
// ============================================================================
__global__ void kernel_sn_modes_fp64(
    const DarwinTraj* __restrict__ trajs,
    const ModeTask* __restrict__ tasks,
    int n_tasks,
    ModeResult* __restrict__ results,
    SWSHResult* __restrict__ swsh_cache,
    int* __restrict__ replay_indices,
    int* __restrict__ replay_count,
    double wronskian_thresh
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tasks) return;
    ModeTask t = tasks[tid];
    const DarwinTraj& tr = trajs[t.orbit_idx];
    double omega = t.m * tr.orb.Omega_phi + t.n_harm * tr.orb.Omega_r;
    if (fabs(omega) < 1e-12) {
        results[tid] = ModeResult{};
        return;
    }
    SWSHResult sh = solve_swsh_m2(t.l, t.m, tr.orb.a * omega);
    swsh_cache[tid] = sh;
    ModeResult r = solve_mode_fp64(tr, t.l, t.m, t.n_harm, sh);
    results[tid] = r;
    if (r.wronskian_err > wronskian_thresh || !isfinite(r.dE_inf) || !isfinite(r.dE_H)) {
        int pos = atomicAdd(replay_count, 1);
        replay_indices[pos] = tid;
    }
}

// ============================================================================
// Kernel 5: Automatic Double-Double (DD, ~31 digits) Replay Kernel
//           Executes ONLY on modes flagged by Kernel 4 (Wronskian err > 1e-11)!
// ============================================================================
__global__ void kernel_sn_modes_dd_replay(
    const DarwinTraj* __restrict__ trajs,
    const ModeTask* __restrict__ tasks,
    const SWSHResult* __restrict__ swsh_cache,
    const int* __restrict__ replay_indices,
    int n_replays,
    ModeResult* __restrict__ results
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_replays) return;
    int tid = replay_indices[k];
    ModeTask t = tasks[tid];
    results[tid] = solve_mode_dd(trajs[t.orbit_idx], t.l, t.m, t.n_harm, swsh_cache[tid]);
}

// ============================================================================
// Kernel 6: Per-Orbit Flux & Max-Wronskian-Error Reduction
// ============================================================================
__global__ void kernel_reduce_orbit_fluxes(
    const ModeTask* __restrict__ tasks,
    const ModeResult* __restrict__ results,
    int n_tasks,
    double* __restrict__ Finf_out,
    double* __restrict__ Jinf_out,
    double* __restrict__ Fh_out,
    double* __restrict__ Jh_out,
    double* __restrict__ max_werr_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tasks) return;
    ModeTask t = tasks[tid];
    ModeResult r = results[tid];
    int oi = t.orbit_idx;
    double w = t.sym_weight;
    atomicAdd(&Finf_out[oi], w * r.dE_inf);
    atomicAdd(&Jinf_out[oi], w * r.dL_inf);
    atomicAdd(&Fh_out[oi],   w * r.dE_H);
    atomicAdd(&Jh_out[oi],   w * r.dL_H);
    // Atomic max for positive double via unsigned long long bitcast
    unsigned long long* addr = reinterpret_cast<unsigned long long*>(&max_werr_out[oi]);
    unsigned long long val = __double_as_longlong(r.wronskian_err);
    atomicMax(addr, val);
}

// ============================================================================
// C API for Python Validation & Benchmarking
// ============================================================================
extern "C" {

int gpu_kerr_geodesics_batch(
    const double* h_a, const double* h_p, const double* h_e, int N,
    double* h_E, double* h_Lz, double* h_Ur, double* h_Uphi,
    double* h_Gamma, double* h_Or, double* h_Ophi, double* h_psep,
    double* out_kernel_ms, double* out_e2e_ms
) {
    size_t bytes = static_cast<size_t>(N) * sizeof(double);
    double *da, *dp, *de, *dE, *dLz, *dUr, *dUphi, *dG, *dOr, *dOphi, *dpsep;
    cudaMalloc(&da, bytes); cudaMalloc(&dp, bytes); cudaMalloc(&de, bytes);
    cudaMalloc(&dE, bytes); cudaMalloc(&dLz, bytes); cudaMalloc(&dUr, bytes);
    cudaMalloc(&dUphi, bytes); cudaMalloc(&dG, bytes); cudaMalloc(&dOr, bytes);
    cudaMalloc(&dOphi, bytes); cudaMalloc(&dpsep, bytes);

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);

    cudaEventRecord(e0);
    cudaMemcpy(da, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dp, h_p, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(de, h_e, bytes, cudaMemcpyHostToDevice);

    int threads = 128;
    int blocks = (N + threads - 1) / threads;
    cudaEventRecord(e1);
    kernel_kerr_geodesics<<<blocks, threads>>>(da, dp, de, N, dE, dLz, dUr, dUphi, dG, dOr, dOphi, dpsep);
    cudaEventRecord(e2);

    cudaMemcpy(h_E, dE, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Lz, dLz, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Ur, dUr, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Uphi, dUphi, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Gamma, dG, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Or, dOr, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Ophi, dOphi, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_psep, dpsep, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(e3);
    cudaEventSynchronize(e3);

    float kms = 0.0f, ems = 0.0f;
    cudaEventElapsedTime(&kms, e1, e2);
    cudaEventElapsedTime(&ems, e0, e3);
    if (out_kernel_ms) *out_kernel_ms = kms;
    if (out_e2e_ms) *out_e2e_ms = ems;

    cudaError_t err = cudaGetLastError();
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(da); cudaFree(dp); cudaFree(de); cudaFree(dE); cudaFree(dLz);
    cudaFree(dUr); cudaFree(dUphi); cudaFree(dG); cudaFree(dOr); cudaFree(dOphi); cudaFree(dpsep);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

int gpu_swsh_batch(
    const int* h_l, const int* h_m, const double* h_c, int N,
    double* h_lam, double* h_S, double* h_dS, double* h_d2S,
    double* out_kernel_ms, double* out_e2e_ms
) {
    size_t ibytes = static_cast<size_t>(N) * sizeof(int);
    size_t dbytes = static_cast<size_t>(N) * sizeof(double);
    int *dl, *dm;
    double *dc, *dlam, *dS, *ddS, *dd2S;
    cudaMalloc(&dl, ibytes); cudaMalloc(&dm, ibytes); cudaMalloc(&dc, dbytes);
    cudaMalloc(&dlam, dbytes); cudaMalloc(&dS, dbytes); cudaMalloc(&ddS, dbytes); cudaMalloc(&dd2S, dbytes);

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);

    cudaEventRecord(e0);
    cudaMemcpy(dl, h_l, ibytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dm, h_m, ibytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dc, h_c, dbytes, cudaMemcpyHostToDevice);

    int threads = 128;
    int blocks = (N + threads - 1) / threads;
    cudaEventRecord(e1);
    kernel_swsh_batch<<<blocks, threads>>>(dl, dm, dc, N, dlam, dS, ddS, dd2S);
    cudaEventRecord(e2);

    cudaMemcpy(h_lam, dlam, dbytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_S, dS, dbytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dS, ddS, dbytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_d2S, dd2S, dbytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(e3);
    cudaEventSynchronize(e3);

    float kms = 0.0f, ems = 0.0f;
    cudaEventElapsedTime(&kms, e1, e2);
    cudaEventElapsedTime(&ems, e0, e3);
    if (out_kernel_ms) *out_kernel_ms = kms;
    if (out_e2e_ms) *out_e2e_ms = ems;

    cudaError_t err = cudaGetLastError();
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(dl); cudaFree(dm); cudaFree(dc);
    cudaFree(dlam); cudaFree(dS); cudaFree(ddS); cudaFree(dd2S);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

// Evaluate explicit mode list (orbit_idx, l, m, n_harm) -> returns per-mode Z^inf, Z^H, fluxes, Wronskian error
int gpu_eval_modes_explicit(
    const double* h_a, const double* h_p, const double* h_e, int n_orbits,
    const int* h_oidx, const int* h_l, const int* h_m, const int* h_n, int n_modes,
    double wronskian_thresh,
    double* out_dEinf, double* out_dLinf, double* out_dEh, double* out_dLh,
    double* out_werr, double* out_Zinf_re, double* out_Zinf_im,
    double* out_Zh_re, double* out_Zh_im,
    int* out_n_dd_replays, double* out_kernel_ms, double* out_e2e_ms
) {
    std::vector<ModeTask> h_tasks(n_modes);
    for (int i = 0; i < n_modes; ++i) {
        h_tasks[i] = {h_oidx[i], h_l[i], h_m[i], h_n[i], 1.0};
    }

    double *da, *dp, *de;
    DarwinTraj* d_trajs;
    ModeTask* d_tasks;
    ModeResult* d_res;
    SWSHResult* d_swsh;
    int *d_ridx, *d_rcnt;

    cudaMalloc(&da, n_orbits * sizeof(double));
    cudaMalloc(&dp, n_orbits * sizeof(double));
    cudaMalloc(&de, n_orbits * sizeof(double));
    cudaMalloc(&d_trajs, n_orbits * sizeof(DarwinTraj));
    cudaMalloc(&d_tasks, n_modes * sizeof(ModeTask));
    cudaMalloc(&d_res, n_modes * sizeof(ModeResult));
    cudaMalloc(&d_swsh, n_modes * sizeof(SWSHResult));
    cudaMalloc(&d_ridx, n_modes * sizeof(int));
    cudaMalloc(&d_rcnt, sizeof(int));

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);

    cudaEventRecord(e0);
    cudaMemcpy(da, h_a, n_orbits * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dp, h_p, n_orbits * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(de, h_e, n_orbits * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tasks, h_tasks.data(), n_modes * sizeof(ModeTask), cudaMemcpyHostToDevice);
    cudaMemset(d_rcnt, 0, sizeof(int));

    cudaEventRecord(e1);
    kernel_build_trajectories<<<(n_orbits + 63) / 64, 64>>>(da, dp, de, n_orbits, d_trajs);
    kernel_sn_modes_fp64<<<(n_modes + 127) / 128, 128>>>(
        d_trajs, d_tasks, n_modes, d_res, d_swsh, d_ridx, d_rcnt, wronskian_thresh
    );
    int h_rcnt = 0;
    cudaMemcpy(&h_rcnt, d_rcnt, sizeof(int), cudaMemcpyDeviceToHost);
    if (h_rcnt > 0) {
        kernel_sn_modes_dd_replay<<<(h_rcnt + 63) / 64, 64>>>(
            d_trajs, d_tasks, d_swsh, d_ridx, h_rcnt, d_res
        );
    }
    cudaEventRecord(e2);

    std::vector<ModeResult> h_res(n_modes);
    cudaMemcpy(h_res.data(), d_res, n_modes * sizeof(ModeResult), cudaMemcpyDeviceToHost);
    cudaEventRecord(e3);
    cudaEventSynchronize(e3);

    for (int i = 0; i < n_modes; ++i) {
        out_dEinf[i]   = h_res[i].dE_inf;
        out_dLinf[i]   = h_res[i].dL_inf;
        out_dEh[i]     = h_res[i].dE_H;
        out_dLh[i]     = h_res[i].dL_H;
        out_werr[i]    = h_res[i].wronskian_err;
        out_Zinf_re[i] = h_res[i].Z_inf_re;
        out_Zinf_im[i] = h_res[i].Z_inf_im;
        out_Zh_re[i]   = h_res[i].Z_H_re;
        out_Zh_im[i]   = h_res[i].Z_H_im;
    }

    float kms = 0.0f, ems = 0.0f;
    cudaEventElapsedTime(&kms, e1, e2);
    cudaEventElapsedTime(&ems, e0, e3);
    if (out_n_dd_replays) *out_n_dd_replays = h_rcnt;
    if (out_kernel_ms) *out_kernel_ms = kms;
    if (out_e2e_ms) *out_e2e_ms = ems;

    cudaError_t err = cudaGetLastError();
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(da); cudaFree(dp); cudaFree(de); cudaFree(d_trajs);
    cudaFree(d_tasks); cudaFree(d_res); cudaFree(d_swsh); cudaFree(d_ridx); cudaFree(d_rcnt);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

// Full 3D (a, p, e) LISA Flux Grid Solver (accumulates all (l, m, n) modes with exact conjugate symmetry!)
int gpu_teukolsky_flux_grid(
    const double* h_a, const double* h_p, const double* h_e, int n_orbits,
    int l_max, int n_max_ecc, double wronskian_thresh,
    double* h_Finf, double* h_Jinf, double* h_Fh, double* h_Jh, double* h_max_werr,
    int* out_total_modes, int* out_n_dd_replays, double* out_kernel_ms, double* out_e2e_ms
) {
    // Expand active mode list using exact equatorial symmetry:
    //   m > 0, n in [-n_lim, +n_lim] -> weight 2.0 (pairs with (-m, -n))
    //   m == 0, n in [1, +n_lim]     -> weight 2.0 (pairs with (0, -n))
    // For circular orbits (e < 1e-12), only n = 0 is non-zero!
    std::vector<ModeTask> h_tasks;
    h_tasks.reserve(static_cast<size_t>(n_orbits) * 64);
    for (int oi = 0; oi < n_orbits; ++oi) {
        int n_lim = (h_e[oi] < 1e-12) ? 0 : n_max_ecc;
        for (int l = 2; l <= l_max; ++l) {
            for (int m = 0; m <= l; ++m) {
                if (m == 0) {
                    for (int n = 1; n <= n_lim; ++n) {
                        h_tasks.push_back({oi, l, 0, n, 2.0});
                    }
                } else {
                    for (int n = -n_lim; n <= n_lim; ++n) {
                        h_tasks.push_back({oi, l, m, n, 2.0});
                    }
                }
            }
        }
    }
    int n_modes = static_cast<int>(h_tasks.size());
    if (out_total_modes) *out_total_modes = n_modes;

    double *da, *dp, *de, *dFinf, *dJinf, *dFh, *dJh, *dWerr;
    DarwinTraj* d_trajs;
    ModeTask* d_tasks;
    ModeResult* d_res;
    SWSHResult* d_swsh;
    int *d_ridx, *d_rcnt;

    size_t obytes = static_cast<size_t>(n_orbits) * sizeof(double);
    cudaMalloc(&da, obytes); cudaMalloc(&dp, obytes); cudaMalloc(&de, obytes);
    cudaMalloc(&dFinf, obytes); cudaMalloc(&dJinf, obytes);
    cudaMalloc(&dFh, obytes); cudaMalloc(&dJh, obytes); cudaMalloc(&dWerr, obytes);
    cudaMalloc(&d_trajs, static_cast<size_t>(n_orbits) * sizeof(DarwinTraj));
    cudaMalloc(&d_tasks, static_cast<size_t>(n_modes) * sizeof(ModeTask));
    cudaMalloc(&d_res, static_cast<size_t>(n_modes) * sizeof(ModeResult));
    cudaMalloc(&d_swsh, static_cast<size_t>(n_modes) * sizeof(SWSHResult));
    cudaMalloc(&d_ridx, static_cast<size_t>(n_modes) * sizeof(int));
    cudaMalloc(&d_rcnt, sizeof(int));

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);

    cudaEventRecord(e0);
    cudaMemcpy(da, h_a, obytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dp, h_p, obytes, cudaMemcpyHostToDevice);
    cudaMemcpy(de, h_e, obytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tasks, h_tasks.data(), static_cast<size_t>(n_modes) * sizeof(ModeTask), cudaMemcpyHostToDevice);
    cudaMemset(dFinf, 0, obytes); cudaMemset(dJinf, 0, obytes);
    cudaMemset(dFh, 0, obytes); cudaMemset(dJh, 0, obytes);
    cudaMemset(dWerr, 0, obytes); cudaMemset(d_rcnt, 0, sizeof(int));

    cudaEventRecord(e1);
    kernel_build_trajectories<<<(n_orbits + 63) / 64, 64>>>(da, dp, de, n_orbits, d_trajs);
    kernel_sn_modes_fp64<<<(n_modes + 127) / 128, 128>>>(
        d_trajs, d_tasks, n_modes, d_res, d_swsh, d_ridx, d_rcnt, wronskian_thresh
    );
    int h_rcnt = 0;
    cudaMemcpy(&h_rcnt, d_rcnt, sizeof(int), cudaMemcpyDeviceToHost);
    if (h_rcnt > 0) {
        kernel_sn_modes_dd_replay<<<(h_rcnt + 63) / 64, 64>>>(
            d_trajs, d_tasks, d_swsh, d_ridx, h_rcnt, d_res
        );
    }
    kernel_reduce_orbit_fluxes<<<(n_modes + 127) / 128, 128>>>(
        d_tasks, d_res, n_modes, dFinf, dJinf, dFh, dJh, dWerr
    );
    cudaEventRecord(e2);

    cudaMemcpy(h_Finf, dFinf, obytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Jinf, dJinf, obytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Fh, dFh, obytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_Jh, dJh, obytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_max_werr, dWerr, obytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(e3);
    cudaEventSynchronize(e3);

    float kms = 0.0f, ems = 0.0f;
    cudaEventElapsedTime(&kms, e1, e2);
    cudaEventElapsedTime(&ems, e0, e3);
    if (out_n_dd_replays) *out_n_dd_replays = h_rcnt;
    if (out_kernel_ms) *out_kernel_ms = kms;
    if (out_e2e_ms) *out_e2e_ms = ems;

    cudaError_t err = cudaGetLastError();
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(da); cudaFree(dp); cudaFree(de);
    cudaFree(dFinf); cudaFree(dJinf); cudaFree(dFh); cudaFree(dJh); cudaFree(dWerr);
    cudaFree(d_trajs); cudaFree(d_tasks); cudaFree(d_res); cudaFree(d_swsh);
    cudaFree(d_ridx); cudaFree(d_rcnt);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

} // extern "C"
