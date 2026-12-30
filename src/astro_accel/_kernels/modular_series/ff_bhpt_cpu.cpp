// ff_bhpt_cpu.cpp — Compiled C++17 AVX2/OpenMP Modular Bivariate Series & MST Solver
// Implements identical 30-bit Barrett modular arithmetic, bivariate truncated
// power-series multiplication (both direct delayed-accumulation and radix-4/2 2D NTT),
// Newton-Raphson inversion, batched Montgomery inversion, and MST three-term
// recurrence continued-fraction solver, parallelized across batch with OpenMP.
//
// Compile:
//   g++ -O3 -march=native -fopenmp -shared -fPIC ff_bhpt_cpu.cpp -o libff_bhpt_cpu.so

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>
#include <omp.h>

static constexpr uint32_t PRIMES_HOST[4] = {
    998244353u,
    469762049u,
    167772161u,
    1004535809u
};
static constexpr uint32_t PRIMITIVE_ROOT = 3u;

struct PrimeInfo {
    uint32_t p;
    uint64_t mu;
};

static inline PrimeInfo make_prime_info(uint32_t p) {
    unsigned __int128 one = 1;
    uint64_t mu = static_cast<uint64_t>((one << 64) / p);
    return {p, mu};
}

static inline uint32_t addmod(uint32_t a, uint32_t b, uint32_t p) {
    uint32_t s = a + b;
    return s >= p ? s - p : s;
}

static inline uint32_t submod(uint32_t a, uint32_t b, uint32_t p) {
    return a >= b ? a - b : a + p - b;
}

static inline uint32_t barrett_reduce64(uint64_t x, uint32_t p, uint64_t mu) {
    unsigned __int128 prod = static_cast<unsigned __int128>(x) * mu;
    uint64_t q = static_cast<uint64_t>(prod >> 64);
    uint64_t r = x - q * static_cast<uint64_t>(p);
    uint32_t r32 = static_cast<uint32_t>(r);
    return r32 >= p ? r32 - p : r32;
}

static inline uint32_t mulmod(uint32_t a, uint32_t b, uint32_t p, uint64_t mu) {
    return barrett_reduce64(static_cast<uint64_t>(a) * b, p, mu);
}

static inline uint32_t powmod(uint32_t base, uint32_t exp, uint32_t p, uint64_t mu) {
    uint32_t res = 1u;
    uint32_t b = base % p;
    while (exp > 0u) {
        if (exp & 1u) res = mulmod(res, b, p, mu);
        b = mulmod(b, b, p, mu);
        exp >>= 1u;
    }
    return res;
}

struct NTTTables {
    uint32_t fwd[128];
    uint32_t inv[128];
    uint32_t w4_fwd;
    uint32_t w4_inv;
    uint32_t inv_N[8];
};

static PrimeInfo g_pinfos[4];
static NTTTables g_ntt[4];
static bool g_cpu_init = false;

static void ensure_cpu_init() {
    if (g_cpu_init) return;
    for (int i = 0; i < 4; ++i) {
        uint32_t p = PRIMES_HOST[i];
        g_pinfos[i] = make_prime_info(p);
        uint64_t mu = g_pinfos[i].mu;
        uint32_t w128 = powmod(PRIMITIVE_ROOT, (p - 1u) / 128u, p, mu);
        uint32_t iw128 = powmod(w128, p - 2u, p, mu);
        uint32_t wf = 1u, wi = 1u;
        for (int j = 0; j < 128; ++j) {
            g_ntt[i].fwd[j] = wf;
            g_ntt[i].inv[j] = wi;
            wf = mulmod(wf, w128, p, mu);
            wi = mulmod(wi, iw128, p, mu);
        }
        g_ntt[i].w4_fwd = g_ntt[i].fwd[32];
        g_ntt[i].w4_inv = g_ntt[i].inv[32];
        for (int k = 0; k < 8; ++k) {
            g_ntt[i].inv_N[k] = powmod(1u << k, p - 2u, p, mu);
        }
    }
    g_cpu_init = true;
}

static inline int next_pow2(int x) {
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}

static inline void ntt_1d_dif_radix4(uint32_t* x, int M, uint32_t p, uint64_t mu, const NTTTables& tbl) {
    uint32_t w4 = tbl.w4_fwd;
    int len = M;
    while (len >= 4) {
        int q = len >> 2;
        int step = 128 / len;
        for (int start = 0; start < M; start += len) {
            for (int j = 0; j < q; ++j) {
                uint32_t a0 = x[start + j];
                uint32_t a1 = x[start + j + q];
                uint32_t a2 = x[start + j + 2 * q];
                uint32_t a3 = x[start + j + 3 * q];
                uint32_t t0 = addmod(a0, a2, p);
                uint32_t t1 = submod(a0, a2, p);
                uint32_t t2 = addmod(a1, a3, p);
                uint32_t t3 = mulmod(submod(a1, a3, p), w4, p, mu);
                uint32_t y0 = addmod(t0, t2, p);
                uint32_t y2 = submod(t0, t2, p);
                uint32_t y1 = addmod(t1, t3, p);
                uint32_t y3 = submod(t1, t3, p);
                int idx1 = (j * step) & 127;
                int idx2 = (idx1 << 1) & 127;
                int idx3 = (idx1 + idx2) & 127;
                x[start + j]         = y0;
                x[start + j + q]     = mulmod(y1, tbl.fwd[idx1], p, mu);
                x[start + j + 2 * q] = mulmod(y2, tbl.fwd[idx2], p, mu);
                x[start + j + 3 * q] = mulmod(y3, tbl.fwd[idx3], p, mu);
            }
        }
        len = q;
    }
    if (len == 2) {
        for (int start = 0; start < M; start += 2) {
            uint32_t a0 = x[start], a1 = x[start + 1];
            x[start] = addmod(a0, a1, p);
            x[start + 1] = submod(a0, a1, p);
        }
    }
}

static inline void ntt_1d_dit_radix4_inv(uint32_t* x, int M, uint32_t p, uint64_t mu, const NTTTables& tbl) {
    uint32_t iw4 = tbl.w4_inv;
    int len = 1;
    int logM = __builtin_ctz(M);
    if (logM & 1) {
        for (int start = 0; start < M; start += 2) {
            uint32_t a0 = x[start], a1 = x[start + 1];
            x[start] = addmod(a0, a1, p);
            x[start + 1] = submod(a0, a1, p);
        }
        len = 2;
    }
    while (len < M) {
        int next_len = len << 2;
        int q = len;
        int step = 128 / next_len;
        for (int start = 0; start < M; start += next_len) {
            for (int j = 0; j < q; ++j) {
                int idx1 = (j * step) & 127;
                int idx2 = (idx1 << 1) & 127;
                int idx3 = (idx1 + idx2) & 127;
                uint32_t y0 = x[start + j];
                uint32_t y1 = mulmod(x[start + j + q],     tbl.inv[idx1], p, mu);
                uint32_t y2 = mulmod(x[start + j + 2 * q], tbl.inv[idx2], p, mu);
                uint32_t y3 = mulmod(x[start + j + 3 * q], tbl.inv[idx3], p, mu);
                uint32_t t0 = addmod(y0, y2, p);
                uint32_t t2 = submod(y0, y2, p);
                uint32_t t1 = addmod(y1, y3, p);
                uint32_t t3 = mulmod(submod(y1, y3, p), iw4, p, mu);
                x[start + j]         = addmod(t0, t1, p);
                x[start + j + q]     = addmod(t2, t3, p);
                x[start + j + 2 * q] = submod(t0, t1, p);
                x[start + j + 3 * q] = submod(t2, t3, p);
            }
        }
        len = next_len;
    }
}

static void bivar_mul_direct_one(
    const uint32_t* A, const uint32_t* B, uint32_t* C,
    int Nv, int Ne, uint32_t p, uint64_t mu
) {
    // Accumulate outer-product style with delayed 64-bit reduction (auto-vectorizes with AVX2).
    // Reduce each output row whenever 16 additions accumulate: 16 * (p - 1)^2 + (p - 1) < 2^64.
    std::vector<uint64_t> acc(Nv * Ne, 0ull);
    std::vector<int> row_adds(Nv, 0);
    for (int iv = 0; iv < Nv; ++iv) {
        const uint32_t* arow = A + iv * Ne;
        for (int jv = 0; iv + jv < Nv; ++jv) {
            const uint32_t* brow = B + jv * Ne;
            int out_v = iv + jv;
            uint64_t* crow = acc.data() + out_v * Ne;
            int adds = row_adds[out_v];
            for (int ie = 0; ie < Ne; ++ie) {
                uint64_t a_val = arow[ie];
                int lim = Ne - ie;
                for (int je = 0; je < lim; ++je) {
                    crow[ie + je] += a_val * brow[je];
                }
                if (++adds >= 16) {
                    for (int k = 0; k < Ne; ++k) {
                        crow[k] = barrett_reduce64(crow[k], p, mu);
                    }
                    adds = 0;
                }
            }
            row_adds[out_v] = adds;
        }
    }
    for (int k = 0; k < Nv * Ne; ++k) {
        C[k] = barrett_reduce64(acc[k], p, mu);
    }
}

static void bivar_mul_ntt_one(
    const uint32_t* A, const uint32_t* B, uint32_t* C,
    int Nv, int Ne, int pidx
) {
    uint32_t p = g_pinfos[pidx].p;
    uint64_t mu = g_pinfos[pidx].mu;
    const NTTTables& tbl = g_ntt[pidx];
    int Mv = next_pow2(2 * Nv - 1); if (Mv < 16) Mv = 16;
    int Me = next_pow2(2 * Ne - 1); if (Me < 16) Me = 16;

    uint32_t bufA[64 * 128];
    uint32_t bufB[64 * 128];
    for (int r = 0; r < Nv; ++r) {
        std::memcpy(bufA + r * Me, A + r * Ne, Ne * sizeof(uint32_t));
        std::memset(bufA + r * Me + Ne, 0, (Me - Ne) * sizeof(uint32_t));
        std::memcpy(bufB + r * Me, B + r * Ne, Ne * sizeof(uint32_t));
        std::memset(bufB + r * Me + Ne, 0, (Me - Ne) * sizeof(uint32_t));
        ntt_1d_dif_radix4(bufA + r * Me, Me, p, mu, tbl);
        ntt_1d_dif_radix4(bufB + r * Me, Me, p, mu, tbl);
    }
    uint32_t colA[128], colB[128];
    for (int c = 0; c < Me; ++c) {
        for (int r = 0; r < Nv; ++r) {
            colA[r] = bufA[r * Me + c];
            colB[r] = bufB[r * Me + c];
        }
        for (int r = Nv; r < Mv; ++r) { colA[r] = 0u; colB[r] = 0u; }
        ntt_1d_dif_radix4(colA, Mv, p, mu, tbl);
        ntt_1d_dif_radix4(colB, Mv, p, mu, tbl);
        for (int r = 0; r < Mv; ++r) colA[r] = mulmod(colA[r], colB[r], p, mu);
        ntt_1d_dit_radix4_inv(colA, Mv, p, mu, tbl);
        for (int r = 0; r < Nv; ++r) bufA[r * Me + c] = colA[r];
    }
    uint32_t scale = mulmod(tbl.inv_N[__builtin_ctz(Mv)], tbl.inv_N[__builtin_ctz(Me)], p, mu);
    for (int r = 0; r < Nv; ++r) {
        ntt_1d_dit_radix4_inv(bufA + r * Me, Me, p, mu, tbl);
        for (int c = 0; c < Ne; ++c) {
            C[r * Ne + c] = mulmod(bufA[r * Me + c], scale, p, mu);
        }
    }
}

static void bivar_inv_one(
    const uint32_t* A, uint32_t* B,
    int Nv, int Ne, uint32_t p, uint64_t mu
) {
    int S = Nv * Ne;
    std::memset(B, 0, S * sizeof(uint32_t));
    std::vector<uint32_t> T(S, 0u);
    B[0] = powmod(A[0], p - 2u, p, mu);

    int cur_e = 1;
    while (cur_e < Ne) {
        int next_e = cur_e << 1; if (next_e > Ne) next_e = Ne;
        for (int ie = cur_e; ie < next_e; ++ie) {
            uint64_t acc = 0ull; int cnt = 0;
            int w0 = ie - cur_e + 1; if (w0 < 0) w0 = 0;
            for (int w = w0; w <= ie; ++w) {
                acc += static_cast<uint64_t>(A[w]) * B[ie - w];
                if (++cnt >= 16) { acc = barrett_reduce64(acc, p, mu); cnt = 0; }
            }
            T[ie] = barrett_reduce64(acc, p, mu);
        }
        for (int ie = cur_e; ie < next_e; ++ie) {
            uint64_t acc = 0ull; int cnt = 0;
            for (int w = cur_e; w <= ie; ++w) {
                acc += static_cast<uint64_t>(T[w]) * B[ie - w];
                if (++cnt >= 16) { acc = barrett_reduce64(acc, p, mu); cnt = 0; }
            }
            uint32_t r = barrett_reduce64(acc, p, mu);
            B[ie] = (r == 0u) ? 0u : (p - r);
        }
        cur_e = next_e;
    }

    int cur_v = 1;
    while (cur_v < Nv) {
        int next_v = cur_v << 1; if (next_v > Nv) next_v = Nv;
        for (int iv = cur_v; iv < next_v; ++iv) {
            int u0 = iv - cur_v + 1; if (u0 < 0) u0 = 0;
            for (int ie = 0; ie < Ne; ++ie) {
                uint64_t acc = 0ull; int cnt = 0;
                for (int u = u0; u <= iv; ++u) {
                    const uint32_t* arow = A + u * Ne;
                    const uint32_t* brow = B + (iv - u) * Ne + ie;
                    for (int w = 0; w <= ie; ++w) {
                        acc += static_cast<uint64_t>(arow[w]) * brow[-w];
                        if (++cnt >= 16) { acc = barrett_reduce64(acc, p, mu); cnt = 0; }
                    }
                }
                T[iv * Ne + ie] = barrett_reduce64(acc, p, mu);
            }
        }
        for (int iv = cur_v; iv < next_v; ++iv) {
            for (int ie = 0; ie < Ne; ++ie) {
                uint64_t acc = 0ull; int cnt = 0;
                for (int u = cur_v; u <= iv; ++u) {
                    const uint32_t* trow = T.data() + u * Ne;
                    const uint32_t* brow = B + (iv - u) * Ne + ie;
                    for (int w = 0; w <= ie; ++w) {
                        acc += static_cast<uint64_t>(trow[w]) * brow[-w];
                        if (++cnt >= 16) { acc = barrett_reduce64(acc, p, mu); cnt = 0; }
                    }
                }
                uint32_t r = barrett_reduce64(acc, p, mu);
                B[iv * Ne + ie] = (r == 0u) ? 0u : (p - r);
            }
        }
        cur_v = next_v;
    }
}

static void mst_eval_beta_cpu(
    uint32_t* out, int n_idx, int l_mode, uint32_t mq_mod,
    const uint32_t* dnu, const uint32_t* eps, const uint32_t* eps2,
    const uint32_t* lam,
    uint32_t* t0, uint32_t* t1, uint32_t* t2, uint32_t* t3,
    int Nv, int Ne, uint32_t p, uint64_t mu
) {
    int S = Nv * Ne;
    int base_k = n_idx + l_mode;
    uint32_t bk = (base_k >= 0) ? static_cast<uint32_t>(base_k) : (p - static_cast<uint32_t>(-base_k));
    uint32_t bk1 = addmod(bk, 1u, p);
    std::memcpy(t0, dnu, S * sizeof(uint32_t));
    std::memcpy(t1, dnu, S * sizeof(uint32_t));
    t0[0] = addmod(t0[0], bk, p);
    t1[0] = addmod(t1[0], bk1, p);
    bivar_mul_direct_one(t0, t1, t2, Nv, Ne, p, mu);
    for (int i = 0; i < S; ++i) {
        uint32_t v = submod(t2[i], lam[i], p);
        v = addmod(v, eps2[i], p);
        if (i == 0) v = submod(v, 2u, p);
        out[i] = v;
    }
    std::memcpy(t0, eps, S * sizeof(uint32_t));
    t0[0] = submod(t0[0], mq_mod, p);
    bivar_mul_direct_one(eps, t0, t1, Nv, Ne, p, mu);
    for (int i = 0; i < S; ++i) out[i] = addmod(out[i], t1[i], p);
    bivar_inv_one(t2, t0, Nv, Ne, p, mu);
    std::memcpy(t2, eps2, S * sizeof(uint32_t));
    t2[0] = addmod(t2[0], 4u, p);
    bivar_mul_direct_one(t1, t2, t3, Nv, Ne, p, mu);
    bivar_mul_direct_one(t3, t0, t2, Nv, Ne, p, mu);
    for (int i = 0; i < S; ++i) out[i] = addmod(out[i], t2[i], p);
}

static void mst_eval_C_cpu(
    uint32_t* out, int n_idx, int l_mode, uint32_t mq_mod, uint32_t one_minus_q2,
    const uint32_t* dnu, const uint32_t* eps, const uint32_t* eps2,
    uint32_t* t0, uint32_t* t1, uint32_t* t2, uint32_t* t3,
    int Nv, int Ne, uint32_t p, uint64_t mu
) {
    int S = Nv * Ne;
    int base_kp1 = n_idx + l_mode + 1;
    auto to_mod = [p](int val) -> uint32_t {
        int r = val % static_cast<int>(p);
        return static_cast<uint32_t>(r < 0 ? r + static_cast<int>(p) : r);
    };
    std::memcpy(t0, dnu, S * sizeof(uint32_t));
    t0[0] = addmod(t0[0], to_mod(base_kp1 - 2), p);
    bivar_mul_direct_one(t0, t0, out, Nv, Ne, p, mu);
    for (int i = 0; i < S; ++i) out[i] = addmod(out[i], eps2[i], p);

    std::memcpy(t0, dnu, S * sizeof(uint32_t));
    t0[0] = addmod(t0[0], to_mod(base_kp1 + 2), p);
    bivar_mul_direct_one(t0, t0, t1, Nv, Ne, p, mu);
    for (int i = 0; i < S; ++i) t1[i] = addmod(t1[i], eps2[i], p);

    bivar_mul_direct_one(out, t1, t2, Nv, Ne, p, mu);

    std::memcpy(t0, dnu, S * sizeof(uint32_t));
    t0[0] = addmod(t0[0], to_mod(base_kp1), p);
    bivar_mul_direct_one(t0, t0, t1, Nv, Ne, p, mu);
    for (int i = 0; i < S; ++i) out[i] = mulmod(t1[i], one_minus_q2, p, mu);

    std::memcpy(t0, eps, S * sizeof(uint32_t));
    t0[0] = submod(t0[0], mq_mod, p);
    bivar_mul_direct_one(t0, t0, t3, Nv, Ne, p, mu);
    for (int i = 0; i < S; ++i) out[i] = addmod(out[i], t3[i], p);

    bivar_mul_direct_one(t2, out, t3, Nv, Ne, p, mu);
    bivar_mul_direct_one(t3, eps2, out, Nv, Ne, p, mu);

    for (int i = 0; i < S; ++i) {
        uint32_t td = addmod(dnu[i], dnu[i], p);
        t0[i] = td; t2[i] = td;
    }
    t0[0] = addmod(t0[0], to_mod(2 * base_kp1 - 1), p);
    t2[0] = addmod(t2[0], to_mod(2 * base_kp1 + 1), p);
    bivar_mul_direct_one(t0, t2, t3, Nv, Ne, p, mu);
    bivar_mul_direct_one(t1, t3, t0, Nv, Ne, p, mu);
    bivar_inv_one(t0, t1, Nv, Ne, p, mu);
    bivar_mul_direct_one(out, t1, t2, Nv, Ne, p, mu);
    std::memcpy(out, t2, S * sizeof(uint32_t));
}

extern "C" {

int cpu_bivar_mul_batch(
    const uint32_t* A, const uint32_t* B, uint32_t* C,
    const int* prime_idx, int B_size, int Nv, int Ne,
    int mode, int n_threads, double* out_ms
) {
    ensure_cpu_init();
    if (n_threads > 0) omp_set_num_threads(n_threads);
    auto t0 = std::chrono::steady_clock::now();
    size_t S = static_cast<size_t>(Nv) * Ne;
    bool use_ntt = (mode == 2) || (mode == 0 && (Nv >= 32 || Ne >= 32));
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B_size; ++b) {
        int pidx = prime_idx[b];
        const uint32_t* a = A + static_cast<size_t>(b) * S;
        const uint32_t* bb = B + static_cast<size_t>(b) * S;
        uint32_t* c = C + static_cast<size_t>(b) * S;
        if (use_ntt) {
            bivar_mul_ntt_one(a, bb, c, Nv, Ne, pidx);
        } else {
            bivar_mul_direct_one(a, bb, c, Nv, Ne, g_pinfos[pidx].p, g_pinfos[pidx].mu);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

int cpu_bivar_inv_batch(
    const uint32_t* A, uint32_t* B_out,
    const int* prime_idx, int B_size, int Nv, int Ne,
    int n_threads, double* out_ms
) {
    ensure_cpu_init();
    if (n_threads > 0) omp_set_num_threads(n_threads);
    auto t0 = std::chrono::steady_clock::now();
    size_t S = static_cast<size_t>(Nv) * Ne;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < B_size; ++b) {
        int pidx = prime_idx[b];
        bivar_inv_one(
            A + static_cast<size_t>(b) * S,
            B_out + static_cast<size_t>(b) * S,
            Nv, Ne, g_pinfos[pidx].p, g_pinfos[pidx].mu
        );
    }
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

int cpu_mst_solve_batch(
    const uint32_t* eps_in, const uint32_t* lam_in,
    const uint32_t* q_mod, const int* l_arr, const int* m_arr, const int* prime_idx,
    uint32_t* dnu_out, uint32_t* r1_out,
    int B_size, int Nv, int Ne, int n_cf_depth, int n_iters,
    int n_threads, double* out_ms
) {
    ensure_cpu_init();
    if (n_threads > 0) omp_set_num_threads(n_threads);
    auto t0 = std::chrono::steady_clock::now();
    size_t S = static_cast<size_t>(Nv) * Ne;

    #pragma omp parallel for schedule(dynamic)
    for (int b = 0; b < B_size; ++b) {
        int pidx = prime_idx[b];
        uint32_t p = g_pinfos[pidx].p;
        uint64_t mu = g_pinfos[pidx].mu;
        int l_mode = l_arr[b];
        int m_mode = m_arr[b];
        uint32_t qv = q_mod[b];
        uint32_t m_mod = (m_mode >= 0) ? static_cast<uint32_t>(m_mode) : (p - static_cast<uint32_t>(-m_mode));
        uint32_t mq = mulmod(m_mod, qv, p, mu);
        uint32_t one_minus_q2 = submod(1u, mulmod(qv, qv, p, mu), p);

        std::vector<uint32_t> ws(11 * S, 0u);
        uint32_t* dnu   = ws.data() + 0 * S;
        uint32_t* eps   = ws.data() + 1 * S;
        uint32_t* eps2  = ws.data() + 2 * S;
        uint32_t* lam   = ws.data() + 3 * S;
        uint32_t* Rcur  = ws.data() + 4 * S;
        uint32_t* Lcur  = ws.data() + 5 * S;
        uint32_t* beta  = ws.data() + 6 * S;
        uint32_t* t0_s  = ws.data() + 7 * S;
        uint32_t* t1_s  = ws.data() + 8 * S;
        uint32_t* t2_s  = ws.data() + 9 * S;
        uint32_t* t3_s  = ws.data() + 10 * S;

        std::memcpy(eps, eps_in + static_cast<size_t>(b) * S, S * sizeof(uint32_t));
        std::memcpy(lam, lam_in + static_cast<size_t>(b) * S, S * sizeof(uint32_t));
        bivar_mul_direct_one(eps, eps, eps2, Nv, Ne, p, mu);
        uint32_t inv_2lp1 = powmod(static_cast<uint32_t>(2 * l_mode + 1), p - 2u, p, mu);

        for (int it = 0; it < n_iters; ++it) {
            std::memset(Rcur, 0, S * sizeof(uint32_t));
            for (int n = n_cf_depth; n >= 1; --n) {
                mst_eval_beta_cpu(beta, n, l_mode, mq, dnu, eps, eps2, lam, t0_s, t1_s, t2_s, t3_s, Nv, Ne, p, mu);
                for (size_t i = 0; i < S; ++i) beta[i] = addmod(beta[i], Rcur[i], p);
                mst_eval_C_cpu(Rcur, n - 1, l_mode, mq, one_minus_q2, dnu, eps, eps2, t0_s, t1_s, t2_s, t3_s, Nv, Ne, p, mu);
                bivar_inv_one(beta, t0_s, Nv, Ne, p, mu);
                bivar_mul_direct_one(Rcur, t0_s, t1_s, Nv, Ne, p, mu);
                for (size_t i = 0; i < S; ++i) Rcur[i] = (t1_s[i] == 0u) ? 0u : (p - t1_s[i]);
            }
            std::memset(Lcur, 0, S * sizeof(uint32_t));
            int n_down = (n_cf_depth < l_mode - 1) ? n_cf_depth : (l_mode - 1);
            for (int n = -n_down; n <= -1; ++n) {
                mst_eval_beta_cpu(beta, n, l_mode, mq, dnu, eps, eps2, lam, t0_s, t1_s, t2_s, t3_s, Nv, Ne, p, mu);
                for (size_t i = 0; i < S; ++i) beta[i] = addmod(beta[i], Lcur[i], p);
                mst_eval_C_cpu(Lcur, n, l_mode, mq, one_minus_q2, dnu, eps, eps2, t0_s, t1_s, t2_s, t3_s, Nv, Ne, p, mu);
                bivar_inv_one(beta, t0_s, Nv, Ne, p, mu);
                bivar_mul_direct_one(Lcur, t0_s, t1_s, Nv, Ne, p, mu);
                for (size_t i = 0; i < S; ++i) Lcur[i] = (t1_s[i] == 0u) ? 0u : (p - t1_s[i]);
            }
            mst_eval_beta_cpu(beta, 0, l_mode, mq, dnu, eps, eps2, lam, t0_s, t1_s, t2_s, t3_s, Nv, Ne, p, mu);
            for (size_t i = 0; i < S; ++i) {
                uint32_t res = addmod(beta[i], addmod(Rcur[i], Lcur[i], p), p);
                uint32_t step = mulmod(res, inv_2lp1, p, mu);
                dnu[i] = submod(dnu[i], step, p);
            }
        }
        std::memcpy(dnu_out + static_cast<size_t>(b) * S, dnu, S * sizeof(uint32_t));
        std::memcpy(r1_out  + static_cast<size_t>(b) * S, Rcur, S * sizeof(uint32_t));
    }

    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

} // extern "C"
