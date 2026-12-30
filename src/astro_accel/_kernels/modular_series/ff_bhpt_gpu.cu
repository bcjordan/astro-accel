// ff_bhpt_gpu.cu — 30-Bit Multi-Prime GPU Modular Bivariate Series
// & Mano-Suzuki-Takasugi (MST) / Confluent Heun Perturbation Engine
//
// Features:
//  - Branchless 30-bit Barrett modular arithmetic (exact for all uint64_t)
//  - Batched Montgomery-trick modular inversion (3K muls + 1 Fermat pow)
//  - Hybrid bivariate truncated power-series multiplication over F_P[[v, e]]/(v^Nv, e^Ne):
//      * Direct warp-parallel 4-corner-balanced schoolbook convolution (N < 64)
//        with delayed 64-bit IMAD.WIDE accumulation
//      * Shared-memory + warp-register radix-4/2 2D NTT (N >= 64)
//  - Newton-Raphson bivariate series inversion
//  - Exact MST three-term recurrence continued-fraction solver for Delta_nu(v, e)
//    and Coulomb series ratios over F_P[[v, e]]
//
// Build as shared library for ctypes/Python benchmark harness:
//   nvcc -O3 -arch=sm_89 --shared -Xcompiler -fPIC ff_bhpt_gpu.cu -o libff_bhpt_gpu.so

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

// 4 NTT-friendly 30-bit primes (all < 2^30, primitive root g = 3)
static constexpr uint32_t PRIMES_HOST[4] = {
    998244353u,   // 119 * 2^23 + 1
    469762049u,   // 7   * 2^26 + 1
    167772161u,   // 5   * 2^25 + 1
    1004535809u   // 479 * 2^21 + 1
};
static constexpr uint32_t PRIMITIVE_ROOT = 3u;

struct PrimeInfo {
    uint32_t p;
    uint64_t mu; // floor(2^64 / p)
};

static inline PrimeInfo make_prime_info(uint32_t p) {
    unsigned __int128 one = 1;
    uint64_t mu = static_cast<uint64_t>((one << 64) / p);
    return {p, mu};
}

__device__ __forceinline__ uint32_t addmod(uint32_t a, uint32_t b, uint32_t p) {
    uint32_t s = a + b;
    return s >= p ? s - p : s;
}

__device__ __forceinline__ uint32_t submod(uint32_t a, uint32_t b, uint32_t p) {
    return a >= b ? a - b : a + p - b;
}

// Exact Barrett reduction for ANY 64-bit unsigned integer x in [0, 2^64 - 1]
// Proof: 0 <= x - floor(x * floor(2^64/p) / 2^64) * p < 2*p
__device__ __forceinline__ uint32_t barrett_reduce64(uint64_t x, uint32_t p, uint64_t mu) {
    uint64_t q = __umul64hi(x, mu);
    uint64_t r = x - q * static_cast<uint64_t>(p);
    uint32_t r32 = static_cast<uint32_t>(r);
    return r32 >= p ? r32 - p : r32;
}

__device__ __forceinline__ uint32_t mulmod(uint32_t a, uint32_t b, uint32_t p, uint64_t mu) {
    return barrett_reduce64(static_cast<uint64_t>(a) * static_cast<uint64_t>(b), p, mu);
}

__device__ __forceinline__ uint32_t powmod_dev(uint32_t base, uint32_t exp, uint32_t p, uint64_t mu) {
    uint32_t res = 1u;
    uint32_t b = base;
    while (exp > 0u) {
        if (exp & 1u) res = mulmod(res, b, p, mu);
        b = mulmod(b, b, p, mu);
        exp >>= 1u;
    }
    return res;
}

static inline uint32_t mulmod_host(uint32_t a, uint32_t b, uint32_t p) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) % p);
}

static inline uint32_t powmod_host(uint32_t base, uint32_t exp, uint32_t p) {
    uint32_t res = 1u;
    uint32_t b = base % p;
    while (exp > 0u) {
        if (exp & 1u) res = mulmod_host(res, b, p);
        b = mulmod_host(b, b, p);
        exp >>= 1u;
    }
    return res;
}

// ============================================================================
// 1. Batched Montgomery-trick modular inversion kernel (SoA across batch)
//    Each thread inverts K elements using 3K muls + 1 Fermat inversion.
// ============================================================================
__global__ void kernel_montgomery_batch_inv(
    const uint32_t* __restrict__ in_soa,
    uint32_t* __restrict__ out_soa,
    int B,
    int K,
    const PrimeInfo* __restrict__ pinfos,
    const int* __restrict__ prime_idx_per_batch
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    PrimeInfo pi = pinfos[prime_idx_per_batch[b]];
    uint32_t p = pi.p;
    uint64_t mu = pi.mu;

    // Prefix products stored in out_soa temporarily
    uint32_t acc = 1u;
    for (int k = 0; k < K; ++k) {
        uint32_t v = in_soa[k * B + b];
        out_soa[k * B + b] = acc;
        acc = (v == 0u) ? acc : mulmod(acc, v, p, mu);
    }
    uint32_t inv_acc = powmod_dev(acc, p - 2u, p, mu);
    for (int k = K - 1; k >= 0; --k) {
        uint32_t v = in_soa[k * B + b];
        uint32_t pref = out_soa[k * B + b];
        if (v == 0u) {
            out_soa[k * B + b] = 0u;
        } else {
            out_soa[k * B + b] = mulmod(inv_acc, pref, p, mu);
            inv_acc = mulmod(inv_acc, v, p, mu);
        }
    }
}

// ============================================================================
// 2. Direct Warp-Parallel 4-Corner-Balanced Schoolbook Bivariate Convolution
//    Optimal for short series (Nv < 64 or Ne < 64) on L4 (15.1 TOPS IMAD.WIDE).
//    Every thread computes 4 symmetric corners whose MAC sum is identically
//    (Nv + 1) * (Ne + 1) -> 100% load balance across every warp!
//    Inner loop accumulates up to 16 products in uint64_t before Barrett reduce.
// ============================================================================
__device__ __forceinline__ uint32_t eval_conv_cell(
    const uint32_t* __restrict__ sA,
    const uint32_t* __restrict__ sB,
    int iv, int ie, int Ne,
    uint32_t p, uint64_t mu
) {
    uint64_t acc = 0ull;
    int cnt = 0;
    for (int u = 0; u <= iv; ++u) {
        const uint32_t* arow = sA + u * Ne;
        const uint32_t* brow = sB + (iv - u) * Ne + ie;
        int w = 0;
        for (; w + 3 <= ie; w += 4) {
            acc += static_cast<uint64_t>(arow[w])     * brow[-w];
            acc += static_cast<uint64_t>(arow[w + 1]) * brow[-(w + 1)];
            acc += static_cast<uint64_t>(arow[w + 2]) * brow[-(w + 2)];
            acc += static_cast<uint64_t>(arow[w + 3]) * brow[-(w + 3)];
            cnt += 4;
            if (cnt >= 16) {
                acc = barrett_reduce64(acc, p, mu);
                cnt = 0;
            }
        }
        for (; w <= ie; ++w) {
            acc += static_cast<uint64_t>(arow[w]) * brow[-w];
            ++cnt;
            if (cnt >= 16) {
                acc = barrett_reduce64(acc, p, mu);
                cnt = 0;
            }
        }
    }
    return barrett_reduce64(acc, p, mu);
}

__global__ void kernel_bivar_mul_direct(
    const uint32_t* __restrict__ A,
    const uint32_t* __restrict__ B,
    uint32_t* __restrict__ C,
    int batch_size,
    int Nv, int Ne,
    const PrimeInfo* __restrict__ pinfos,
    const int* __restrict__ prime_idx_per_batch
) {
    extern __shared__ uint32_t smem[];
    int b = blockIdx.x;
    if (b >= batch_size) return;

    int S = Nv * Ne;
    uint32_t* sA = smem;
    uint32_t* sB = smem + S;

    const uint32_t* gA = A + static_cast<size_t>(b) * S;
    const uint32_t* gB = B + static_cast<size_t>(b) * S;
    uint32_t* gC = C + static_cast<size_t>(b) * S;

    for (int idx = threadIdx.x; idx < S; idx += blockDim.x) {
        sA[idx] = gA[idx];
        sB[idx] = gB[idx];
    }
    __syncthreads();

    PrimeInfo pi = pinfos[prime_idx_per_batch[b]];
    uint32_t p = pi.p;
    uint64_t mu = pi.mu;

    // 4-corner pairing over half-ranges hv = (Nv+1)/2, he = (Ne+1)/2
    int hv = (Nv + 1) >> 1;
    int he = (Ne + 1) >> 1;
    int n_quads = hv * he;

    for (int q = threadIdx.x; q < n_quads; q += blockDim.x) {
        int iv0 = q / he;
        int ie0 = q % he;
        int iv1 = Nv - 1 - iv0;
        int ie1 = Ne - 1 - ie0;

        gC[iv0 * Ne + ie0] = eval_conv_cell(sA, sB, iv0, ie0, Ne, p, mu);
        if (ie1 != ie0) {
            gC[iv0 * Ne + ie1] = eval_conv_cell(sA, sB, iv0, ie1, Ne, p, mu);
        }
        if (iv1 != iv0) {
            gC[iv1 * Ne + ie0] = eval_conv_cell(sA, sB, iv1, ie0, Ne, p, mu);
            if (ie1 != ie0) {
                gC[iv1 * Ne + ie1] = eval_conv_cell(sA, sB, iv1, ie1, Ne, p, mu);
            }
        }
    }
}

// ============================================================================
// 3. Shared-Memory Radix-4 / Radix-2 2D NTT Bivariate Convolution
//    Designed for N >= 64 (and benchmarked across Nv, Ne up to 64 -> M <= 128).
//    Zero global-memory round-trips: bufA[Nv][Me+1] and bufB[Nv][Me+1] stay in
//    SMEM, and column transforms of length Mv <= 128 execute in registers/SMEM
//    with padded stride (Me+1) eliminating bank conflicts.
// ============================================================================
struct NTTTables {
    uint32_t fwd[128]; // twiddles for len up to 128 (bit-reversed/stage-packed)
    uint32_t inv[128];
    uint32_t w4_fwd;   // 4th root of unity g^((p-1)/4)
    uint32_t w4_inv;   // inverse 4th root
    uint32_t inv_N[8]; // modular inverse of 2^k for k=0..7
};

// Precompute root-of-unity powers for length 128 (supports any pow2 len <= 128
// by striding step = 128 / len).
static void build_ntt_tables(uint32_t p, NTTTables& tbl) {
    uint32_t g = PRIMITIVE_ROOT;
    uint32_t w128 = powmod_host(g, (p - 1u) / 128u, p);
    uint32_t iw128 = powmod_host(w128, p - 2u, p);
    uint32_t wf = 1u, wi = 1u;
    for (int i = 0; i < 128; ++i) {
        tbl.fwd[i] = wf;
        tbl.inv[i] = wi;
        wf = mulmod_host(wf, w128, p);
        wi = mulmod_host(wi, iw128, p);
    }
    tbl.w4_fwd = tbl.fwd[32];
    tbl.w4_inv = tbl.inv[32];
    for (int k = 0; k < 8; ++k) {
        tbl.inv_N[k] = powmod_host(1u << k, p - 2u, p);
    }
}

// In-place 1D DIF/DIT Radix-4 + Radix-2 NTT on shared-memory or local array
// of length M (power of 2, M in {16, 32, 64, 128}).
// Note: We use DIF (decimation in frequency) for forward NTT and DIT
// (decimation in time) for inverse NTT so NO bit-reversal permutation is needed!
__device__ __forceinline__ void ntt_1d_dif_radix4(
    uint32_t* x, int M, uint32_t p, uint64_t mu, const NTTTables& tbl
) {
    uint32_t w4 = tbl.w4_fwd;
    int len = M;
    // Radix-4 stages while len >= 4
    while (len >= 4) {
        int q = len >> 2;
        int step = (128 / len);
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
    // Optional final Radix-2 stage if log2(M) is odd (e.g. M = 32, 128)
    if (len == 2) {
        for (int start = 0; start < M; start += 2) {
            uint32_t a0 = x[start];
            uint32_t a1 = x[start + 1];
            x[start]     = addmod(a0, a1, p);
            x[start + 1] = submod(a0, a1, p);
        }
    }
}

// Matching DIT Inverse NTT (exact inverse of DIF without bit-reversal!)
__device__ __forceinline__ void ntt_1d_dit_radix4_inv(
    uint32_t* x, int M, uint32_t p, uint64_t mu, const NTTTables& tbl
) {
    uint32_t iw4 = tbl.w4_inv;
    int len = 1;
    // Check if log2(M) is odd -> undo final Radix-2 stage first
    int logM = 31 - __clz(M);
    if (logM & 1) {
        for (int start = 0; start < M; start += 2) {
            uint32_t a0 = x[start];
            uint32_t a1 = x[start + 1];
            x[start]     = addmod(a0, a1, p);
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

// Fused 2D Shared-Memory Radix-4 NTT Bivariate Convolution Kernel
// 1 block (128 threads) processes 1 batch element (Nv <= 64, Ne <= 64; Mv, Me <= 128).
// SMEM layout: bufA[Nv][stride] + bufB[Nv][stride] where stride = Me + 1.
// Row phase: threads 0..Nv-1 do row NTT of bufA, threads 64..64+Nv-1 do bufB in parallel!
// Col phase: threads 0..Me-1 each handle 1 full column in registers/local buf of length Mv!
__global__ void kernel_bivar_mul_ntt2d(
    const uint32_t* __restrict__ A,
    const uint32_t* __restrict__ B,
    uint32_t* __restrict__ C,
    int batch_size,
    int Nv, int Ne,
    int Mv, int Me,
    const PrimeInfo* __restrict__ pinfos,
    const NTTTables* __restrict__ ntt_tables,
    const int* __restrict__ prime_idx_per_batch
) {
    extern __shared__ uint32_t smem[];
    int b = blockIdx.x;
    if (b >= batch_size) return;

    int pidx = prime_idx_per_batch[b];
    PrimeInfo pi = pinfos[pidx];
    uint32_t p = pi.p;
    uint64_t mu = pi.mu;

    // Cache NTT table in shared memory
    __shared__ NTTTables sTbl;
    if (threadIdx.x < 128) {
        sTbl.fwd[threadIdx.x] = ntt_tables[pidx].fwd[threadIdx.x];
        sTbl.inv[threadIdx.x] = ntt_tables[pidx].inv[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        sTbl.w4_fwd = ntt_tables[pidx].w4_fwd;
        sTbl.w4_inv = ntt_tables[pidx].w4_inv;
        for (int k = 0; k < 8; ++k) sTbl.inv_N[k] = ntt_tables[pidx].inv_N[k];
    }

    int stride = Me + 1;
    uint32_t* bufA = smem;
    uint32_t* bufB = smem + Nv * stride;

    int S = Nv * Ne;
    const uint32_t* gA = A + static_cast<size_t>(b) * S;
    const uint32_t* gB = B + static_cast<size_t>(b) * S;
    uint32_t* gC = C + static_cast<size_t>(b) * S;

    // Cooperative load + zero pad along e-axis
    int total_row_elems = Nv * Me;
    for (int idx = threadIdx.x; idx < total_row_elems; idx += blockDim.x) {
        int r = idx / Me;
        int c = idx % Me;
        bufA[r * stride + c] = (c < Ne) ? gA[r * Ne + c] : 0u;
        bufB[r * stride + c] = (c < Ne) ? gB[r * Ne + c] : 0u;
    }
    __syncthreads();

    // Step 1: Parallel Row NTT on bufA (threads 0..Nv-1) and bufB (threads 64..64+Nv-1)
    if (threadIdx.x < Nv) {
        ntt_1d_dif_radix4(bufA + threadIdx.x * stride, Me, p, mu, sTbl);
    } else if (threadIdx.x >= 64 && threadIdx.x < 64 + Nv) {
        ntt_1d_dif_radix4(bufB + (threadIdx.x - 64) * stride, Me, p, mu, sTbl);
    }
    __syncthreads();

    // Step 2: Column NTT (A & B), pointwise multiply, Column INTT
    // Each thread c < Me processes column c (no SMEM bank conflicts due to Me+1 stride)
    int logMv = 31 - __clz(Mv);
    int logMe = 31 - __clz(Me);
    uint32_t scale = mulmod(sTbl.inv_N[logMv], sTbl.inv_N[logMe], p, mu);

    if (threadIdx.x < Me) {
        int c = threadIdx.x;
        uint32_t colA[128];
        uint32_t colB[128];
        for (int r = 0; r < Nv; ++r) {
            colA[r] = bufA[r * stride + c];
            colB[r] = bufB[r * stride + c];
        }
        for (int r = Nv; r < Mv; ++r) {
            colA[r] = 0u;
            colB[r] = 0u;
        }
        ntt_1d_dif_radix4(colA, Mv, p, mu, sTbl);
        ntt_1d_dif_radix4(colB, Mv, p, mu, sTbl);
        for (int r = 0; r < Mv; ++r) {
            colA[r] = mulmod(colA[r], colB[r], p, mu);
        }
        ntt_1d_dit_radix4_inv(colA, Mv, p, mu, sTbl);
        for (int r = 0; r < Nv; ++r) {
            bufA[r * stride + c] = colA[r];
        }
    }
    __syncthreads();

    // Step 3: Row INTT on bufA (rows 0..Nv-1)
    if (threadIdx.x < Nv) {
        ntt_1d_dit_radix4_inv(bufA + threadIdx.x * stride, Me, p, mu, sTbl);
    }
    __syncthreads();

    // Step 4: Scale and store C[0..Nv-1, 0..Ne-1]
    for (int idx = threadIdx.x; idx < S; idx += blockDim.x) {
        int r = idx / Ne;
        int c = idx % Ne;
        gC[idx] = mulmod(bufA[r * stride + c], scale, p, mu);
    }
}

// ============================================================================
// 4. Bivariate Truncated Power Series Inversion via Newton-Raphson Iteration
//    Computes B = A^{-1} mod (v^Nv, e^Ne, P) for A(0,0) != 0.
//    Runs completely on-device inside 1 block per series (fits in SMEM up to 64x64).
// ============================================================================
__global__ void kernel_bivar_inv(
    const uint32_t* __restrict__ A,
    uint32_t* __restrict__ B_out,
    int batch_size,
    int Nv, int Ne,
    const PrimeInfo* __restrict__ pinfos,
    const int* __restrict__ prime_idx_per_batch
) {
    // SMEM holds sA[S], sB[S], sT[S] -> 3 * 64 * 64 * 4 = 48 KB max
    extern __shared__ uint32_t smem[];
    int b = blockIdx.x;
    if (b >= batch_size) return;

    int S = Nv * Ne;
    uint32_t* sA = smem;
    uint32_t* sB = smem + S;
    uint32_t* sT = smem + 2 * S;

    const uint32_t* gA = A + static_cast<size_t>(b) * S;
    uint32_t* gB = B_out + static_cast<size_t>(b) * S;

    PrimeInfo pi = pinfos[prime_idx_per_batch[b]];
    uint32_t p = pi.p;
    uint64_t mu = pi.mu;

    for (int idx = threadIdx.x; idx < S; idx += blockDim.x) {
        sA[idx] = gA[idx];
        sB[idx] = 0u;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        sB[0] = powmod_dev(sA[0], p - 2u, p, mu);
    }
    __syncthreads();

    // Exact Newton doubling along e first (at v=0), then along v!
    // First invert univariate A(0, e) in O(Ne^2)
    int cur_e = 1;
    while (cur_e < Ne) {
        int next_e = cur_e << 1;
        if (next_e > Ne) next_e = Ne;
        // sT[0, ie] = sum_{w=0}^{ie} sA[0, w] * sB[0, ie - w] for ie in [cur_e, next_e)
        for (int ie = cur_e + threadIdx.x; ie < next_e; ie += blockDim.x) {
            uint64_t acc = 0ull;
            int cnt = 0;
            int w_min = ie - cur_e + 1;
            if (w_min < 0) w_min = 0;
            for (int w = w_min; w <= ie; ++w) {
                acc += static_cast<uint64_t>(sA[w]) * sB[ie - w];
                if (++cnt >= 16) { acc = barrett_reduce64(acc, p, mu); cnt = 0; }
            }
            sT[ie] = barrett_reduce64(acc, p, mu);
        }
        __syncthreads();
        // sB[0, ie] = -sum_{w=cur_e}^{ie} sT[0, w] * sB[0, ie - w]
        for (int ie = cur_e + threadIdx.x; ie < next_e; ie += blockDim.x) {
            uint64_t acc = 0ull;
            int cnt = 0;
            for (int w = cur_e; w <= ie; ++w) {
                acc += static_cast<uint64_t>(sT[w]) * sB[ie - w];
                if (++cnt >= 16) { acc = barrett_reduce64(acc, p, mu); cnt = 0; }
            }
            uint32_t r = barrett_reduce64(acc, p, mu);
            sB[ie] = (r == 0u) ? 0u : (p - r);
        }
        __syncthreads();
        cur_e = next_e;
    }

    // Now Newton doubling along v: B_{k+1} = B_k - B_k * (A * B_k - 1) mod v^{next_v}
    int cur_v = 1;
    while (cur_v < Nv) {
        int next_v = cur_v << 1;
        if (next_v > Nv) next_v = Nv;
        int n_cells = (next_v - cur_v) * Ne;

        // Compute R = (A * B) for iv in [cur_v, next_v) into sT
        for (int idx = threadIdx.x; idx < n_cells; idx += blockDim.x) {
            int iv = cur_v + idx / Ne;
            int ie = idx % Ne;
            uint64_t acc = 0ull;
            int cnt = 0;
            int u_start = iv - cur_v + 1; // because B[iv-u] == 0 for iv-u >= cur_v
            if (u_start < 0) u_start = 0;
            for (int u = u_start; u <= iv; ++u) {
                const uint32_t* arow = sA + u * Ne;
                const uint32_t* brow = sB + (iv - u) * Ne + ie;
                for (int w = 0; w <= ie; ++w) {
                    acc += static_cast<uint64_t>(arow[w]) * brow[-w];
                    if (++cnt >= 16) { acc = barrett_reduce64(acc, p, mu); cnt = 0; }
                }
            }
            sT[iv * Ne + ie] = barrett_reduce64(acc, p, mu);
        }
        __syncthreads();

        // B[iv, ie] = -(sT * sB)[iv, ie] for iv in [cur_v, next_v)
        for (int idx = threadIdx.x; idx < n_cells; idx += blockDim.x) {
            int iv = cur_v + idx / Ne;
            int ie = idx % Ne;
            uint64_t acc = 0ull;
            int cnt = 0;
            for (int u = cur_v; u <= iv; ++u) {
                const uint32_t* trow = sT + u * Ne;
                const uint32_t* brow = sB + (iv - u) * Ne + ie;
                for (int w = 0; w <= ie; ++w) {
                    acc += static_cast<uint64_t>(trow[w]) * brow[-w];
                    if (++cnt >= 16) { acc = barrett_reduce64(acc, p, mu); cnt = 0; }
                }
            }
            uint32_t r = barrett_reduce64(acc, p, mu);
            sB[iv * Ne + ie] = (r == 0u) ? 0u : (p - r);
        }
        __syncthreads();
        cur_v = next_v;
    }

    for (int idx = threadIdx.x; idx < S; idx += blockDim.x) {
        gB[idx] = sB[idx];
    }
}

// ============================================================================
// 5. Full MST / Confluent Heun Perturbation Solver over F_P[[v, e]]/(v^Nv, e^Ne)
//
//    For each task b = (prime, q_mod_p, l, m, n_harm) in batch:
//      Input: bivariate frequency series eps(v, e) = 2 M omega_{mn}(v, e) = O(v^3)
//             and spin-weighted spheroidal eigenvalue lambda(v, e) mod (v^Nv, e^Ne).
//      Computes:
//        1. Renormalized angular momentum shift Delta_nu(v, e) = nu - l
//           solving beta_0(nu) + R_1(nu) + L_{-1}(nu) = 0 exactly to O(v^{Nv-1}, e^{Ne-1})
//           via MST three-term continued-fraction contraction:
//             R_n = -C_{n-1} / (beta_n + R_{n+1})   (n >= 1)
//             L_n = -C_n     / (beta_n + L_{n-1})   (n <= -1)
//           using exact rational C_n = alpha_n * gamma_{n+1} (no sqrt(1-q^2), no i!).
//        2. Outputs Delta_nu(v, e) and MST continued-fraction ratio R_1(v, e)
//           for exact multi-prime CRT reconstruction on host!
// ============================================================================

// Device helpers operating on in-SMEM bivariate series of size S = Nv * Ne
__device__ void smem_zero(uint32_t* dst, int S) {
    for (int i = threadIdx.x; i < S; i += blockDim.x) dst[i] = 0u;
    __syncthreads();
}

__device__ void smem_copy(uint32_t* dst, const uint32_t* src, int S) {
    for (int i = threadIdx.x; i < S; i += blockDim.x) dst[i] = src[i];
    __syncthreads();
}

__device__ void smem_set_const(uint32_t* dst, uint32_t c, int S) {
    for (int i = threadIdx.x; i < S; i += blockDim.x) dst[i] = (i == 0) ? c : 0u;
    __syncthreads();
}

__device__ void smem_add(uint32_t* dst, const uint32_t* a, const uint32_t* b, int S, uint32_t p) {
    for (int i = threadIdx.x; i < S; i += blockDim.x) dst[i] = addmod(a[i], b[i], p);
    __syncthreads();
}

__device__ void smem_sub(uint32_t* dst, const uint32_t* a, const uint32_t* b, int S, uint32_t p) {
    for (int i = threadIdx.x; i < S; i += blockDim.x) dst[i] = submod(a[i], b[i], p);
    __syncthreads();
}

__device__ void smem_scale(uint32_t* dst, const uint32_t* a, uint32_t c, int S, uint32_t p, uint64_t mu) {
    for (int i = threadIdx.x; i < S; i += blockDim.x) dst[i] = mulmod(a[i], c, p, mu);
    __syncthreads();
}

__device__ __noinline__ void smem_mul(
    uint32_t* dst, const uint32_t* a, const uint32_t* b,
    uint32_t* sA, uint32_t* sB,
    int Nv, int Ne, uint32_t p, uint64_t mu
) {
    int S = Nv * Ne;
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        sA[i] = a[i];
        sB[i] = b[i];
    }
    __syncthreads();
    int hv = (Nv + 1) >> 1;
    int he = (Ne + 1) >> 1;
    int n_quads = hv * he;
    for (int q = threadIdx.x; q < n_quads; q += blockDim.x) {
        int iv0 = q / he;
        int ie0 = q % he;
        int iv1 = Nv - 1 - iv0;
        int ie1 = Ne - 1 - ie0;
        dst[iv0 * Ne + ie0] = eval_conv_cell(sA, sB, iv0, ie0, Ne, p, mu);
        if (ie1 != ie0) dst[iv0 * Ne + ie1] = eval_conv_cell(sA, sB, iv0, ie1, Ne, p, mu);
        if (iv1 != iv0) {
            dst[iv1 * Ne + ie0] = eval_conv_cell(sA, sB, iv1, ie0, Ne, p, mu);
            if (ie1 != ie0) dst[iv1 * Ne + ie1] = eval_conv_cell(sA, sB, iv1, ie1, Ne, p, mu);
        }
    }
    __syncthreads();
}

// Invert series A into B using shared memory sA, sB, sT (fits up to 64x64 in 48KB SMEM)
__device__ __noinline__ void smem_inv(
    uint32_t* B_out, const uint32_t* A_in,
    uint32_t* sA, uint32_t* sB, uint32_t* sT,
    int Nv, int Ne, uint32_t p, uint64_t mu
) {
    int S = Nv * Ne;
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        sA[i] = A_in[i];
        sB[i] = 0u;
    }
    __syncthreads();
    if (threadIdx.x == 0) sB[0] = powmod_dev(sA[0], p - 2u, p, mu);
    __syncthreads();

    int cur_e = 1;
    while (cur_e < Ne) {
        int next_e = cur_e << 1;
        if (next_e > Ne) next_e = Ne;
        for (int ie = cur_e + threadIdx.x; ie < next_e; ie += blockDim.x) {
            uint64_t acc = 0ull; int cnt = 0;
            int w0 = ie - cur_e + 1; if (w0 < 0) w0 = 0;
            for (int w = w0; w <= ie; ++w) {
                acc += static_cast<uint64_t>(sA[w]) * sB[ie - w];
                if (++cnt >= 16) { acc = barrett_reduce64(acc, p, mu); cnt = 0; }
            }
            sT[ie] = barrett_reduce64(acc, p, mu);
        }
        __syncthreads();
        for (int ie = cur_e + threadIdx.x; ie < next_e; ie += blockDim.x) {
            uint64_t acc = 0ull; int cnt = 0;
            for (int w = cur_e; w <= ie; ++w) {
                acc += static_cast<uint64_t>(sT[w]) * sB[ie - w];
                if (++cnt >= 16) { acc = barrett_reduce64(acc, p, mu); cnt = 0; }
            }
            uint32_t r = barrett_reduce64(acc, p, mu);
            sB[ie] = (r == 0u) ? 0u : (p - r);
        }
        __syncthreads();
        cur_e = next_e;
    }

    int cur_v = 1;
    while (cur_v < Nv) {
        int next_v = cur_v << 1;
        if (next_v > Nv) next_v = Nv;
        int n_cells = (next_v - cur_v) * Ne;
        for (int idx = threadIdx.x; idx < n_cells; idx += blockDim.x) {
            int iv = cur_v + idx / Ne;
            int ie = idx % Ne;
            uint64_t acc = 0ull; int cnt = 0;
            int u0 = iv - cur_v + 1; if (u0 < 0) u0 = 0;
            for (int u = u0; u <= iv; ++u) {
                const uint32_t* arow = sA + u * Ne;
                const uint32_t* brow = sB + (iv - u) * Ne + ie;
                for (int w = 0; w <= ie; ++w) {
                    acc += static_cast<uint64_t>(arow[w]) * brow[-w];
                    if (++cnt >= 16) { acc = barrett_reduce64(acc, p, mu); cnt = 0; }
                }
            }
            sT[iv * Ne + ie] = barrett_reduce64(acc, p, mu);
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_cells; idx += blockDim.x) {
            int iv = cur_v + idx / Ne;
            int ie = idx % Ne;
            uint64_t acc = 0ull; int cnt = 0;
            for (int u = cur_v; u <= iv; ++u) {
                const uint32_t* trow = sT + u * Ne;
                const uint32_t* brow = sB + (iv - u) * Ne + ie;
                for (int w = 0; w <= ie; ++w) {
                    acc += static_cast<uint64_t>(trow[w]) * brow[-w];
                    if (++cnt >= 16) { acc = barrett_reduce64(acc, p, mu); cnt = 0; }
                }
            }
            uint32_t r = barrett_reduce64(acc, p, mu);
            sB[iv * Ne + ie] = (r == 0u) ? 0u : (p - r);
        }
        __syncthreads();
        cur_v = next_v;
    }
    for (int i = threadIdx.x; i < S; i += blockDim.x) B_out[i] = sB[i];
    __syncthreads();
}

// Compute MST beta_n(nu) in SMEM:
//   beta_n = -lam - 2 + k*(k+1) + eps^2 + eps*(eps - m*q)
//            + eps*(eps - m*q)*(4 + eps^2) / (k*(k+1))
// where s = -2 (so s(s+1) = 2, s^2 = 4) and k = n + l + dnu.
// Scratch workspace needs 4 temporary series: t0, t1, t2, t3.
__device__ void mst_eval_beta(
    uint32_t* out,
    int n_idx, int l_mode, uint32_t mq_mod,
    const uint32_t* dnu, const uint32_t* eps, const uint32_t* eps2,
    const uint32_t* lam,
    uint32_t* t0, uint32_t* t1, uint32_t* t2, uint32_t* t3,
    uint32_t* sA, uint32_t* sB, uint32_t* sT,
    int Nv, int Ne, uint32_t p, uint64_t mu
) {
    int S = Nv * Ne;
    int base_k = n_idx + l_mode;
    uint32_t bk = (base_k >= 0) ? static_cast<uint32_t>(base_k) : (p - static_cast<uint32_t>(-base_k));
    uint32_t bk1 = addmod(bk, 1u, p);

    smem_copy(t0, dnu, S);
    smem_copy(t1, dnu, S);
    if (threadIdx.x == 0) {
        t0[0] = addmod(t0[0], bk, p);
        t1[0] = addmod(t1[0], bk1, p);
    }
    __syncthreads();

    smem_mul(t2, t0, t1, sA, sB, Nv, Ne, p, mu);

    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        uint32_t v = submod(t2[i], lam[i], p);
        v = addmod(v, eps2[i], p);
        if (i == 0) v = submod(v, 2u, p);
        out[i] = v;
    }
    __syncthreads();

    smem_copy(t0, eps, S);
    if (threadIdx.x == 0) t0[0] = submod(t0[0], mq_mod, p);
    __syncthreads();

    smem_mul(t1, eps, t0, sA, sB, Nv, Ne, p, mu);
    smem_add(out, out, t1, S, p);

    smem_inv(t0, t2, sA, sB, sT, Nv, Ne, p, mu);

    smem_copy(t2, eps2, S);
    if (threadIdx.x == 0) t2[0] = addmod(t2[0], 4u, p);
    __syncthreads();

    smem_mul(t3, t1, t2, sA, sB, Nv, Ne, p, mu);
    smem_mul(t2, t3, t0, sA, sB, Nv, Ne, p, mu);
    smem_add(out, out, t2, S, p);
}

__device__ void mst_eval_C(
    uint32_t* out,
    int n_idx, int l_mode, uint32_t mq_mod, uint32_t one_minus_q2,
    const uint32_t* dnu, const uint32_t* eps, const uint32_t* eps2,
    uint32_t* t0, uint32_t* t1, uint32_t* t2, uint32_t* t3,
    uint32_t* sA, uint32_t* sB, uint32_t* sT,
    int Nv, int Ne, uint32_t p, uint64_t mu
) {
    int S = Nv * Ne;
    int base_kp1 = n_idx + l_mode + 1;
    auto to_mod = [p](int val) -> uint32_t {
        int r = val % static_cast<int>(p);
        return static_cast<uint32_t>(r < 0 ? r + static_cast<int>(p) : r);
    };

    smem_copy(t0, dnu, S);
    if (threadIdx.x == 0) t0[0] = addmod(t0[0], to_mod(base_kp1 - 2), p);
    __syncthreads();
    smem_mul(out, t0, t0, sA, sB, Nv, Ne, p, mu);
    smem_add(out, out, eps2, S, p);

    smem_copy(t0, dnu, S);
    if (threadIdx.x == 0) t0[0] = addmod(t0[0], to_mod(base_kp1 + 2), p);
    __syncthreads();
    smem_mul(t1, t0, t0, sA, sB, Nv, Ne, p, mu);
    smem_add(t1, t1, eps2, S, p);

    smem_mul(t2, out, t1, sA, sB, Nv, Ne, p, mu);

    smem_copy(t0, dnu, S);
    if (threadIdx.x == 0) t0[0] = addmod(t0[0], to_mod(base_kp1), p);
    __syncthreads();
    smem_mul(t1, t0, t0, sA, sB, Nv, Ne, p, mu);
    smem_scale(out, t1, one_minus_q2, S, p, mu);

    smem_copy(t0, eps, S);
    if (threadIdx.x == 0) t0[0] = submod(t0[0], mq_mod, p);
    __syncthreads();
    smem_mul(t3, t0, t0, sA, sB, Nv, Ne, p, mu);
    smem_add(out, out, t3, S, p);

    smem_mul(t3, t2, out, sA, sB, Nv, Ne, p, mu);
    smem_mul(out, t3, eps2, sA, sB, Nv, Ne, p, mu);

    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        uint32_t two_d = addmod(dnu[i], dnu[i], p);
        t0[i] = two_d;
        t2[i] = two_d;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        t0[0] = addmod(t0[0], to_mod(2 * base_kp1 - 1), p);
        t2[0] = addmod(t2[0], to_mod(2 * base_kp1 + 1), p);
    }
    __syncthreads();
    smem_mul(t3, t0, t2, sA, sB, Nv, Ne, p, mu);
    smem_mul(t0, t1, t3, sA, sB, Nv, Ne, p, mu);

    smem_inv(t1, t0, sA, sB, sT, Nv, Ne, p, mu);

    smem_mul(t2, out, t1, sA, sB, Nv, Ne, p, mu);
    smem_copy(out, t2, S);
}

__global__ void kernel_mst_solve_batch(
    const uint32_t* __restrict__ eps_in,
    const uint32_t* __restrict__ lam_in,
    const uint32_t* __restrict__ q_mod,
    const int* __restrict__ l_arr,
    const int* __restrict__ m_arr,
    const int* __restrict__ prime_idx,
    const PrimeInfo* __restrict__ pinfos,
    uint32_t* __restrict__ workspace,
    uint32_t* __restrict__ dnu_out,
    uint32_t* __restrict__ r1_out,
    int B, int Nv, int Ne, int n_cf_depth, int n_iters
) {
    extern __shared__ uint32_t smem[];
    int b = blockIdx.x;
    if (b >= B) return;

    int S = Nv * Ne;
    uint32_t* sA = smem;
    uint32_t* sB = smem + S;
    uint32_t* sT = smem + 2 * S;

    PrimeInfo pi = pinfos[prime_idx[b]];
    uint32_t p = pi.p;
    uint64_t mu = pi.mu;

    int l_mode = l_arr[b];
    int m_mode = m_arr[b];
    uint32_t qv = q_mod[b];
    uint32_t m_mod = (m_mode >= 0) ? static_cast<uint32_t>(m_mode) : (p - static_cast<uint32_t>(-m_mode));
    uint32_t mq = mulmod(m_mod, qv, p, mu);
    uint32_t q2 = mulmod(qv, qv, p, mu);
    uint32_t one_minus_q2 = submod(1u, q2, p);

    uint32_t* ws = workspace + static_cast<size_t>(b) * 11 * S;
    uint32_t* dnu   = ws + 0 * S;
    uint32_t* eps   = ws + 1 * S;
    uint32_t* eps2  = ws + 2 * S;
    uint32_t* lam   = ws + 3 * S;
    uint32_t* Rcur  = ws + 4 * S;
    uint32_t* Lcur  = ws + 5 * S;
    uint32_t* beta  = ws + 6 * S;
    uint32_t* t0    = ws + 7 * S;
    uint32_t* t1    = ws + 8 * S;
    uint32_t* t2    = ws + 9 * S;
    uint32_t* t3    = ws + 10 * S;

    smem_copy(eps, eps_in + static_cast<size_t>(b) * S, S);
    smem_copy(lam, lam_in + static_cast<size_t>(b) * S, S);
    smem_zero(dnu, S);
    smem_mul(eps2, eps, eps, sA, sB, Nv, Ne, p, mu);

    uint32_t inv_2lp1 = powmod_dev(static_cast<uint32_t>(2 * l_mode + 1), p - 2u, p, mu);

    for (int it = 0; it < n_iters; ++it) {
        smem_zero(Rcur, S);
        for (int n = n_cf_depth; n >= 1; --n) {
            mst_eval_beta(beta, n, l_mode, mq, dnu, eps, eps2, lam, t0, t1, t2, t3, sA, sB, sT, Nv, Ne, p, mu);
            smem_add(beta, beta, Rcur, S, p);
            mst_eval_C(Rcur, n - 1, l_mode, mq, one_minus_q2, dnu, eps, eps2, t0, t1, t2, t3, sA, sB, sT, Nv, Ne, p, mu);
            smem_inv(t0, beta, sA, sB, sT, Nv, Ne, p, mu);
            smem_mul(t1, Rcur, t0, sA, sB, Nv, Ne, p, mu);
            for (int i = threadIdx.x; i < S; i += blockDim.x) {
                Rcur[i] = (t1[i] == 0u) ? 0u : (p - t1[i]);
            }
            __syncthreads();
        }

        smem_zero(Lcur, S);
        int n_down = (n_cf_depth < l_mode - 1) ? n_cf_depth : (l_mode - 1);
        for (int n = -n_down; n <= -1; ++n) {
            mst_eval_beta(beta, n, l_mode, mq, dnu, eps, eps2, lam, t0, t1, t2, t3, sA, sB, sT, Nv, Ne, p, mu);
            smem_add(beta, beta, Lcur, S, p);
            mst_eval_C(Lcur, n, l_mode, mq, one_minus_q2, dnu, eps, eps2, t0, t1, t2, t3, sA, sB, sT, Nv, Ne, p, mu);
            smem_inv(t0, beta, sA, sB, sT, Nv, Ne, p, mu);
            smem_mul(t1, Lcur, t0, sA, sB, Nv, Ne, p, mu);
            for (int i = threadIdx.x; i < S; i += blockDim.x) {
                Lcur[i] = (t1[i] == 0u) ? 0u : (p - t1[i]);
            }
            __syncthreads();
        }

        mst_eval_beta(beta, 0, l_mode, mq, dnu, eps, eps2, lam, t0, t1, t2, t3, sA, sB, sT, Nv, Ne, p, mu);
        for (int i = threadIdx.x; i < S; i += blockDim.x) {
            uint32_t res = addmod(beta[i], addmod(Rcur[i], Lcur[i], p), p);
            uint32_t step = mulmod(res, inv_2lp1, p, mu);
            dnu[i] = submod(dnu[i], step, p);
        }
        __syncthreads();
    }

    smem_copy(dnu_out + static_cast<size_t>(b) * S, dnu, S);
    smem_copy(r1_out  + static_cast<size_t>(b) * S, Rcur, S);
}

// ============================================================================
// C API for Python/ctypes benchmark & verification harness (includes H2D+D2H!)
// ============================================================================
static inline int next_pow2(int x) {
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}

struct GPUContext {
    PrimeInfo* d_pinfos = nullptr;
    NTTTables* d_ntt = nullptr;
    bool initialized = false;
};

static GPUContext g_ctx;

static void ensure_init() {
    if (g_ctx.initialized) return;
    PrimeInfo h_pinfos[4];
    NTTTables h_ntt[4];
    for (int i = 0; i < 4; ++i) {
        h_pinfos[i] = make_prime_info(PRIMES_HOST[i]);
        build_ntt_tables(PRIMES_HOST[i], h_ntt[i]);
    }
    cudaMalloc(&g_ctx.d_pinfos, 4 * sizeof(PrimeInfo));
    cudaMalloc(&g_ctx.d_ntt, 4 * sizeof(NTTTables));
    cudaMemcpy(g_ctx.d_pinfos, h_pinfos, 4 * sizeof(PrimeInfo), cudaMemcpyHostToDevice);
    cudaMemcpy(g_ctx.d_ntt, h_ntt, 4 * sizeof(NTTTables), cudaMemcpyHostToDevice);

    // Enable >48KB SMEM for 2D NTT and direct kernels on Ada/Ampere
    cudaFuncSetAttribute(kernel_bivar_mul_ntt2d, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    cudaFuncSetAttribute(kernel_bivar_mul_direct, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    cudaFuncSetAttribute(kernel_bivar_inv, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    cudaFuncSetAttribute(kernel_mst_solve_batch, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    g_ctx.initialized = true;
}

extern "C" {

// mode: 0 = auto (direct if Nv<64 && Ne<64 else ntt), 1 = force direct, 2 = force 2D NTT
// Returns kernel_ms and total_e2e_ms (including H2D + D2H).
int gpu_bivar_mul_batch(
    const uint32_t* hA, const uint32_t* hB, uint32_t* hC,
    const int* h_prime_idx,
    int B, int Nv, int Ne, int mode,
    double* out_kernel_ms, double* out_e2e_ms
) {
    ensure_init();
    size_t n_elems = static_cast<size_t>(B) * Nv * Ne;
    size_t bytes = n_elems * sizeof(uint32_t);

    uint32_t *dA = nullptr, *dB = nullptr, *dC = nullptr;
    int *d_pidx = nullptr;
    cudaMalloc(&dA, bytes);
    cudaMalloc(&dB, bytes);
    cudaMalloc(&dC, bytes);
    cudaMalloc(&d_pidx, B * sizeof(int));

    cudaEvent_t ev_start, ev_kstart, ev_kstop, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_kstart);
    cudaEventCreate(&ev_kstop);
    cudaEventCreate(&ev_stop);

    cudaEventRecord(ev_start);
    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pidx, h_prime_idx, B * sizeof(int), cudaMemcpyHostToDevice);

    bool use_ntt = (mode == 2) || (mode == 0 && (Nv >= 64 || Ne >= 64));

    cudaEventRecord(ev_kstart);
    if (!use_ntt) {
        size_t smem_bytes = 2ull * Nv * Ne * sizeof(uint32_t);
        int threads = 256;
        kernel_bivar_mul_direct<<<B, threads, smem_bytes>>>(
            dA, dB, dC, B, Nv, Ne, g_ctx.d_pinfos, d_pidx
        );
    } else {
        int Mv = next_pow2(2 * Nv - 1);
        int Me = next_pow2(2 * Ne - 1);
        if (Mv < 16) Mv = 16;
        if (Me < 16) Me = 16;
        size_t smem_bytes = 2ull * Nv * (Me + 1) * sizeof(uint32_t);
        int threads = 128;
        kernel_bivar_mul_ntt2d<<<B, threads, smem_bytes>>>(
            dA, dB, dC, B, Nv, Ne, Mv, Me, g_ctx.d_pinfos, g_ctx.d_ntt, d_pidx
        );
    }
    cudaEventRecord(ev_kstop);

    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(ev_stop);
    cudaEventSynchronize(ev_stop);

    float kms = 0.0f, ems = 0.0f;
    cudaEventElapsedTime(&kms, ev_kstart, ev_kstop);
    cudaEventElapsedTime(&ems, ev_start, ev_stop);
    if (out_kernel_ms) *out_kernel_ms = static_cast<double>(kms);
    if (out_e2e_ms) *out_e2e_ms = static_cast<double>(ems);

    cudaError_t err = cudaGetLastError();
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_kstart);
    cudaEventDestroy(ev_kstop);
    cudaEventDestroy(ev_stop);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(d_pidx);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

int gpu_bivar_inv_batch(
    const uint32_t* hA, uint32_t* hB,
    const int* h_prime_idx,
    int B, int Nv, int Ne,
    double* out_kernel_ms, double* out_e2e_ms
) {
    ensure_init();
    size_t bytes = static_cast<size_t>(B) * Nv * Ne * sizeof(uint32_t);
    uint32_t *dA = nullptr, *dB = nullptr;
    int *d_pidx = nullptr;
    cudaMalloc(&dA, bytes);
    cudaMalloc(&dB, bytes);
    cudaMalloc(&d_pidx, B * sizeof(int));

    cudaEvent_t ev_start, ev_kstart, ev_kstop, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_kstart);
    cudaEventCreate(&ev_kstop);
    cudaEventCreate(&ev_stop);

    cudaEventRecord(ev_start);
    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pidx, h_prime_idx, B * sizeof(int), cudaMemcpyHostToDevice);

    size_t smem_bytes = 3ull * Nv * Ne * sizeof(uint32_t);
    cudaEventRecord(ev_kstart);
    kernel_bivar_inv<<<B, 256, smem_bytes>>>(dA, dB, B, Nv, Ne, g_ctx.d_pinfos, d_pidx);
    cudaEventRecord(ev_kstop);

    cudaMemcpy(hB, dB, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(ev_stop);
    cudaEventSynchronize(ev_stop);

    float kms = 0.0f, ems = 0.0f;
    cudaEventElapsedTime(&kms, ev_kstart, ev_kstop);
    cudaEventElapsedTime(&ems, ev_start, ev_stop);
    if (out_kernel_ms) *out_kernel_ms = static_cast<double>(kms);
    if (out_e2e_ms) *out_e2e_ms = static_cast<double>(ems);

    cudaError_t err = cudaGetLastError();
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_kstart);
    cudaEventDestroy(ev_kstop);
    cudaEventDestroy(ev_stop);
    cudaFree(dA); cudaFree(dB); cudaFree(d_pidx);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

int gpu_montgomery_inv_batch(
    const uint32_t* h_in_soa, uint32_t* h_out_soa,
    const int* h_prime_idx, int B, int K,
    double* out_kernel_ms, double* out_e2e_ms
) {
    ensure_init();
    size_t bytes = static_cast<size_t>(B) * K * sizeof(uint32_t);
    uint32_t *d_in = nullptr, *d_out = nullptr;
    int *d_pidx = nullptr;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);
    cudaMalloc(&d_pidx, B * sizeof(int));

    cudaEvent_t ev_start, ev_kstart, ev_kstop, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_kstart);
    cudaEventCreate(&ev_kstop);
    cudaEventCreate(&ev_stop);

    cudaEventRecord(ev_start);
    cudaMemcpy(d_in, h_in_soa, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pidx, h_prime_idx, B * sizeof(int), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (B + threads - 1) / threads;
    cudaEventRecord(ev_kstart);
    kernel_montgomery_batch_inv<<<blocks, threads>>>(d_in, d_out, B, K, g_ctx.d_pinfos, d_pidx);
    cudaEventRecord(ev_kstop);

    cudaMemcpy(h_out_soa, d_out, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(ev_stop);
    cudaEventSynchronize(ev_stop);

    float kms = 0.0f, ems = 0.0f;
    cudaEventElapsedTime(&kms, ev_kstart, ev_kstop);
    cudaEventElapsedTime(&ems, ev_start, ev_stop);
    if (out_kernel_ms) *out_kernel_ms = static_cast<double>(kms);
    if (out_e2e_ms) *out_e2e_ms = static_cast<double>(ems);

    cudaError_t err = cudaGetLastError();
    cudaEventDestroy(ev_start); cudaEventDestroy(ev_kstart);
    cudaEventDestroy(ev_kstop); cudaEventDestroy(ev_stop);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_pidx);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

int gpu_mst_solve_batch(
    const uint32_t* h_eps, const uint32_t* h_lam,
    const uint32_t* h_q, const int* h_l, const int* h_m, const int* h_pidx,
    uint32_t* h_dnu, uint32_t* h_r1,
    int B, int Nv, int Ne, int n_cf_depth, int n_iters,
    double* out_kernel_ms, double* out_e2e_ms
) {
    ensure_init();
    size_t S = static_cast<size_t>(Nv) * Ne;
    size_t s_bytes = static_cast<size_t>(B) * S * sizeof(uint32_t);
    size_t ws_bytes = static_cast<size_t>(B) * 11 * S * sizeof(uint32_t);

    uint32_t *d_eps, *d_lam, *d_q, *d_ws, *d_dnu, *d_r1;
    int *d_l, *d_m, *d_pidx;
    cudaMalloc(&d_eps, s_bytes);
    cudaMalloc(&d_lam, s_bytes);
    cudaMalloc(&d_q, B * sizeof(uint32_t));
    cudaMalloc(&d_l, B * sizeof(int));
    cudaMalloc(&d_m, B * sizeof(int));
    cudaMalloc(&d_pidx, B * sizeof(int));
    cudaMalloc(&d_ws, ws_bytes);
    cudaMalloc(&d_dnu, s_bytes);
    cudaMalloc(&d_r1, s_bytes);

    cudaEvent_t ev_start, ev_kstart, ev_kstop, ev_stop;
    cudaEventCreate(&ev_start); cudaEventCreate(&ev_kstart);
    cudaEventCreate(&ev_kstop); cudaEventCreate(&ev_stop);

    cudaEventRecord(ev_start);
    cudaMemcpy(d_eps, h_eps, s_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lam, h_lam, s_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q, B * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_l, h_l, B * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_m, h_m, B * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pidx, h_pidx, B * sizeof(int), cudaMemcpyHostToDevice);

    size_t smem_bytes = 3ull * S * sizeof(uint32_t);
    cudaEventRecord(ev_kstart);
    kernel_mst_solve_batch<<<B, 256, smem_bytes>>>(
        d_eps, d_lam, d_q, d_l, d_m, d_pidx, g_ctx.d_pinfos,
        d_ws, d_dnu, d_r1, B, Nv, Ne, n_cf_depth, n_iters
    );
    cudaEventRecord(ev_kstop);

    cudaMemcpy(h_dnu, d_dnu, s_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_r1, d_r1, s_bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(ev_stop);
    cudaEventSynchronize(ev_stop);

    float kms = 0.0f, ems = 0.0f;
    cudaEventElapsedTime(&kms, ev_kstart, ev_kstop);
    cudaEventElapsedTime(&ems, ev_start, ev_stop);
    if (out_kernel_ms) *out_kernel_ms = static_cast<double>(kms);
    if (out_e2e_ms) *out_e2e_ms = static_cast<double>(ems);

    cudaError_t err = cudaGetLastError();
    cudaEventDestroy(ev_start); cudaEventDestroy(ev_kstart);
    cudaEventDestroy(ev_kstop); cudaEventDestroy(ev_stop);
    cudaFree(d_eps); cudaFree(d_lam); cudaFree(d_q);
    cudaFree(d_l); cudaFree(d_m); cudaFree(d_pidx);
    cudaFree(d_ws); cudaFree(d_dnu); cudaFree(d_r1);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

} // extern "C"
