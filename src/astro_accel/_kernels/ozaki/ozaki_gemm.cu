// Row-major, one independent power-of-two scale per vector.
// Compile with nvcc -std=c++17 -O3 -arch=sm_89 --shared -Xcompiler=-fPIC -lcublas.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cub/block/block_reduce.cuh>
#include <cstdint>
#include <cmath>

namespace {
using U = unsigned long long;
constexpr int threads = 256;
constexpr U hidden = 1ULL << 52;
struct Range { int lo, hi; };
struct Join {
    __device__ Range operator()(Range a, Range b) const {
        return {min(a.lo,b.lo), max(a.hi,b.hi)};
    }
};
struct Energy {
    double residual, total;
    __device__ Energy operator+(const Energy& v) const {
        return {residual + v.residual, total + v.total};
    }
};

// Aligned signed-magnitude truncation. Mantissa extraction avoids accumulating
// floating-point roundoff across slices. Padded rows and pixels write zeros.
template<int S, bool Reverse>
__global__ void split(const double* x, int rows, int k, int pitch, int b,
                      int8_t* out, int* exponent, int* status) {
    using R = cub::BlockReduce<Range,threads>;
    using E = cub::BlockReduce<Energy,threads>;
    __shared__ typename R::TempStorage rs;
    __shared__ typename E::TempStorage es;
    __shared__ int top;
    int row = blockIdx.x, t = threadIdx.x;
    Range r{2048,-1};
    if (row < rows) {
        for (int p=t; p<k; p+=threads) {
            U u = __double_as_longlong(x[size_t(row)*k+p]) & 0x7fffffffffffffffULL;
            int e = u >> 52;
            if (u) r = Join{}(r,{e,e});
        }
    }
    Range limits = R(rs).Reduce(r,Join{});
    if (!t) {
        bool empty = limits.hi < 0;
        top = empty ? 1022 : limits.hi;
        exponent[row] = empty ? -2048 : top-1022;
        if (!empty && (limits.hi>1423 || limits.lo<623)) atomicOr(status,1);
        if (limits.hi-limits.lo>48) atomicOr(status,2);
    }
    __syncthreads();
    Energy en{0.,0.};
    for (int p=t; p<pitch; p+=threads) {
        double v = row<rows && p<k ? x[size_t(row)*k+p] : 0.;
        U u = __double_as_longlong(v);
        int gap = top-int((u>>52)&2047);
        U m = v==0. ? 0 : (u & (hidden-1)) | hidden;
        int mask = (1<<b)-1;
        #pragma unroll
        for (int i=0;i<S;++i) {
            int shift = 53 + gap - (i+1)*b;
            U digit = shift>=64 ? 0 : (shift>=0 ? m>>shift : m<<(-shift));
            int q = int(digit) & mask;
            int j = Reverse ? S-1-i : i;
            out[(size_t(row)*S+j)*pitch+p] = int8_t((u>>63) ? -q : q);
        }
        // Compute the discarded suffix directly, including gaps >= S*b.
        int drop = min(53,max(0,53+gap-S*b));
        U rm = m & ((1ULL<<drop)-1);
        double scale = __longlong_as_double(U(1023-53-min(gap,900))<<52);
        double z = double(rm)*scale, w = double(m)*scale;
        en.residual += z*z;
        en.total += w*w;
    }
    Energy sum = E(es).Sum(en);
    if (!t && sum.residual>1.e-30*sum.total) atomicOr(status,4);
}

template<int S, bool Batch>
__global__ void assemble(const int* partial, int m, int n, int mp, int np,
                         int k, int b, const int* ea, const int* eb,
                         double* c, int* status) {
    size_t idx = size_t(blockIdx.x)*threads+threadIdx.x;
    if (idx>=size_t(m)*n) return;
    int row=idx/n, col=idx%n;
    size_t at=size_t(row)*np+col, area=size_t(mp)*np;
    if (ea[row]==-2048 || eb[col]==-2048) { c[idx]=0.; return; }
    int d[S];
    #pragma unroll
    for (int h=0;h<S;++h) d[h]=0;
    if constexpr (Batch) {
        int plane=0;
        #pragma unroll
        for (int i=0;i<S;++i) {
            #pragma unroll
            for (int j=0;j<S-i;++j)
                d[i+j]+=partial[area*(plane++)+at];
        }
    } else {
        #pragma unroll
        for (int h=0;h<S;++h) d[h]=partial[area*h+at];
    }
    // Sum the first three diagonals exactly. Only the small remaining tail
    // undergoes multiple roundings before the final addition.
    double base=double(1<<b), inv=__longlong_as_double(U(1023-b)<<52);
    double head=(double(d[0])*base+d[1])*base+d[2], tail=0.;
    #pragma unroll
    for (int h=S-1;h>=3;--h) tail=tail*inv+d[h];
    double y=(head+tail*inv)*(inv*inv*inv*inv);
    if (fabs(y)<2.e-5*k)
        atomicOr(status,8);
    int power=ea[row]+eb[col];
    c[idx]=abs(power)<=900 ? y*__longlong_as_double(U(1023+power)<<52)
                           : ldexp(y,power);
}

#define BLAS(call) do { int err=(call); if(err) return 10000+err; } while(0)
#define CUDA(call) do { int err=(call); if(err) return err; } while(0)
struct Args {
    cublasHandle_t handle;
    cudaStream_t stream;
    int m,k,n,mp,kp,np,b;
    const double *a,*bt;
    double *c;
    int8_t *as,*bs;
    int *ea,*eb,*partial,*status;
};

template<int S>
int run(const Args& x, bool batch) {
    auto [handle,stream,m,k,n,mp,kp,np,b,a,bt,c,as,bs,ea,eb,partial,status]=x;
    CUDA(cudaMemsetAsync(status,0,sizeof(int),stream));
    split<S,false><<<mp,threads,0,stream>>>(a,m,k,kp,b,as,ea,status);
    split<S,true><<<np,threads,0,stream>>>(bt,n,k,kp,b,bs,eb,status);
    CUDA(cudaGetLastError());
    int one=1, zero=0;
    long long area=1LL*mp*np;
    // Tensor-friendly TN: column-major output is the transpose of row-major C.
    // Packed B runs backwards. One (h+1)*kp dot equals the full diagonal h.
    int plane=0;
    for(int h=0;h<S;++h) {
        auto left=bs+(S-1-h)*kp;
        if(batch) {
            BLAS(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,
                 np,mp,kp,&one,left,CUDA_R_8I,S*kp,0,as,CUDA_R_8I,S*kp,kp,
                 &zero,partial+area*plane,CUDA_R_32I,np,area,S-h,
                 CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            plane+=S-h;
        } else {
            BLAS(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,np,mp,kp*(h+1),
                 &one,left,CUDA_R_8I,S*kp,as,CUDA_R_8I,S*kp,&zero,
                 partial+area*h,CUDA_R_32I,np,CUBLAS_COMPUTE_32I,
                 CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
    int blocks=(size_t(m)*n+threads-1)/threads;
    if(batch) assemble<S,true><<<blocks,threads,0,stream>>>(partial,m,n,mp,np,k,b,ea,eb,c,status);
    else assemble<S,false><<<blocks,threads,0,stream>>>(partial,m,n,mp,np,k,b,ea,eb,c,status);
    CUDA(cudaGetLastError());
    return 0;
}
} // namespace

extern "C" int multiply(cublasHandle_t handle,cudaStream_t stream,
        int m,int k,int n,int mp,int kp,int np,int b,int s,int batch,
        const void* a,const void* B,void* c,const double* bt,int8_t* as,int8_t* bs,
        int* ea,int* eb,int* partial,int* status) {
    BLAS(cublasSetStream(handle,stream));
    if(s==0) {
        double one=1.,zero=0.;
        BLAS(cublasDgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&one,
              (const double*)B,n,(const double*)a,k,&zero,(double*)c,n));
        return 0;
    }
    if(s==1) {
        float one=1.f,zero=0.f;
        BLAS(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&one,
             B,CUDA_R_32F,n,a,CUDA_R_32F,k,&zero,c,CUDA_R_32F,n,
             CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
        return 0;
    }
    Args x{handle,stream,m,k,n,mp,kp,np,b,(const double*)a,bt,(double*)c,as,bs,ea,eb,partial,status};
    switch(s) {
        case 4:return run<4>(x,batch);
        case 6:return run<6>(x,batch);
        case 7:return run<7>(x,batch);
        case 8:return run<8>(x,batch);
        case 9:return run<9>(x,batch);
        case 10:return run<10>(x,batch);
        default:return -1;
    }
}
