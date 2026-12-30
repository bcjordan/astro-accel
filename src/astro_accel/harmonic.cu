// Compile with NVRTC. One block per window, W warps cooperate on a 41-value reduction.
template<typename T>
__device__ __forceinline__ T sum_warp(T x){
    #pragma unroll
    for(int d=16; d; d/=2) x+=__shfl_down_sync(0xffffffff,x,d);
    return x;
}
template<class T, int W>
__device__ __forceinline__ void paired(int n,int replicas,const double *p,const double *w,const double *t,double *out){
    const int r=blockIdx.x, src=r/replicas, tid=threadIdx.x, warp=tid/32, lane=tid%32;
    T acc[41]={};
    for(int i=tid;i<n;i+=32*W){
        size_t pos=size_t(r)*n+i;
        T c,s,wt=w[size_t(src)*n+i],ang=T(p[pos])*T(6.2831853071795864769);
        sincos(ang,&s,&c);
        T re=wt*c,im=wt*s;
        acc[40]+=wt*wt;
        #pragma unroll
        for(int k=0;k<20;++k){
            acc[2*k]+=re; acc[2*k+1]+=im;
            T u=re*c-im*s; im=re*s+im*c; re=u;
        }
    }
    __shared__ T tmp[W][41];
    #pragma unroll
    for(int j=0;j<41;++j){
        T v=sum_warp(acc[j]);
        if(lane==0) tmp[warp][j]=v;
    }
    __syncthreads();
    if(tid==0){
        T z=0,h=0,dot=0;
        #pragma unroll
        for(int u=1;u<W;++u) tmp[0][40]+=tmp[u][40];
        T sc=T(2)/tmp[0][40];
        for(int k=0;k<20;++k){
            T re=0,im=0;
            #pragma unroll
            for(int u=0;u<W;++u){ re+=tmp[u][2*k]; im+=tmp[u][2*k+1]; }
            dot+=re*T(t[40*src+2*k])+im*T(t[40*src+2*k+1]);
            z+=re*re+im*im;
            h=max(h,z*sc-T(4*k));
        }
        out[2ULL*r]=h; out[2ULL*r+1]=dot*sqrt(sc);
    }
}

// Plain entry names keep NVRTC independent of template name lowering.
#define ENTRY(W) \
extern "C" __global__ void paired##W(int n, int replicas, const double *p, \
                                     const double *w, const double *t, double *out) { \
    paired<double,W>(n,replicas,p,w,t,out); \
}
ENTRY(1)
ENTRY(2)
ENTRY(4)
ENTRY(8)
