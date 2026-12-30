#include <cuda_runtime.h>
#define FN __device__ __forceinline__
#include "common.h"
using T=double;
#define EX(i,j) {T lo=fmin(a[i],a[j]);a[j]=fmax(a[i],a[j]);a[i]=lo;}
#include "net.h"
template<int K,bool tiled> __global__ void median(double *src,double *dst,int w,int h){
    constexpr int W=32+K-1,H=8+K-1,R=K/2;
    __shared__ double tile[W*H];
    int x0=blockIdx.x*32,y0=blockIdx.y*8;
    int x=x0+threadIdx.x,y=y0+threadIdx.y;
    if(tiled){
        for(int j=threadIdx.y*32+threadIdx.x;j<W*H;j+=256)
            tile[j]=src[clampi(y0+j/W-R,h)*w+clampi(x0+j%W-R,w)];
        __syncthreads();
    }
    if(x>=w||y>=h)return;
    T v[K*K];
    #pragma unroll
    for(int j=0;j<K*K;j++)
        v[j]=tiled?tile[(threadIdx.y+j/K)*W+threadIdx.x+j%K]:
            src[clampi(y+j/K-R,h)*w+clampi(x+j%K-R,w)];
    dst[y*w+x]=K==3?med3(v):K==5?med5(v):med7(v);
}
template<int OP> __global__ void pass(PARAMS){
    int i=blockIdx.x*256+threadIdx.x;
    if(i<w*h)stage(OP,i,ARGS);
}
#define MED(K,X,Y) median<K,tiled><<<grid,dim3(32,8)>>>(X,Y,w,h)
#define PASS(OP) pass<OP><<<(w*h+255)/256,256>>>(ARGS)
template<bool tiled> void launch(PARAMS){
    dim3 grid((w+31)/32,(h+7)/8);
    ITERATE
}
#define CHECK(call) if((err=(call))!=cudaSuccess){cudaFree(p);return int(err);}
extern "C" int run(double *input,B *output,int w,int h,int mode){
    size_t n=size_t(w)*h, bytes=n*sizeof(double);
    double *p=nullptr; cudaError_t err;
    CHECK(cudaMalloc(&p,n*51))
    B *q=(B*)(p+6*n);
    CHECK(cudaMemcpy(p,input,bytes,cudaMemcpyHostToDevice))
    CHECK(cudaMemset(q+2*n,0,n))
    (mode?launch<true>:launch<false>)(p,p+n,p+2*n,p+3*n,p+4*n,p+5*n,q,q+n,q+2*n,w,h);
    CHECK(cudaGetLastError())
    CHECK(cudaMemcpy(input,p,bytes,cudaMemcpyDeviceToHost))
    CHECK(cudaMemcpy(output,q+2*n,n,cudaMemcpyDeviceToHost))
    return int(cudaFree(p));
}
