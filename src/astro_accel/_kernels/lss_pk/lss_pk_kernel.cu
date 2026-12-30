#include "common.h"
#include <cub/device/device_radix_sort.cuh>
#include <cufft.h>
#include <vector>
template<int P> __global__ void keys(double4 *x,int m,int n,double shift,int *key,int *idx){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m) return;
    double4 q=x[i];
    int a=origin<P>(q.x-shift)&(n-1), b=origin<P>(q.y-shift)&(n-1);
    key[i]=(a*n+b)*n+(origin<P>(q.z-shift)&(n-1));
    idx[i]=i;
}
template<int P> __global__ void paint(double4 *x,int m,int n,double shift,int *order,double *grid){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m) return;
    double4 q=x[order?order[i]:i];
    double a[P],b[P],c[P];
    int r=stencil<P>(q.x-shift,a,n),s=stencil<P>(q.y-shift,b,n),t=stencil<P>(q.z-shift,c,n);
    unsigned mask=order?__match_any_sync(__activemask(),(r*n+s)*n+t):0;
    int lane=threadIdx.x%32, leader=__ffs(mask)-1;
    for(int u=0;u<P;u++) for(int v=0;v<P;v++) for(int l=0;l<P;l++){
        int j=(((r+u)&(n-1))*n+((s+v)&(n-1)))*n+((t+l)&(n-1));
        double val=q.w*a[u]*b[v]*c[l];
        if(!order || __popc(mask)==1) atomicAdd(grid+j,val);
        else {
            double sum=0;
            for(unsigned bits=mask;bits;bits&=bits-1)
                sum+=__shfl_sync(mask,val,__ffs(bits)-1);
            if(lane==leader) atomicAdd(grid+j,sum);
        }
    }
}
__global__ void reduce(double *f,int h,double *g,double shot,double *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    double a[16]={};
    if(i<h) accumulate(i,f,f+2*h,g,shot,a);
    for(int j=0;j<16;j++){
        double x=a[j];
        for(int d=16;d;d/=2) x+=__shfl_down_sync(0xffffffff,x,d);
        if(threadIdx.x%32==0) out[(i/32)*16+j]=x;
    }
}
struct Buffer {
    void *p=nullptr;
    ~Buffer(){if(p) cudaFree(p);}
};
struct Plan {
    cufftHandle id=0;
    ~Plan(){if(id) cufftDestroy(id);}
};
#define CHECK(x) if((x)!=0) return __LINE__
#define ALLOC(T,name,count) Buffer name##buf; CHECK(cudaMalloc(&name##buf.p,sizeof(T)*(count))); T *name=(T*)name##buf.p
extern "C" int run(double *x,int m,int n,int p,double *geom,double shot,double *out,int sorted){
    int size=n*n*n,h=n*n*(n/2+1),blocks=(h+255)/256;
    ALLOC(double4,pos,m);
    ALLOC(double,grid,size);
    ALLOC(double,f,4*h);
    ALLOC(double,g,5*h);
    ALLOC(double,partial,blocks*128);
    ALLOC(int,tmp,sorted?4*m:1);
    CHECK(cudaMemcpy(pos,x,32ull*m,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g,geom,40ull*h,cudaMemcpyHostToDevice));
    Plan plan;
    CHECK(cufftPlan3d(&plan.id,n,n,n,CUFFT_D2Z));
    for(int k=0;k<2;k++){
        CHECK(cudaMemset(grid,0,8ull*size));
        int *order=nullptr;
        if(sorted){
            if(p==2) keys<2><<<(m+255)/256,256>>>(pos,m,n,.5*k,tmp,tmp+m);
            else keys<3><<<(m+255)/256,256>>>(pos,m,n,.5*k,tmp,tmp+m);
            size_t bytes=0;
            order=tmp+3*m;
            CHECK(cub::DeviceRadixSort::SortPairs(nullptr,bytes,tmp,tmp+2*m,tmp+m,order,m));
            ALLOC(char,work,bytes);
            CHECK(cub::DeviceRadixSort::SortPairs(work,bytes,tmp,tmp+2*m,tmp+m,order,m));
        }
        if(p==2) paint<2><<<(m+255)/256,256>>>(pos,m,n,.5*k,order,grid);
        else paint<3><<<(m+255)/256,256>>>(pos,m,n,.5*k,order,grid);
        CHECK(cudaGetLastError());
        CHECK(cufftExecD2Z(plan.id,grid,(cufftDoubleComplex*)(f+2*h*k)));
        CHECK(cudaMemcpy(out+16+k,f+2*h*k,8,cudaMemcpyDeviceToHost));
    }
    reduce<<<blocks,256>>>(f,h,g,shot,partial);
    CHECK(cudaMemcpy(out+18,partial,blocks*128ull*8,cudaMemcpyDeviceToHost));
    return 0;
}
