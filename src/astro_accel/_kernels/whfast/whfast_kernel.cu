#include "whfast_kernel.cpp"
extern "C" __global__ void advance(REAL*x,const REAL*m,const REAL*H,REAL*f,int B,int n,REAL h){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<B)integrate<NB>(x+j,m+j,H+j,f+j,B,n,h);
}
