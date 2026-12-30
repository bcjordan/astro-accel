#pragma once
#include <cmath>
#ifdef __CUDACC__
#define FN __device__ inline
#else
#define FN inline
#endif
// n is a power of two. Coordinates are in cells.
template<int P> FN int origin(double x){
    return int(floor(x+(P==3?.5:0)))-(P==3);
}
template<int P> FN int stencil(double x,double *w,int n){
    int i=origin<P>(x);
    // Subtract the integer center once to avoid double rounding near zero.
    double d=x-(i+(P==3));
    if(P==2){ w[0]=1-d; w[1]=d; }
    else { w[0]=.5*(.5-d)*(.5-d); w[1]=.75-d*d; w[2]=.5*(.5+d)*(.5+d); }
    return i&(n-1);
}
// g holds phase, inverse squared window, multiplicity and Legendre weight.
FN void accumulate(int i,const double *a,const double *b,const double *g,
                   double shot,double *out){
    g+=5*i;
    int j=int(g[0]);
    if(j<0) return;
    double re=a[2*i]+g[1]*b[2*i]-g[2]*b[2*i+1];
    double im=a[2*i+1]+g[1]*b[2*i+1]+g[2]*b[2*i];
    double v=((re*re+im*im)*g[3]-shot)*(1+(g[0]>j));
    out[j]+=v;
    out[j+8]+=v*g[4];
}
