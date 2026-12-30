#include "common.h"
#include <fftw3.h>
#include <omp.h>
#include <vector>
#include <algorithm>

template<int P> void paint(const double *x,int m,int n,double shift,double *grid,int nt){
    // Stable counting sort into x slabs. Same-color stencils never overlap.
    std::vector<int> end(n+1),order(m);
    for(int i=0;i<m;i++) ++end[origin<P>(x[4*i]-shift)&(n-1)];
    for(int i=1;i<=n;i++) end[i]+=end[i-1];
    for(int i=m-1;i>=0;i--) order[--end[origin<P>(x[4*i]-shift)&(n-1)]]=i;
    #pragma omp parallel num_threads(nt)
    {
        for(int color=0;color<4;color++){
            #pragma omp for schedule(dynamic,1)
            for(int s=color;s<n;s+=4)
                for(int t=end[s];t<end[s+1];t++){
                    auto q=x+4*order[t];
                    double a[P],b[P],c[P];
                    stencil<P>(q[0]-shift,a,n);
                    int y=stencil<P>(q[1]-shift,b,n),z=stencil<P>(q[2]-shift,c,n);
                    for(int u=0;u<P;u++) for(int v=0;v<P;v++){
                        int row=(((s+u)&(n-1))*n+((y+v)&(n-1)))*n;
                        double f=q[3]*a[u]*b[v];
                        for(int l=0;l<P;l++) grid[row+((z+l)&(n-1))]+=f*c[l];
                    }
                }
        }
    }
}
extern "C" int run(double *x,int m,int n,int p,double *g,double shot,double *out,int nt){
    int size=n*n*n,h=n*n*(n/2+1);
    std::vector<double> grid(size),f(4*h);
    fftw_init_threads();
    fftw_plan_with_nthreads(nt);
    auto plan=fftw_plan_dft_r2c_3d(n,n,n,grid.data(),(fftw_complex*)f.data(),FFTW_ESTIMATE);
    if(!plan) return 1;
    for(int k=0;k<2;k++){
        if(k) std::fill(grid.begin(),grid.end(),0.);
        (p==2?paint<2>:paint<3>)(x,m,n,.5*k,grid.data(),nt);
        double sum=0;
        #pragma omp parallel for simd reduction(+:sum) num_threads(nt)
        for(int i=0;i<size;i++) sum+=grid[i];
        out[16+k]=sum;
        fftw_execute_dft_r2c(plan,grid.data(),(fftw_complex*)(f.data()+2*h*k));
    }
    fftw_destroy_plan(plan);
    #pragma omp parallel for num_threads(nt)
    for(int t=0;t<(h+255)/256;t++)
        for(int i=t*256;i<std::min(h,t*256+256);i++)
            accumulate(i,f.data(),f.data()+2*h,g,shot,out+18+16*t);
    return 0;
}
