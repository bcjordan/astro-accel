#include "kernels.cu"
// Each tile fits its triangular Gram and RHS in private cache.
extern "C" void gram_kernel(int n,const double *a,const double *t,double *out){
    #pragma omp parallel for
    for(int q=0;q<(n+511)/512;q++){
        double *g=out+q*30*31;
        for(int i=q*512;i<n && i<(q+1)*512;i++){
            const double *m=a+i*30;
            for(int j=0;j<30;j++){
                #pragma omp simd
                for(int k=j;k<30;k++)g[j*31+k]+=m[j]*m[k];
                g[j*31+30]+=m[j]*t[i];
            }
        }
    }
}
