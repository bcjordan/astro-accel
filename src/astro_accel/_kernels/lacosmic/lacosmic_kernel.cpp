#include <cmath>
#include <immintrin.h>
#define FN inline
#include "common.h"
using T=__m256d;
#define EX(i,j) {T lo=_mm256_min_pd(a[i],a[j]);a[j]=_mm256_max_pd(a[i],a[j]);a[i]=lo;}
#include "net.h"
template<int K> void median(double *src,double *dst,int w,int h){
    constexpr int R=K/2;
    #pragma omp parallel for schedule(static)
    for(int y=0;y<h;y++)for(int x=0;x<w;x+=4){
        T v[K*K];
        for(int j=-R;j<=R;j++){
            auto p=src+w*clampi(y+j,h);
            for(int k=-R;k<=R;k++){
                int z=x+k;
                v[(j+R)*K+k+R]=(z>=0 && z+3<w)?_mm256_loadu_pd(p+z):
                    _mm256_setr_pd(p[clampi(z,w)],p[clampi(z+1,w)],p[clampi(z+2,w)],p[clampi(z+3,w)]);
            }
        }
        T r=K==3?med3(v):K==5?med5(v):med7(v);
        if(x+3<w)_mm256_storeu_pd(dst+y*w+x,r);
        else for(int k=0;k<w-x;k++)dst[y*w+x+k]=r[k];
    }
}
#define MED(K,X,Y) median<K>(X,Y,w,h)
#define PASS(OP) _Pragma("omp parallel for schedule(static)") \
    for(int i=0;i<w*h;i++)stage(OP,i,ARGS)
extern "C" int run(PARAMS){ITERATE return 0;}
