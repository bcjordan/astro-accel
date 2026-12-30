#include <immintrin.h>
#include <cmath>
struct Cell {
    int count;
    double sum, square;
    void add(double y) { ++count; sum+=y; square+=y*y; }
};
extern "C" void scan(const double *t,const double *y,const double *f,
                     double *out,int n,int m,double total,int threads,int simd) {
#pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<m;i++){
        Cell h[64]={};
        int j=0;
        if(simd){
            auto freq=_mm256_set1_pd(f[i]);
            for(;j+4<=n;j+=4){
                auto v=_mm256_mul_pd(freq,_mm256_loadu_pd(t+j));
                auto p=_mm256_sub_pd(v,_mm256_floor_pd(v));
                int idx[4];
                _mm_storeu_si128((__m128i*)idx,_mm256_cvttpd_epi32(_mm256_mul_pd(p,_mm256_set1_pd(64))));
                for(int l=0;l<4;l++) h[idx[l]&63].add(y[j+l]);
            }
        }
        for(;j<n;j++){
            double v=t[j]*f[i];
            h[int((v-std::floor(v))*64)&63].add(y[j]);
        }
        double w[2]={};
        int k[2]={};
        for(int b=0;b<64;b++){
            auto a=h[b],z=h[(b+1)&63];
            int c=a.count+z.count;
            double s=a.sum+z.sum;
            if(c){k[b&1]++; w[b&1]+=a.square+z.square-s*s/c;}
        }
        out[2*i]=(w[0]+w[1])*(n-1)/((2*n-k[0]-k[1])*total);
        out[2*i+1]=k[0]>1?(total-w[0])*(n-k[0])/((k[0]-1)*w[0]):NAN;
    }
}
