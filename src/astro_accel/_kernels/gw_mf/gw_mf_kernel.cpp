// Interleaved complex bins [bank,16,n]. Tile over time for cache locality.
#include <cmath>
#include <immintrin.h>
extern "C" void reduce16(const double *z,double *out,int b,int n,int threads){
#pragma omp parallel for collapse(2) num_threads(threads)
 for(int m=0;m<b;m++) for(int t=0;t<n;t+=256){
  for(int i=t;i<t+256;i+=4){
   auto x=_mm256_setzero_pd(),y=x,e=x;
   for(int j=0;j<16;j++){
    auto p=z+2*((16*m+j)*n+i);
    auto a=_mm256_loadu_pd(p),c=_mm256_loadu_pd(p+4);
    auto r=_mm256_unpacklo_pd(a,c),s=_mm256_unpackhi_pd(a,c);
    x+=r; y+=s; e+=r*r+s*s;
   }
   auto power=x*x+y*y;
   auto chi=(e*_mm256_set1_pd(16)-power)*_mm256_set1_pd(1./30);
   auto base=out+4*m*n+i;
   _mm256_storeu_pd(base,_mm256_permute4x64_pd(x,216));
   _mm256_storeu_pd(base+n,_mm256_permute4x64_pd(y,216));
   _mm256_storeu_pd(base+2*n,_mm256_permute4x64_pd(chi,216));
   _mm256_storeu_pd(base+3*n,_mm256_permute4x64_pd(_mm256_sqrt_pd(power),216));
   for(int k=0;k<4;k++){
    double q=base[2*n+k];
    if(q>1)base[3*n+k]*=std::pow(.5*(1+q*q*q),-1./6);
   }
  }
 }
}
