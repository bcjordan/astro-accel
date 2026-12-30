// Stationary OU innovations, vectorized across independent amplitudes.
// GNU libmvec AVX2 vector log ABI. Input times are relative, sorted doubles.
#include <cmath>
#include <immintrin.h>
extern "C" __m256d _ZGVdN4v_log(__m256d);
extern "C" __m256 _ZGVdN8v_logf(__m256);
inline __m256d vlog(__m256d x){ return _ZGVdN4v_log(x); }
inline __m256 vlog(__m256 x){ return _ZGVdN8v_logf(x); }

template<class T, class V>
void scan(int n,int k,int m,const double*t,const double*y,const double*err,
          const double*tau,const double*amp,double*out){
    constexpr int W=32/sizeof(T);
    // Interface requires m=32. Keep all amplitudes live across each epoch.
    constexpr int B=32/W;
    V a2[B], mu[B], p[B], cost[B];
    for(int b=0;b<B;b++) for(int j=0;j<W;j++){
        T a=amp[b*W+j];
        a2[b][j]=a*a;
    }
    for(int l=0;l<k;l++){
        for(int b=0;b<B;b++){
            mu[b]=V{}; p[b]=a2[b]; cost[b]=V{};
        }
        for(int i=0;i<n;i++){
            T r=T(err[i])*T(err[i]), obs=y[i];
            T h=i+1<n ? T((t[i+1]-t[i])/tau[l]) : 0;
            T phi=std::exp(-h), q=-std::expm1(-2*h);
            for(int b=0;b<B;b++){
                V s=p[b]+r, e=obs-mu[b], inv=T(1)/s;
                V gain=p[b]*inv;
                cost[b]+=vlog(s)+e*e*inv;
                mu[b]=phi*(mu[b]+gain*e);
                p[b]=(phi*phi*r)*gain+q*a2[b];
            }
        }
        for(int b=0;b<B;b++) for(int j=0;j<W;j++)
            out[l*m+b*W+j]=-0.5*(cost[b][j]+n*1.8378770664093455);
    }
}
extern "C" int grid(int fp,int n,int k,int m,const double*t,const double*y,
 const double*err,const double*tau,const double*amp,double*out){
    if(m!=32 || n<=0 || k<=0) return -1;
    if(fp==64) scan<double,__m256d>(n,k,m,t,y,err,tau,amp,out);
    else if(fp==32) scan<float,__m256>(n,k,m,t,y,err,tau,amp,out);
    else return -1;
    return 0;
}
