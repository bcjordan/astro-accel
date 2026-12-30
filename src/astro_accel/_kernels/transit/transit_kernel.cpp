#include <limits>
#include <vector>
#include "upstream/limbdark.h"

// Integrals of the three visible Green basis functions, ALFM 2020.
template<class T> inline void basis(T z,T p,T *s) {
    if (z>=1+p || p==0) {s[0]=M_PI;s[1]=2*M_PI/3;s[2]=0;return;}
    if (z<=p-1) {s[0]=s[1]=s[2]=0;return;}
    // Avoid the sign discontinuity in Lambda1's convention within one ulp.
    if (z!=p && std::abs(z-p)<=std::numeric_limits<T>::epsilon()) z=p;
    exoplanet::limbdark::quad_solution_vector<false,T>(
        std::numeric_limits<T>::epsilon(),z,p,s,nullptr,nullptr);
}

template<class T> void batch(int n,int g,int l,int threads,int share,int emit,
    T width,const T* t,const T* y,const T* err,const T* geo,const T* ld,T* chi,T* flux) {
    std::vector<T> coef(3*l);
    for(int j=0;j<l;j++){
        T a=ld[j],b=ld[l+j],norm=T(M_PI)*(1-a/3-b/6);
        coef[j]=(1-a-T(1.5)*b)/norm;
        coef[l+j]=(a+2*b)/norm;
        coef[2*l+j]=-b/(4*norm);
    }
    int block=share?l:1;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int k=0;k<g*l;k+=block){
        int h=k/l,off=k%l;
        T p=geo[h],b=geo[g+h],epoch=geo[2*g+h],speed=geo[3*g+h];
        std::fill(chi+k,chi+k+block,T(0));
        for(int i=0;i<n;i++){
            T A=0,B=0,C=0;
            for(int q=-3;q<=3;q++){
                T x=speed*((t[i]-epoch)+width*q/7),s[3];
                basis(std::sqrt(b*b+x*x),p,s);
                A+=s[0];B+=s[1];C+=s[2];
            }
            A/=7;B/=7;C/=7;
            #pragma omp simd
            for(int j=0;j<block;j++){
                int m=j+off;
                T f=A*coef[m]+B*coef[l+m]+C*coef[2*l+m];
                T d=(f-y[i])/err[i];
                chi[k+j]+=d*d;
                if(emit) flux[(size_t)(k+j)*n+i]=f;
            }
        }
    }
}
#define API(T,name) extern "C" void name(int n,int g,int l,int threads,int share,int emit,T w, \
const T*t,const T*y,const T*e,const T*geo,const T*ld,T*c,T*f){ \
batch(n,g,l,threads,share,emit,w,t,y,e,geo,ld,c,f); }
API(double,run64)
API(float,run32)
