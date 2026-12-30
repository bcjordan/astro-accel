#include <cmath>
#include <vector>
#include <algorithm>

// Rows of orbit are (period, eccentricity, initial mean anomaly).
// Coefficients are (K cos omega, -K sin omega).
template<class T>
void scan(int n,int m,int k,const T*t,const T*y,const T*w,const T*orbit,
          const T*a,const T*b,T*out){
    T sw=0,sy=0;
    for(int j=0;j<n;j++){sw+=w[j];sy+=w[j]*y[j];}
    sy/=sw;
    const T pi=std::acos(T(-1)),tau=2*pi;
    std::vector<T> x(n),z(n);
    for(int i=0;i<m;i++){
        const T p=orbit[3*i],e=orbit[3*i+1],phase=orbit[3*i+2];
        T mx=0,mz=0;
        for(int j=0;j<n;j++){
            T M=std::remainder(tau*t[j]/p+phase,tau);
            T E=M+std::copysign(T(.85)*e,M);
            for(int l=0;l<16;l++){
                T s=e*std::sin(E),d=1-e*std::cos(E),f=E-s-M;
                T step=f/(d-T(.5)*f*s/d);
                E-=step;
                if(std::abs(step)<(sizeof(T)==8?2e-15:2e-7)) break;
            }
            T c=std::cos(E),h=1/(1-e*c);
            x[j]=(c-e)*h; z[j]=std::sqrt(1-e*e)*std::sin(E)*h;
            mx+=w[j]*x[j];mz+=w[j]*z[j];
        }
        mx/=sw;mz/=sw;
        T xx=0,xz=0,zz=0,xy=0,zy=0;
        for(int j=0;j<n;j++){
            T u=x[j]-mx,v=z[j]-mz,r=y[j]-sy;
            xx+=w[j]*u*u;xz+=w[j]*u*v;zz+=w[j]*v*v;
            xy+=w[j]*u*r;zy+=w[j]*v*r;
        }
        T* __restrict__ row=out+i*k;
        #pragma GCC ivdep
        for(int l=0;l<k;l++)
            row[l]=a[l]*(2*xy-xx*a[l]-2*xz*b[l])+b[l]*(2*zy-zz*b[l]);
    }
}
#define API(name,T) extern "C" void name(int n,int m,int k,const T*t,const T*y,const T*w,const T*o,const T*a,const T*b,T*r){scan(n,m,k,t,y,w,o,a,b,r);}
API(rv64,double)
API(rv32,float)
