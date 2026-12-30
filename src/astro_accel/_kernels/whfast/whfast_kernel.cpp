// SoA [planet,component,clone]. Compile with contraction disabled.
#ifdef __CUDACC__
#define FN __device__ __forceinline__
#define UNROLL _Pragma("unroll")
#else
#include <cmath>
#include <immintrin.h>
#define FN inline
#define UNROLL
using vec=double __attribute__((vector_size(32)));
inline vec root(vec x){return _mm256_sqrt_pd(x);}
inline vec mask(vec x,vec y){return (x<y)?vec{1,1,1,1}:vec{};}
#endif
template<class T> FN T root(T x){return sqrt(x);}
template<class T> FN T mask(T x,T y){return T(x<y);}
template<class T> FN T dot3(T *a,T *b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}

template<int N,class T,class S>
FN void integrate(T *state,const T *mass,const T *hill,T *out,int B,int n,S h){
#ifdef STREAM_HILL
    const volatile T *limits=hill;
#else
    const T *limits=hill;
#endif
    constexpr S G=S(.01720209895*.01720209895);
    T x[N][6],m[N+1],M[N+1];
#ifdef CACHE_MU
    __shared__ volatile T mus[N][TILE],roots[N][TILE];
#define MU(i) mus[i][threadIdx.x]
#define ROOTMU(i) roots[i][threadIdx.x]
#else
    T mu[N],u[N];
#define MU(i) mu[i]
#define ROOTMU(i) u[i]
#endif
    T close={},far={},bad={};
    M[0]=m[0]=mass[0];
    UNROLL
    for(int i=0;i<N;i++){
        m[i+1]=mass[(i+1)*B];
        M[i+1]=M[i]+m[i+1];
        MU(i)=G*M[i+1]; ROOTMU(i)=root(MU(i));
        UNROLL
        for(int k=0;k<6;k++)x[i][k]=state[(6*i+k)*B];
    }
    for(int t=0;t<=n;t++){
        T com[3]={},force[3]={};
#ifdef TILE
        __shared__ volatile T ys[N+1][3][TILE],as[N+1][3][TILE];
#define Y(i,k) ys[i][k][threadIdx.x]
#define A(i,k) as[i][k][threadIdx.x]
        UNROLL
        for(int k=0;k<3;k++){
            Y(0,k)=0;
            UNROLL
            for(int i=0;i<=N;i++)A(i,k)=0;
        }
#else
        T y[N+1][3]={},a[N+1][3]={};
#define Y(i,k) y[i][k]
#define A(i,k) a[i][k]
#endif
        UNROLL
        for(int i=0;i<N;i++){
            UNROLL
            for(int k=0;k<3;k++){
                Y(i+1,k)=com[k]+x[i][k];
                com[k]+=x[i][k]*(m[i+1]/M[i+1]);
            }
        }
        UNROLL
        for(int i=0;i<N;i++){
            UNROLL
            for(int j=i+1;j<=N;j++){
                T d[3];
                UNROLL
                for(int k=0;k<3;k++)d[k]=Y(j,k)-Y(i,k);
                T s=dot3(d,d),w=G/(s*root(s));
                if(i)close+=mask(s,limits[((i-1)*N+j-1)*B]);
                else far+=mask(s*0+S(10000),s);
                UNROLL
                for(int k=0;k<3;k++){
                    T f=w*d[k];
                    A(i,k)+=m[j]*f; A(j,k)-=m[i]*f;
                }
            }
        }
        UNROLL
        for(int i=0;i<N;i++){
            T *r=x[i],*v=x[i]+3;
            T rr=dot3(r,r),R=root(rr),w=MU(i)/(rr*R);
            UNROLL
            for(int k=0;k<3;k++){
                force[k]+=m[i]*A(i,k);
                v[k]+=((t==0||t==n)?h*S(.5):h)*(A(i+1,k)-force[k]/M[i]+r[k]*w);
            }
            if(t==n)continue;
            T alpha=S(2)/R-dot3(v,v)/MU(i),b=dot3(r,v)/ROOTMU(i),c=S(1)-alpha*R;
            T X=ROOTMU(i)*h/R,U,W,D,z,F;
            UNROLL
            for(int l=0;l<4;l++){
                z=alpha*X*X;
                T C=S(.5)-z*(S(1./24)-z*(S(1./720)-z*(S(1./40320)-z*(S(1./3628800)-z*(S(1./479001600)-z*(S(1./87178291200)-z*S(1./20922789888000)))))));
                T S3=S(1./6)-z*(S(1./120)-z*(S(1./5040)-z*(S(1./362880)-z*(S(1./39916800)-z*(S(1./6227020800)-z*(S(1./1307674368000)-z*S(1./355687428096000)))))));
                U=X*X*C; W=X*X*X*S3;
                T T1=X*(S(1)-z*S3);
                F=(R*X+b*U+c*W)-ROOTMU(i)*h;
                D=R+b*T1+c*U;
                if(l<3)X-=F/(D-S(.5)*F*(b*(S(1)-z*C)+c*T1)/D);
            }
            T err=F/D,zero={};
            bad+=S(1)-mask(err*err,zero+S(sizeof(S)==8?1e-28:1e-12))*mask(z*z,zero+S(.06250000000000001))*mask(zero,D);
            T p=h-W/ROOTMU(i),q=U/R,d=ROOTMU(i)*(alpha*W-X)/(R*D),e=U/D;
            UNROLL
            for(int k=0;k<3;k++){
                T nr=r[k]+p*v[k]-q*r[k];
                v[k]+=d*r[k]-e*v[k]; r[k]=nr;
            }
        }
    }
    UNROLL
    for(int i=0;i<N;i++){
        UNROLL
        for(int k=0;k<6;k++)state[(6*i+k)*B]=x[i][k];
    }
    out[0]=close;out[B]=far;out[2*B]=bad;
}
#ifndef __CUDACC__
template<int N,class T,class S>
void run(T*x,T*m,T*H,T*f,int B,int n,S h,int threads){
#pragma omp parallel for num_threads(threads) schedule(static)
    for(int j=0;j<B;j++)integrate<N>(x+j,m+j,H+j,f+j,B,n,h);
}
extern "C" void cpu(double*x,double*m,double*H,double*f,int B,int n,double h,int threads,int packed){
    if(packed)run<NB>((vec*)x,(vec*)m,(vec*)H,(vec*)f,B/4,n,h,threads);
    else run<NB>(x,m,H,f,B,n,h,threads);
}
#endif
