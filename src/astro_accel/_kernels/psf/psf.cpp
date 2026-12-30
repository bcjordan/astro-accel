#include <vector>
// g[0..10] is the center and one wing of a symmetric unit-sum PSF.
// h x w input, (h-20) x (w-20) output. Non-overlapping row-major arrays.
template<class T>
void run(int h,int w,const T* __restrict x,const T* __restrict g,T scale,T* __restrict out){
    const int n=w-20;
    std::vector<T> buf(43*n);
    T *a=buf.data(), *b=a+21*n, *sum=b+21*n;
    for(int r=0;r<h;++r){
        const T *p=x+r*w+10;
        T *u=a+r%21*n,*v=b+r%21*n;
        #pragma omp simd
        for(int j=0;j<n;++j){
            T s=p[j], t=p[j]*g[0];
            #pragma GCC unroll 10
            for(int k=1;k<=10;++k){
                T pair=p[j-k]+p[j+k];
                s+=pair; t+=pair*g[k];
            }
            sum[j]+=s-v[j]; v[j]=s; u[j]=t;
        }
        if(r<20) continue;
        const T *rows[21];
        for(int k=0;k<21;k++) rows[k]=a+(r-20+k)%21*n;
        #pragma omp simd
        for(int j=0;j<n;++j){
            T t=rows[10][j]*g[0];
            #pragma GCC unroll 10
            for(int k=1;k<=10;k++) t+=(rows[10-k][j]+rows[10+k][j])*g[k];
            out[(r-20)*n+j]=(t-sum[j]*(T(1)/441))*scale;
        }
    }
}
extern "C" void fit64(int h,int w,double*x,double*g,double scale,double*out){run(h,w,x,g,scale,out);}
extern "C" void fit32(int h,int w,float*x,float*g,float scale,float*out){run(h,w,x,g,scale,out);}
