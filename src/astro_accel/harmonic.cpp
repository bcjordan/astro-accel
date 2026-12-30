// FP64 CPU reference, tiled over events for independent SIMD lanes.
#include <cmath>
#include <algorithm>
extern "C" void scores(int rows, int n, const double *phase, const double *weight,
                       const double *profile, double *out, int workers){
 #pragma omp parallel for num_threads(workers) schedule(static)
 for(int r=0;r<rows;++r){
    double a[20]={}, b[20]={}, norm=0;
    for(int j=0;j<n;j+=64){
        int len=std::min(n-j,64);
        alignas(64) double c[64],s[64],x[64],y[64];
        for(int i=0;i<len;++i){
            size_t pos=(size_t)r*n+j+i;
            double ang=phase[pos]*6.2831853071795864769, w=weight[pos];
            c[i]=std::cos(ang); s[i]=std::sin(ang);
            x[i]=c[i]*w; y[i]=s[i]*w; norm+=w*w;
        }
        for(int k=0;k<20;++k){
            double re=0,im=0;
            #pragma omp simd reduction(+:re,im)
            for(int i=0;i<len;++i){
                double u=x[i],v=y[i]; re+=u; im+=v;
                x[i]=u*c[i]-v*s[i]; y[i]=v*c[i]+u*s[i];
            }
            a[k]+=re; b[k]+=im;
        }
    }
    double h=0, z=0, l=0;
    for(int k=0;k<20;++k){
        z+=a[k]*a[k]+b[k]*b[k]; h=std::max(h,2*z/norm-4*k);
        l+=a[k]*profile[40*r+2*k]+b[k]*profile[40*r+2*k+1];
    }
    out[2*r]=h; out[2*r+1]=l*std::sqrt(2/norm);
 }
}
