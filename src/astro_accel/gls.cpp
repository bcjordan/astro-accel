#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>

// Regular grid, positive frequencies. Moments are thread-local and L1 resident.
extern "C" int scan(int n, const double *t, const double *y, const double *dy,
                    int m, double start, double step, int threads, double *out) {
    constexpr int B=256;
    constexpr double tau=6.2831853071795864769;
    if(n<4 || m<1 || threads<1 || !(start>0 && step>0)) return 1;
    std::vector<double> w(n), z(n), dc(n), ds(n);
    double sw=0, sy=0, yy=0;
    for(int i=0;i<n;i++){
        if(!(dy[i]>0) || !std::isfinite(t[i]+y[i]+dy[i])) return 1;
        w[i]=1/(dy[i]*dy[i]);
        sw+=w[i]; sy+=w[i]*(y[i]-y[0]);
        dc[i]=std::cos(tau*step*t[i]); ds[i]=std::sin(tau*step*t[i]);
    }
    for(int i=0;i<n;i++){
        double r=(y[i]-y[0])-sy/sw;
        w[i]/=sw; z[i]=w[i]*r; yy+=z[i]*r;
    }
    if(!(yy>0 && std::isfinite(yy))) return 2;
    int bad=0;
    #pragma omp parallel for num_threads(threads) reduction(|:bad) schedule(static)
    for(int base=0;base<m;base+=B){
        alignas(64) double C[B]={},S[B]={},CC[B]={},CS[B]={},YC[B]={},YS[B]={};
        for(int i=0;i<n;i++){
            double angle=tau*(start+step*base)*t[i];
            alignas(64) double c[8],s[8];
            c[0]=std::cos(angle); s[0]=std::sin(angle);
            double a=dc[i], b=ds[i];
            for(int stride=1;stride<=4;stride*=2){
                for(int l=0;l<stride;l++){
                    c[l+stride]=c[l]*a-s[l]*b; s[l+stride]=s[l]*a+c[l]*b;
                }
                double tmp=a*a-b*b; b=2*a*b; a=tmp;
            }
            for(int j=0;j<B;j+=8){
                #pragma omp simd
                for(int l=0;l<8;l++){
                    double x=c[l],v=s[l],wx=w[i]*x;
                    C[j+l]+=wx; S[j+l]+=w[i]*v;
                    CC[j+l]+=wx*x; CS[j+l]+=wx*v;
                    YC[j+l]+=z[i]*x; YS[j+l]+=z[i]*v;
                    c[l]=x*a-v*b; s[l]=v*a+x*b;
                }
            }
        }
        for(int j=0;j<std::min(B,m-base);j++){
            double u=CC[j]-C[j]*C[j], v=1-CC[j]-S[j]*S[j], h=CS[j]-C[j]*S[j];
            double det=u*v-h*h;
            double p=(v*YC[j]*YC[j]+u*YS[j]*YS[j]-2*h*YC[j]*YS[j])/(det*yy);
            if(!(det>1e-12 && std::isfinite(p))) bad=4;
            out[base+j]=p;
        }
    }
    return bad;
}
