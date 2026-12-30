// Fixed 32-pixel windows. Match NumPy's contiguous pairwise sum tree.
#include <cmath>
#include <algorithm>
template<class F> inline double sum32(F term){
    double a[8];
    for(int k=0;k<8;k++) a[k]=term(k);
    for(int j=8;j<32;j+=8)
        for(int k=0;k<8;k++) a[k]+=term(j+k);
    return ((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
}
extern "C" void fit(int n, const double* flux,const double* ivar,
                    const double* bank,const int* index,double* out){
    #pragma omp parallel for schedule(static) num_threads(8)
    for(int i=0;i<n;i++){
        const double *y=flux+32*i,*w=ivar+32*i,*p=bank+32*index[i];
        double sw=sum32([&](int j){return w[j];});
        double mp=sum32([&](int j){return w[j]*p[j];})/sw;
        double my=sum32([&](int j){return w[j]*y[j];})/sw;
        double norm=sum32([&](int j){return w[j]*(p[j]-mp)*(p[j]-mp);});
        double dot=sum32([&](int j){return w[j]*(mp-p[j])*(y[j]-my);});
        out[3*i]=dot/std::sqrt(norm);
        out[3*i+1]=std::max(0.,dot/norm);
        out[3*i+2]=out[3*i]>=5.;
    }
}
