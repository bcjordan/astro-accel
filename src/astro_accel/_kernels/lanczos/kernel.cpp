#include <utility>
#include <cstddef>

// Fold left to reproduce the scalar accumulation order in correlate2d.
// Vector lanes represent independent pixels. Do not contract multiply-adds.
template<size_t... I>
inline double dot(const double* p, int stride, const double* w,
                  std::index_sequence<I...>) {
    return (0.0 + ... + (p[(I/6)*stride + I%6]*w[I]));
}
extern "C" void stack(const double* __restrict a, const double* __restrict w,
                      double* __restrict out, int n, int count, int threads) {
    const int m=n-5;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int y=0;y<m;y++){
        double* row=out+size_t(y)*m;
        for(int k=0;k<count;k++){
            auto src=a+(size_t(k)*n+y)*n;
            #pragma omp simd
            for(int x=0;x<m;x++){
                double val=dot(src+x,n,w+36*k,std::make_index_sequence<36>{});
                row[x]=(k ? row[x] : 0.)+val;
            }
        }
        #pragma omp simd
        for(int x=0;x<m;x++) row[x]/=count;
    }
}
