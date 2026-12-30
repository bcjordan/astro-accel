// Four right endpoints share each candidate start. Compile without contraction.
#include <immintrin.h>
#include <limits>

extern "C" void solve(int n, const double* w, const double* y, double penalty,
                      double* best, int* last) {
    const auto broadcast = [](double x){return _mm256_set1_pd(x);};
    for(int r=0;r<n;r+=4) {
        // Strict upper triangle inside the tile depends on unfinished scores.
        // Seed reverse sums here, defer these candidates until the end.
        double a[4]={}, b[4]={}, deferred[4][4]={};
        for(int k=0;k<4 && r+k<n;k++)
            for(int j=k;j>0;j--) {
                a[k]+=w[r+j];
                b[k]+=y[r+j];
                deferred[k][j]=b[k]*b[k]/(4.*(.5*a[k]))-penalty;
            }
        auto A=_mm256_loadu_pd(a), B=_mm256_loadu_pd(b);
        auto top=broadcast(-std::numeric_limits<double>::infinity());
        auto index=broadcast(0.);
        for(int j=r;j>=0;--j) {
            A+=broadcast(w[j]);
            B+=broadcast(y[j]);
            auto s=B*B/(broadcast(4.)*(broadcast(.5)*A))-broadcast(penalty);
            if(j) s+=broadcast(best[j-1]);
            // Reverse traversal replaces ties to reproduce first argmax.
            auto take=_mm256_cmp_pd(s,top,_CMP_GE_OQ);
            top=_mm256_blendv_pd(top,s,take);
            index=_mm256_blendv_pd(index,broadcast(j),take);
        }
        _mm256_storeu_pd(a,top);
        _mm256_storeu_pd(b,index);
        for(int k=0;k<4 && r+k<n;k++) {
            best[r+k]=a[k];
            last[r+k]=int(b[k]);
            for(int j=1;j<=k;j++) {
                double s=deferred[k][j]+best[r+j-1];
                if(s>best[r+k]) {
                    best[r+k]=s;
                    last[r+k]=r+j;
                }
            }
        }
    }
}
