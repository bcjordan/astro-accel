#include "common.h"
#include <vector>
// One owner per output x plane. Offset-major traversal within that plane
// exactly reproduces add.at order for each destination, even at wrap.
template<int P> void ordered(double* x,int m,int n,double shift,double* grid,int nt){
    struct Particle {double w,a[P],b[P],c[P]; int y,z;};
    std::vector<std::vector<Particle>> slabs(n);
    for(int i=0;i<m;i++,x+=4){
        Particle q;
        int row=stencil<P>(x[0]-shift,q.a,n);
        q.y=stencil<P>(x[1]-shift,q.b,n);
        q.z=stencil<P>(x[2]-shift,q.c,n);
        q.w=x[3];
        slabs[row].push_back(q);
    }
    #pragma omp parallel for schedule(dynamic) num_threads(nt)
    for(int row=0;row<n;row++)
        for(int i=0;i<P;i++) for(int j=0;j<P;j++) for(int k=0;k<P;k++)
            for(auto &q:slabs[(row-i+n)%n]){
                int index=(row*n+((q.y+j)&(n-1)))*n+((q.z+k)&(n-1));
                grid[index]+=q.w*q.a[i]*q.b[j]*q.c[k];
            }
}
extern "C" void deposit(double*x,int m,int n,int p,double s,double*g,int nt){
    (p==2?ordered<2>:ordered<3>)(x,m,n,s,g,nt);
}
