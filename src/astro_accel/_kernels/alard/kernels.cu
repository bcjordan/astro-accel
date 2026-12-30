#ifdef __CUDACC__
#define FN extern "C" __global__
#define TILE int y=blockIdx.y*blockDim.y+threadIdx.y; int x=blockIdx.x*blockDim.x+threadIdx.x; if(y>0 && x>0 && y<h-1 && x<w-1)
#else
#define FN extern "C"
#define TILE _Pragma("omp parallel for") for(int y=1;y<h-1;y++) _Pragma("omp simd") for(int x=1;x<w-1;x++)
#endif
// Horizontal triples reused across all three vertical filters.
FN void basis(int h,int w,const double* __restrict__ r,double* __restrict__ b){
    int n=h*w;
    TILE {
        int i=y*w+x;
        double t[3][3];
        for(int j=0;j<3;j++){
            int k=i+(j-1)*w;
            double sum=r[k-1]+r[k+1];
            t[j][0]=sum+2*r[k];
            t[j][1]=r[k+1]-r[k-1];
            t[j][2]=sum-2*r[k];
        }
        for(int j=0;j<3;j++){
            double sum=t[0][j]+t[2][j];
            b[i+j*n]=sum+2*t[1][j];
            b[i+(3+j)*n]=t[2][j]-t[0][j];
            b[i+(6+j)*n]=sum-2*t[1][j];
        }
    }
}

FN void apply_kernel(int h,int w,const double* __restrict__ b,const double* __restrict__ s,
 const double* __restrict__ vr,const double* __restrict__ vs,const double* __restrict__ c,
 double* __restrict__ d,double* __restrict__ var){
    int n=h*w;
    TILE {
        int i=y*w+x;
        double X=2.*x/(w-1)-1,Y=2.*y/(h-1)-1;
        double m=c[27]+X*c[28]+Y*c[29], v=vs[i];
        for(int j=0;j<9;j++){
            const double *a=c+3*j;
            double k=a[30]+X*a[31]+Y*a[32];
            m+=(a[0]+X*a[1]+Y*a[2])*b[j*n+i];
            v+=k*k*vr[i+(j/3-1)*w+j%3-1];
        }
        d[i]=s[i]-m;
        var[i]=v;
    }
}
#ifdef __CUDACC__
// Column-major augmented matrix. One thread per partial dot product.
FN void gram_kernel(int n,const double *a,double *out){
    int j=blockIdx.x, k=blockIdx.y;
    if(k<j)return;
    __shared__ double t[256];
    int l=threadIdx.x;
    double sum=0;
    for(int i=l;i<n;i+=256)sum+=a[j*n+i]*a[k*n+i];
    t[l]=sum;
    __syncthreads();
    for(int step=128;step;step/=2){
        if(l<step)t[l]+=t[l+step];
        __syncthreads();
    }
    if(!l)out[j*31+k]=out[k*31+j]=t[0];
}
#endif
