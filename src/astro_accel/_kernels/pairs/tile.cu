__device__ __forceinline__ double distance2(double3 a,double3 b){
    double x=a.x-b.x,y=a.y-b.y,z=a.z-b.z;
    return x*x+y*y+z*z;
}
__device__ __forceinline__ int bin(double x,const double *e){
    if(x>e[15])return 16;
    int w=(x>e[7])*8;
    w+=(x>e[w+3])*4;
    w+=(x>e[w+1])*2;
    return w+(x>e[w]);
}
extern "C" __global__ void classify(const double3 *a,const double3 *b,int n,const double *e,int *labels,double *d){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        double x=distance2(a[i],b[i]);
        d[i]=x;
        labels[i]=bin(x,e);
    }
}
// One lane per box pair. Use exact FP64 lower bounds even at the rejection boundary.
extern "C" __global__ void screen(const double3 *lo,const double3 *hi,const double *e,
                                 int tiles,int2 *queue,int *size){
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
    if(i>j || i>=tiles)return;
    double3 a=lo[i],b=hi[i],c=lo[j],d=hi[j];
    double x=fmax(0.,fmax(a.x-d.x,c.x-b.x));
    double y=fmax(0.,fmax(a.y-d.y,c.y-b.y));
    double z=fmax(0.,fmax(a.z-d.z,c.z-b.z));
    if(x*x+y*y+z*z>e[15])return;
    queue[atomicAdd(size,1)]=make_int2(i,j);
}
extern "C" __global__ void count(const double3 *p,const int2 *queue,const int *size,
                                const double *e,int n,int m,int cut,unsigned long long *out){
    __shared__ double3 u[64],v[64];
    __shared__ unsigned h[16];
    int t=threadIdx.x;
    for(int tile=blockIdx.x;tile<*size;tile+=gridDim.x){
    int i=queue[tile].x,j=queue[tile].y;
    if(t<64){
        u[t]=p[64*i+t];
        v[t]=p[64*j+t];
        if(t<16) h[t]=0;
    }
    __syncthreads();
    int l=t%64,ii=i*64+l;
    int last=i<cut?n:cut*64+m;
    int end=j<cut?n:cut*64+m;
    if(ii<last){
        double3 f=u[l];
        #pragma unroll 4
        for(int q=t/64;q<64;q+=4){
            int jj=j*64+q;
            if(jj>ii && jj<end){
                double r=distance2(f,v[q]);
                int w=bin(r,e);
                if(w<16)atomicAdd(h+w,1u);
            }
        }
    }
    __syncthreads();
    if(t<16 && h[t])atomicAdd(out+16*((i>=cut)+(j>=cut))+t,(unsigned long long)h[t]);
    __syncthreads();
    }
}
