// One warp per frequency. Each lane owns a pair of adjacent fine cells.
#define SH(x,l) __shfl_sync(0xffffffff,x,l)
extern "C" __global__ void warp_scan(const double *t,const double *y,const double *f,
                                    double *out,int n,int m,double total){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    if(i>=m) return;
    int a=0,b=0;
    double u=0,v=0,r=0,s=0;
    for(int j=0;j<n;j++){
        double x=t[j]*f[i],z=y[j];
        int cell=int(64*(x-floor(x)))&63;
        if(cell==2*lane){a++;u+=z;r+=z*z;}
        if(cell==2*lane+1){b++;v+=z;s+=z*z;}
    }
    int next=(lane+1)&31;
    int c=a+b,d=b+SH(a,next);
    double p=u+v,q=v+SH(u,next);
    double e=r+s-p*p/max(c,1),o=s+SH(r,next)-q*q/max(d,1);
    double w=0,h=0;
    int k=0,l=0;
    // Preserve the NumPy order, including exact ties.
    for(int j=0;j<32;j++){
        w+=SH(e,j); h+=SH(o,j); k+=SH(int(c>0),j); l+=SH(int(d>0),j);
    }
    if(!lane){
        out[2*i]=(w+h)*(n-1)/((2*n-k-l)*total);
        out[2*i+1]=k>1?(total-w)*(n-k)/((k-1)*w):__longlong_as_double(0x7ff8000000000000LL);
    }
}
