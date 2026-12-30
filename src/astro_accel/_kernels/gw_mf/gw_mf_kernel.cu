extern "C" __global__ void reduce16(const COMPLEX* z, REAL* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int m=blockIdx.y;
    REAL x=0,y=0,e=0;
    #pragma unroll
    for(int j=0;j<16;j++){
        COMPLEX a=z[(16*m+j)*n+i];
        x+=a.x; y+=a.y; e+=a.x*a.x+a.y*a.y;
    }
    REAL v=x*x+y*y,q=(16*e-v)/30;
    REAL* p=out+4*m*n+i;
    p[0]=x; p[n]=y; p[2*n]=q;
    p[3*n]=sqrt(v)*(q>1?pow((1+q*q*q)/REAL(2),REAL(-1)/6):REAL(1));
}
