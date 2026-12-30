#include <cstdint>
#include <algorithm>
#include <memory>

// Four-level radix tree. Max bin occupancy 1600, even on a flat field.
struct Tree {
    uint16_t a[16]{}, b[256]{}, c[4096]{}, d[65536]{};
    template<int delta> inline void change(int16_t pixel) {
        unsigned x=int(pixel)+32768;
        a[x>>12]+=delta; b[x>>8]+=delta; c[x>>4]+=delta; d[x]+=delta;
    }
    static inline unsigned descend(const uint16_t* p,unsigned base,int& k) {
        unsigned j=base*16;
        while(k>=p[j]) k-=p[j++];
        return j;
    }
    int select(int k) const {
        unsigned j=descend(a,0,k);
        j=descend(b,j,k);
        j=descend(c,j,k);
        return int(descend(d,j,k))-32768;
    }
};

extern "C" void sky(const int16_t* im,int h,int w,int16_t* q,double* z,uint8_t* flag){
    if(h<41 || w<41) return;
    auto t=std::make_unique<Tree>();
    const int n=(w-40)*(h-40);
    for(int y=0;y<h-40;y++){
        const int dir=(y&1)?-1:1;
        int x=dir>0?0:w-41;
        const auto* p=im+y*w+x;
        if(!y){
            for(int j=0;j<41;j++) for(int i=0;i<41;i++)
                if(j<16||j>24||i<16||i>24) t->change<1>(p[j*w+i]);
        }else{
            for(int i=0;i<41;i++){
                t->change<-1>(p[i-w]); t->change<1>(p[i+40*w]);
            }
            for(int i=16;i<=24;i++){
                t->change<1>(p[i+15*w]); t->change<-1>(p[i+24*w]);
            }
        }
        for(;;){
            int k=y*(w-40)+x;
            int lo=t->select(400), med=t->select(800), hi=t->select(1200);
            q[k]=lo; q[n+k]=med; q[2*n+k]=hi;
            z[k]=(p[20*w+20]-med)*1.3489795003921634/std::max(1,hi-lo);
            flag[k]=z[k]>=5.;
            x+=dir;
            if(x<0||x>w-41) break;
            const int left=dir>0?0:40, right=dir>0?41:-1;
            for(int j=0;j<41;j++){
                t->change<-1>(p[j*w+left]); t->change<1>(p[j*w+right]);
            }
            for(int j=16;j<=24;j++){
                t->change<1>(p[j*w+left+16*dir]);
                t->change<-1>(p[j*w+right-16*dir]);
            }
            p+=dir;
        }
    }
}
