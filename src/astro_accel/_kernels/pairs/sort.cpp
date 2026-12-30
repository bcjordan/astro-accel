#include <algorithm>
#include <cstdint>
#include <vector>
static uint32_t spread(double x){
    uint32_t v=uint32_t(std::clamp((x+1)*512.,0.,1023.));
    v=(v|v<<16)&0x030000ff;
    v=(v|v<<8)&0x0300f00f;
    v=(v|v<<4)&0x030c30c3;
    return (v|v<<2)&0x09249249;
}
struct Key{uint32_t code,index;};
struct Point{double x,y,z;};
extern "C" void reorder(const Point *p,int n,Point *out,Point *lo,Point *hi){
    std::vector<Key> a(n),b(n);
    int h[3][1024]={};
    for(int i=0;i<n;i++){
        uint32_t c=spread(p[i].x)|(spread(p[i].y)<<1)|(spread(p[i].z)<<2);
        a[i]={c,uint32_t(i)};
        for(int j=0;j<3;j++)++h[j][(c>>(10*j))&1023];
    }
    for(int j=0;j<3;j++){
        int s=0;
        for(int &v:h[j]){int count=v;v=s;s+=count;}
        for(auto k:a)b[h[j][(k.code>>(10*j))&1023]++]=k;
        a.swap(b);
    }
    for(int i=0;i<n;i+=64){
        Point l=p[a[i].index],u=l;
        for(int j=i;j<i+64;j++){
            Point v=j<n?p[a[j].index]:l;
            out[j]=v;
            l={std::min(l.x,v.x),std::min(l.y,v.y),std::min(l.z,v.z)};
            u={std::max(u.x,v.x),std::max(u.y,v.y),std::max(u.z,v.z)};
        }
        lo[i/64]=l;hi[i/64]=u;
    }
}
