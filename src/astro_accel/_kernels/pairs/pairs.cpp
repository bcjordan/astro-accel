#include <algorithm>
#include <vector>
#include <cstdint>
#include <cmath>

struct Point { double v[3]; };
static double sq(double x){ return x*x; }
static double dist(const Point &a,const Point &b){
    return sq(a.v[0]-b.v[0])+sq(a.v[1]-b.v[1])+sq(a.v[2]-b.v[2]);
}
struct Node {
    Point lo,hi;
    int begin,end,left=-1,right=-1;
    int size()const{return end-begin;}
};
struct Tree {
    std::vector<Point> p;
    std::vector<Node> nodes;
    Tree(const Point *a,int n):p(a,a+n){build(0,n);}
    int build(int i,int j){
        Node t{p[i],p[i],i,j};
        for(int l=i+1;l<j;l++) for(int k=0;k<3;k++){
            t.lo.v[k]=std::min(t.lo.v[k],p[l].v[k]);
            t.hi.v[k]=std::max(t.hi.v[k],p[l].v[k]);
        }
        if(j-i>12){
            int d=0,m=i+(j-i)/2;
            for(int k=1;k<3;k++)
                if(t.hi.v[k]-t.lo.v[k]>t.hi.v[d]-t.lo.v[d]) d=k;
            std::nth_element(p.begin()+i,p.begin()+m,p.begin()+j,
                [d](auto &a,auto &b){return a.v[d]<b.v[d];});
            t.left=build(i,m);
            t.right=build(m,j);
        }
        nodes.push_back(t);
        return int(nodes.size())-1;
    }
};
struct Bins {
    const double *r;
    int n;
    int bin(double x)const{return std::lower_bound(r,r+n,x)-r;}
    void visit(const Tree &a,int i,const Tree &b,int j,int64_t *out) const {
        const Node &u=a.nodes[i],&v=b.nodes[j];
        bool same=&a==&b && i==j;
        double low=0,high=0;
        for(int k=0;k<3;k++){
            double x=u.lo.v[k]-v.hi.v[k],y=v.lo.v[k]-u.hi.v[k];
            low+=sq(std::max(0.,std::max(x,y)));
            high+=std::max(sq(x),sq(y));
        }
        if(low>r[n-1]) return;
        if(high<=r[n-1] && bin(low)==bin(high)){
            out[bin(high)]+=same?int64_t(u.size())*(u.size()-1)/2:int64_t(u.size())*v.size();
        } else if(u.left<0 && v.left<0){
            for(int l=u.begin;l<u.end;l++)
                for(int m=same?l+1:v.begin;m<v.end;m++){
                    double x=dist(a.p[l],b.p[m]);
                    if(x<=r[n-1]) ++out[bin(x)];
                }
        } else if(same){
            visit(a,u.left,b,u.left,out);
            visit(a,u.left,b,u.right,out);
            visit(a,u.right,b,u.right,out);
        } else if(u.size()>=v.size()){
            visit(a,u.left,b,j,out);
            visit(a,u.right,b,j,out);
        } else {
            visit(a,i,b,v.left,out);
            visit(a,i,b,v.right,out);
        }
    }
};
extern "C" void count3(const Point *a,int n,const Point *b,int m,const double *r,int k,int64_t *out){
    Tree x(a,n),y(b,m);
    int i=x.nodes.size()-1,j=y.nodes.size()-1;
    Bins h{r,k};
    h.visit(x,i,x,i,out);
    h.visit(x,i,y,j,out+k);
    h.visit(y,j,y,j,out+2*k);
}
extern "C" void labels(const Point *a,const Point *b,int n,const double *r,int k,int *out,double *d){
    Bins h{r,k};
    for(int i=0;i<n;i++)out[i]=h.bin(d[i]=dist(a[i],b[i]));
}
