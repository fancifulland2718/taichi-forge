// Independent C++17 incremental and conflict-list hull references.
// Each invocation starts from raw points. No solver state crosses groups.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <omp.h>

namespace {
using Mask=uint32_t;
constexpr int CAP=32;
inline Mask bit(int i){ return Mask(1)<<i; }
inline int pop(Mask &s){ int i=__builtin_ctz(s); s&=s-1; return i; }

struct P {
    double x,y,z;
    double operator[](int d)const{ return d==0?x:d==1?y:z; }
};
static_assert(sizeof(P)==3*sizeof(double));
inline P operator-(P a,P b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline P operator*(P a,double s){return {a.x*s,a.y*s,a.z*s};}
inline double dot(P a,P b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline P cross(P a,P b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline P absvec(P a){ return {std::fabs(a.x),std::fabs(a.y),std::fabs(a.z)}; }
inline bool same(P a,P b){return a.x==b.x&&a.y==b.y&&a.z==b.z;}

// Use FMA residuals for the ambiguous signs. Each signed triple product
// contributes at most four components; the total is at most 96.
struct Expansion {
    int n=0;
    double x[96];
    void add(double h){
        if(!h)return;
        int j=0;
        for(int i=0;i<n;i++){
            double a=x[i],s=a+h,u=s-h;
            double err=(a-u)+(h-(s-u));
            if(err) x[j++]=err;
            h=s;
        }
        if(h)x[j++]=h;
        n=j;
    }
    void product(double a,double b){
        double p=a*b;
        add(std::fma(a,b,-p));
        add(p);
    }
    void triple(double a,double b,double c){
        double p=a*b;
        product(std::fma(a,b,-p),c);
        product(p,c);
    }
    void determinant(P a,P b,P c,int sign){
        for(int i=0;i<3;i++){
            int j=(i+1)%3,k=(i+2)%3;
            triple(sign*a[i],b[j],c[k]);
            triple(-sign*a[i],b[k],c[j]);
        }
    }
};
[[gnu::noinline]] bool exact(P a,P b,P c,P p){
    if(same(p,a)||same(p,b)||same(p,c)) return false;
    Expansion total;
    total.determinant(b,c,p,1);
    total.determinant(a,c,p,-1);
    total.determinant(a,b,p,1);
    total.determinant(a,b,c,-1);
    return total.n>0 && total.x[total.n-1]>0;
}

struct Face {
    int id[3];
    Mask exterior;
    P normal,err;
    void set(const P *x,int a,int b,int c){
        id[0]=a; id[1]=b; id[2]=c; exterior=0;
        P u=x[b]-x[a],v=x[c]-x[a];
        normal=cross(u,v);
        u=absvec(u); v=absvec(v);
        err=P{u.y*v.z+u.z*v.y,u.z*v.x+u.x*v.z,u.x*v.y+u.y*v.x}*1.8e-15;
    }
    bool sees(const P *x,int i)const{
        P a=x[id[0]],s=x[i]-a;
        double bound=dot(absvec(s),err),d=dot(s,normal);
        if(d>bound)return true;
        if(d< -bound || !bound)return false;
        return exact(a,x[id[1]],x[id[2]],x[i]);
    }
};

template<bool quick>
struct Hull {
    P x[CAP];
    Face f[2*CAP-4];
    int n,m=0;
    Mask remaining;
    int seed(){
        int a=0,b=0,c=0,d=0;
        double span=0;
        for(int axis=0;axis<3;axis++){
            int lo=0,hi=0;
            for(int j=1;j<n;j++){
                if(x[j][axis]<x[lo][axis])lo=j;
                if(x[j][axis]>x[hi][axis])hi=j;
            }
            if(x[hi][axis]-x[lo][axis]>span){
                a=lo; b=hi;
                span=x[hi][axis]-x[lo][axis];
            }
        }
        if(!span)return -10;
        P r=x[b]-x[a];
        double r2=dot(r,r);
        double area=0;
        P normal{};
        for(int j=0;j<n;j++){
            P v=cross(r,x[j]-x[a]);
            if(dot(v,v)>area){c=j; area=dot(v,v); normal=v;}
        }
        if(area<4.e-28*r2*r2)return -11;
        normal=normal-r*(dot(normal,r)/r2);
        double depth=0;
        for(int j=0;j<n;j++)if(j!=a&&j!=b&&j!=c){
            double t=dot(normal,x[j]-x[a]);
            if(std::abs(t)>depth){d=j; depth=std::abs(t);}
        }
        if(depth<2.e-14*std::sqrt(r2*area))return -12;
        f[0].set(x,a,b,c);
        if(!f[0].sees(x,d)){
            std::swap(b,c);
            f[0].set(x,a,b,c);
            if(!f[0].sees(x,d))return -12;
        }
        f[0].set(x,a,c,b);
        f[1].set(x,a,b,d);
        f[2].set(x,a,d,c);
        f[3].set(x,b,c,d);
        m=4;
        remaining=(~Mask(0)>>(32-n))&~(bit(a)|bit(b)|bit(c)|bit(d));
        return 0;
    }
    void assign(Mask candidates,int start){
        while(candidates){
            int i=pop(candidates);
            int j=start;
            for(;j<m&&!f[j].sees(x,i);++j){}
            if(j<m) f[j].exterior|=bit(i);
            else for(int k=0;k<start;k++)if(f[k].sees(x,i)){f[k].exterior|=bit(i);break;}
        }
    }
    int insert(int i){
        Mask in[CAP]={},out[CAP]={},touched=0,orphan=0;
        int kept=0;
        for(int j=0;j<m;j++){
            if(!f[j].sees(x,i)){
                if(kept!=j) f[kept]=f[j];
                ++kept;
                continue;
            }
            if constexpr(quick) orphan|=f[j].exterior;
            for(int k=0;k<3;k++){
                int u=f[j].id[k],v=f[j].id[(k+1)%3];
                in[v]|=bit(u); out[u]|=bit(v); touched|=bit(u);
            }
        }
        if(kept==m) return quick?-23:0;
        m=kept;
        while(touched){
            int u=pop(touched);
            Mask horizon=out[u]&~in[u];
            if(horizon){
                if(m>=2*n-4 || (horizon&(horizon-1)))return -21;
                f[m++].set(x,u,pop(horizon),i);
            }
        }
        if(m-kept<3)return -20;
        if constexpr(quick) assign(orphan&~bit(i),kept);
        return 0;
    }
    int build(const double *raw,int count,int *faces){
        n=count;
        if(n<4 || n>CAP)return -50;
        std::memcpy(x,raw,n*sizeof(P));
        int rc=seed();
        if(rc)return rc;
        if constexpr(quick){
            assign(remaining,0);
            for(int step=0;step<n;step++){
                int j=0;
                while(j<m&&!f[j].exterior)++j;
                if(j==m)break;
                Mask candidates=f[j].exterior;
                int pivot=-1;
                double maxdist=0;
                while(candidates){
                    int p=pop(candidates);
                    double dist=dot(x[p]-x[f[j].id[0]],f[j].normal);
                    if(pivot<0||dist>maxdist){maxdist=dist;pivot=p;}
                }
                if((rc=insert(pivot)))return rc;
            }
        }else{
            while(remaining)if((rc=insert(pop(remaining))))return rc;
        }
        for(int j=0;j<m;j++)std::memcpy(faces+j*3,f[j].id,3*sizeof(int));
        return m;
    }
};

template<bool quick>
void batch(const double*x,int b,int n,int*out,int*counts,int threads){
    #pragma omp parallel for num_threads(threads) schedule(static) if(threads>1)
    for(int g=0;g<b;g++){
        Hull<quick> h;
        counts[g]=h.build(x+g*3*n,n,out+g*3*(2*n-4));
    }
}
}

extern "C" void hull_cached(const double*x,int b,int n,int*out,int*counts,int threads){
    batch<false>(x,b,n,out,counts,threads);
}
extern "C" void hull_quick(const double*x,int b,int n,int*out,int*counts,int threads){
    batch<true>(x,b,n,out,counts,threads);
}
