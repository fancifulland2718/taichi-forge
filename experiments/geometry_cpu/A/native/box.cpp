// CPU C++17 baseline for small tight boxes. One native dispatch for the batch.
// The support-triple solver uses a tangent coordinate in an orthonormal basis
// of the first edge's perpendicular plane, independent of the Forge chord.
#include "hull.cpp"
#include <limits>

namespace {
inline P operator+(P a,P b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline P unit(P a){return a*(1/std::sqrt(dot(a,a)));}
inline P minimum(P a,P b){return {std::min(a.x,b.x),std::min(a.y,b.y),std::min(a.z,b.z)};}
inline P maximum(P a,P b){return {std::max(a.x,b.x),std::max(a.y,b.y),std::max(a.z,b.z)};}
struct Frame {
    P u,v,w;
    P map(P x)const{return {dot(u,x),dot(v,x),dot(w,x)};}
    P inverse(P x)const{return u*x.x+v*x.y+w*x.z;}
};
struct Edge {
    P dir,a,b;
    bool contains(P n)const{
        // n is already perpendicular to dir. Positive or negative cone.
        P p=cross(a,dir),q=cross(b,dir);
        return dot(n,p)*dot(n,q)<=1e-11*dot(n,n);
    }
    bool pair(const Edge &other)const{
        double p=dot(a,other.a),q=dot(a,other.b);
        double r=dot(b,other.a),s=dot(b,other.b);
        return std::min({p,q,r,s})<=1e-14 && std::max({p,q,r,s})>=-1e-14;
    }
};

struct Bits {
    uint64_t lo=0,hi=0;
    void set(int i){
        if(i<64)lo|=uint64_t(1)<<i;
        else hi|=uint64_t(1)<<(i-64);
    }
    int first(){
        if(lo){int i=__builtin_ctzll(lo);lo&=lo-1;return i;}
        int i=__builtin_ctzll(hi);hi&=hi-1;return i+64;
    }
    Bits operator&(Bits y)const{return {lo&y.lo,hi&y.hi};}
    operator bool()const{return lo||hi;}
};

struct Solver {
    static constexpr int MAXF=2*CAP-4,MAXE=3*CAP-6;
    P x[CAP],normals[MAXF];
    Edge edges[MAXE];
    int n,ne=0,norms=0;
    int trials=0,triples=0;
    Frame best{{1,0,0},{0,1,0},{0,0,1}};
    double volume=std::numeric_limits<double>::infinity();
    void evaluate(Frame f){
        trials++;
        P lo{},hi{};
        for(int i=1;i<n;i++){
            P q=f.map(x[i]);
            lo=minimum(lo,q);hi=maximum(hi,q);
        }
        auto d=hi-lo;
        auto v=d.x*d.y*d.z;
        if(v<volume){volume=v;best=f;}
    }
    void planar(P axis,bool check_edges){
        // The first width is constant for all orientations about axis.
        double low=0,high=0;
        for(int i=1;i<n;i++){
            double t=dot(axis,x[i]);
            low=std::min(low,t);high=std::max(high,t);
        }
        double width=high-low;
        for(int i=0;i<ne;i++){
            P b=cross(edges[i].dir,axis);
            if(dot(b,b)<1e-24 || (check_edges&&!edges[i].contains(b)))continue;
            P c=unit(cross(axis,b));
            b=cross(c,axis);
            trials++;
            double lo=0,hi=0,lo2=0,hi2=0;
            double v=0;
            for(int j=1;j<n;j++){
                double u=dot(x[j],b),t=dot(x[j],c);
                lo=std::min(lo,u);hi=std::max(hi,u);lo2=std::min(lo2,t);hi2=std::max(hi2,t);
                v=width*(hi-lo)*(hi2-lo2);
                if(v>=volume)break;
            }
            if(v<volume){volume=v;best={axis,b,c};}
        }
    }
    void orientation(P u,const Edge& e,const Edge& f,const Edge& g){
        if(!e.contains(u))return;
        P v=cross(f.dir,u);
        if(!f.contains(v) || dot(v,v)<=1e-24*dot(u,u))return;
        P w=cross(u,v);
        if(!g.contains(w))return;
        u=unit(u); w=unit(w);
        evaluate({u,cross(w,u),w});
    }
    void triple(const Edge& e,const Edge& f,const Edge& g){
        ++triples;
        // u=p+tq, where p and q are orthonormal and perpendicular to e.
        // w=u cross (f cross u). For w perpendicular to g one solves
        // (1+t^2)(f.g)=(u.f)(u.g), also retaining the point at infinity.
        P p=e.a,q=unit(cross(e.dir,p));
        double ab=dot(f.dir,g.dir);
        double a=ab-dot(q,f.dir)*dot(q,g.dir);
        double b=-dot(q,f.dir)*dot(p,g.dir)-dot(p,f.dir)*dot(q,g.dir);
        double c=ab-dot(p,f.dir)*dot(p,g.dir);
        if(std::abs(a)<1e-14){
            orientation(q,e,f,g);
            if(std::abs(b)>1e-15)orientation(p*b-q*c,e,f,g);
            return;
        }
        double d=b*b-4*a*c;
        if(d>=0){
            double h=-.5*(b+std::copysign(std::sqrt(d),b));
            orientation(p+q*(h/a),e,f,g);
            if(h)orientation(p+q*(c/h),e,f,g);
        }
    }
    void events(){
        Bits ok[MAXE];
        for(int i=0;i<ne;i++){
            const Edge& e=edges[i];
            planar(e.dir,true); // shared contact
            for(int j=i+1;j<ne;j++){
                const Edge& f=edges[j];
                if(e.pair(f))ok[i].set(j);
                P z=cross(e.dir,f.dir);
                if(dot(z,z)>1e-24 && e.contains(z) && f.contains(z))planar(unit(z),true);
            }
        }
        for(int i=0;i<ne;i++){
            Bits pairs=ok[i];
            while(pairs){
                int j=pairs.first();
                Bits common=ok[i]&ok[j];
                while(common)triple(edges[i],edges[j],edges[common.first()]);
            }
        }
    }
    int solve(const double*raw,int count,double*out,bool tight){
        int face_ids[3*MAXF],mate[CAP][CAP];
        Hull<false> hull;
        int m=hull.build(raw,count,face_ids);
        if(m<4)return m;
        n=count;
        for(int i=0;i<n;i++)x[i]=hull.x[i]-hull.x[0];
        for(int i=0;i<m;i++){
            auto& f=hull.f[i];
            normals[i]=unit(f.normal);
            for(int j=0;j<3;j++)mate[f.id[j]][f.id[(j+1)%3]]=i;
        }
        for(int i=0;i<m;i++){
            auto& f=hull.f[i];
            for(int j=0;j<3;j++){
                int u=f.id[j],v=f.id[(j+1)%3];
                if(u<v){
                    P a=normals[i],b=normals[mate[v][u]],d=a-b;
                    if(dot(d,d)>1e-22)edges[ne++]={unit(hull.x[u]-hull.x[v]),a,b};
                }
            }
        }
        evaluate(best);
        for(int i=0;i<m;i++)planar(normals[i],false);
        if(tight)events();
        P lo{},hi{};
        for(int i=1;i<n;i++){
            auto q=best.map(x[i]);lo=minimum(lo,q);hi=maximum(hi,q);
        }
        P center=hull.x[0]+best.inverse((lo+hi)*.5);
        P ext{};
        for(int i=0;i<n;i++)ext=maximum(ext,absvec(best.map(hull.x[i]-center)));
        double padding=std::max({ext.x,ext.y,ext.z})*3.552713678800501e-15;
        P result[5]={center,best.u,best.v,best.w,ext+P{padding,padding,padding}};
        std::memcpy(out,result,sizeof(result));
        return m;
    }
};
}

extern "C" void batch_box(const double*x,int b,int n,double*out,int*stats,int threads,int tight){
    #pragma omp parallel for num_threads(threads) schedule(static) if(threads>1)
    for(int g=0;g<b;g++){
        Solver solver;
        int count=solver.solve(x+g*3*n,n,out+15*g,tight!=0);
        int data[]={count,solver.ne,solver.trials,solver.triples};
        std::memcpy(stats+4*g,data,sizeof(data));
    }
}
