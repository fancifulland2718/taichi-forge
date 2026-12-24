// Same projected support filtering and singular-axis rule as Forge Contact.
// Retain tangent-coordinate equations, native cached hull and scalar C++ widths.
#include "box.cpp"

namespace {
struct Filtered : Solver {
    void refine(){
        Bits ok[MAXE];
        for(int i=0;i<ne;i++){
            const Edge& e=edges[i];
            bool needed=dot(e.a,e.b)<=1e-12;
            // Tangent coordinates cover the plane of e, so singularity
            // can only arise when a later edge is itself the first box axis.
            for(int j=0;!needed && j<i;j++)
                needed=std::abs(dot(e.dir,edges[j].dir))<1e-7;
            if(needed)planar(e.dir,true);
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
    int filtered(const double*raw,int count,double*out,bool tight){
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
        for(int i=0;i<m;i++)planar(normals[i],true);
        if(tight)refine();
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

extern "C" void batch_contact(const double*x,int b,int n,double*out,int*stats,int threads,int tight){
    #pragma omp parallel for num_threads(threads) schedule(static) if(threads>1)
    for(int g=0;g<b;g++){
        Filtered solver;
        int count=solver.filtered(x+g*3*n,n,out+15*g,tight!=0);
        int data[]={count,solver.ne,solver.trials,solver.triples};
        std::memcpy(stats+4*g,data,sizeof(data));
    }
}
