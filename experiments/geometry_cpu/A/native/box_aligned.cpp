// Long-rod conditioning around the filtered native tangent solver.
#include "box_contact.cpp"

namespace {
inline double sum_error(double a,double b,double s){
    double u=s-a;
    return (a-(s-u))+(b-u);
}
inline double precise(P p,P anchor,P axis){
    double total=0.,tail=0.;
    for(int j=0;j<3;j++){
        double d=p[j]-anchor[j],dlo=sum_error(p[j],-anchor[j],d);
        double m=d*axis[j],e=std::fma(d,axis[j],-m);
        double q=total+m;
        tail+=(dlo*axis[j]+e)+sum_error(total,m,q);
        total=q;
    }
    return total+tail;
}
inline P project(P p,P o,const Frame& f){
    return {precise(p,o,f.u),precise(p,o,f.v),precise(p,o,f.w)};
}
inline P safety(P r){
    double tiny=std::max({r.x,r.y,r.z})*1.262177448353619e-29;
    return r+r*3.552713678800501e-15+P{tiny,tiny,tiny};
}
inline double prod(P r){return r.x*r.y*r.z;}
inline double shifted(double x,int step){
    return step?std::nextafter(x,step>0?INFINITY:-INFINITY):x;
}

struct NativeAligned : Filtered {
    int run(const double*raw,int count,double*out){
        P original[CAP];
        std::memcpy(original,raw,count*sizeof(P));
        P origin=original[0],axis{};
        double far=0;
        for(int i=1;i<count;i++){
            P d=original[i]-origin;
            if(dot(d,d)>far){far=dot(d,d);axis=d;}
        }
        if(!far)return -10;
        axis=unit(axis);
        double lateral=0.;
        for(int i=1;i<count;i++){
            P c=cross(axis,original[i]-origin);
            lateral=std::max(lateral,dot(c,c));
        }
        if(lateral>far*1e-6)return filtered(raw,count,out,true);
        P seed=std::abs(axis.x)>.7?P{0,1,0}:P{1,0,0};
        P w=unit(cross(axis,seed));
        Frame local{axis,cross(w,axis),w};
        P aligned[CAP];
        for(int i=0;i<count;i++)aligned[i]=project(original[i],origin,local);
        int rc=filtered(reinterpret_cast<const double*>(aligned),count,out,true);
        if(rc<4)return rc;
        Frame f{unit(local.inverse(best.u)),unit(local.inverse(best.v)),unit(local.inverse(best.w))};
        P lo{},hi{};
        for(int i=1;i<count;i++){
            P z=project(original[i],origin,f);
            lo=minimum(lo,z);hi=maximum(hi,z);
        }
        Frame dual{cross(f.v,f.w),cross(f.w,f.u),cross(f.u,f.v)};
        double det=dot(dual.u,f.u);
        P mid=(lo+hi)*.5;
        P center=origin+dual.inverse(mid)*(1./det);
        for(int it=0;it<2;it++)
            center=center+dual.inverse(mid-project(center,origin,f))*(1./det);
        P z=project(center,origin,f);
        P r=safety(maximum(hi-z,z-lo));
        if(std::min({r.x,r.y,r.z})<1e-7*std::max({r.x,r.y,r.z})){
            P original_center=center;
            for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++)for(int k=-1;k<=1;k++){
                P c{shifted(original_center.x,i),shifted(original_center.y,j),shifted(original_center.z,k)};
                P pos=project(c,origin,f);
                P h=safety(maximum(hi-pos,pos-lo));
                if(prod(h)<prod(r)){center=c;r=h;}
            }
        }
        P result[5]={center,f.u,f.v,f.w,r};
        std::memcpy(out,result,sizeof(result));
        return rc;
    }
};
}

extern "C" void batch_aligned(const double*x,int b,int n,double*out,int*stats,int threads,int){
    #pragma omp parallel for num_threads(threads) schedule(static) if(threads>1)
    for(int g=0;g<b;g++){
        NativeAligned solver;
        int count=solver.run(x+3LL*g*n,n,out+15LL*g);
        int data[]={count,solver.ne,solver.trials,solver.triples};
        std::memcpy(stats+4LL*g,data,sizeof(data));
    }
}
