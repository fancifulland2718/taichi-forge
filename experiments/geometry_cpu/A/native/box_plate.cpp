// Native plate repair, matching the all-edge minimum-width screen.
// Both tangent events and the width pass reuse one local hull.
#include "box_aligned.cpp"

namespace {
struct Plate : NativeAligned {
    double thickness(P axis,double stop) const{
        double lo=0.,hi=0.;
        for(int i=1;i<n;i++){
            double z=dot(axis,x[i]);
            lo=std::min(lo,z);
            hi=std::max(hi,z);
            if(hi-lo>=stop)break;
        }
        return hi-lo;
    }
    int sheet(P* aligned,int count){
        int ids[MAXF*3],mate[CAP][CAP];
        Hull<false> h;
        int m=h.build(reinterpret_cast<const double*>(aligned),count,ids);
        if(m<4)return m;
        n=count;
        for(int i=0;i<n;i++)x[i]=aligned[i]-aligned[0];
        for(int i=0;i<m;i++){
            auto& f=h.f[i];
            normals[i]=unit(f.normal);
            for(int j=0;j<3;j++)mate[f.id[j]][f.id[(j+1)%3]]=i;
        }
        P all[MAXE];
        int full=0;
        for(int i=0;i<m;i++){
            auto& f=h.f[i];
            for(int j=0;j<3;j++){
                int u=f.id[j],v=f.id[(j+1)%3];
                if(u>=v)continue;
                P a=normals[i],b=normals[mate[v][u]],d=a-b;
                P dir=unit(aligned[u]-aligned[v]);
                all[full++]=dir;
                if(dot(d,d)>1e-22)edges[ne++]={dir,a,b};
            }
        }
        evaluate(best);
        for(int i=0;i<m;i++)planar(normals[i],true);
        refine();
        P z{0,0,1};
        double width=thickness(z,1e300);
        for(int i=0;i<full;i++) for(int j=0;j<i;j++){
            P axis=cross(all[i],all[j]);
            if(dot(axis,axis)<=1e-40)continue;
            axis=unit(axis);
            double trial=thickness(axis,width);
            if(trial<width){width=trial;z=axis;}
        }
        for(int i=0;i<full;i++){
            P y=cross(z,all[i]);
            if(dot(y,y)<=1e-36)continue;
            P u=unit(cross(y,z));
            evaluate({u,cross(z,u),z});
        }
        return m;
    }

    int run_all(const double*raw,int count,double*out){
        P original[CAP];
        std::memcpy(original,raw,count*sizeof(P));
        P origin=original[0],u{};
        double far=0.;
        for(int i=1;i<count;i++){
            P d=original[i]-origin;
            if(dot(d,d)>far){far=dot(d,d);u=d;}
        }
        if(!far)return -10;
        u=unit(u);
        double lateral=0.;
        P w{};
        for(int i=1;i<count;i++){
            auto c=cross(u,original[i]-origin);
            if(dot(c,c)>lateral){w=c;lateral=dot(c,c);}
        }
        if(lateral<=far*1e-6)return run(raw,count,out);
        w=unit(w-u*dot(w,u));
        for(int i=1;i<count;i++){
            double h=dot(w,original[i]-origin);
            if(h*h>far*1e-6)return filtered(raw,count,out,true);
        }
        Frame local{u,cross(w,u),w};
        P aligned[CAP];
        for(int i=0;i<count;i++)aligned[i]=project(original[i],origin,local);
        int rc=sheet(aligned,count);
        if(rc<4)return rc;
        Frame f{unit(local.inverse(best.u)),unit(local.inverse(best.v)),unit(local.inverse(best.w))};
        P lo{},hi{};
        for(int i=1;i<count;i++){
            P q=project(original[i],origin,f);
            lo=minimum(lo,q);
            hi=maximum(hi,q);
        }
        Frame dual{cross(f.v,f.w),cross(f.w,f.u),cross(f.u,f.v)};
        double det=dot(dual.u,f.u);
        P mid=(lo+hi)*.5;
        P center=origin+dual.inverse(mid)*(1./det);
        for(int it=0;it<2;it++)
            center=center+dual.inverse(mid-project(center,origin,f))*(1./det);
        P z=project(center,origin,f);
        P radius=safety(maximum(hi-z,z-lo));
        if(std::min({radius.x,radius.y,radius.z})<1e-7*std::max({radius.x,radius.y,radius.z})){
            P p=center;
            for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++)for(int k=-1;k<=1;k++){
                P q{shifted(p.x,i),shifted(p.y,j),shifted(p.z,k)};
                P r=project(q,origin,f);
                P side=safety(maximum(hi-r,r-lo));
                if(prod(side)<prod(radius)){center=q;radius=side;}
            }
        }
        P result[5]={center,f.u,f.v,f.w,radius};
        std::memcpy(out,result,sizeof(result));
        return rc;
    }
};
}

extern "C" void batch_plate(const double*x,int b,int n,double*out,int*stats,int threads,int){
    #pragma omp parallel for num_threads(threads) schedule(static) if(threads>1)
    for(int g=0;g<b;g++){
        Plate solver;
        int count=solver.run_all(x+3LL*g*n,n,out+15LL*g);
        int data[]={count,solver.ne,solver.trials,solver.triples};
        std::memcpy(stats+4LL*g,data,sizeof(data));
    }
}
