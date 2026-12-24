// Complete KD heap, reading the identical bounds, meta rows and leaf order
// accepted by the Forge kernel. No template expansion for unrelated k.
#include "control.cpp"
#include <numeric>

namespace {
struct ImplicitTree {
    const double* xyz;
    const int32_t* orig;
    const double* bounds;
    const int32_t* meta;
    int leaves;

    template<int K, bool Profile>
    void search(const double* q,Neighbours<K>& found,int32_t* stats) const {
        int node=1, pending=0;
        int boxes=0, touched=0, checked=0;
        while(node) {
            if constexpr(Profile) ++boxes;
            const double* b=bounds+7*std::size_t(node);
            const int32_t* m=meta+4*std::size_t(node);
            const double x=std::max(0.,std::max(b[0]-q[0],q[0]-b[3]));
            const double y=std::max(0.,std::max(b[1]-q[1],q[1]-b[4]));
            const double z=std::max(0.,std::max(b[2]-q[2],q[2]-b[5]));
            const bool visit=found.accepts(x*x+y*y+z*z,m[2]);
            if(visit && node<leaves) {
                const double coordinate=m[3]==0?q[0]:(m[3]==1?q[1]:q[2]);
                node=2*node+(coordinate>=b[6]);
                pending=2*pending+1;
                continue;
            }
            if(visit) {
                if constexpr(Profile) { ++touched; checked+=m[1]-m[0]; }
                for(int j=m[0];j<m[1];++j) {
                    const double* p=xyz+3*std::size_t(j);
                    const double dx=q[0]-p[0],dy=q[1]-p[1],dz=q[2]-p[2];
                    found.insert(dx*dx+dy*dy+dz*dz,orig[j]);
                }
            }
            while(node>1 && !(pending&1)) {
                node>>=1;
                pending>>=1;
            }
            if(node==1) node=0;
            else {
                node^=1;
                --pending;
            }
        }
        if constexpr(Profile) {
            stats[0]=boxes;
            stats[1]=touched;
            stats[2]=checked;
        }
    }
};

template<int K,bool Profile>
int query_implicit(const ImplicitTree& tree, const double* q,int n,int workers,
                   double* distance,int64_t* index,int32_t* stats) {
    int team=0;
    #pragma omp parallel num_threads(workers)
    {
        #pragma omp master
        team=omp_get_num_threads();
        #pragma omp for schedule(static)
        for(int i=0;i<n;++i) {
            Neighbours<K> found;
            tree.search<K,Profile>(q+3*std::size_t(i),found,Profile?stats+3*std::size_t(i):nullptr);
            for(int j=0;j<K;++j) {
                distance[K*std::size_t(i)+j]=std::sqrt(found.squared[j]);
                index[K*std::size_t(i)+j]=found.index[j];
            }
        }
    }
    return team;
}
}

extern "C" int implicit_build(int n,int leaves,const double* points,
                         double* xyz,int32_t* orig,double* bounds,int32_t* meta) {
    if(n<1 || leaves<1 || leaves>n || (leaves&(leaves-1))) return -1;
    std::iota(orig,orig+n,0);
    meta[4]=0;
    meta[5]=n;
    for(int node=1;node<2*leaves;++node) {
        int32_t* m=meta+4*std::size_t(node);
        double* b=bounds+7*std::size_t(node);
        const int start=m[0],stop=m[1];
        if(stop<=start) return -2;
        m[2]=orig[start];
        for(int j=0;j<3;++j) b[j]=b[j+3]=points[3*std::size_t(m[2])+j];
        for(int i=start+1;i<stop;++i) {
            m[2]=std::min(m[2],orig[i]);
            const double* p=points+3*std::size_t(orig[i]);
            for(int j=0;j<3;++j) {
                b[j]=std::min(b[j],p[j]);
                b[j+3]=std::max(b[j+3],p[j]);
            }
        }
        if(node<leaves) {
            int axis=0;
            for(int a=1;a<3;++a)
                if(b[3+a]-b[a]>b[3+axis]-b[axis]) axis=a;
            const int mid=start+(stop-start)/2;
            std::nth_element(orig+start,orig+mid,orig+stop,[axis,points](int a,int c) {
                return points[3*std::size_t(a)+axis]<points[3*std::size_t(c)+axis];
            });
            m[3]=axis;
            b[6]=points[3*std::size_t(orig[mid])+axis];
            auto children=meta+8*std::size_t(node);
            children[0]=start;
            children[1]=children[4]=mid;
            children[5]=stop;
        }
    }
    for(int i=0;i<n;++i)
        std::copy_n(points+3*std::size_t(orig[i]),3,xyz+3*std::size_t(i));
    return 0;
}

extern "C" int implicit_query(int n,int k,int workers,int leaves,const double* q,
           const double* xyz,const int32_t* orig,const double* bounds,const int32_t* meta,
           double* d,int64_t* ids,int32_t* stats) {
    if(n<0 || workers<1 || leaves<1) return -1;
    ImplicitTree tree{xyz,orig,bounds,meta,leaves};
    if(k==1) {
        return stats ? query_implicit<1,true>(tree,q,n,workers,d,ids,stats)
                     : query_implicit<1,false>(tree,q,n,workers,d,ids,nullptr);
    }
    if(k==16) {
        return stats ? query_implicit<16,true>(tree,q,n,workers,d,ids,stats)
                     : query_implicit<16,false>(tree,q,n,workers,d,ids,nullptr);
    }
    return -1;
}
