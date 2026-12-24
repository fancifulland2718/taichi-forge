// AVX-512 over candidate sites with no reassociation between x, y, z.
// Tree traversal, tie rule and median/block logic match g7/implicit.cpp.
#include "../g1/implicit.cpp"
#include <immintrin.h>
#ifndef __AVX512F__
#error "Explicit eight-lane comparator requires AVX-512F."
#endif

namespace {
struct PacketHeap {
    const double* soa;
    const int32_t* orig;
    const double* bounds;
    const int32_t* meta;
    int leaves;

    static inline __m512d distances(const double* x,const double* p,std::size_t stride) {
        const auto dx=_mm512_sub_pd(_mm512_set1_pd(x[0]),_mm512_loadu_pd(p));
        const auto dy=_mm512_sub_pd(_mm512_set1_pd(x[1]),_mm512_loadu_pd(p+stride));
        const auto dz=_mm512_sub_pd(_mm512_set1_pd(x[2]),_mm512_loadu_pd(p+2*stride));
        const auto xy=_mm512_add_pd(_mm512_mul_pd(dx,dx),_mm512_mul_pd(dy,dy));
        return _mm512_add_pd(xy,_mm512_mul_pd(dz,dz));
    }
    inline void identify(const double* x,int first,std::size_t stride,Neighbours<1>& found) const {
        const __m512d d=distances(x,soa+first,stride);
        if(!_mm512_cmp_pd_mask(d,_mm512_set1_pd(found.squared[0]),_CMP_LE_OQ)) return;
        const double low=_mm512_reduce_min_pd(d);
        unsigned int mask=_mm512_cmp_pd_mask(d,_mm512_set1_pd(low),_CMP_EQ_OQ);
        while(mask) {
            const int site=first+__builtin_ctz(mask);
            found.insert(low,orig[site]);
            mask&=mask-1;
        }
    }
    template<int K,bool Profile>
    void search(const double* x,Neighbours<K>& found,int32_t* stats) const {
        static_assert(K==1);
        const std::size_t n=meta[5];
        int node=1,pending=0,checked=0,boxes=0,touched=0;
        while(node) {
            if constexpr(Profile) ++boxes;
            const double* b=bounds+7*std::size_t(node);
            const int32_t* m=meta+4*std::size_t(node);
            const double dx=std::max(0.,std::max(b[0]-x[0],x[0]-b[3]));
            const double dy=std::max(0.,std::max(b[1]-x[1],x[1]-b[4]));
            const double dz=std::max(0.,std::max(b[2]-x[2],x[2]-b[5]));
            const bool visit=found.accepts(dx*dx+dy*dy+dz*dz,m[2]);
            if(visit && node<leaves) {
                node=2*node+int(x[m[3]]>=b[6]);
                pending=2*pending+1;
                continue;
            }
            if(visit) {
                if constexpr(Profile) { ++touched; checked+=m[1]-m[0]; }
                int j=m[0];
                for(;j+8<=m[1];j+=8) identify(x,j,n,found);
                for(;j<m[1];++j) {
                    const double u=x[0]-soa[j],v=x[1]-soa[n+j],w=x[2]-soa[2*n+j];
                    found.insert(u*u+v*v+w*w,orig[j]);
                }
            }
            while(node>1 && !(pending&1)) {
                node>>=1;
                pending>>=1;
            }
            if(node==1) node=0;
            else { node^=1; --pending; }
        }
        if constexpr(Profile) {
            stats[0]=boxes; stats[1]=touched; stats[2]=checked;
        }
    }
};

template<bool Profile>
int rigid_packet(const PacketHeap& tree, int count, int workers,
                          const double* x, const double* y, double* pose,
                          double* distance, int32_t* ids, double* median_buffer,
                          double* statistics,int32_t* stats) {
    if(count<3 || workers<1) return -1;
    constexpr int block_size=256;
    const int blocks=(count+block_size-1)/block_size;
    int team=0;
    #pragma omp parallel num_threads(workers)
    {
        #pragma omp for schedule(static)
        for(int i=0;i<count;++i) {
            const double* p=x+3*std::size_t(i);
            double center[3];
            for(int a=0;a<3;++a)
                center[a]=pose[4*a]*p[0]+pose[4*a+1]*p[1]+pose[4*a+2]*p[2]+pose[4*a+3];
            Neighbours<1> found;
            tree.search<1,Profile>(center,found,Profile?stats+3*std::size_t(i):nullptr);
            distance[i]=median_buffer[i]=std::sqrt(found.squared[0]);
            ids[i]=found.index[0];
        }
        #pragma omp single
        {
            team=omp_get_num_threads();
            auto middle=median_buffer+count/2;
            std::nth_element(median_buffer,middle,median_buffer+count);
            double value=*middle;
            if(count%2==0) value=.5*(value+*std::max_element(median_buffer,middle));
            pose[12]=std::max(2.5*value,1.e-10);
            pose[13]=0.;
        }
        #pragma omp for schedule(static)
        for(int b=0;b<blocks;++b) {
            double local[17]={};
            const int stop=std::min((b+1)*block_size,count);
            for(int j=b*block_size;j<stop;++j) {
                if(distance[j]>pose[12]) continue;
                const double* a=x+3*std::size_t(j);
                const double* z=y+3*std::size_t(ids[j]);
                local[0]+=1.;
                local[1]+=distance[j]*distance[j];
                for(int u=0;u<3;++u) {
                    local[2+u]+=a[u];
                    local[5+u]+=z[u];
                    for(int v=0;v<3;++v) local[8+3*u+v]+=a[u]*z[v];
                }
            }
            std::copy_n(local,17,statistics+17*std::size_t(b));
        }
    }
    return team;
}

}

extern "C" int packet_step(int count,int workers,int leaves,
                 const double* x,const double* y,double* pose,
                 const double* packed,const int32_t* ids,const double* b,const int32_t* meta,
                 double* d,int32_t* i,double* scratch,double* partial,int32_t* stats) {
    PacketHeap tree{packed,ids,b,meta,leaves};
    if(stats) return rigid_packet<true>(tree,count,workers,x,y,pose,d,i,scratch,partial,stats);
    return rigid_packet<false>(tree,count,workers,x,y,pose,d,i,scratch,partial,nullptr);
}
