// Standalone exact binary64 CPU comparator. Recursive KD traversal, local
// fixed-capacity sorted array, deterministic original-ID secondary ordering.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>
#include <omp.h>

namespace {
struct Point {
    double v[3];
    int id;
};
struct Box {
    double low[3];
    double high[3];
    double cut;
    int first,last,axis,min_id,left,right;
    double bound(const double* query) const {
        double sum=0;
        for(int a=0;a<3;++a) {
            const double edge=std::max(0.,std::max(low[a]-query[a],query[a]-high[a]));
            sum+=edge*edge;
        }
        return sum;
    }
};

template<int K> struct Neighbours {
    std::array<double,K> squared;
    std::array<int,K> index;
    Neighbours() {
        squared.fill(1.e300);
        index.fill(std::numeric_limits<int>::max());
    }
    bool accepts(double value,int id) const {
        return value<squared[K-1] || (value==squared[K-1] && id<index[K-1]);
    }
    void insert(double value,int id) {
        if (!accepts(value,id)) return;
        int at=K-1;
        while(at>0 && (value<squared[at-1] || (value==squared[at-1] && id<index[at-1]))) {
            squared[at]=squared[at-1];
            index[at]=index[at-1];
            --at;
        }
        squared[at]=value;
        index[at]=id;
    }
};

struct Tree {
    int width;
    std::vector<Point> packed;
    std::vector<Box> nodes;
    Tree(const double* p,int n,int leaf):width(leaf),packed(n) {
        nodes.reserve(4*std::size_t(n)/width+8);
        for(int i=0;i<n;++i) {
            packed[i]={{p[3*std::size_t(i)],p[3*std::size_t(i)+1],p[3*std::size_t(i)+2]},i};
        }
        build(0,n);
    }
    int build(int first,int last) {
        Box b{};
        b.first=first;
        b.last=last;
        b.min_id=packed[first].id;
        for(int a=0;a<3;++a) b.low[a]=b.high[a]=packed[first].v[a];
        for(int i=first+1;i<last;++i) {
            b.min_id=std::min(b.min_id,packed[i].id);
            for (int a=0;a<3;++a) {
                b.low[a]=std::min(b.low[a],packed[i].v[a]);
                b.high[a]=std::max(b.high[a],packed[i].v[a]);
            }
        }
        const int here=static_cast<int>(nodes.size());
        nodes.emplace_back();
        b.axis=-1;
        if(last-first>width) {
            int axis=0;
            for(int a=1;a<3;++a)
                if(b.high[a]-b.low[a]>b.high[axis]-b.low[axis]) axis=a;
            const int mid=first+(last-first)/2;
            std::nth_element(packed.begin()+first,packed.begin()+mid,packed.begin()+last,
                         [axis](const Point& a,const Point& c){return a.v[axis]<c.v[axis];});
            b.axis=axis;
            b.cut=packed[mid].v[axis];
            b.left=build(first,mid);
            b.right=build(mid,last);
        }
        nodes[here]=b;
        return here;
    }
    template<int K>
    void visit(const double* q,int node,Neighbours<K>& found) const {
        const Box& b=nodes[node];
        if(!found.accepts(b.bound(q),b.min_id)) return;
        if(b.axis<0) {
            for(int j=b.first;j<b.last;++j) {
                const auto& pt=packed[j];
                double x=q[0]-pt.v[0], y=q[1]-pt.v[1], z=q[2]-pt.v[2];
                found.insert(x*x+y*y+z*z,pt.id);
            }
        } else {
            const bool right=q[b.axis]>=b.cut;
            visit(q,right?b.right:b.left,found);
            visit(q,right?b.left:b.right,found);
        }
    }
    template<int K>
    int query(const double* q,int n,int workers,double* d,int64_t* ids) const {
        int team=0;
        #pragma omp parallel num_threads(workers)
        {
            #pragma omp master
            team=omp_get_num_threads();
            #pragma omp for schedule(static)
            for(int j=0;j<n;++j) {
                Neighbours<K> found;
                visit(q+3*std::size_t(j),0,found);
                const auto start=K*std::size_t(j);
                for(int a=0;a<K;++a) {
                    d[start+a]=std::sqrt(found.squared[a]);
                    ids[start+a]=found.index[a];
                }
            }
        }
        return team;
    }
};
}

extern "C" void* make_tree(const double* points,int n,int leaf) {
    if(!points || n<1 || leaf<1) return nullptr;
    try { return new Tree(points,n,leaf); }
    catch(...) { return nullptr; }
}
extern "C" void release_tree(void* handle) { delete static_cast<Tree*>(handle); }
extern "C" int exact_query(const void* handle,const double* q,int n,int k,int workers,
                           double* distance,int64_t* index) {
    const auto* tree=static_cast<const Tree*>(handle);
    if(!tree || n<0 || workers<1 || tree->packed.size()<std::size_t(k)) return -1;
    if(k==16) return tree->query<16>(q,n,workers,distance,index);
    if(k==1) return tree->query<1>(q,n,workers,distance,index);
    return -1;
}
