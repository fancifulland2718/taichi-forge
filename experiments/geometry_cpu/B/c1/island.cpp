// Dense endpoint buckets. Fully linear and no edge hash table or sort.
// Two passes pack records contiguously by lower endpoint, then each row
// uses a stamped direct lookup for upper endpoint.
#include <algorithm>
#include <memory>
#include <vector>

namespace {
struct Edge {int hi,face;};
struct Slot {int stamp=-1, owner=-1, degree=0;};
struct Groups {
    std::vector<int> parent;
    explicit Groups(int n):parent(n,-1){}
    int find(int a) {
        while(parent[a]>=0) {
            int b=parent[a];
            if(parent[b]>=0) parent[a]=parent[b];
            a=b;
        }
        return a;
    }
    void join(int a,int b) {
        a=find(a);
        b=find(b);
        if(a==b) return;
        if(parent[a]>parent[b]) std::swap(a,b);
        parent[a]+=parent[b];
        parent[b]=a;
    }
    int write(int* labels,int* offsets,int* members) {
        int n=int(parent.size()), count=0;
        std::vector<int> remap(n,-1);
        offsets[0]=0;
        for(int i=0;i<n;++i) {
            int r=find(i);
            if(remap[r]<0) {
                remap[r]=count;
                offsets[count+1]=offsets[count]-parent[r];
                ++count;
            }
            labels[i]=remap[r];
        }
        std::copy(offsets,offsets+count,remap.begin());
        for(int i=0;i<n;++i) members[remap[labels[i]]++]=i;
        return count;
    }
};
}

extern "C" int island_components(const int* f,int nf,int nv,int* labels,int* offsets,
                                  int* members,int* stats) {
    Groups uf(nf);
    std::vector<int> ptr(nv+1,0);
    for(int i=0;i<nf;++i) for(int k=0;k<3;++k) {
        ++ptr[std::min(f[3*i+k],f[3*i+(k+1)%3])];
    }
    int sum=0;
    for(int& p:ptr) {int cnt=p; p=sum; sum+=cnt;}
    std::unique_ptr<Edge[]> bucket(new Edge[3*nf]);
    for(int i=0;i<nf;++i) for(int k=0;k<3;++k) {
        int a=f[3*i+k], b=f[3*i+(k+1)%3];
        bucket[ptr[std::min(a,b)]++]={std::max(a,b),i};
    }
    std::vector<Slot> table(nv);
    int edges=0,boundary=0,nonmanifold=0,peak=0,begin=0;
    for(int low=0;low<nv;++low) {
        int end=ptr[low];
        for(int j=begin;j<end;++j) {
            auto [hi,face]=bucket[j];
            auto& slot=table[hi];
            if(slot.stamp!=low) {
                slot={low,face,1};
                ++edges;
                ++boundary;
            } else {
                ++slot.degree;
                if(slot.degree==2) --boundary;
                if(slot.degree==3) ++nonmanifold;
                uf.join(slot.owner,face);
            }
            peak=std::max(peak,slot.degree);
        }
        begin=end;
    }
    stats[0]=edges;
    stats[1]=boundary;
    stats[2]=nonmanifold;
    stats[3]=peak;
    return uf.write(labels,offsets,members);
}
