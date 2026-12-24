// Exact paired uint64 keys. A zero degree, never a magic key, marks free.
#include "island.cpp"
#include <cstdint>

namespace {
inline uint64_t scramble(uint64_t v) {
    v ^= v >> 30;
    v *= UINT64_C(0xbf58476d1ce4e5b9);
    v ^= v >> 27;
    v *= UINT64_C(0x94d049bb133111eb);
    return v^(v>>31);
}
struct Pair {uint64_t low, high;};
}

extern "C" int wide_components(const uint64_t* f,int n,int cap,int* labels,int* offsets,
                               int* members,int* summary) {
    Groups groups(n);
    std::unique_ptr<Pair[]> keys(new Pair[cap]);
    std::unique_ptr<int[]> owner(new int[cap]);
    std::vector<int> fan(cap,0);
    int count=0,boundary=0,nonmanifold=0,peak=0,longest=0;
    for(int i=0;i<n;++i) {
        for(int k=0;k<3;++k) {
            uint64_t a=f[3*i+k],b=f[3*i+(k+1)%3];
            if(b<a) std::swap(a,b);
            auto z=scramble(a+UINT64_C(0x9e3779b97f4a7c15))
                 ^ (scramble(b)*UINT64_C(0xd6e8feb86659fd93));
            int h=int(z & uint64_t(cap-1)),walk=1;
            while(fan[h] && (keys[h].low!=a || keys[h].high!=b)) {
                h=(h+1)&(cap-1);
                ++walk;
            }
            longest=std::max(longest,walk);
            int d=++fan[h];
            if(d==1) {
                keys[h]={a,b};
                owner[h]=i;
                ++count;
                ++boundary;
            } else {
                if(d==2) --boundary;
                if(d==3) ++nonmanifold;
                groups.join(owner[h],i);
            }
            peak=std::max(peak,d);
        }
    }
    summary[0]=count;
    summary[1]=boundary;
    summary[2]=nonmanifold;
    summary[3]=peak;
    summary[4]=longest;
    return groups.write(labels,offsets,members);
}
