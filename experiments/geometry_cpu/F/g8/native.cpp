// f64 CPU control. FMA for exact boundary products, different hash mix,
// and compensated sums relative to a per-cell anchor.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

static inline uint64_t raw(double v) {
  uint64_t bits;
  std::memcpy(&bits, &v, 8);
  return bits;
}
static inline bool less(double x, double y) {
  const uint64_t a=raw(x), b=raw(y);
  if ((a>>63)!=(b>>63)) return (a>>63) && ((a<<1) || (b<<1));
  return (a>>63) ? (a>b) : (a<b);
}
static inline int64_t cell(double x, double o, double h, double a, double q) {
  double j=std::nearbyint(q);
  if (std::abs(q-j)>8*std::numeric_limits<double>::epsilon()*std::max(1.,std::abs(q)))
    return int64_t(std::floor(q));
  if (j==0.) return less(x,o) ? -1 : 0;
  double p=j*h;
  bool below=a<p;
  if (a==p) {
    double z=a-x;
    double lo=(x-(a-z))+(-o-z);
    double err=std::fma(j,h,-p);
    below=lo<err;
    if (err==0.) {
      if (((raw(x)<<1)>>53)==0) below=less(x,0.);
      else if (((raw(o)<<1)>>53)==0) below=less(0.,o);
    }
  }
  return int64_t(j)-below;
}

extern "C" int quantize(int n, const double* p, const double* o, const double* h,
                         int64_t* key, int64_t* lo, int64_t* shape) {
  int64_t hi[3];
  for(int k=0;k<3;++k) {
    lo[k]=INT64_MAX;
    hi[k]=INT64_MIN;
  }
  for(int i=0;i<n;++i) {
    for(int k=0;k<3;++k) {
      double x=p[3*i+k], a=x-o[k], q=a/h[k];
      if (!(std::abs(q)<=281474976710656.)) return -1;
      int64_t z=cell(x,o[k],h[k],a,q);
      key[3*i+k]=z;
      lo[k]=std::min(lo[k],z);
      hi[k]=std::max(hi[k],z);
    }
  }
  for(int k=0;k<3;++k) shape[k]=hi[k]-lo[k]+1;
  return 0;
}

static inline uint64_t triple(const int64_t* a) {
  uint64_t h=uint64_t(a[0])*0x9e3779b185ebca87ULL;
  h ^= uint64_t(a[1])*0xc2b2ae3d27d4eb4fULL;
  h += uint64_t(a[2])*0x165667b19e3779f9ULL;
  h ^= h>>33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h>>33;
  return h;
}

extern "C" int group_points(int n, const double* p, const int64_t* xyz,
                             const int64_t* lo,const int64_t* shape,
                             int32_t slots,int dense, int64_t* keys, int32_t* inv,
                             int32_t* counts,int32_t* offsets,int32_t* members,
                             double* centers) {
  try {
    std::vector<int32_t> table(slots,-1);
    int groups=0;
    for(int i=0;i<n;++i) {
      const int64_t* a=xyz+3*i;
      int32_t pos;
      if(dense) {
        int64_t q=a[0]-lo[0]+shape[0]*(a[1]-lo[1]+shape[1]*(a[2]-lo[2]));
        if(q<0 || q>=slots) return -2;
        pos=int32_t(q);
      } else {
        pos=triple(a)&(slots-1);
        while(table[pos]>=0) {
          const int64_t* b=keys+3*table[pos];
          if(a[0]==b[0] && a[1]==b[1] && a[2]==b[2]) break;
          pos=(pos+1)&(slots-1);
        }
      }
      if(table[pos]<0) {
        std::memcpy(keys+groups*3,a,24);
        counts[groups]=0;
        table[pos]=groups++;
      }
      int32_t g=table[pos];
      inv[i]=g;
      ++counts[g];
    }
    offsets[0]=0;
    for(int i=0;i<groups;++i) offsets[i+1]=offsets[i]+counts[i];
    // Fill backwards to avoid an extra cursor allocation.
    for(int i=n-1;i>=0;--i) members[--offsets[inv[i]+1]]=i;
    for(int i=0;i<groups;++i) offsets[i]=offsets[i+1];
    offsets[groups]=n;
    for(int i=0;i<groups;++i) {
      auto anchor=p+3*members[offsets[i]];
      double acc[3]={}, correction[3]={};
      for(int j=offsets[i]+1;j<offsets[i+1];++j) {
        const double* x=p+3*members[j];
        for(int k=0;k<3;++k) {
          double delta=x[k]-anchor[k]-correction[k];
          double t=acc[k]+delta;
          correction[k]=(t-acc[k])-delta;
          acc[k]=t;
        }
      }
      for(int k=0;k<3;++k) centers[3*i+k]=anchor[k]+acc[k]/double(counts[i]);
    }
    return groups;
  } catch(...) {return -3;}
}
