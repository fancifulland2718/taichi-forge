// Matched C++ replay of the very same precomputed Forge factors. This isolates
// source-query overhead. Assembly is shared, so this is not an independent solver.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>

template<int W>
static inline void substitute(int n, const int* __restrict st, const int* __restrict row,
                              const double* __restrict lower, const double* __restrict diag,
                              double* __restrict x) {
  for(int i=0;i<n;++i) {
    double* xi=x+W*i;
    for(int k=st[i];k<st[i+1];++k) {
      double* xj=x+W*row[k];
      double c=lower[k];
      for(int t=0;t<W;++t) xj[t]-=c*xi[t];
    }
    for(int t=0;t<W;++t) xi[t]/=diag[i];
  }
  for(int i=n-1;i>=0;--i) {
    double sums[W];
    std::copy(x+W*i,x+W*i+W,sums);
    for(int k=st[i];k<st[i+1];++k) {
      double* xj=x+W*row[k];
      double c=lower[k];
      for(int t=0;t<W;++t) sums[t]-=c*xj[t];
    }
    std::copy(sums,sums+W,x+W*i);
  }
}

template<int W>
static void query(int n,int nz,int nnz,int nf,int global,const int* ii,const double* dd,
                  const int* sources,double* x,double* y,double* out,double* checks) {
  const int* active=ii+n+1;
  const int* where=active+n;
  const int* ptr=where+n;
  const int* rows=ptr+n+1;
  const int* col=rows+nz;
  const int* faces=col+nnz;
  const double* diag=dd+2*nz;
  const double* mass=diag+2*n;
  const double* val=mass+n;
  const double* tangent=val+nnz;
  std::fill(x,x+W*n,0.);
  std::fill(y,y+W*n,0.);
  for(int t=0;t<W;++t) x[W*where[sources[t]]+t]=1.;
  substitute<W>(n,ii,rows,dd,diag,x);
  double worst[W]={};
  for(int i=0;i<n;++i) {
    double lhs[W],size[W];
    const double* xi=x+W*where[i];
    for(int t=0;t<W;++t) {
      lhs[t]=mass[i]*xi[t];
      size[t]=std::abs(lhs[t])+(i==sources[t]);
    }
    for(int k=ptr[i];k<ptr[i+1];++k) {
      const double* xj=x+W*col[k];
      for(int t=0;t<W;++t) {
        double q=val[k]*xj[t];
        lhs[t]-=q;
        size[t]+=std::abs(q);
      }
    }
    for(int t=0;t<W;++t) {
      double e=std::abs(lhs[t]-(i==sources[t]))/size[t];
      if(!(xi[t]>0. && size[t]>0. && e>=0.)) e=1.;
      worst[t]=std::max(worst[t],e);
    }
  }
  for(int a=0;a<nf;++a) {
    int i=faces[3*a], j=faces[3*a+1], l=faces[3*a+2];
    const double* c=tangent+4*a;
    for(int t=0;t<W;++t) {
      double p=x[W*i+t]-x[W*j+t];
      double q=x[W*i+t]-x[W*l+t];
      double gx=p*c[0]+q*c[1],gy=q*c[2];
      double scale=std::max(std::abs(gx),std::abs(gy));
      if(scale>0.) {
        gx/=scale;
        gy/=scale;
        double s=c[3]/std::sqrt(gx*gx+gy*gy);
        double v=c[0]*gx*s;
        double w=(c[1]*gx+c[2]*gy)*s;
        y[W*i+t]-=v+w;
        y[W*j+t]+=v;
        y[W*l+t]+=w;
      } else worst[t]=1.;
    }
  }
  for(int t=0;t<W;++t) {
    y[W*(n-1)+t]=0.;
    checks[t]=worst[t];
  }
  substitute<W>(n,ii,rows,dd+nz,diag+n,y);
  for(int t=0;t<W;++t) {
    double base=y[W*where[sources[t]]+t];
    for(int i=0;i<n;++i) out[t*global+active[i]]=y[W*i+t]-base;
  }
}

extern "C" int run_query(int n,int nz,int nnz,int nf,int global,int width,int blocks,
                          int threads,const int* ii,const double* dd,const int* src,
                          double* x,double* y,double* out,double* checks) {
  if(width!=1 && width!=4) return -1;
  int actual=1;
#pragma omp parallel for schedule(static) num_threads(threads) if(blocks>1 && threads>1) reduction(max:actual)
  for(int b=0;b<blocks;++b) {
    actual=omp_get_num_threads();
    int j=b*width;
    if(width==1)
      query<1>(n,nz,nnz,nf,global,ii,dd,src+j,x+n*j,y+n*j,out+global*j,checks+j);
    else
      query<4>(n,nz,nnz,nf,global,ii,dd,src+j,x+n*j,y+n*j,out+global*j,checks+j);
  }
  return actual;
}
