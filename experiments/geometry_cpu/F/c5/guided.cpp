// Strengthened native baseline. Retain the independent axis projection,
// add a uniform CDF index and process each candidate in a single traversal.
#include "native.cpp"

extern "C" int index_cdf(int nf,const double* cdf,int32_t* bins) {
  int k=0;
  for(int j=0;j<nf;++j) {
    auto edge=cdf[nf-1]*(double(j)/nf);
    while(k<nf-1 && cdf[k]<=edge) ++k;
    bins[j]=k;
  }
  return 0;
}

extern "C" int guided(int n,int nf,const double* v,const int32_t* f,
                      const double* u,double r,const double* cdf,const double* p,
                      const int32_t* bins,int32_t* face,double* bary,double* pts,
                      uint8_t* mask) {
  try {
    int x=int(p[0]),y=int(p[1]),nx=int(p[4]),ny=int(p[5]);
    std::vector<int32_t> head(nx*ny,-1),links(n);
    int delta[9]={0,-nx,nx,-1,1,1-nx,-1-nx,-1+nx,1+nx};
    for(int i=0;i<n;++i) {
      double a=u[3*i], t=a*cdf[nf-1];
      if(t>=cdf[nf-1]) t=std::nextafter(cdf[nf-1],-INFINITY);
      int k=bins[std::min(nf-1,int(a*nf))];
      while(k>0 && cdf[k-1]>t) --k;
      while(k<nf-1 && cdf[k]<=t) ++k;
      face[i]=k;
      auto b=bary+3*i;
      double s=std::sqrt(u[3*i+1]);
      b[0]=1.-s; b[1]=s*(1.-u[3*i+2]); b[2]=s*u[3*i+2];
      auto tri=f+3*k;
      auto q=pts+3*i;
      for(int j=0;j<3;++j)
        q[j]=b[0]*v[tri[0]*3+j]+b[1]*v[tri[1]*3+j]+b[2]*v[tri[2]*3+j];
      int ix=std::clamp(1+int(std::floor((q[x]-p[2])*p[6])),1,nx-2);
      int iy=std::clamp(1+int(std::floor((q[y]-p[3])*p[6])),1,ny-2);
      int cell=ix+nx*iy;
      bool ok=true;
      for(int j=0;j<9 && ok;++j) {
        for(int id=head[cell+delta[j]];id>=0;id=links[id]) {
          auto b=pts+3*id;
          double a0=q[0]-b[0],a1=q[1]-b[1],a2=q[2]-b[2];
          if(a0*a0+a1*a1+a2*a2<r*r) {ok=false;break;}
        }
      }
      mask[i]=ok;
      if(ok) {links[i]=head[cell];head[cell]=i;}
    }
  } catch(...) {return -5;}
  return 0;
}
