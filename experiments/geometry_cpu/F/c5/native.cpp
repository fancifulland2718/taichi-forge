// Independent CPU baseline. Drop the coordinate with greatest summed absolute
// projected triangle area. Every short 3D pair is a short pair in projection.
// Reject using original f64 Euclidean distances, never the projected metric.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" int prepare(int nv, int nf, const double* v, const int32_t* f,
                        double* cdf, double* params, double r) {
  double normal[3] = {}, total = 0.;
  for (int i=0; i<nf; ++i) {
    auto a = v+3*f[3*i];
    auto b = v+3*f[3*i+1];
    auto c = v+3*f[3*i+2];
    double w = 0.;
    for (int j=0; j<3; ++j) {
      int k=(j+1)%3, l=(j+2)%3;
      double t=(b[k]-a[k])*(c[l]-a[l])-(b[l]-a[l])*(c[k]-a[k]);
      normal[j] += std::abs(t);
      w += t*t;
    }
    total += std::sqrt(w)*.5;
    cdf[i]=total;
  }
  if (!(total>0.) || !std::isfinite(total)) return -1;
  int j=std::max_element(normal,normal+3)-normal;
  int x=(j+1)%3, y=(j+2)%3;
  double lo[2]={v[x],v[y]}, hi[2]={v[x],v[y]};
  for (int i=1; i<nv; ++i) {
    lo[0]=std::min(lo[0],v[3*i+x]); lo[1]=std::min(lo[1],v[3*i+y]);
    hi[0]=std::max(hi[0],v[3*i+x]); hi[1]=std::max(hi[1],v[3*i+y]);
  }
  double w=hi[0]-lo[0], h=hi[1]-lo[1];
  double inv=1./(r+128*std::numeric_limits<double>::epsilon()*(r+std::max(w,h)));
  params[0]=x; params[1]=y;
  params[2]=lo[0]; params[3]=lo[1];
  params[4]=std::floor(w*inv)+3.; params[5]=std::floor(h*inv)+3.;
  params[6]=inv;
  if (!(params[4]*params[5] <= 67108864.)) return -2;
  return 0;
}

extern "C" int draw(int n, int nf, const double* v, const int32_t* f,
                     const double* u, double r, const double* cdf, const double* p,
                     int32_t* face, double* bary, double* pts, uint8_t* mask) {
  try {
    int x=int(p[0]), y=int(p[1]), nx=int(p[4]), ny=int(p[5]);
    std::vector<int32_t> head(nx*ny,-1), next(n);
    for (int i=0; i<n; ++i) {
      double a=u[3*i]*cdf[nf-1];
      if (a==cdf[nf-1]) a=std::nextafter(a,-std::numeric_limits<double>::infinity());
      int k=std::upper_bound(cdf,cdf+nf,a)-cdf;
      if (k>=nf) return -3;
      face[i]=k;
      auto b=bary+3*i;
      double s=std::sqrt(u[3*i+1]);
      b[0]=1.-s; b[1]=s*(1.-u[3*i+2]); b[2]=s*u[3*i+2];
      auto t=f+3*k;
      auto pos=pts+3*i;
      for (int j=0; j<3; ++j) {
        pos[j]=b[0]*v[t[0]*3+j]+b[1]*v[t[1]*3+j]+b[2]*v[t[2]*3+j];
      }
      int ix=std::clamp(1+int(std::floor((pos[x]-p[2])*p[6])),1,nx-2);
      int iy=std::clamp(1+int(std::floor((pos[y]-p[3])*p[6])),1,ny-2);
      int center=ix+nx*iy;
      bool ok=true;
      for (int row=-1; row<=1 && ok; ++row) {
        for (int col=-1; col<=1 && ok; ++col) {
          for (int q=head[center+row*nx+col]; q>=0; q=next[q]) {
            auto other=pts+3*q;
            double dx=pos[0]-other[0], dy=pos[1]-other[1], dz=pos[2]-other[2];
            if (dx*dx+dy*dy+dz*dz < r*r) {ok=false; break;}
          }
        }
      }
      mask[i]=ok;
      if (ok) {
        next[i]=head[center];
        head[center]=i;
      }
    }
  } catch (...) {return -4;}
  return 0;
}
