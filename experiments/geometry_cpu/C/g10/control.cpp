// Independently compiled CPU control. One OpenMP worker owns each full column.
// A null planes pointer selects exhaustive integration over the entire cube.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <omp.h>

namespace {
inline bool z_bounds(const double* planes, double x, double y, int n, int& begin, int& end) {
    double z0 = -.5, z1 = .5;
    for (int side=0; side<6; ++side, planes+=4) {
        const double constant = x*planes[0]+y*planes[1]+planes[3];
        const double slope = planes[2];
        if (slope>1.e-20) z0 = std::max(z0,-constant/slope);
        else if (slope< -1.e-20) z1 = std::min(z1,-constant/slope);
        else if (constant< -1.e-15) return false;
        if (z0>z1) return false;
    }
    begin = std::max(0,static_cast<int>(std::floor((z0+.5)*n))-1);
    end = std::min(n,static_cast<int>(std::ceil((z1+.5)*n))+1);
    return true;
}
}

extern "C" int integrate(int n, int frames, int height, int width, int cap,
                         int threads, double mu, double near_z, double far_z,
                         const double* depth, const int32_t* confidence,
                         const double* extrinsics, const double* intrinsics,
                         const double* planes, double* field, int32_t* weight) {
    int actual_workers=0;
    const std::size_t stride = std::size_t(height)*width;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp master
        actual_workers = omp_get_num_threads();
        #pragma omp for schedule(static)
        for (int col=0; col<n*n; ++col) {
            double *S = field+std::size_t(col)*n;
            int32_t *W = weight+std::size_t(col)*n;
            std::fill_n(S,n,0.);
            std::fill_n(W,n,0);
            const double X=(col/n+.5)/n-.5, Y=(col%n+.5)/n-.5;
            for (int f=0; f<frames; ++f) {
                int begin=0, end=n;
                if (planes && !z_bounds(planes+24*f,X,Y,n,begin,end)) continue;
                const auto E=extrinsics+12*f;
                const auto K=intrinsics+4*f;
                const double ax=E[0]*X+E[1]*Y, ay=E[4]*X+E[5]*Y, az=E[8]*X+E[9]*Y;
                const auto d=depth+stride*f;
                const auto w=confidence+stride*f;
                for (int k=begin; k<end; ++k) {
                    if (W[k]>=cap) continue;
                    const double Z=(k+.5)/n-.5;
                    const double z=az+E[10]*Z+E[11];
                    if (!(z>0.)) continue;
                    const double u=(ax+E[2]*Z+E[3])/z*K[0]+K[2]+.5;
                    const double v=(ay+E[6]*Z+E[7])/z*K[1]+K[3]+.5;
                    if (!(u>=0. && u<width && v>=0. && v<height)) continue;
                    const auto pixel=std::size_t(int(v))*width+int(u);
                    const double measured=d[pixel];
                    if (!(measured>=near_z && measured<=far_z && measured-z>=-mu)) continue;
                    const int used=std::min(cap-W[k],w[pixel]);
                    if (!used) continue;
                    W[k]+=used;
                    S[k]+=used*std::min(1.,(measured-z)/mu);
                }
            }
            for (int k=0;k<n;++k) S[k]=W[k] ? S[k]/W[k] : 1.;
        }
    }
    return actual_workers;
}
