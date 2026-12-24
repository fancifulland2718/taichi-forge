// Native nearest + transform + gate + covariance. Same arithmetic order and
// 256-correspondence block layout as the Forge fused update. This translation
// unit owns the tree, avoiding a cross-library C++ object ABI dependency.
#include "../g1/control.cpp"

extern "C" int rigid_step(const void* handle, int count, int workers,
                          const double* x, const double* y, double* pose,
                          double* distance, int32_t* ids, double* median_buffer,
                          double* statistics) {
    if(count<3 || workers<1 || !handle) return -1;
    const Tree* tree=static_cast<const Tree*>(handle);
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
            tree->visit(center,0,found);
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
