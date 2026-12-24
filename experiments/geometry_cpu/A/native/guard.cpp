// Full binary64 reference. Keep the existing cached FMA hull where one
// common power-of-two suffices. For widely separated exponents use GMP
// signed integers and cache exact face equations. The input is decoded
// by bit pattern even when the hosting thread flushes subnormals.
#include "hull.cpp"
#include <gmpxx.h>
#include <array>
namespace {
constexpr uint64_t MASK=(uint64_t(1)<<52)-1;
uint64_t raw_word(const double& x){
    uint64_t bits;
    std::memcpy(&bits,&x,sizeof(bits));
    return bits;
}

int normalize(const double* src,int n,double* dst,int& exponent){
    uint64_t values[3*CAP];
    int powers[3*CAP],hi=-2000,lo=2047;
    for(int j=0;j<3*n;j++){
        uint64_t b=raw_word(src[j]),m=b&MASK;
        int e=(b>>52)&2047;
        if(e==0){
            if(!m){e=-2000;}
            else{
                int shift=__builtin_clzll(m)-11;
                m=(m<<shift)&MASK;
                e=1-shift;
            }
        }
        values[j]=(b&(uint64_t(1)<<63))|m;
        powers[j]=e;
        if(e!=-2000){hi=std::max(hi,e);lo=std::min(lo,e);}
    }
    if(hi==-2000)hi=1023;
    exponent=hi-1023;
    int status=hi==2047?-33:(hi-lo>240?-32:0);
    for(int j=0;j<3*n;j++){
        uint64_t word=!status && powers[j]!=-2000?
            (values[j]|(uint64_t(1023+powers[j]-hi)<<52)):0;
        std::memcpy(dst+j,&word,sizeof(word));
    }
    return status;
}

struct Small : Hull<false> {
    bool area(P a,P b,P c){
        for(int k=0;k<3;k++){
            int t=(k+1)%3;
            Expansion total;
            total.product(a[k],b[t]);total.product(-a[t],b[k]);
            total.product(b[k],c[t]);total.product(-b[t],c[k]);
            total.product(c[k],a[t]);total.product(-c[t],a[k]);
            if(total.n)return true;
        }
        return false;
    }
    int exact_seed(){
        int i=1,j=1,k=1;
        while(i<n && same(x[0],x[i]))i++;
        if(i==n)return -10;
        while(j<n && (j==i||!area(x[0],x[i],x[j])))j++;
        if(j==n)return -11;
        for(;k<n;k++){
            if(k==i||k==j)continue;
            if(exact(x[0],x[i],x[j],x[k]))break;
            if(exact(x[0],x[j],x[i],x[k])){std::swap(i,j);break;}
        }
        if(k==n)return -12;
        f[0].set(x,0,j,i);f[1].set(x,0,i,k);
        f[2].set(x,0,k,j);f[3].set(x,i,j,k);
        m=4;
        remaining=(~Mask(0)>>(32-n))&~(bit(0)|bit(i)|bit(j)|bit(k));
        return 0;
    }
    int strict(const double *raw,int count,int *faces){
        n=count;
        std::memcpy(x,raw,n*sizeof(P));
        int rc=seed();
        if(rc==-11||rc==-12)rc=exact_seed();
        if(rc)return rc;
        while(remaining)if((rc=insert(pop(remaining))))return rc;
        for(int j=0;j<m;j++)std::memcpy(faces+j*3,f[j].id,3*sizeof(int));
        return m;
    }
};

using Z=mpz_class;
using V=std::array<Z,3>;
Z dyadic(uint64_t word){
    int e=(word>>52)&2047;
    Z m=word&MASK;
    if(e){m+=uint64_t(1)<<52; m<<=e-1;}
    return word>>63?-m:m;
}
V sub(const V& a,const V& b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
V prod3(const V& a,const V& b){
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
Z scalar(const V& a,const V& b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}

struct Plane {
    V normal;
    Z h;
    int id[3];
    void set(V* x,int a,int b,int c){
        id[0]=a;id[1]=b;id[2]=c;
        normal=prod3(sub(x[b],x[a]),sub(x[c],x[a]));
        h=scalar(normal,x[a]);
    }
};
struct Wide {
    V x[CAP];
    Plane faces[2*CAP-4];
    int solve(const double* src,int n,int* result){
        for(int i=0;i<n;i++)for(int j=0;j<3;j++)x[i][j]=dyadic(raw_word(src[3*i+j]));
        int a=1,b=1,c=1;
        while(a<n && x[a]==x[0])a++;
        if(a==n)return -10;
        V u=sub(x[a],x[0]),normal,zero{};
        for(;b<n;b++){
            normal=prod3(u,sub(x[b],x[0]));
            if(normal!=zero)break;
        }
        if(b==n)return -11;
        for(;c<n;c++){
            Z t=scalar(normal,sub(x[c],x[0]));
            if(t<0){std::swap(a,b);break;}
            if(t>0)break;
        }
        if(c==n)return -12;
        faces[0].set(x,0,b,a);faces[1].set(x,0,a,c);
        faces[2].set(x,0,c,b);faces[3].set(x,a,b,c);
        int count=4;
        for(int i=1;i<n;i++){
            if(i==a||i==b||i==c)continue;
            Mask mask[CAP]={},used=0;
            int j=0;
            while(j<count){
                auto& face=faces[j];
                if(scalar(face.normal,x[i])<=face.h){j++;continue;}
                for(int k=0;k<3;k++){
                    int p=face.id[k],q=face.id[(k+1)%3];
                    mask[p]|=bit(q);used|=bit(p);
                }
                if(--count!=j)std::swap(face,faces[count]);
            }
            while(used){
                int p=pop(used);
                Mask candidates=mask[p];
                while(candidates){
                    int q=pop(candidates);
                    if(mask[q]&bit(p))continue;
                    if(count>=2*n-4)return -21;
                    faces[count++].set(x,p,q,i);
                }
            }
        }
        for(int i=0;i<count;i++)std::memcpy(result+3*i,faces[i].id,3*sizeof(int));
        return count;
    }
};
}

extern "C" void guarded(const double*x,int b,int n,int*out,int*counts,int threads,
                        double*normalized,int*exponents,int*errors){
    #pragma omp parallel for num_threads(threads) schedule(static) if(threads>1)
    for(int i=0;i<b;i++){
        auto src=x+3LL*i*n;
        auto dst=normalized+3LL*i*n;
        int *f=out+3LL*i*(2*n-4);
        int rc=normalize(src,n,dst,exponents[i]);
        errors[i]=rc;
        if(!rc){Small solver;rc=solver.strict(dst,n,f);}
        else if(rc==-32){Wide solver;rc=solver.solve(src,n,f);}
        counts[i]=rc;
    }
}
