"""Optional full binary64 input range for StrictHull.

Only clouds tagged RANGE_ERROR by the shared-exponent kernel enter this
path. Represent each coordinate as a signed integer times 2**-1074.
A determinant expands into at most 24 triple products. A signed digit sum
has magnitude < 24 * 5**3 * 2**48 < 2**60 before carry propagation.
Explicit finite-input bit decoding is independent of FTZ mode.
"""
import numpy as np
import taichi_forge as ti
from .forge import D3,I3
from .scaled import RANGE_ERROR
from .strict import StrictHull

# 2098 bits per finite binary64 integer after scaling by 2**1074.
# 3*2098 + 5 bits suffice for a sum of 24 triple products.
BINS=396


@ti.func
def _digits(x:ti.template(),d:ti.template(),g,r):
    for i in range(x.shape[1]):
        for j in range(3):
            u=ti.bit_cast(x[g,i][j],ti.u64)
            e=ti.cast((u>>52)&ti.u64(2047),ti.i32)
            m=u&((ti.u64(1)<<52)-ti.u64(1))
            if e!=0:
                m=m|(ti.u64(1)<<52)
                e-=1
            d[r,i,j,0]=e>>4
            sign=1
            if u>>63!=ti.u64(0):
                sign=-1
            a=e&15
            d[r,i,j,1]=sign*ti.cast((m<<a)&ti.u64(65535),ti.i32)
            for k in range(1,5):
                d[r,i,j,k+1]=sign*ti.cast((m>>ti.min(63,16*k-a))&ti.u64(65535),ti.i32)


@ti.func
def _positive(bins:ti.template(),r):
    carry=ti.i64(0)
    nonzero=False
    for k in range(BINS):
        total=carry+bins[r,k]
        if (total&ti.i64(65535))!=0:
            nonzero=True
        carry=total>>16
        bins[r,k]=ti.i64(0)
    result=0
    if carry<0:
        result=-1
    elif nonzero or carry>0:
        result=1
    return result


@ti.func
def _turn(d:ti.template(),b:ti.template(),r,ids,axis):
    for term in range(6):
        start=term//2
        i,j=ids[start],ids[(start+1)%3]
        a,c=(axis+term%2)%3,(axis+1-term%2)%3
        off=d[r,i,a,0]+d[r,j,c,0]
        sign=ti.i64(1-2*(term%2))
        for u in range(5):
            digit=sign*ti.cast(d[r,i,a,u+1],ti.i64)
            if digit!=0:
                for v in range(5):
                    dest=off+u+v
                    b[r,dest]=b[r,dest]+digit*ti.cast(d[r,j,c,v+1],ti.i64)
    return _positive(b,r)


@ti.func
def _orient(d:ti.template(),b:ti.template(),r,tri,k):
    ids=ti.Vector([tri[0],tri[1],tri[2],k])
    for term in range(24):
        skip=term//6
        i,j,l=ids[(skip+1)%4],ids[(skip+2)%4],ids[(skip+3)%4]
        a,rev=(term//2)%3,term%2
        c,e=(a+1+rev)%3,(a+2-rev)%3
        sign=ti.i64(1-2*((skip+rev)%2))
        off=d[r,i,a,0]+d[r,j,c,0]+d[r,l,e,0]
        for u in range(5):
            h=sign*ti.cast(d[r,i,a,u+1],ti.i64)
            if h!=0:
                for v in range(5):
                    t=h*ti.cast(d[r,j,c,v+1],ti.i64)
                    if t!=0:
                        for w in range(5):
                            dest=off+u+v+w
                            b[r,dest]=b[r,dest]+t*ti.cast(d[r,l,e,w+1],ti.i64)
    return _positive(b,r)


@ti.func
def _seed(d:ti.template(),b:ti.template(),r,n):
    i,j,k,rank=0,0,0,0
    for t in range(1,n):
        for h in range(3):
            for l in range(6):
                if d[r,0,h,l]!=d[r,t,h,l]:
                    rank=1
        if rank>0:
            i=t
            break
    if rank==1:
        for t in range(1,n):
            if t!=i:
                for axis in range(3):
                    if _turn(d,b,r,I3([0,i,t]),axis)!=0:
                        rank=2
                        j=t
                        break
            if rank==2:
                break
    if rank==2:
        for t in range(1,n):
            if t!=i and t!=j:
                value=_orient(d,b,r,I3([0,i,j]),t)
                if value!=0:
                    rank=3
                    k=t
                    if value<0:
                        i,j=j,i
                    break
    return rank,i,j,k


@ti.kernel
def _wide(x:ti.types.ndarray(dtype=D3,ndim=2),
          active:ti.types.ndarray(dtype=ti.i32,ndim=1),
          digits:ti.types.ndarray(dtype=ti.i32,ndim=4),
          bins:ti.types.ndarray(dtype=ti.i64,ndim=2),
          f:ti.types.ndarray(dtype=I3,ndim=2),
          counts:ti.types.ndarray(dtype=ti.i32,ndim=1),
          flags:ti.types.ndarray(dtype=ti.u32,ndim=3)):
    for r in range(active.shape[0]):
        g=active[r]
        n=x.shape[1]
        _digits(x,digits,g,r)
        for z in range(BINS):
            bins[r,z]=ti.i64(0)
        rank,i,j,k=_seed(digits,bins,r,n)
        m=-10-rank
        if rank==3:
            f[g,0],f[g,1]=I3([0,j,i]),I3([0,i,k])
            f[g,2],f[g,3]=I3([0,k,j]),I3([i,j,k])
            m=4
            for a in range(n):
                flags[g,a,0],flags[g,a,1]=ti.u32(0),ti.u32(0)
            for p in range(1,n):
                if m>0 and p!=i and p!=j and p!=k:
                    keep=0
                    touched=ti.u32(0)
                    for s in range(m):
                        ids=f[g,s]
                        if _orient(digits,bins,r,ids,p)>0:
                            for t in ti.static(range(3)):
                                a,c=ids[t],ids[(t+1)%3]
                                u,v=ti.u32(1)<<a,ti.u32(1)<<c
                                touched=touched|u
                                flags[g,a,0]=flags[g,a,0]|v
                                flags[g,c,1]=flags[g,c,1]|u
                        else:
                            f[g,keep]=ids
                            keep+=1
                    if keep!=m:
                        m=keep
                        error=0
                        while touched!=ti.u32(0):
                            a=31-ti.cast(ti.math.clz(touched),ti.i32)
                            touched=touched^(ti.u32(1)<<a)
                            crossing=flags[g,a,0]&(~flags[g,a,1])
                            flags[g,a,0],flags[g,a,1]=ti.u32(0),ti.u32(0)
                            if crossing!=ti.u32(0):
                                c=31-ti.cast(ti.math.clz(crossing),ti.i32)
                                if crossing&(crossing-ti.u32(1)):
                                    error=-20
                                if m>=2*n-4:
                                    error=-21
                                else:
                                    f[g,m]=I3([a,c,p])
                                    m+=1
                        if m-keep<3:
                            error=-20
                        if error!=0:
                            m=error
        counts[g]=m


class TotalHull(StrictHull):
    """G2 exact mathematical rank and outward indexed faces for finite binary64.

    The unscaled input is the source of truth. For groups marked wide,
    inherited normalized values are not meaningful. Inspect counts, where
    -33 remains the non-finite-input marker.
    """
    def __init__(self,shape):
        super().__init__(shape)
        self.digits=None
        self.bins=None

    def launch(self,x):
        super().launch(x)
        ti.sync()
        self.wide=np.flatnonzero(self.errors==RANGE_ERROR).astype(np.int32)
        b=len(self.wide)
        if b:
            if self.digits is None or len(self.digits)<b:
                self.digits=np.empty((b,self.shape[1],3,6),np.int32)
                self.bins=np.empty((b,BINS),np.int64)
            _wide(x,self.wide,self.digits,self.bins,self.faces,self.counts,self.flags)
