"""Alternative G2 implementation for profiling predicate reuse.

The face buffer is dense and unordered. An eliminated triangle is filled
by the last surviving slot. Normals and sign-filter coefficients are
computed once at insertion. Ambiguous signs use the exact G2 fallback.
"""
import numpy as np
import taichi_forge as ti
from .forge import D3,I3,_frame,_exact_positive,SIGN_BOUND

@ti.func
def _store(g,x:ti.template(),f:ti.template(),coeff:ti.template(),slot,ids):
    f[g,slot]=ids
    a=x[g,ids[0]]
    u=x[g,ids[1]]-a
    v=x[g,ids[2]]-a
    coeff[g,slot,0]=u.cross(v)
    coeff[g,slot,1]=SIGN_BOUND*(ti.abs(u.yzx*v.zxy)+ti.abs(u.zxy*v.yzx))


@ti.func
def _cached_visible(g,x:ti.template(),ids,k,coeff:ti.template(),slot,scratch:ti.template()):
    p=x[g,k]
    a=x[g,ids[0]]
    d=p-a
    bound=ti.abs(d).dot(coeff[g,slot,1])
    det=d.dot(coeff[g,slot,0])
    visible=det>bound
    if ti.abs(det)<=bound and bound!=0:
        if (p!=a).any() and (p!=x[g,ids[1]]).any() and (p!=x[g,ids[2]]).any():
            visible=_exact_positive(g,x,ids,k,scratch)
    return visible


@ti.kernel
def _build_cached(x:ti.types.ndarray(dtype=D3,ndim=2),
                  f:ti.types.ndarray(dtype=I3,ndim=2),
                  nfaces:ti.types.ndarray(dtype=ti.i32,ndim=1),
                  coeff:ti.types.ndarray(dtype=D3,ndim=3),
                  flags:ti.types.ndarray(dtype=ti.u32,ndim=3),
                  scratch:ti.types.ndarray(dtype=ti.f64,ndim=2),
                  duplicates:ti.template()):
    for g in range(x.shape[0]):
        n=x.shape[1]
        rank,i,j,k=_frame(g,x,n,scratch)
        m=-10-rank
        if rank==3:
            _store(g,x,f,coeff,0,I3([0,j,i]))
            _store(g,x,f,coeff,1,I3([0,i,k]))
            _store(g,x,f,coeff,2,I3([0,k,j]))
            _store(g,x,f,coeff,3,I3([i,j,k]))
            m=4
            for t in range(n):
                flags[g,t,0]=ti.u32(0)
                flags[g,t,1]=ti.u32(0)
            seen=ti.u32(0)
            for t in range(n):
                process=m>0 and t!=0 and t!=i and t!=j and t!=k
                if ti.static(duplicates):
                    key=ti.cast(ti.bit_cast(x[g,t][0],ti.u64)&ti.u64(31),ti.i32)
                    mask=ti.u32(1)<<key
                    if (seen&mask)!=ti.u32(0):
                        prior=ti.cast(flags[g,key,2],ti.i32)
                        if (x[g,t]==x[g,prior]).all():
                            process=False
                    seen=seen|mask
                    flags[g,key,2]=ti.cast(t,ti.u32)
                if process:
                    active=ti.u32(0)
                    slot=0
                    while slot<m:
                        ids=f[g,slot]
                        if _cached_visible(g,x,ids,t,coeff,slot,scratch):
                            for z in ti.static(range(3)):
                                a,b=ids[z],ids[(z+1)%3]
                                ai=ti.u32(1)<<a
                                bi=ti.u32(1)<<b
                                active=active|ai
                                flags[g,a,0]=flags[g,a,0]|bi
                                flags[g,b,1]=flags[g,b,1]|ai
                            m-=1
                            if slot!=m:
                                f[g,slot]=f[g,m]
                                coeff[g,slot,0]=coeff[g,m,0]
                                coeff[g,slot,1]=coeff[g,m,1]
                        else:
                            slot+=1
                    if active!=ti.u32(0):
                        before=m
                        error=0
                        while active!=ti.u32(0):
                            a=31-ti.cast(ti.math.clz(active),ti.i32)
                            active=active^(ti.u32(1)<<a)
                            outgoing=flags[g,a,0]&(~flags[g,a,1])
                            flags[g,a,0]=ti.u32(0)
                            flags[g,a,1]=ti.u32(0)
                            if outgoing!=ti.u32(0):
                                if outgoing&(outgoing-ti.u32(1)):
                                    error=-20
                                b=31-ti.cast(ti.math.clz(outgoing),ti.i32)
                                if m>=2*n-4:
                                    error=-21
                                else:
                                    _store(g,x,f,coeff,m,I3([a,b,t]))
                                    m+=1
                        if m-before<3:
                            error=-20
                        if error!=0:
                            m=error
        nfaces[g]=m


class Cached:
    def __init__(self,shape,duplicates=False):
        b,n,d=shape
        if not b or not 4<=n<=32 or d!=3:
            raise ValueError(shape)
        self.shape=tuple(shape)
        self.duplicates=bool(duplicates)
        self.faces=np.empty((b,2*n-4,3),np.int32)
        self.counts=np.empty(b,np.int32)
        self.coeff=np.empty((b,2*n-4,2,3),np.float64)
        self.flags=np.empty((b,32,3),np.uint32)
        self.scratch=np.empty((b,96),np.float64)

    def launch(self,x):
        if x.shape!=self.shape or x.dtype!=np.float64 or not x.flags.c_contiguous:
            raise ValueError('expected matching C-contiguous f64')
        _build_cached(x,self.faces,self.counts,self.coeff,self.flags,self.scratch,self.duplicates)

    def __call__(self,x):
        self.launch(x)
        ti.sync()
        return self.faces,self.counts
