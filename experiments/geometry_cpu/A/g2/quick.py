"""Forge conflict-list hull. Each exterior point owns one visible face.

Selecting the farthest point of one exterior set avoids inserting many
points that a fixed-order incremental scan would later remove. Conflicts
of surviving faces stay intact; only orphans need reassignment.
"""
import numpy as np
import taichi_forge as ti
from .forge import D3,I3,_frame
from .cached import _store,_cached_visible


@ti.func
def _pop(bits):
    i=31-ti.cast(ti.math.clz(bits),ti.i32)
    return i,bits^(ti.u32(1)<<i)


@ti.func
def _assign(g,x:ti.template(),f:ti.template(),work:ti.template(),coeff:ti.template(),
            scratch:ti.template(),m,pending):
    left=pending
    while left!=ti.u32(0):
        p,left=_pop(left)
        # New triangles were appended, so check those first.
        for j in range(m):
            s=m-1-j
            if _cached_visible(g,x,f[g,s],p,coeff,s,scratch):
                work[g,s,0]=work[g,s,0]|(ti.u32(1)<<p)
                break


@ti.func
def _pivot(g,x:ti.template(),f:ti.template(),work:ti.template(),coeff:ti.template(),m):
    p=-1
    for j in range(m):
        slot=m-1-j
        choices=work[g,slot,0]
        if choices!=ti.u32(0):
            far=0.
            a=x[g,f[g,slot][0]]
            normal=coeff[g,slot,0]
            while choices!=ti.u32(0):
                t,choices=_pop(choices)
                dist=normal.dot(x[g,t]-a)
                if p<0 or dist>far:
                    p=t
                    far=dist
            break
    return p


@ti.func
def _insert(g,x:ti.template(),f:ti.template(),work:ti.template(),coeff:ti.template(),
            scratch:ti.template(),count,t):
    n=x.shape[1]
    m=count
    active=ti.u32(0)
    orphan=ti.u32(0)
    slot=0
    while slot<m:
        ids=f[g,slot]
        if _cached_visible(g,x,ids,t,coeff,slot,scratch):
            for z in ti.static(range(3)):
                a,b=ids[z],ids[(z+1)%3]
                ai=ti.u32(1)<<a
                bi=ti.u32(1)<<b
                active=active|ai
                work[g,a,1]=work[g,a,1]|bi
                work[g,b,2]=work[g,b,2]|ai
            orphan=orphan|work[g,slot,0]
            m-=1
            if slot!=m:
                f[g,slot]=f[g,m]
                coeff[g,slot,0]=coeff[g,m,0]
                coeff[g,slot,1]=coeff[g,m,1]
                work[g,slot,0]=work[g,m,0]
        else:
            slot+=1
    before=m
    error=0
    while active!=ti.u32(0):
        a,active=_pop(active)
        crossing=work[g,a,1]&(~work[g,a,2])
        work[g,a,1]=ti.u32(0)
        work[g,a,2]=ti.u32(0)
        if crossing!=ti.u32(0):
            b,rest=_pop(crossing)
            if rest!=ti.u32(0):
                error=-20
            if m>=2*n-4:
                error=-21
            else:
                _store(g,x,f,coeff,m,I3([a,b,t]))
                work[g,m,0]=ti.u32(0)
                m+=1
    if m-before<3:
        error=-20
    if error!=0:
        m=error
    return m,orphan&(~(ti.u32(1)<<t))


@ti.kernel
def _quick(x:ti.types.ndarray(dtype=D3,ndim=2),
           f:ti.types.ndarray(dtype=I3,ndim=2),
           nfaces:ti.types.ndarray(dtype=ti.i32,ndim=1),
           coeff:ti.types.ndarray(dtype=D3,ndim=3),
           work:ti.types.ndarray(dtype=ti.u32,ndim=3),
           scratch:ti.types.ndarray(dtype=ti.f64,ndim=2)):
    for g in range(x.shape[0]):
        n=x.shape[1]
        rank,i,j,k=_frame(g,x,n,scratch)
        m=-10-rank
        inserts=0
        if rank==3:
            _store(g,x,f,coeff,0,I3([0,j,i]))
            _store(g,x,f,coeff,1,I3([0,i,k]))
            _store(g,x,f,coeff,2,I3([0,k,j]))
            _store(g,x,f,coeff,3,I3([i,j,k]))
            m=4
            pending=ti.u32(0)
            for t in range(n):
                work[g,t,0]=ti.u32(0)
                work[g,t,1]=ti.u32(0)
                work[g,t,2]=ti.u32(0)
                if t!=0 and t!=i and t!=j and t!=k:
                    pending=pending|(ti.u32(1)<<t)
            for step in range(n-3):
                _assign(g,x,f,work,coeff,scratch,m,pending)
                t=_pivot(g,x,f,work,coeff,m)
                if t<0:
                    break
                m,pending=_insert(g,x,f,work,coeff,scratch,m,t)
                inserts+=1
                if m<0:
                    break
            if inserts>n-4:
                m=-22
        nfaces[g]=m
        work[g,0,0]=ti.cast(inserts,ti.u32)


class Quick:
    """Conflict-list hull, up to 32 points in each cloud."""
    def __init__(self,shape):
        b,n,d=shape
        if b<1 or not 4<=n<=32 or d!=3:
            raise ValueError(shape)
        self.shape=tuple(shape)
        self.faces=np.empty((b,2*n-4,3),np.int32)
        self.counts=np.empty(b,np.int32)
        self.coeff=np.empty((b,2*n-4,2,3),np.float64)
        self.work=np.empty((b,2*n-4,3),np.uint32)
        self.scratch=np.empty((b,96),np.float64)

    def launch(self,x):
        if x.shape!=self.shape or x.dtype!=np.float64 or not x.flags.c_contiguous:
            raise ValueError('expected matching contiguous f64')
        _quick(x,self.faces,self.counts,self.coeff,self.work,self.scratch)

    def __call__(self,x):
        self.launch(x)
        ti.sync()
        return self.faces,self.counts

    @property
    def additions(self):
        return self.work[:,0,0]
