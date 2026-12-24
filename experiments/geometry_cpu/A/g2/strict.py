"""Optional exact affine-rank recovery for range-normalized binary64 clouds.

The default G2 deliberately reports low numerical rank at a relative
threshold. Here exact rank of the stored coordinates is the contract.
A numerical rank-1/2 result invokes a second CPU kernel with expansion
tests and a conflict-list rebuild only on these groups.
"""
import numpy as np
import taichi_forge as ti
from .scaled import ScaledHull
from .forge import D3,I3,_two_sum,_times,_visible
from .cached import _store
from .quick import _assign,_pivot,_insert


@ti.func
def _turn(g,x:ti.template(),ids,coord,expansion:ti.template()):
    length=0
    # Six signed products in the 2D shoelace determinant.
    for j in range(6):
        source=j//2
        first=(coord+j%2)%3
        second=(coord+1-j%2)%3
        a=x[g,ids[source]][first]
        b=x[g,ids[(source+1)%3]][second]
        if j%2:
            b=-b
        high,low=_times(a,b)
        terms=ti.Vector([low,high])
        for part in range(2):
            carry=terms[part]
            if carry!=0.:
                w=0
                for k in range(length):
                    carry,err=_two_sum(carry,expansion[g,k])
                    if err!=0.:
                        expansion[g,w]=err
                        w+=1
                if carry!=0.:
                    expansion[g,w]=carry
                    w+=1
                length=w
    return length!=0


@ti.func
def _affine_seed(g,x:ti.template(),scratch:ti.template()):
    i,j,k=0,0,0
    rank=0
    n=x.shape[1]
    for u in range(1,n):
        if (x[g,u]!=x[g,0]).any():
            i=u
            rank=1
            break
    if rank==1:
        for u in range(1,n):
            if u!=i:
                for q in range(3):
                    if _turn(g,x,I3([0,i,u]),q,scratch):
                        j=u
                        rank=2
                        break
                if rank==2:
                    break
    if rank==2:
        for u in range(1,n):
            if u!=i and u!=j:
                if _visible(g,x,I3([0,i,j]),u,scratch):
                    k=u
                    rank=3
                elif _visible(g,x,I3([0,j,i]),u,scratch):
                    k=u
                    rank=3
                    i,j=j,i
                if rank==3:
                    break
    return rank,i,j,k


@ti.kernel
def _certify(x:ti.types.ndarray(dtype=D3,ndim=2),
             counts:ti.types.ndarray(dtype=ti.i32,ndim=1),
             faces:ti.types.ndarray(dtype=I3,ndim=2),
             coeff:ti.types.ndarray(dtype=D3,ndim=3),
             work:ti.types.ndarray(dtype=ti.u32,ndim=3),
             scratch:ti.types.ndarray(dtype=ti.f64,ndim=2)):
    for g in range(counts.shape[0]):
        if counts[g]==-11 or counts[g]==-12:
            n=x.shape[1]
            rank,i,j,k=_affine_seed(g,x,scratch)
            m=-10-rank
            if rank==3:
                _store(g,x,faces,coeff,0,I3([0,j,i]))
                _store(g,x,faces,coeff,1,I3([0,i,k]))
                _store(g,x,faces,coeff,2,I3([0,k,j]))
                _store(g,x,faces,coeff,3,I3([i,j,k]))
                m=4
                pending=ti.u32(0)
                for t in range(n):
                    work[g,t,0],work[g,t,1],work[g,t,2]=ti.u32(0),ti.u32(0),ti.u32(0)
                    if t!=0 and t!=i and t!=j and t!=k:
                        pending=pending|(ti.u32(1)<<t)
                inserts=0
                for step in range(n-3):
                    _assign(g,x,faces,work,coeff,scratch,m,pending)
                    t=_pivot(g,x,faces,work,coeff,m)
                    if t<0:
                        break
                    m,pending=_insert(g,x,faces,work,coeff,scratch,m,t)
                    inserts+=1
                    if m<0:
                        break
                if inserts>n-4:
                    m=-22
            counts[g]=m


class StrictHull(ScaledHull):
    """Shared exponent bound and input requirements are those of ScaledHull."""
    def __init__(self,shape):
        super().__init__(shape)
        b,n,_=shape
        self.numerical=np.empty(b,np.int32)
        self.coeff=np.empty((b,2*n-4,2,3),np.float64)
        self.work=np.empty((b,2*n-4,3),np.uint32)

    def launch(self,x):
        super().launch(x)
        self.numerical[:]=self.counts
        if np.any((self.numerical==-11)|(self.numerical==-12)):
            _certify(self.normalized,self.counts,self.faces,self.coeff,self.work,self.expansion)
