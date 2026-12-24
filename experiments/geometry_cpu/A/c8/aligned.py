"""A local frame prevents cancellation in normals of extremely long rods."""
import numpy as np
import taichi_forge as ti
from g2.forge import D3,_distance
from .contact import Contact


@ti.kernel
def _align(x:ti.types.ndarray(dtype=D3,ndim=2),
           y:ti.types.ndarray(dtype=D3,ndim=2),
           frame:ti.types.ndarray(dtype=D3,ndim=2),
           flags:ti.types.ndarray(dtype=ti.i32,ndim=1),tol:ti.f64):
    for g in range(x.shape[0]):
        anchor=x[g,0]
        diam=0.
        u=D3([0.,0.,0.])
        for i in range(1,x.shape[1]):
            v=x[g,i]-anchor
            if v.dot(v)>diam:
                u=v
                diam=v.dot(v)
        triggered=0
        if diam>0.:
            u=u.normalized()
            width=0.
            for i in range(1,x.shape[1]):
                c=u.cross(x[g,i]-anchor)
                width=ti.max(width,c.dot(c))
            if width<=diam*tol*tol:
                triggered=1
                e=D3([1.,0.,0.])
                if ti.abs(u[0])>.7:
                    e=D3([0.,1.,0.])
                w=u.cross(e).normalized()
                v=w.cross(u)
                frame[g,0],frame[g,1],frame[g,2]=u,v,w
                for i in range(x.shape[1]):
                    p=x[g,i]
                    y[g,i]=D3([_distance(p,anchor,u),_distance(p,anchor,v),_distance(p,anchor,w)])
        if triggered==0:
            for i in range(x.shape[1]):
                y[g,i]=x[g,i]
        flags[g]=triggered


@ti.func
def _support(p,anchor,u,v,w):
    return D3([_distance(p,anchor,u),_distance(p,anchor,v),_distance(p,anchor,w)])


@ti.kernel
def _restore(x:ti.types.ndarray(dtype=D3,ndim=2),
             frame:ti.types.ndarray(dtype=D3,ndim=2),
             flags:ti.types.ndarray(dtype=ti.i32,ndim=1),
             boxes:ti.types.ndarray(dtype=D3,ndim=2)):
    for g in range(x.shape[0]):
        if flags[g]>0 and boxes[g,4][0]>=0.:
            mat=ti.Matrix.cols([frame[g,0],frame[g,1],frame[g,2]])
            u=(mat@boxes[g,1]).normalized()
            v=(mat@boxes[g,2]).normalized()
            w=(mat@boxes[g,3]).normalized()
            anchor=x[g,0]
            low,high=D3([0.,0.,0.]),D3([0.,0.,0.])
            for i in range(1,x.shape[1]):
                p=_support(x[g,i],anchor,u,v,w)
                low,high=ti.min(low,p),ti.max(high,p)
            mid=(low+high)*.5
            # Use the dual basis for center reconstruction. This avoids
            # assuming dot products between stored axes are exactly zero.
            d0,d1,d2=v.cross(w),w.cross(u),u.cross(v)
            center=anchor+(mid[0]*d0+mid[1]*d1+mid[2]*d2)/d0.dot(u)
            z=_support(center,anchor,u,v,w)
            radius=ti.max(high-z,z-low)
            radius+=3.552713678800501e-15*ti.max(radius[0],radius[1],radius[2])
            boxes[g,0]=center
            boxes[g,1],boxes[g,2],boxes[g,3]=u,v,w
            boxes[g,4]=radius


class Aligned:
    """Same five rows as ordinary OBB. Extra conditioning only for rods."""
    def __init__(self,shape,threshold=1e-3,all_edges=False):
        self.shape=tuple(shape)
        self.solver=Contact(shape,all_edges)
        self.local=np.empty(shape,np.float64)
        self.frame=np.empty((shape[0],3,3),np.float64)
        self.flags=np.empty(shape[0],np.int32)
        self.out=self.solver.out
        self.threshold=float(threshold)

    def launch(self,x):
        if x.shape!=self.shape or x.dtype!=np.float64 or not x.flags.c_contiguous:
            raise ValueError('matching contiguous binary64 clouds required')
        _align(x,self.local,self.frame,self.flags,self.threshold)
        self.solver.launch(self.local)
        _restore(x,self.frame,self.flags,self.out)

    def __call__(self,x):
        self.launch(x)
        ti.sync()
        return self.out
