"""Optional preconditioning of both narrow rods and nearly planar clouds."""
import numpy as np
import taichi_forge as ti
from g2.forge import D3,_distance
from .aligned import _support,_restore
from .polished import Polished,_polish


@ti.kernel
def _local(x:ti.types.ndarray(dtype=D3,ndim=2),
           y:ti.types.ndarray(dtype=D3,ndim=2),
           frames:ti.types.ndarray(dtype=D3,ndim=2),
           flags:ti.types.ndarray(dtype=ti.i32,ndim=1),tol:ti.f64):
    for g in range(x.shape[0]):
        anchor=x[g,0]
        far=0.
        u=D3([1.,0.,0.])
        for i in range(1,x.shape[1]):
            d=x[g,i]-anchor
            if d.dot(d)>far:
                u=d
                far=d.dot(d)
        trigger=0
        if far>0.:
            u=u.normalized()
            width=0.
            normal=D3([0.,0.,1.])
            for i in range(1,x.shape[1]):
                cross=u.cross(x[g,i]-anchor)
                if cross.dot(cross)>width:
                    width=cross.dot(cross)
                    normal=cross
            if width<=far*tol*tol:
                trigger=1
                e=D3([1.,0.,0.])
                if ti.abs(u[0])>.7:
                    e=D3([0.,1.,0.])
                normal=u.cross(e).normalized()
            else:
                normal=(normal-u*u.dot(normal)).normalized()
                depth=0.
                for i in range(1,x.shape[1]):
                    h=normal.dot(x[g,i]-anchor)
                    depth=ti.max(depth,ti.abs(h))
                if depth*depth<=far*tol*tol:
                    trigger=2
            if trigger>0:
                v=normal.cross(u)
                frames[g,0],frames[g,1],frames[g,2]=u,v,normal
                for i in range(x.shape[1]):
                    y[g,i]=_support(x[g,i],anchor,u,v,normal)
        if trigger==0:
            for i in range(x.shape[1]):
                y[g,i]=x[g,i]
        flags[g]=trigger


class FlatAware(Polished):
    """Same output as Polished. flags 0 generic, 1 rod, 2 flat cloud."""
    def launch(self,x):
        if x.shape!=self.shape or x.dtype!=np.float64 or not x.flags.c_contiguous:
            raise ValueError('matching contiguous binary64 clouds required')
        _local(x,self.local,self.frame,self.flags,self.threshold)
        self.solver.launch(self.local)
        _restore(x,self.frame,self.flags,self.out)
        _polish(x,self.flags,self.out,self.steps)
