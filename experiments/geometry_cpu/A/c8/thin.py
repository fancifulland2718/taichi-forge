"""Retain every supporting edge in a thin-sheet width pass.

The minimum-width direction may be perpendicular to two opposed edges,
including edges with almost coincident incident normals. The usual cone
angle cutoff would erase some of these contacts. This pass uses the
original hull edges and obtains a feasible planar rectangle at the chosen
width direction. It keeps the previous candidate whenever it is tighter.
"""
import numpy as np
import taichi_forge as ti
from g2.forge import D3,I3
from .forge import _bounds,_partial
from .edgepair import _write
from .flat import FlatAware,_local,_restore,_polish


@ti.func
def _width(x:ti.template(),g,w,limit):
    low,high=0.,0.
    origin=x[g,0]
    for j in range(1,x.shape[1]):
        z=w.dot(x[g,j]-origin)
        low,high=ti.min(low,z),ti.max(high,z)
        if high-low>=limit:
            break
    return high-low


@ti.kernel
def _sheet(x:ti.types.ndarray(dtype=D3,ndim=2),f:ti.types.ndarray(dtype=I3,ndim=2),
           n:ti.types.ndarray(dtype=ti.i32,ndim=1),flags:ti.types.ndarray(dtype=ti.i32,ndim=1),
           edges:ti.types.ndarray(dtype=D3,ndim=3),out:ti.types.ndarray(dtype=D3,ndim=2),
           diagnostics:ti.types.ndarray(dtype=ti.i32,ndim=2)):
    for g in range(x.shape[0]):
        ne,attempts,changed=0,0,0
        if flags[g]==2 and n[g]>0:
            for i in range(n[g]):
                t=f[g,i]
                for j in ti.static(range(3)):
                    a,b=t[j],t[(j+1)%3]
                    if a<b:
                        d=x[g,b]-x[g,a]
                        edges[g,ne,2]=d.normalized()
                        ne+=1
            z=D3([0.,0.,1.])
            width=_width(x,g,z,1e300)
            for i in range(ne):
                for j in range(i+1,ne):
                    axis=edges[g,i,2].cross(edges[g,j,2])
                    if axis.dot(axis)>1e-40:
                        axis=axis.normalized()
                        value=_width(x,g,axis,width)
                        attempts+=1
                        if value<width:
                            z,width=axis,value
            u,v,w=out[g,1],out[g,2],out[g,3]
            lo,hi=_bounds(x,g,u,v,w)
            d=hi-lo
            best=d[0]*d[1]*d[2]
            for i in range(ne):
                y=z.cross(edges[g,i,2])
                if y.dot(y)>1e-36:
                    a=y.cross(z).normalized()
                    b=z.cross(a)
                    value=_partial(x,g,a,b,width,best)
                    if value<best:
                        best,u,v,w=value,a,b,z
                        changed=1
            if changed:
                _write(x,out,g,u,v,w)
        diagnostics[g,0],diagnostics[g,1],diagnostics[g,2]=ne,attempts,changed


class PlateAware(FlatAware):
    def __init__(self,shape,threshold=1e-3,all_edges=False,steps=1):
        super().__init__(shape,threshold,all_edges,steps)
        self.diagnostics=np.empty((shape[0],3),np.int32)

    def launch(self,x):
        if x.shape!=self.shape or x.dtype!=np.float64 or not x.flags.c_contiguous:
            raise ValueError('matching contiguous binary64 clouds required')
        _local(x,self.local,self.frame,self.flags,self.threshold)
        self.solver.launch(self.local)
        h=self.solver.coarse.hull
        _sheet(self.local,h.faces,h.counts,self.flags,self.solver.edges,self.out,self.diagnostics)
        _restore(x,self.frame,self.flags,self.out)
        _polish(x,self.flags,self.out,self.steps)
