"""Optional OBB via discrete support-switch events of three box sides.

This is a candidate search: the smooth portions of an edge-pair volume
function can contain stationary points, and no global bound is claimed.
"""
import numpy as np
import taichi_forge as ti
from g2.forge import D3,I3
from .forge import _bounds
from .edgepair import Tight,_write,_cones,_candidate


@ti.func
def _in_cone(a,b,r):
    # If r is perpendicular to the edge, its angle to the bisector
    # determines if it lies in the positive cone or its antipode.
    s=r.dot(a+b)
    h=1.+a.dot(b)
    return s*s >= r.dot(r)*(h*h-1e-11)


@ti.func
def _linear(c,b):
    result=-2.0
    if ti.abs(b)>1e-16:
        result=-c/b
    return result


@ti.func
def _quadratic(c,b,a):
    first,second=-2.,-2.
    if ti.abs(a)<1e-15:
        first=_linear(c,b)
    else:
        det=b*b-4.*a*c
        if det>=0.:
            s=ti.sqrt(det)
            if b<0:
                s=-s
            q=-0.5*(b+s)
            first=q/a
            if q!=0:
                second=c/q
    return first,second


@ti.kernel
def _events(x:ti.types.ndarray(dtype=D3,ndim=2),f:ti.types.ndarray(dtype=I3,ndim=2),
            n:ti.types.ndarray(dtype=ti.i32,ndim=1),
            lookup:ti.types.ndarray(dtype=ti.i32,ndim=3),
            normals:ti.types.ndarray(dtype=D3,ndim=2),
            edges:ti.types.ndarray(dtype=D3,ndim=3),
            out:ti.types.ndarray(dtype=D3,ndim=2),
            stats:ti.types.ndarray(dtype=ti.i32,ndim=2),
            unique:ti.i32):
    for g in range(x.shape[0]):
        ne=_cones(x,f,g,ti.max(0,n[g]),lookup,normals,edges)
        u,v,w=out[g,1],out[g,2],out[g,3]
        l,h=_bounds(x,g,u,v,w)
        d=h-l
        best=d[0]*d[1]*d[2]
        pairs,evals,hits=0,0,0
        for i in range(ne):
            a,b=edges[g,i,0],edges[g,i,1]
            delta=b-a
            for j in range(i+1,ne):
                c,e,axis=edges[g,j,0],edges[g,j,1],edges[g,j,2]
                ac,bc,ae,be=a.dot(c),b.dot(c),a.dot(e),b.dot(e)
                if ti.min(ac,bc,ae,be)<=0 and ti.max(ac,bc,ae,be)>=0:
                    pairs+=1
                    # U(t)=a+t*delta, V(t)=axis x U, W(t)=U x V.
                    va,vb=axis.cross(a),axis.cross(delta)
                    wa,wb,wc=a.cross(va),a.cross(vb)+delta.cross(va),delta.cross(vb)
                    for k in range(ne):
                        side=edges[g,k,2]
                        roots=ti.Vector([-2.,-2.,-2.,-2.])
                        if i!=k and (unique==0 or k>i):
                            roots[0]=_linear(a.dot(side),delta.dot(side))
                        # One edge may support two adjacent faces when it
                        # lies exactly on a box edge. Keep k==i in that case.
                        if j!=k and (unique==0 or k>j or k==i):
                            roots[1]=_linear(va.dot(side),vb.dot(side))
                        if unique==0 or k>j or k==i:
                            roots[2],roots[3]=_quadratic(wa.dot(side),wb.dot(side),wc.dot(side))
                        for event in range(4):
                            t=roots[event]
                            if t>0. and t<1.:
                                axis0=a+delta*t
                                if axis0.dot(c)*axis0.dot(e)<=1.e-12:
                                    r=axis0
                                    if event==1:
                                        r=va+vb*t
                                    elif event>1:
                                        r=wa+(wb+wc*t)*t
                                    if _in_cone(edges[g,k,0],edges[g,k,1],r):
                                        value,u0,v0,w0=_candidate(x,g,axis0,axis)
                                        evals+=1
                                        if value<best:
                                            best,u,v,w=value,u0,v0,w0
                                            hits+=1
        if hits>0:
            _write(x,out,g,u,v,w)
        stats[g,0],stats[g,1],stats[g,2],stats[g,3]=ne,pairs,evals,hits


class Events(Tight):
    def __init__(self,shape,unique=True):
        super().__init__(shape)
        self.unique=int(unique)

    def refine(self,x):
        h=self.coarse.hull
        _events(x,h.faces,h.counts,self.lookup,self.normals,self.edges,
                self.out,self.stats,self.unique)
