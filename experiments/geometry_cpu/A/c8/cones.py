"""Compact OBB candidate enumeration using hull-edge normal cones.

Enumerate fixed axes from opposed supporting edges and from box edges,
then triples of pairwise compatible edges. Compatibility bitsets are upper
triangular. A face-normal/PCA box is always available as the initial bound.
"""
import numpy as np
import taichi_forge as ti
from g2.forge import D3,I3
from .forge import _bounds
from .edgepair import Tight,_write,_cones,_candidate
from .events import _quadratic,_in_cone


@ti.func
def _compatible(a,b,c,d):
    s0,s1,s2,s3=a.dot(c),a.dot(d),b.dot(c),b.dot(d)
    return ti.min(s0,s1,s2,s3)<=1e-14 and ti.max(s0,s1,s2,s3)>=-1e-14


@ti.func
def _supported(edges:ti.template(),g,i,r):
    return _in_cone(edges[g,i,0],edges[g,i,1],r)


@ti.kernel
def _cone_search(x:ti.types.ndarray(dtype=D3,ndim=2),f:ti.types.ndarray(dtype=I3,ndim=2),
                 n:ti.types.ndarray(dtype=ti.i32,ndim=1),
                 lookup:ti.types.ndarray(dtype=ti.i32,ndim=3),
                 normals:ti.types.ndarray(dtype=D3,ndim=2),
                 edges:ti.types.ndarray(dtype=D3,ndim=3),
                 adj:ti.types.ndarray(dtype=ti.u32,ndim=3),
                 out:ti.types.ndarray(dtype=D3,ndim=2),
                 stats:ti.types.ndarray(dtype=ti.i32,ndim=2),
                 include_all_edges:ti.i32):
    for g in range(x.shape[0]):
        ne=_cones(x,f,g,ti.max(0,n[g]),lookup,normals,edges)
        u,v,w=out[g,1],out[g,2],out[g,3]
        l,h=_bounds(x,g,u,v,w)
        d=h-l
        best=d[0]*d[1]*d[2]
        triples,evals,hits=0,0,0
        words=(ne+31)//32
        for i in range(ne):
            a,b=edges[g,i,0],edges[g,i,1]
            axis=edges[g,i,2]
            for word in range(words):
                adj[g,i,word]=ti.u32(0)
            for j in range(i,ne):
                fixed=D3([0.,0.,0.])
                valid=False
                if i==j:
                    # If one hull edge is simultaneously on two adjacent
                    # faces, its support cone spans a right angle or more.
                    fixed=axis
                    valid=(include_all_edges!=0 or a.dot(b)<=1e-13)
                else:
                    c,e=edges[g,j,0],edges[g,j,1]
                    if _compatible(a,b,c,e):
                        word=j//32
                        adj[g,i,word]=adj[g,i,word] | (ti.u32(1)<<(j%32))
                    # Opposite box faces support two nonparallel edges.
                    fixed=axis.cross(edges[g,j,2])
                    if fixed.dot(fixed)>1e-24:
                        fixed=fixed.normalized()
                        valid=_in_cone(a,b,fixed) and _in_cone(c,e,fixed)
                if valid:
                    # Planar minimum-area rectangles need a support edge.
                    for k in range(ne):
                        e=edges[g,k,2]
                        y=e.cross(fixed)
                        if _supported(edges,g,k,y):
                            value,u0,v0,w0=_candidate(x,g,fixed,e)
                            evals+=1
                            if value<best:
                                best,u,v,w=value,u0,v0,w0
                                hits+=1
        for i in range(ne):
            a=edges[g,i,0]
            delta=edges[g,i,1]-a
            for wi in range(i//32,words):
                bits=adj[g,i,wi]
                while bits!=ti.u32(0):
                    off=31-ti.cast(ti.math.clz(bits),ti.i32)
                    bits=bits^(ti.u32(1)<<off)
                    j=wi*32+off
                    axis=edges[g,j,2]
                    va,vb=axis.cross(a),axis.cross(delta)
                    wa,wb,wc=a.cross(va),a.cross(vb)+delta.cross(va),delta.cross(vb)
                    for wj in range(wi,words):
                        common=adj[g,i,wj]&adj[g,j,wj]
                        while common!=ti.u32(0):
                            pos=31-ti.cast(ti.math.clz(common),ti.i32)
                            common=common^(ti.u32(1)<<pos)
                            k=wj*32+pos
                            triples+=1
                            side=edges[g,k,2]
                            t0,t1=_quadratic(wa.dot(side),wb.dot(side),wc.dot(side))
                            for root in range(2):
                                t=t0
                                if root:
                                    t=t1
                                if t>0 and t<1:
                                    if _supported(edges,g,j,va+vb*t) and _supported(edges,g,k,wa+(wb+wc*t)*t):
                                        value,u0,v0,w0=_candidate(x,g,a+delta*t,axis)
                                        evals+=1
                                        if value<best:
                                            best,u,v,w=value,u0,v0,w0
                                            hits+=1
        if hits>0:
            _write(x,out,g,u,v,w)
        stats[g,0],stats[g,1],stats[g,2],stats[g,3]=ne,triples,evals,hits


class ConeBox(Tight):
    def __init__(self,shape,all_edges=False):
        super().__init__(shape)
        b,n,_=shape
        self.adj=np.empty((b,3*n-6,(3*n-6+31)//32),np.uint32)
        self.all_edges=int(all_edges)

    def refine(self,x):
        h=self.coarse.hull
        _cone_search(x,h.faces,h.counts,self.lookup,self.normals,self.edges,self.adj,
                     self.out,self.stats,self.all_edges)
