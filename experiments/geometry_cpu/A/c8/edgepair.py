"""Optional OBB refinement over compatible pairs of supporting hull edges.

A supporting edge admits a cone between its two incident face normals.
An adjacent box side must have a perpendicular support normal from the
other cone. Restricting both normals leaves a one-dimensional search.
This module samples the resulting intervals, without a global certificate.
"""
import numpy as np
import taichi_forge as ti
from g2.forge import D3,I3
from .forge import Box,_bounds


@ti.func
def _write(x:ti.template(),out:ti.template(),g,u,v,w):
    l,h = _bounds(x,g,u,v,w)
    mid=0.5*(l+h)
    c=x[g,0]+u*mid[0]+v*mid[1]+w*mid[2]
    r=D3([0.,0.,0.])
    for j in range(x.shape[1]):
        p=x[g,j]-c
        r=ti.max(r,ti.abs(D3([p.dot(u),p.dot(v),p.dot(w)])))
    r+=3.552713678800501e-15*ti.max(r[0],r[1],r[2])
    out[g,0]=c
    out[g,1]=u
    out[g,2]=v
    out[g,3]=w
    out[g,4]=r


@ti.func
def _cones(x:ti.template(),f:ti.template(),g,m,lookup:ti.template(),normals:ti.template(),
           edges:ti.template()):
    for j in range(m):
        ids=f[g,j]
        a=x[g,ids[0]]
        normal=(x[g,ids[1]]-a).cross(x[g,ids[2]]-a)
        normals[g,j]=normal.normalized()
        for k in ti.static(range(3)):
            lookup[g,ids[k],ids[(k+1)%3]]=j
    ne=0
    for t in range(3*m):
        ids=f[g,t//3]
        a,b=ids[t%3],ids[(t+1)%3]
        if a<b:
            n=normals[g,t//3]
            other=normals[g,lookup[g,b,a]]
            diff=other-n
            if diff.dot(diff)>1e-22:
                edges[g,ne,0]=n
                edges[g,ne,1]=other
                edges[g,ne,2]=(x[g,b]-x[g,a]).normalized()
                ne+=1
    return ne


@ti.func
def _candidate(x:ti.template(),g,axis,e):
    u,v,w=D3([1.,0.,0.]),D3([0.,1.,0.]),D3([0.,0.,1.])
    vol=1e300
    t=e.cross(axis)
    if t.dot(t)>1.e-24 and axis.dot(axis)>1.e-24:
        u=axis.normalized()
        w=u.cross(t).normalized()
        v=w.cross(u)
        l,h=_bounds(x,g,u,v,w)
        d=h-l
        vol=d[0]*d[1]*d[2]
    return vol,u,v,w


@ti.func
def _root(lo,hi):
    # An absent crossing has no interior breakpoint.
    t=0.
    if lo*hi<0:
        t=lo/(lo-hi)
    return t


@ti.kernel
def _refine(x:ti.types.ndarray(dtype=D3,ndim=2),f:ti.types.ndarray(dtype=I3,ndim=2),
            n:ti.types.ndarray(dtype=ti.i32,ndim=1),
            lookup:ti.types.ndarray(dtype=ti.i32,ndim=3),
            normals:ti.types.ndarray(dtype=D3,ndim=2),
            edges:ti.types.ndarray(dtype=D3,ndim=3),
            out:ti.types.ndarray(dtype=D3,ndim=2),
            stats:ti.types.ndarray(dtype=ti.i32,ndim=2),
            grid:ti.i32, iterations:ti.i32,gate:ti.f64):
    for g in range(x.shape[0]):
        m=n[g]
        ne=_cones(x,f,g,ti.max(0,m),lookup,normals,edges)
        u,v,w=out[g,1],out[g,2],out[g,3]
        l,h=_bounds(x,g,u,v,w)
        d=h-l
        best=d[0]*d[1]*d[2]
        spans,evals,hit=0,0,0
        for i in range(ne):
            a,b=edges[g,i,0],edges[g,i,1]
            for j in range(i+1,ne):
                c,e,axis=edges[g,j,0],edges[g,j,1],edges[g,j,2]
                ac,bc,ae,be=a.dot(c),b.dot(c),a.dot(e),b.dot(e)
                if ti.min(ac,bc,ae,be)<=0 and ti.max(ac,bc,ae,be)>=0:
                    r=_root(ac,bc)
                    s=_root(ae,be)
                    knots=ti.Vector([0.,ti.min(r,s),ti.max(r,s),1.])
                    for k in range(3):
                        lo,hi=knots[k],knots[k+1]
                        mid=0.5*(lo+hi)
                        t=a+(b-a)*mid
                        if hi>lo+1e-13 and t.dot(c)*t.dot(e)<=0.:
                            z0=a+lo*(b-a)
                            z1=a+hi*(b-a)
                            if z0.dot(z0)>1.e-24 and z1.dot(z1)>1.e-24:
                                spans+=1
                                z0=z0.normalized()
                                z1=z1.normalized()
                                delta=z1-z0
                                local=1e300
                                parameter=0.
                                inv=1./ti.cast(grid,ti.f64)
                                for q in range(grid+1):
                                    pos=q*inv
                                    value,u0,v0,w0=_candidate(x,g,z0+pos*delta,axis)
                                    evals+=1
                                    if value<local:
                                        local,parameter=value,pos
                                        if value<best:
                                            best,u,v,w=value,u0,v0,w0
                                            hit+=1
                                if local<=best*(1.+gate):
                                    step=inv
                                    for it in range(iterations):
                                        step*=0.5
                                        prev=parameter
                                        for k2 in range(2):
                                            z=prev+(2*k2-1)*step
                                            if z>0 and z<1:
                                                value,u0,v0,w0=_candidate(x,g,z0+z*delta,axis)
                                                evals+=1
                                                if value<local:
                                                    local,parameter=value,z
                                                    if value<best:
                                                        best,u,v,w=value,u0,v0,w0
                                                        hit+=1
        if hit>0:
            _write(x,out,g,u,v,w)
        stats[g,0],stats[g,1],stats[g,2],stats[g,3]=ne,spans,evals,hit


class Tight:
    """Refine the existing facet/PCA box with compatible pairs. Borrowed output."""
    def __init__(self,shape,grid=4,iterations=14,gate=0.05):
        self.coarse=Box(shape,'pruned')
        self.grid=int(grid)
        self.iterations=int(iterations)
        self.gate=float(gate)
        if grid<1 or iterations<0 or gate<0:
            raise ValueError('invalid pair search parameters')
        b,n,_=shape
        self.lookup=np.empty((b,n,n),np.int32)
        self.normals=np.empty((b,2*n-4,3),np.float64)
        self.edges=np.empty((b,3*n-6,3,3),np.float64)
        self.stats=np.empty((b,4),np.int32)
        self.out=self.coarse.out

    def refine(self,x):
        h=self.coarse.hull
        _refine(x,h.faces,h.counts,self.lookup,self.normals,self.edges,
                self.out,self.stats,self.grid,self.iterations,self.gate)

    def launch(self,x):
        self.coarse.launch(x)
        self.refine(x)

    def __call__(self,x):
        self.launch(x)
        ti.sync()
        return self.out
