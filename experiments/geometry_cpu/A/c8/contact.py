"""Joint projected-facet and cone search with a targeted singular-axis pass.

If the tangent solver for an ordered triple (i,j,k) is singular because
axis U is parallel to edge j, edge j must be perpendicular to edge i.
With no such perpendicular pair, the axis can only be needed separately
for a repeated contact edge, whose normal cone spans a right angle.
"""
import taichi_forge as ti
from g2.forge import D3,I3
from .forge import _pca,_bounds,_partial,_face_info
from .cones import ConeBox,_compatible,_supported,_cones,_in_cone,_write,_quadratic,_candidate


@ti.func
def _planar(x:ti.template(),edges:ti.template(),g,ne,z,limit):
    # For fixed z only projected supporting edges can define an optimal
    # enclosing rectangle. Evaluate their widths with progressive bounds.
    best=limit
    u,v=D3([1.,0.,0.]),D3([0.,1.,0.])
    height,lower=_face_info(x,g,x[g,0],z)
    evals=0
    if lower<=best*(1.+1e-12):
        for k in range(ne):
            y=z.cross(edges[g,k,2])
            if _supported(edges,g,k,y) and y.dot(y)>1e-24:
                r=y.cross(z).normalized()
                y=z.cross(r)
                value=_partial(x,g,r,y,height,best)
                evals+=1
                if value<best:
                    best,u,v=value,r,y
    return best,u,v,evals


@ti.kernel
def _contact(x:ti.types.ndarray(dtype=D3,ndim=2),f:ti.types.ndarray(dtype=I3,ndim=2),
             n:ti.types.ndarray(dtype=ti.i32,ndim=1),
             lookup:ti.types.ndarray(dtype=ti.i32,ndim=3),
             normals:ti.types.ndarray(dtype=D3,ndim=2),
             edges:ti.types.ndarray(dtype=D3,ndim=3),
             adj:ti.types.ndarray(dtype=ti.u32,ndim=3),
             out:ti.types.ndarray(dtype=D3,ndim=2),
             stats:ti.types.ndarray(dtype=ti.i32,ndim=2),
             include_all:ti.i32):
    for g in range(x.shape[0]):
        m=ti.max(0,n[g])
        ne=_cones(x,f,g,m,lookup,normals,edges)
        u,v,w=D3([1.,0.,0.]),D3([0.,1.,0.]),D3([0.,0.,1.])
        l,h=_bounds(x,g,u,v,w)
        d=h-l
        best=d[0]*d[1]*d[2]
        triples,evals,hits=0,0,0
        if m>0:
            pu,pv,pw=_pca(x,g)
            lo,hi=_bounds(x,g,pu,pv,pw)
            extent=hi-lo
            value=extent[0]*extent[1]*extent[2]
            if value>0 and value<best:
                best,u,v,w=value,pu,pv,pw
        for i in range(m):
            z=normals[g,i]
            value,u0,v0,count=_planar(x,edges,g,ne,z,best)
            evals+=count
            if value<best:
                best,u,v,w=value,u0,v0,z
                hits+=1
        words=(ne+31)//32
        for i in range(ne):
            a,b=edges[g,i,0],edges[g,i,1]
            axis=edges[g,i,2]
            for word in range(words):
                adj[g,i,word]=ti.u32(0)
            # Test perpendicular contacts before the same-edge pair. A
            # singularity for this axis can only arise from j<i.
            singular=False
            for j in range(i):
                if ti.abs(axis.dot(edges[g,j,2]))<1e-7:
                    singular=True
                    break
            for j in range(i,ne):
                fixed=axis
                valid=False
                if i==j:
                    valid=(include_all!=0 or a.dot(b)<=1e-12 or singular)
                else:
                    c,e=edges[g,j,0],edges[g,j,1]
                    if _compatible(a,b,c,e):
                        word=j//32
                        adj[g,i,word]=adj[g,i,word] | (ti.u32(1)<<(j%32))
                    fixed=axis.cross(edges[g,j,2])
                    if fixed.dot(fixed)>1e-24:
                        fixed=fixed.normalized()
                        valid=_in_cone(a,b,fixed) and _in_cone(c,e,fixed)
                if valid:
                    value,u0,v0,count=_planar(x,edges,g,ne,fixed,best)
                    evals+=count
                    if value<best:
                        best,u,v,w=value,u0,v0,fixed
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
        _write(x,out,g,u,v,w)
        if m==0:
            out[g,4]=D3([-1.,-1.,-1.])
        stats[g,0],stats[g,1],stats[g,2],stats[g,3]=ne,triples,evals,hits


class Contact(ConeBox):
    def launch(self,x):
        h=self.coarse.hull
        h.launch(x)
        _contact(x,h.faces,h.counts,self.lookup,self.normals,self.edges,self.adj,
                 self.out,self.stats,self.all_edges)
