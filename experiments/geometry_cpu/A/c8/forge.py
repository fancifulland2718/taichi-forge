"""Facet-frame enclosing boxes on top of the actual G2 Forge hull."""
import numpy as np
import taichi_forge as ti
from g2.forge import Hull,D3,I3

VERSIONS = ('v0','pruned')


@ti.func
def _bounds(x:ti.template(),g,u,v,w):
    zero = x[g,0]
    low,high = D3([0.,0.,0.]), D3([0.,0.,0.])
    for i in range(1,x.shape[1]):
        p = x[g,i]-zero
        t = D3([u.dot(p),v.dot(p),w.dot(p)])
        low,high = ti.min(low,t),ti.max(high,t)
    return low,high


@ti.func
def _pca(x:ti.template(),g):
    # Compute the covariance after local translation. Re-orthogonalize
    # the returned columns before testing their actual support volume.
    o=x[g,0]
    center=D3([0.,0.,0.])
    for i in range(1,x.shape[1]):
        center += x[g,i]-o
    center /= ti.cast(x.shape[1],ti.f64)
    cov=ti.Matrix.zero(ti.f64,3,3)
    for i in range(x.shape[1]):
        d=(x[g,i]-o)-center
        cov += d.outer_product(d)
    _,axes=ti.sym_eig(cov,ti.f64)
    u=axes[:,2].normalized()
    w=u.cross(axes[:,1]).normalized()
    v=w.cross(u)
    return u,v,w


@ti.func
def _face_info(x:ti.template(),g,a,w):
    # The area of any triangle in a rectangle is at most half its area.
    # Choose a distant projected vertex, then maximize doubled triangle area.
    far = -1.0
    e = D3([0.,0.,0.])
    z0,z1 = 0.,0.
    for i in range(x.shape[1]):
        r = x[g,i]-a
        z = r.dot(w)
        z0,z1 = ti.min(z0,z),ti.max(z1,z)
        length = r.dot(r)-z*z
        if length>far:
            e = r
            far = length
    perp = w.cross(e)
    lower = 0.0
    for i in range(x.shape[1]):
        lower = ti.max(lower,ti.abs(perp.dot(x[g,i]-a)))
    return z1-z0, lower*(z1-z0)


@ti.func
def _partial(x:ti.template(),g,u,v,h,current):
    lowx,highx,lowy,highy = 0.,0.,0.,0.
    o = x[g,0]
    volume = 0.
    for i in range(1,x.shape[1]):
        p=x[g,i]-o
        a,b=p.dot(u),p.dot(v)
        lowx,highx = ti.min(lowx,a),ti.max(highx,a)
        lowy,highy = ti.min(lowy,b),ti.max(highy,b)
        volume=(highx-lowx)*(highy-lowy)*h
        if volume >= current:
            break
    return volume


@ti.kernel
def _search(x:ti.types.ndarray(dtype=D3,ndim=2), f:ti.types.ndarray(dtype=I3,ndim=2),
            n:ti.types.ndarray(dtype=ti.i32,ndim=1),
            out:ti.types.ndarray(dtype=D3,ndim=2), pruned:ti.template()):
    for g in range(x.shape[0]):
        u = D3([1.,0.,0.])
        v = D3([0.,1.,0.])
        w = D3([0.,0.,1.])
        low,high = _bounds(x,g,u,v,w)
        span = high-low
        best = span[0]*span[1]*span[2]
        m = n[g]
        if m>0:
            pu,pv,pw = _pca(x,g)
            pl,ph = _bounds(x,g,pu,pv,pw)
            size = ph-pl
            pvol = size[0]*size[1]*size[2]
            if pvol > 0 and pvol<best:
                best = pvol
                u,v,w = pu,pv,pw
        for i in range(m):
            t = f[g,i]
            a = x[g,t[0]]
            normal = (x[g,t[1]]-a).cross(x[g,t[2]]-a)
            if normal.dot(normal)>0:
                z = normal.normalized()
                height, lower = 0.,0.
                if ti.static(pruned):
                    height,lower = _face_info(x,g,a,z)
                if lower <= best*(1.+1e-12):
                    for j in range(m*3):
                        edge = f[g,j//3]
                        p,q = edge[j%3],edge[(j+1)%3]
                        if (not ti.static(pruned)) or p<q:
                            e = x[g,p]-x[g,q]
                            y = z.cross(e)
                            y -= z*y.dot(z)
                            if y.dot(y) > 1e-26 * e.dot(e):
                                y = y.normalized()
                                r = y.cross(z)
                                val = 0.
                                if ti.static(pruned):
                                    val = _partial(x,g,r,y,height,best)
                                else:
                                    l,h = _bounds(x,g,r,y,z)
                                    size = h-l
                                    val = size[0]*size[1]*size[2]
                                if val<best:
                                    best = val
                                    u,v,w = r,y,z
        # Re-evaluate support around the *returned* center to absorb its
        # rounding and add a margin for dot products.
        l,h = _bounds(x,g,u,v,w)
        mid = 0.5*(l+h)
        center = x[g,0] + u*mid[0]+v*mid[1]+w*mid[2]
        radius = D3([0.,0.,0.])
        for j in range(x.shape[1]):
            p = x[g,j]-center
            radius = ti.max(radius,ti.abs(D3([p.dot(u),p.dot(v),p.dot(w)])))
        radius += 3.552713678800501e-15 * ti.max(radius[0],radius[1],radius[2])
        if m <= 0:
            radius = D3([-1.,-1.,-1.])
        out[g,0] = center
        out[g,1] = u
        out[g,2] = v
        out[g,3] = w
        out[g,4] = radius


class Box:
    """Output shape [B,5,3], rows center, u,v,w, and half-extents.

    Negative half-extents report an unsupported hull rank or hull error.
    The returned array belongs to the instance and is overwritten on reuse.
    """
    def __init__(self,shape,version='pruned'):
        if version not in VERSIONS:
            raise ValueError(version)
        self.hull = Hull(shape,'bits')
        self.version=version
        self.out = np.empty((shape[0],5,3),np.float64)

    def launch(self,x):
        self.hull.launch(x)
        _search(x,self.hull.faces,self.hull.counts,self.out,self.version=='pruned')

    def __call__(self,x):
        self.launch(x)
        ti.sync()
        return self.out
