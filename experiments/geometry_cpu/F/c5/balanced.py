"""Power-of-two normalization, two-term area prefixes and anchored positions."""
from dataclasses import replace
import math
import numpy as np
import taichi_forge as ti
from .forge import D,D2,I,I2,Sampler,Draw,_setup,_screen


@ti.func
def _two_sum(x,y):
    t = x+y
    z = t-x
    e = (x-(t-z))+(y-z)
    return t,e


@ti.func
def _product_delta(a,b,p):
    ca,cb = a*134217729.,b*134217729.
    ah,bh = ca-(ca-a),cb-(cb-b)
    al,bl = a-ah,b-bh
    return (((ah*bh-p)+ah*bl)+al*bh)+al*bl


@ti.kernel
def _prefix_pair(area:D,hi:D,lo:D) -> ti.i32:
    s,c = 0.,0.
    lost = 0
    ti.loop_config(serialize=True)
    for i in range(area.shape[0]):
        a = area[i]
        if a>0.:
            t,e = _two_sum(s,a)
            u,v = _two_sum(t,c+e)
            if u<s or (u==s and v<=c):
                lost += 1
            s,c = u,v
        hi[i],lo[i] = s,c
    return lost


@ti.kernel
def _anchored(v:D2,f:I2,u:D2,base:D,hi:D,lo:D,face:I,bary:D2,points:D2):
    for k in range(u.shape[0]):
        x = u[k,0]
        m = hi.shape[0]
        p = x*hi[m-1]
        t,e = _two_sum(p,_product_delta(x,hi[m-1],p)+x*lo[m-1])
        i,j = 0,m-1
        while i<j:
            h = (i+j)//2
            if hi[h]<t or (hi[h]==t and lo[h]<=e):
                i = h+1
            else:
                j = h
        face[k] = i
        root = ti.sqrt(u[k,1])
        b,c = root*(1.-u[k,2]),root*u[k,2]
        bary[k,0],bary[k,1],bary[k,2] = 1.-root,b,c
        for axis in ti.static(range(3)):
            a = v[f[i,0],axis]
            ab = v[f[i,1],axis]-a
            ac = v[f[i,2],axis]-a
            points[k,axis] = base[axis]+(a+(b*ab+c*ac))


class Balanced:
    """A stronger numerical option. Use only with non-degenerate f64 local areas."""
    def __init__(self,m):
        v,_,_ = _setup(m)
        # The kernel compares rounded points in scaled world coordinates so
        # the returned positions, not their unrounded ideals, satisfy spacing.
        with np.errstate(over='ignore'):
            local = v-v[0]
            span = float(np.abs(local).max())
        e = math.frexp(span)[1]
        if not np.isfinite(span) or not 0.<span or not -900<=e<=900:
            raise ValueError('unsupported coordinate span')
        self.scale = math.ldexp(1.,e)
        radius = m.radius/self.scale
        if not 2.**-28<=radius<=2.**15:
            raise ValueError('unsupported relative radius')
        with np.errstate(over='ignore'):
            self.base = np.ascontiguousarray(v[0]/self.scale)
        if np.max(np.abs(self.base))>2.**54:
            raise ValueError('translation too large')
        self.spacing_over_radius = float(np.max(np.spacing(np.abs(v)))/m.radius)
        local /= self.scale
        self.static = s = Sampler(replace(m,vertices=local,radius=radius))
        self.lo = np.empty_like(s.cdf)
        lost = _prefix_pair(s.area,s.cdf,self.lo)
        if lost:
            raise ArithmeticError(f'{lost} positive faces invisible even with compensated prefixes')

    def solve(self):
        s = self.static
        n = len(s.u)
        face,mask = np.empty(n,np.int32),np.empty(n,np.int32)
        bary,points = np.empty((n,3)),np.empty((n,3))
        _anchored(s.v,s.f,s.u,self.base,s.cdf,self.lo,face,bary,points)
        if np.any(s.area[face]<=0.):
            raise ArithmeticError('zero-area face selected')
        _screen(s.dense,points,self.base,s.axes,s.bounds,s.inv_h,s.shape,s.shifts,
                s.radius*s.radius,np.empty(s.slots,np.int32),np.empty(n,np.int32),mask)
        points *= self.scale
        if not np.isfinite(points).all():
            raise ArithmeticError('output outside binary64')
        return Draw(face,bary,points,mask.astype(bool))
