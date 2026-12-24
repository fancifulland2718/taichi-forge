"""Fused transformed nearest queries and blocked Kabsch sufficient statistics."""
import taichi_forge as ti
from g1.forge import F64,I32,ORD,_bound,_sq

DIST = ti.types.ndarray(dtype=ti.f64,ndim=1)
BLOCK = 256


@ti.func
def _closest(x,y,z,p:ti.template(),orig:ti.template(),b:ti.template(),meta:ti.template(),leaves):
    # The nearest-only specialization keeps a single incumbent in registers.
    best = ti.f64(1.e300)
    chosen = 2147483647
    node = 1
    pending = 0
    while node>0:
        lower = _bound(b,node,x,y,z)
        inside = (lower<best) or (lower==best and meta[node,2]<chosen)
        if inside and node<leaves:
            axis = meta[node,3]
            a = ti.select(axis==0,x,ti.select(axis==1,y,z))
            node = 2*node+ti.cast(a>=b[node,6],ti.i32)
            pending = 2*pending+1
        else:
            if inside:
                for j in range(meta[node,0],meta[node,1]):
                    d2 = _sq(p,j,x,y,z)
                    if d2<best or (d2==best and orig[j]<chosen):
                        best,chosen = d2,orig[j]
            while node>1 and (pending&1)==0:
                node >>= 1
                pending >>= 1
            if node==1:
                node = 0
            else:
                node ^= 1
                pending -= 1
    return ti.sqrt(best),chosen


@ti.kernel
def match(source:F64, pose:F64, packed:F64, orig:ORD, b:F64, meta:I32, leaves:ti.i32,
          distances:DIST, ids:ORD):
    for j in range(source.shape[0]):
        x,y,z = source[j,0],source[j,1],source[j,2]
        xx = pose[0,0]*x+pose[0,1]*y+pose[0,2]*z+pose[0,3]
        yy = pose[1,0]*x+pose[1,1]*y+pose[1,2]*z+pose[1,3]
        zz = pose[2,0]*x+pose[2,1]*y+pose[2,2]*z+pose[2,3]
        d,i = _closest(xx,yy,zz,packed,orig,b,meta,leaves)
        distances[j],ids[j] = d,i


@ti.kernel
def accumulate(source:F64,target:F64,distances:DIST,ids:ORD,cap:ti.f64,partial:F64):
    for block in range(partial.shape[0]):
        count = 0
        residual = ti.f64(0.)
        left = ti.Vector.zero(ti.f64,3)
        right = ti.Vector.zero(ti.f64,3)
        cross = ti.Matrix.zero(ti.f64,3,3)
        for j in range(block*BLOCK,ti.min((block+1)*BLOCK,source.shape[0])):
            if distances[j] <= cap:
                k = ids[j]
                a = ti.Vector([source[j,0],source[j,1],source[j,2]])
                b = ti.Vector([target[k,0],target[k,1],target[k,2]])
                count += 1
                residual += distances[j]*distances[j]
                left += a
                right += b
                cross += a.outer_product(b)
        partial[block,0] = ti.cast(count,ti.f64)
        partial[block,1] = residual
        for i in ti.static(range(3)):
            partial[block,2+i] = left[i]
            partial[block,5+i] = right[i]
            for j in ti.static(range(3)):
                partial[block,8+3*i+j] = cross[i,j]
