"""A deterministic, collision-independent path for sparse voxel grouping."""
import numpy as np
import taichi_forge as ti
from .forge import I,L,L2,D2,Cells
from .packed import Packed
I2 = ti.types.ndarray(dtype=ti.i32,ndim=2)


@ti.func
def _scatter(src:ti.template(),dst:ti.template(),counts:ti.template(),
             xyz:ti.template(),axis,shift,origin):
    for j in range(counts.shape[0]):
        counts[j] = 0
    mask = ti.cast(counts.shape[0]-1,ti.i64)
    for t in range(src.shape[0]):
        pos = src[t]
        digit = ti.cast(((xyz[pos,axis]-origin)>>shift) & mask,ti.i32)
        counts[digit] += 1
    offset = 0
    for j in range(counts.shape[0]):
        n = counts[j]
        counts[j] = offset
        offset += n
    for t in range(src.shape[0]):
        pos = src[t]
        digit = ti.cast(((xyz[pos,axis]-origin)>>shift) & mask,ti.i32)
        dst[counts[digit]] = pos
        counts[digit] += 1


@ti.kernel
def _radix(p:D2,xyz:L2,lo:L,steps:I2,hist:I,a:I,b:I,
           keys:L2,counts:I,inverse:I,offsets:I,members:I,centers:D2) -> ti.i32:
    n = xyz.shape[0]
    for i in range(n):
        a[i] = i
    ti.loop_config(serialize=True)
    for k in range(steps.shape[0]):
        axis,shift = steps[k,0],steps[k,1]
        if k%2==0:
            _scatter(a,b,hist,xyz,axis,shift,lo[axis])
        else:
            _scatter(b,a,hist,xyz,axis,shift,lo[axis])
    # Stable sort makes the lowest original ID first within each voxel.
    first = 0
    ti.loop_config(serialize=True)
    for t in range(n):
        i = a[t] if steps.shape[0]%2==0 else b[t]
        same = t>0
        for j in ti.static(range(3)):
            same = same and xyz[first,j]==xyz[i,j]
        if not same:
            first = i
        inverse[i] = first
    groups = 0
    ti.loop_config(serialize=True)
    for i in range(n):
        ref = inverse[i]
        if ref==i:
            inverse[i] = groups
            counts[groups] = 1
            for k in ti.static(range(3)):
                keys[groups,k] = xyz[i,k]
            groups += 1
        else:
            g = inverse[ref]
            inverse[i] = g
            counts[g] += 1
    total = 0
    ti.loop_config(serialize=True)
    for g in range(groups):
        total += counts[g]
        offsets[g] = total
    offsets[groups] = n
    ti.loop_config(serialize=True)
    for t in range(n):
        i = n-1-t
        g = inverse[i]
        k = offsets[g]-1
        members[k] = i
        offsets[g] = k
    for g in range(groups):
        start,end = offsets[g],offsets[g+1]
        anchor = members[start]
        s = ti.Vector.zero(ti.f64,3)
        c = ti.Vector.zero(ti.f64,3)
        for j in range(start+1,end):
            for k in ti.static(range(3)):
                v = p[members[j],k]-p[anchor,k]-c[k]
                t = s[k]+v
                c[k] = (t-s[k])-v
                s[k] = t
        for k in ti.static(range(3)):
            centers[g,k] = p[anchor,k]+s[k]/ti.cast(end-start,ti.f64)
    return groups


class Radix(Packed):
    """Exact bounds make signed subtraction safe. Stable LSD counting passes."""
    def __init__(self,m,bits=10):
        if not 4<=bits<=14:
            raise ValueError('histogram bits must be 4 through 14')
        super().__init__(m)
        passes = []
        for axis in (2,1,0):
            length = (int(self.shape[axis])-1).bit_length()
            passes.extend((axis,j) for j in range(0,length,bits))
        self.steps = np.asarray(passes or [(0,0)],np.int32)
        self.bits = bits

    def solve(self):
        n = len(self.p)
        a,b,counts,inverse,members = [np.empty(n,np.int32) for _ in range(5)]
        hist = np.empty(1<<self.bits,np.int32)
        keys = np.empty((n,3),np.int64)
        offsets = np.empty(n+1,np.int32)
        centers = np.empty((n,3))
        g = _radix(self.p,self.coords,self.lo,self.steps,hist,a,b,keys,counts,inverse,
                   offsets,members,centers)
        keys.resize((g,3))
        counts.resize(g)
        offsets.resize(g+1)
        centers.resize((g,3))
        return Cells(keys,counts,inverse,offsets,members,centers)
