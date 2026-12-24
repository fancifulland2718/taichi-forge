"""Two-launch path. Quantize with tiled bounds, then group, invert and center."""
import numpy as np
import taichi_forge as ti
from .forge import D,D2,I,L,L2,_floor_exact,prepare,Cells

BLOCK = 1024


@ti.kernel
def _tile_keys(p:D2, o:D, h:D, keys:L2, bounds:L2) -> ti.i32:
    bad = 0
    for block in range(bounds.shape[0]):
        lo = ti.Vector.zero(ti.i64,3)
        hi = ti.Vector.zero(ti.i64,3)
        for i in range(block*BLOCK,ti.min((block+1)*BLOCK,p.shape[0])):
            for k in ti.static(range(3)):
                x = p[i,k]
                a = x-o[k]
                q = a/h[k]
                if ti.abs(q)<=281474976710656.:
                    j = _floor_exact(x,o[k],h[k],a,q)
                    keys[i,k] = j
                    if i==block*BLOCK:
                        lo[k],hi[k] = j,j
                    else:
                        lo[k],hi[k] = ti.min(lo[k],j),ti.max(hi[k],j)
                else:
                    ti.atomic_max(bad,1)
        for k in ti.static(range(3)):
            bounds[block,k],bounds[block,k+3] = lo[k],hi[k]
    return bad


@ti.func
def _mix(x,y,z,mask):
    # Full i64 input. Fold the high word before taking the table mask.
    h = ti.bit_cast(x,ti.u64)*ti.u64(1597334677)
    h ^= ti.bit_cast(y,ti.u64)*ti.u64(1431374977)
    h += ti.bit_cast(z,ti.u64)*ti.u64(123456791)
    w = ti.cast(h ^ (h>>32),ti.u32)
    w = (w ^ (w>>16))*ti.u32(73244475)
    return ti.cast((w ^ (w>>16)) & ti.u32(mask),ti.i32)


@ti.kernel
def _pack(dense:ti.template(), p:D2, xyz:L2, lower:L, shape:L, table:I, links:I,
          keys:L2, counts:I, inverse:I, offsets:I, members:I, out:D2) -> ti.i32:
    for i in range(table.shape[0]):
        table[i] = -1
    groups = 0
    ti.loop_config(serialize=True)
    for i in range(xyz.shape[0]):
        x,y,z = xyz[i,0],xyz[i,1],xyz[i,2]
        pos = 0
        if ti.static(dense):
            linear = (x-lower[0])+shape[0]*((y-lower[1])+shape[1]*(z-lower[2]))
            pos = ti.cast(linear,ti.i32)
        else:
            pos = _mix(x,y,z,table.shape[0]-1)
        g = table[pos]
        if ti.static(not dense):
            while g>=0:
                if keys[g,0]==x and keys[g,1]==y and keys[g,2]==z:
                    break
                g = links[g]
        if g<0:
            g = groups
            groups += 1
            if ti.static(not dense):
                links[g] = table[pos]
            table[pos] = g
            keys[g,0],keys[g,1],keys[g,2] = x,y,z
            counts[g] = 0
        counts[g] += 1
        inverse[i] = g
    total = 0
    ti.loop_config(serialize=True)
    for g in range(groups):
        total += counts[g]
        offsets[g] = total
    offsets[groups] = total
    ti.loop_config(serialize=True)
    for k in range(total):
        i = total-1-k
        g = inverse[i]
        j = offsets[g]-1
        members[j] = i
        offsets[g] = j
    for g in range(groups):
        begin,end = offsets[g],offsets[g+1]
        anchor = members[begin]
        s = ti.Vector.zero(ti.f64,3)
        c = ti.Vector.zero(ti.f64,3)
        for j in range(begin+1,end):
            for k in ti.static(range(3)):
                y = p[members[j],k]-p[anchor,k]-c[k]
                t = s[k]+y
                c[k] = (t-s[k])-y
                s[k] = t
        for k in ti.static(range(3)):
            out[g,k] = p[anchor,k]+s[k]/ti.cast(end-begin,ti.f64)
    return groups


class Packed:
    def __init__(self,m):
        self.p,o,h = prepare(m)
        n = len(self.p)
        self.coords = np.empty((n,3),np.int64)
        bounds = np.empty(((n+BLOCK-1)//BLOCK,6),np.int64)
        if _tile_keys(self.p,o,h,self.coords,bounds):
            raise ValueError('voxel index exceeds supported range')
        self.lo = bounds[:,:3].min(axis=0)
        self.shape = bounds[:,3:].max(axis=0)-self.lo+1
        x,y,z = map(int,self.shape)
        self.dense = x*y*z<=min(4*n,2**26)
        self.slots = x*y*z if self.dense else 1 << (2*n-1).bit_length()

    def solve(self):
        n = len(self.p)
        table = np.empty(self.slots,np.int32)
        links = np.empty(1 if self.dense else n,np.int32)
        keys = np.empty((n,3),np.int64)
        counts = np.empty(n,np.int32)
        inverse = np.empty(n,np.int32)
        offsets = np.empty(n+1,np.int32)
        members = np.empty(n,np.int32)
        centers = np.empty((n,3))
        g = _pack(self.dense,self.p,self.coords,self.lo,self.shape,table,links,keys,
                  counts,inverse,offsets,members,centers)
        # Own compact arrays even when only a few voxels were occupied.
        keys.resize((g,3))
        counts.resize(g)
        offsets.resize(g+1)
        centers.resize((g,3))
        return Cells(keys,counts,inverse,offsets,members,centers)
