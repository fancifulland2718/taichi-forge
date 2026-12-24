"""Stable 3D voxelization in Forge CPU. Input coordinates are binary64 values."""
import numpy as np
import taichi_forge as ti
from .inputs import Cells

D = ti.types.ndarray(dtype=ti.f64, ndim=1)
D2 = ti.types.ndarray(dtype=ti.f64, ndim=2)
I = ti.types.ndarray(dtype=ti.i32, ndim=1)
L = ti.types.ndarray(dtype=ti.i64, ndim=1)
L2 = ti.types.ndarray(dtype=ti.i64, ndim=2)


@ti.func
def _difference_error(x, origin, rounded):
    b = rounded - x
    return (x - (rounded - b)) + (-origin - b)


@ti.func
def _product_error(a, b, rounded):
    # Dekker product split for binary64. Inputs are kept in normal range.
    ca = 134217729. * a
    cb = 134217729. * b
    ahi, bhi = ca - (ca - a), cb - (cb - b)
    alo, blo = a - ahi, b - bhi
    return (((ahi*bhi - rounded) + ahi*blo) + alo*bhi) + alo*blo


@ti.func
def _bit_lt(x, y):
    # Signed order handling subnormal values and treating both zeros equally.
    a, b = ti.bit_cast(x, ti.u64), ti.bit_cast(y, ti.u64)
    sa, sb = a >> 63, b >> 63
    result = 0
    if sa != sb:
        if sa != 0 and ((a << 1) != 0 or (b << 1) != 0):
            result = 1
    elif sa == 0:
        result = ti.cast(a < b, ti.i32)
    else:
        result = ti.cast(a > b, ti.i32)
    return result


@ti.func
def _floor_exact(x, o, h, a, q):
    # Near a rounded integer j, compare the exact binary input difference
    # x-o with j*h. Distinct rounded values certify the sign by monotonicity.
    # When equal, compare only their exact rounding errors.
    j = ti.floor(q+.5)
    key = ti.floor(q)
    if ti.abs(q-j) <= 1.7763568394002505e-15 * ti.max(1., ti.abs(q)):
        t = j*h
        lower = ti.cast(a < t, ti.i32)
        if j == 0.:
            lower = _bit_lt(x,o)
        elif a == t:
            e = _difference_error(x,o,a)
            f = _product_error(j,h,t)
            lower = ti.cast(e < f, ti.i32)
            # With a tiny addend, x-o may round to a normal value but
            # the residual can be flushed. Use the raw bits on exact edges.
            if f == 0.:
                xb = ti.bit_cast(x, ti.u64)
                ob = ti.bit_cast(o, ti.u64)
                if ((xb << 1) >> 53) == 0:
                    lower = _bit_lt(x, 0.)
                elif ((ob << 1) >> 53) == 0:
                    lower = _bit_lt(0., o)
        key = j - ti.cast(lower, ti.f64)
    return ti.cast(key, ti.i64)


@ti.kernel
def _quantize(p: D2, o: D, h: D, key: L2) -> ti.i32:
    invalid = 0
    for i in range(p.shape[0]):
        for k in ti.static(range(3)):
            x = p[i,k]
            a = x-o[k]
            q = a/h[k]
            if ti.abs(q) <= 281474976710656.:
                key[i,k] = _floor_exact(x,o[k],h[k],a,q)
            else:
                ti.atomic_max(invalid, 1)
    return invalid


@ti.kernel
def _bounds(coords: L2, lo: L, hi: L):
    low = ti.Vector([coords[0,0], coords[0,1], coords[0,2]])
    high = low
    ti.loop_config(serialize=True)
    for i in range(coords.shape[0]):
        for j in ti.static(range(3)):
            low[j] = ti.min(low[j], coords[i,j])
            high[j] = ti.max(high[j], coords[i,j])
    for j in ti.static(range(3)):
        lo[j], hi[j] = low[j], high[j]


@ti.func
def _hash(x, y, z, slots):
    a = ti.bit_cast(x, ti.u64)
    b = ti.bit_cast(y, ti.u64)
    c = ti.bit_cast(z, ti.u64)
    h = ti.cast(a,ti.u32)*ti.u32(73856093) + ti.cast(a >> 32,ti.u32)*ti.u32(83125651)
    h ^= ti.cast(b,ti.u32)*ti.u32(19349663) + ti.cast(b >> 32,ti.u32)*ti.u32(14964481)
    h ^= ti.cast(c,ti.u32)*ti.u32(83492791) + ti.cast(c >> 32,ti.u32)*ti.u32(76996529)
    h = (h ^ (h >> 16)) * ti.u32(73244475)
    h = (h ^ (h >> 16)) * ti.u32(73244475)
    return ti.cast((h ^ (h >> 16)) & ti.u32(slots-1), ti.i32)


@ti.kernel
def _group(route: ti.template(), xyz: L2, lo: L, shape: L, table: I,
           links: I, keys: L2, counts: I, inverse: I) -> ti.i32:
    for i in range(table.shape[0]):
        table[i] = -1
    groups = 0
    ti.loop_config(serialize=True)
    for i in range(xyz.shape[0]):
        x, y, z = xyz[i,0], xyz[i,1], xyz[i,2]
        pos = 0
        if ti.static(route == 2):
            linear = (x-lo[0]) + shape[0]*((y-lo[1]) + shape[1]*(z-lo[2]))
            pos = ti.cast(linear, ti.i32)
        else:
            pos = _hash(x,y,z,table.shape[0])
        g = table[pos]
        if ti.static(route != 2):
            while g >= 0:
                if keys[g,0] == x and keys[g,1] == y and keys[g,2] == z:
                    break
                if ti.static(route == 0):
                    g = links[g]
                else:
                    pos = (pos+1) & (table.shape[0]-1)
                    g = table[pos]
        if g < 0:
            g = groups
            groups += 1
            if ti.static(route == 0):
                links[g] = table[pos]
            table[pos] = g
            keys[g,0], keys[g,1], keys[g,2] = x, y, z
            counts[g] = 0
        counts[g] += 1
        inverse[i] = g
    return groups


@ti.kernel
def _gather(counts: I, inverse: I, offsets: I, cursor: I, members: I):
    n = 0
    ti.loop_config(serialize=True)
    for i in range(counts.shape[0]):
        offsets[i] = n
        cursor[i] = n
        n += counts[i]
    offsets[counts.shape[0]] = n
    ti.loop_config(serialize=True)
    for i in range(inverse.shape[0]):
        g = inverse[i]
        members[cursor[g]] = i
        cursor[g] += 1


@ti.kernel
def _centers(p: D2, offsets: I, members: I, out: D2):
    for i in range(out.shape[0]):
        begin, end = offsets[i], offsets[i+1]
        anchor = members[begin]
        s = ti.Vector.zero(ti.f64, 3)
        c = ti.Vector.zero(ti.f64, 3)
        for j in range(begin+1, end):
            for k in ti.static(range(3)):
                y = (p[members[j], k] - p[anchor, k]) - c[k]
                t = s[k] + y
                c[k] = (t-s[k])-y
                s[k] = t
        for k in ti.static(range(3)):
            out[i,k] = p[anchor,k] + s[k] / ti.cast(end-begin,ti.f64)


def prepare(m):
    p, o, h = (np.ascontiguousarray(x, np.float64) for x in (m.points,m.origin,m.step))
    if p.ndim != 2 or p.shape[1] != 3 or not 0 < len(p) <= 2**28:
        raise ValueError('point count outside supported range')
    if o.shape != (3,) or h.shape != (3,):
        raise ValueError('origin and step must have length 3')
    if not (np.isfinite(p).all() and np.isfinite(o).all() and np.isfinite(h).all()
            and np.all(h >= 2.**-400) and np.all(h <= 2.**400)):
        raise ValueError('nonfinite coordinates or unsupported step')
    return p, o, h


class Voxelizer:
    """A deterministic first-hit map. The CSR members are ordered by input ID."""
    def __init__(self, m, mode='adaptive'):
        if mode not in ('chain', 'adaptive'):
            raise ValueError(mode)
        self.p, self.o, self.h = prepare(m)
        n = len(self.p)
        self.coords = np.empty((n, 3), np.int64)
        if _quantize(self.p, self.o, self.h, self.coords):
            raise ValueError('voxel index exceeds supported range')
        self.lo, self.shape = np.zeros(3, np.int64), np.ones(3, np.int64)
        self.slots = 1 << (2*n-1).bit_length()
        self.route = 0
        if mode == 'adaptive':
            hi = np.empty(3, np.int64)
            _bounds(self.coords, self.lo, hi)
            self.shape = hi-self.lo+1
            x,y,z = map(int, self.shape)
            self.route = 1
            if x*y*z <= min(4*n, 2**26):
                self.slots = x*y*z
                self.route = 2

    def solve(self):
        n = len(self.p)
        table = np.empty(self.slots, np.int32)
        links = np.empty(n if self.route == 0 else 1, np.int32)
        keys = np.empty((n,3), np.int64)
        counts = np.empty(n, np.int32)
        inverse = np.empty(n, np.int32)
        g = _group(self.route, self.coords, self.lo, self.shape, table, links, keys, counts, inverse)
        counts = counts[:g].copy()
        keys = keys[:g].copy()
        offsets = np.empty(g+1, np.int32)
        members = np.empty(n, np.int32)
        _gather(counts, inverse, offsets, np.empty(g, np.int32), members)
        centers = np.empty((g,3))
        _centers(self.p, offsets, members, centers)
        return Cells(keys, counts, inverse, offsets, members, centers)
