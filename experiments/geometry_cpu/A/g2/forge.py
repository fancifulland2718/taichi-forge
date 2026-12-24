"""Batched incremental 3D hull. No SciPy or host fallback in solver code.

v0 removes reverse edges of the visible patch by a linear search.
bits uses per-vertex directed incidence masks, valid for at most 32 points.
Both versions emit outward faces indexing the original buffer.
"""
import numpy as np
import taichi_forge as ti

VERSIONS = ('v0', 'bits')
ERRORS = {-10:'rank0', -11:'rank1', -12:'rank2', -20:'invalid horizon', -21:'overflow'}
RANK_EPS = 2e-14
SIGN_BOUND = 1.8e-15  # conservative orient3d filter, binary64
D3 = ti.types.vector(3, ti.f64)
I3 = ti.types.vector(3, ti.i32)


@ti.func
def _two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s-v)) + (b-v)


@ti.func
def _times(a, b):
    # Error-free product in the absence of reassociation or underflow.
    z = 134217729.0 * a
    ah = z - (z-a)
    al = a-ah
    z = 134217729.0 * b
    bh = z - (z-b)
    bl = b-bh
    p = a*b
    return p, (((ah*bh-p)+ah*bl)+al*bh)+al*bl


@ti.func
def _distance(x, origin, axis):
    # Thin rotated clouds lose the local depth if projection and
    # subtraction each round before summation.
    total, carry = ti.f64(0.0), ti.f64(0.0)
    for j in ti.static(range(3)):
        d, de = _two_sum(x[j], -origin[j])
        a, ae = _times(d, axis[j])
        total, te = _two_sum(total, a)
        carry += (de*axis[j] + ae) + te
    return total + carry


@ti.func
def _exact_positive(g, x:ti.template(), ids, p, expansion:ti.template()):
    # det(b-a,c-a,p-a) is a sum of 24 signed triple products.
    # Two-product on both limbs gives at most 4 terms per product.
    # Grow a non-overlapping expansion in place and remove zeros.
    # Assumes round-to-nearest, no fast math, no over/underflow.
    tet = ti.Vector([ids[0],ids[1],ids[2],p])
    length = 0
    for term in range(24):
        omitted = term//6
        axis = (term//2)%3
        rev = term%2
        a = x[g,tet[(omitted+1)%4]][axis]
        b = x[g,tet[(omitted+2)%4]][(axis+1+rev)%3]
        c = x[g,tet[(omitted+3)%4]][(axis+2-rev)%3]
        if (omitted+rev)%2:
            a = -a
        hi,lo = _times(a,b)
        h1,l1 = _times(hi,c)
        h2,l2 = _times(lo,c)
        terms = ti.Vector([l2,h2,l1,h1])
        for part in range(4):
            carry = terms[part]
            if carry != 0.0:
                w = 0
                for idx in range(length):
                    carry,err = _two_sum(carry,expansion[g,idx])
                    if err != 0.0:
                        expansion[g,w] = err
                        w += 1
                if carry != 0.0:
                    expansion[g,w] = carry
                    w += 1
                length = w
    positive = False
    if length > 0:
        positive = expansion[g,length-1] > 0
    return positive


@ti.func
def _visible(g, x:ti.template(), ids, p, expansion:ti.template()):
    a = x[g,ids[0]]
    u = x[g,ids[1]]-a
    v = x[g,ids[2]]-a
    w = x[g,p]-a
    det = u.cross(v).dot(w)
    permanent = 0.0
    for k in ti.static(range(3)):
        i,j = (k+1)%3,(k+2)%3
        permanent += (ti.abs(u[i]*v[j]) + ti.abs(u[j]*v[i])) * ti.abs(w[k])
    limit = SIGN_BOUND * permanent
    positive = det > limit
    if permanent != 0 and ti.abs(det) <= limit:
        # Compare raw coordinates in case two subtractions round alike.
        pt = x[g,p]
        if (pt != a).any() and (pt != x[g,ids[1]]).any() and (pt != x[g,ids[2]]).any():
            positive = _exact_positive(g,x,ids,p,expansion)
    return positive


@ti.func
def _frame(group, x:ti.template(), n, expansion:ti.template()):
    origin = x[group,0]
    far = 0.0
    i,j,k = 0,0,0
    for t in range(1,n):
        d = x[group,t]-origin
        if d.dot(d) > far:
            far = d.dot(d)
            i = t
    rank = 0
    if far > 0:
        rank = 1
        u = (x[group,i]-origin)/ti.sqrt(far)
        width2 = 0.0
        for t in range(1,n):
            c = u.cross(x[group,t]-origin)
            if c.dot(c) > width2:
                width2 = c.dot(c)
                j = t
        if width2 > far*(RANK_EPS*RANK_EPS):
            rank = 2
            w = u.cross(x[group,j]-origin)/ti.sqrt(width2)
            # On very long rods, normalizing a tiny cross product leaks
            # a spurious axial component. Remove it before measuring depth.
            w = (w-u*w.dot(u)).normalized()
            depth = 0.0
            for t in range(1,n):
                z = _distance(x[group,t], origin, w)
                if t != i and t != j and ti.abs(z) > ti.abs(depth):
                    depth = z
                    k = t
            if ti.abs(depth) > ti.sqrt(far)*RANK_EPS:
                if _visible(group,x,I3([0,i,j]),k,expansion):
                    rank = 3
                elif _visible(group,x,I3([0,j,i]),k,expansion):
                    rank = 3
                    i, j = j, i
    return rank, i, j, k


@ti.kernel
def _build(x:ti.types.ndarray(dtype=D3, ndim=2), expansion:ti.types.ndarray(dtype=ti.f64, ndim=2),
           faces:ti.types.ndarray(dtype=I3, ndim=2),
           counts:ti.types.ndarray(dtype=ti.i32, ndim=1),
           edges:ti.types.ndarray(dtype=ti.i32, ndim=3),
           flags:ti.types.ndarray(dtype=ti.u32, ndim=3),
           bits:ti.template()):
    for g in range(x.shape[0]):
        n = x.shape[1]
        rank, i, j, k = _frame(g, x, n, expansion)
        count = -10-rank
        if rank == 3:
            faces[g,0] = I3([0,j,i])
            faces[g,1] = I3([0,i,k])
            faces[g,2] = I3([0,k,j])
            faces[g,3] = I3([i,j,k])
            count = 4
            if ti.static(bits):
                for f in range(n):
                    flags[g,f,0], flags[g,f,1] = ti.u32(0), ti.u32(0)
            for t in range(1,n):
                if count > 0 and t != i and t != j and t != k:
                    remain = 0
                    nedge = 0
                    touched = ti.u32(0)
                    for f in range(count):
                        ids = faces[g,f]
                        if _visible(g, x, ids, t, expansion):
                            for h in ti.static(range(3)):
                                a1, b1 = ids[h], ids[(h+1)%3]
                                if ti.static(bits):
                                    ba = ti.u32(1) << a1
                                    bb = ti.u32(1) << b1
                                    touched = touched | ba
                                    flags[g,a1,0] = flags[g,a1,0] | bb
                                    flags[g,b1,1] = flags[g,b1,1] | ba
                                else:
                                    pair = -1
                                    for e in range(nedge):
                                        if edges[g,e,0] == b1 and edges[g,e,1] == a1:
                                            pair = e
                                            break
                                    if pair == -1:
                                        edges[g,nedge,0] = a1
                                        edges[g,nedge,1] = b1
                                        nedge += 1
                                    else:
                                        nedge -= 1
                                        edges[g,pair,0] = edges[g,nedge,0]
                                        edges[g,pair,1] = edges[g,nedge,1]
                        else:
                            if f != remain:
                                faces[g,remain] = ids
                            remain += 1
                    if remain != count:
                        count = remain
                        problem = 0
                        if ti.static(bits):
                            while touched != ti.u32(0):
                                src = 31 - ti.cast(ti.math.clz(touched), ti.i32)
                                touched = touched ^ (ti.u32(1)<<src)
                                out = flags[g,src,0] & (~flags[g,src,1])
                                flags[g,src,0], flags[g,src,1] = ti.u32(0), ti.u32(0)
                                if out != ti.u32(0):
                                    if (out & (out - ti.u32(1))) != ti.u32(0):
                                        problem = -20
                                    dest = 31 - ti.cast(ti.math.clz(out), ti.i32)
                                    if count >= 2*n-4:
                                        problem = -21
                                    else:
                                        faces[g,count] = I3([src,dest,t])
                                        count += 1
                        else:
                            if count+nedge > 2*n-4:
                                problem = -21
                            else:
                                for e in range(nedge):
                                    faces[g,count] = I3([edges[g,e,0], edges[g,e,1], t])
                                    count += 1
                        if count-remain < 3:
                            problem = -20
                        if problem != 0:
                            count = problem
        counts[g] = count


class Hull:
    """Reusable buffers; returned arrays are borrowed until the next call."""
    def __init__(self, shape, version='bits'):
        b,n,d = shape
        if version not in VERSIONS or d != 3 or n < 4 or not b or (version=='bits' and n>32):
            raise ValueError((shape,version))
        self.version = version
        self.shape = tuple(shape)
        self.expansion = np.empty((b,96),np.float64)
        self.faces = np.empty((b,2*n-4,3),np.int32)
        self.counts = np.empty(b,np.int32)
        self.edges = np.empty((b,6*n,2) if version=='v0' else (1,1,2),np.int32)
        self.flags = np.empty((b,n,2) if version=='bits' else (1,1,2),np.uint32)

    def launch(self, x):
        if x.shape != self.shape or x.dtype != np.float64 or not x.flags.c_contiguous:
            raise ValueError('expected matching C-contiguous float64 [batch, points, 3]')
        _build(x,self.expansion,self.faces,self.counts,self.edges,self.flags,self.version=='bits')

    def __call__(self, x):
        self.launch(x)
        ti.sync()
        return self.faces,self.counts
