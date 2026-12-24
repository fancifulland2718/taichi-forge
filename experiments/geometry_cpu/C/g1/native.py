"""Build the exact KD tree in Forge; querying reuses g1.forge.kd_kernel.

The median-of-three selection has a pass limit; a heapsort of the remaining
subrange guarantees progress on adversarial permutations. Meta[0, 0] counts
those fallbacks and is ignored by the traversal.
"""
import numpy as np
import taichi_forge as ti
from .forge import F64, I32, ORD, query
from .tree import rows3, KdTree


@ti.func
def _sift(p: ti.template(), ids: ti.template(), lo, size, root, axis):
    j = root
    elem = ids[lo + j]
    value = p[elem, axis]
    while 2*j + 1 < size:
        child = 2*j + 1
        if child + 1 < size:
            if p[ids[lo + child + 1], axis] > p[ids[lo + child], axis]:
                child += 1
        if p[ids[lo + child], axis] <= value:
            break
        ids[lo + j] = ids[lo + child]
        j = child
    ids[lo + j] = elem


@ti.func
def _sort(p: ti.template(), ids: ti.template(), lo, hi, axis):
    n = hi - lo
    j = n // 2
    while j > 0:
        j -= 1
        _sift(p, ids, lo, n, j, axis)
    while n > 1:
        n -= 1
        x = ids[lo]
        ids[lo] = ids[lo+n]
        ids[lo+n] = x
        _sift(p, ids, lo, n, 0, axis)


@ti.func
def _partition(p: ti.template(), ids: ti.template(), start, stop, k, axis, limit):
    lo, hi = start, stop
    used_heap = 0
    for _ in range(limit):
        if hi <= lo + 1:
            break
        l, h = lo, hi-1
        a, b, c = p[ids[l], axis], p[ids[(lo+hi)//2], axis], p[ids[h], axis]
        pivot = ti.max(ti.min(a,b), ti.min(ti.max(a,b), c))
        # Scan inwards. The in-range pivot guards the first advance and
        # exchanged endpoints then serve as sentinels for the inner loops.
        while l <= h:
            while p[ids[l], axis] < pivot:
                l += 1
            while p[ids[h], axis] > pivot:
                h -= 1
            if l <= h:
                temp = ids[l]
                ids[l] = ids[h]
                ids[h] = temp
                l += 1
                h -= 1
        if k <= h:
            hi = h+1
        elif k >= l:
            lo = l
        else:
            hi = lo
    if hi > lo+1:
        _sort(p, ids, lo, hi, axis)
        used_heap = 1
    return used_heap


@ti.kernel
def build_kernel(p: F64, ids: ORD, b: F64, meta: I32, packed: F64,
                 leaves: ti.i32, limit: ti.i32):
    for i in range(p.shape[0]):
        ids[i] = i
    meta[0, 0] = 0
    meta[1, 0] = 0
    meta[1, 1] = p.shape[0]
    # One serial builder, matching the single-threaded SciPy tree build.
    ti.loop_config(serialize=True)
    for node in range(1, 2*leaves):
        start, stop = meta[node, 0], meta[node, 1]
        j = ids[start]
        xlo, ylo, zlo = p[j, 0], p[j, 1], p[j, 2]
        xhi, yhi, zhi = xlo, ylo, zlo
        min_id = j
        for i in range(start+1, stop):
            u = ids[i]
            x, y, z = p[u, 0], p[u, 1], p[u, 2]
            min_id = ti.min(min_id, u)
            xlo, ylo, zlo = ti.min(xlo,x), ti.min(ylo,y), ti.min(zlo,z)
            xhi, yhi, zhi = ti.max(xhi,x), ti.max(yhi,y), ti.max(zhi,z)
        b[node, 0], b[node, 1], b[node, 2] = xlo, ylo, zlo
        b[node, 3], b[node, 4], b[node, 5] = xhi, yhi, zhi
        meta[node, 2] = min_id
        if node < leaves:
            span, axis = xhi-xlo, 0
            if yhi-ylo > span:
                span, axis = yhi-ylo, 1
            if zhi-zlo > span:
                axis = 2
            mid = (start+stop)//2
            used_heap = _partition(p, ids, start, stop, mid, axis, limit)
            meta[0, 0] = meta[0, 0] + used_heap
            meta[node, 3] = axis
            b[node, 6] = p[ids[mid], axis]
            meta[node*2, 0], meta[node*2, 1] = start, mid
            meta[node*2+1, 0], meta[node*2+1, 1] = mid, stop
    for i in range(p.shape[0]):
        u = ids[i]
        for axis in ti.static(range(3)):
            packed[i, axis] = p[u, axis]


def allocate(n, leaf):
    if n < 1 or type(leaf) is not int or leaf < 1:
        raise ValueError("empty point cloud or invalid leaf width")
    leaves = min(1 << ((n-1)//leaf).bit_length(),1 << (n.bit_length()-1))
    return KdTree(np.empty((n,3),np.float64), np.empty(n,np.int32),
                  np.zeros((2*leaves,7),np.float64), np.zeros((2*leaves,4),np.int32), leaves)


def build(points, leaf=16, limit=48):
    points = rows3(points, "points")
    tree = allocate(len(points), leaf)
    build_kernel(points, tree.orig_id, tree.bounds, tree.meta, tree.xyz, tree.leaves, limit)
    ti.sync()
    return tree


def knn(points, queries, k=16, leaf=16):
    return query(build(points, leaf), queries, k)
