"""Forge exact queries. Kernels consume C-contiguous arrays directly on CPU."""
import numpy as np
import taichi_forge as ti
from .tree import rows3, build

F64 = ti.types.ndarray(dtype=ti.f64, ndim=2)
I32 = ti.types.ndarray(dtype=ti.i32, ndim=2)
ORD = ti.types.ndarray(dtype=ti.i32, ndim=1)
I64 = ti.types.ndarray(dtype=ti.i64, ndim=2)


@ti.func
def _begin(d: ti.template(), idx: ti.template(), q, k: ti.template()):
    for t in range(k):
        d[q, t] = ti.f64(1.e300)
        idx[q, t] = ti.i64(2147483647)


@ti.func
def _try_insert(d: ti.template(), idx: ti.template(), q, k: ti.template(), d2, point):
    # Sentinel values are displaced by the first k visits. Equal distances
    # are ordered by the original point id, independent of tree shape.
    p = ti.i64(point)
    if d2 < d[q, k-1] or (d2 == d[q, k-1] and p < idx[q, k-1]):
        t = k - 1
        while t > 0:
            if d2 > d[q, t-1] or (d2 == d[q, t-1] and p >= idx[q, t-1]):
                break
            d[q, t] = d[q, t-1]
            idx[q, t] = idx[q, t-1]
            t -= 1
        d[q, t] = d2
        idx[q, t] = p


@ti.func
def _sq(p: ti.template(), j, x, y, z):
    a = x - p[j, 0]
    b = y - p[j, 1]
    c = z - p[j, 2]
    return a*a + b*b + c*c


@ti.kernel
def scan_kernel(p: F64, qs: F64, k: ti.template(), d: F64, idx: I64):
    for q in range(qs.shape[0]):
        x, y, z = qs[q, 0], qs[q, 1], qs[q, 2]
        _begin(d, idx, q, k)
        for j in range(p.shape[0]):
            d2 = _sq(p, j, x, y, z)
            _try_insert(d, idx, q, k, d2, j)
        for t in range(k):
            d[q, t] = ti.sqrt(d[q, t])


@ti.func
def _bound(b: ti.template(), node, x, y, z):
    a = ti.max(0., b[node, 0]-x, x-b[node, 3])
    c = ti.max(0., b[node, 1]-y, y-b[node, 4])
    e = ti.max(0., b[node, 2]-z, z-b[node, 5])
    return a*a + c*c + e*e


@ti.kernel
def kd_kernel(p: F64, orig: ORD, b: F64, meta: I32, leaves: ti.i32,
              qs: F64, k: ti.template(), d: F64, idx: I64):
    for q in range(qs.shape[0]):
        x, y, z = qs[q, 0], qs[q, 1], qs[q, 2]
        _begin(d, idx, q, k)
        node = 1
        pending = 0
        # Heap numbering stores the path. One extra bit per depth records
        # whether the sibling is pending. Only descend into admissible boxes.
        while node > 0:
            lower = _bound(b, node, x, y, z)
            admissible = lower < d[q, k-1] or (lower == d[q, k-1] and meta[node, 2] < idx[q, k-1])
            if admissible and node < leaves:
                axis = meta[node, 3]
                pos = ti.select(axis == 0, x, ti.select(axis == 1, y, z))
                node = node*2 + ti.cast(pos >= b[node, 6], ti.i32)
                pending = 2*pending + 1
            else:
                if admissible:
                    for j in range(meta[node, 0], meta[node, 1]):
                        d2 = _sq(p, j, x, y, z)
                        _try_insert(d, idx, q, k, d2, orig[j])
                while node > 1 and pending & 1 == 0:
                    node = node >> 1
                    pending = pending >> 1
                if node == 1:
                    node = 0
                else:
                    node = node ^ 1
                    pending -= 1
        for t in range(k):
            d[q, t] = ti.sqrt(d[q, t])


def allocate(n, nq, k):
    if not 1 <= k <= n or type(k) is not int:
        raise ValueError("expected 1 <= k <= number of points")
    return np.empty((nq, k), np.float64), np.empty((nq, k), np.int64)


def scan(points, queries, k=16):
    p, qs = rows3(points, "points"), rows3(queries, "queries")
    out = allocate(len(p), len(qs), k)
    if len(qs):
        scan_kernel(p, qs, k, *out)
        ti.sync()
    return out


def query(tree, queries, k=16):
    qs = rows3(queries, "queries")
    out = allocate(len(tree.xyz), len(qs), k)
    if len(qs):
        kd_kernel(tree.xyz, tree.orig_id, tree.bounds, tree.meta, tree.leaves, qs, k, *out)
        ti.sync()
    return out


def knn(points, queries, k=16, leaf=16):
    return query(build(points, leaf=leaf), queries, k)
