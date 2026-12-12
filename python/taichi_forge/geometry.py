"""Portable geometry. Topology preparation happens in Python scope."""

from copy import copy as _copy
from functools import cached_property as _cached_property

import numpy as _np

import taichi_forge as _ti
from taichi_forge.lang.mesh import Mesh

__all__ = ["Mesh", "closest_point_triangle"]


def _field(values):
    """Upload one dense scalar/vector table. Connectivity is always i32."""
    if _ti.lang.impl.inside_kernel():
        raise _ti.TaichiSyntaxError("Prepare the requested mesh table in Python scope before launching the kernel")
    array = _np.ascontiguousarray(values, dtype=_np.int32)
    if array.ndim == 1:
        result = _ti.field(_ti.i32, shape=len(array))
    else:
        result = _ti.Vector.field(array.shape[1], _ti.i32, shape=len(array))
    result.from_numpy(array)
    return result


def _positions(values, count=None):
    if isinstance(values, (_ti.Field, _ti.Ndarray)):
        vector = isinstance(values, _ti.VectorNdarray) or (isinstance(values, _ti.MatrixField) and values.ndim == 1)
        if not vector or values.n != 3 or values.dtype != _ti.f32 or len(values.shape) != 1:
            raise TypeError("expected a rank-one Field or Ndarray of vec3f")
        values._check_runtime()
        if isinstance(values, _ti.Field) and any(values.snode.ptr.offset):
            raise ValueError("position Fields must be zero-based")
        if values.shape[0] == 0 or (count is not None and values.shape[0] != count):
            raise ValueError("vertex count does not match topology")
        return values

    array = _np.asarray(values, dtype=_np.float32)
    if array.ndim != 2 or array.shape[1] != 3 or not len(array):
        raise ValueError("expected nonempty positions with shape (n, 3)")
    if count is not None and len(array) != count:
        raise ValueError("vertex count does not match topology")
    result = _ti.Vector.field(3, _ti.f32, shape=len(array))
    result.from_numpy(_np.ascontiguousarray(array))
    return result


@_ti.data_oriented
class _Topology:
    def __init__(self, count, elements, vertex_map):
        indices = _np.asarray(elements)
        if indices.ndim != 2 or indices.shape[1] not in (3, 4) or not len(indices):
            raise ValueError("expected nonempty triangles (m, 3) or tetrahedra (m, 4)")
        if indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= count:
            raise ValueError("connectivity must contain integer vertex IDs in [0, n)")
        self.count = count
        self.elements = _np.array(indices, dtype=_np.int32, copy=True)
        if vertex_map is None:
            self.mapping = None
        else:
            mapping = _np.asarray(vertex_map)
            if mapping.dtype.kind not in "iu" or not _np.array_equal(_np.sort(mapping), _np.arange(count)):
                raise ValueError("vertex_map must be a permutation of [0, n)")
            self.mapping = _np.array(mapping, dtype=_np.int32, copy=True)

        # Primary connectivity is immediately usable as mesh.cells[i] in a
        # kernel. Only derived tables require explicit Python preparation.
        self._cells = _field(self.elements) if self.elements.shape[1] == 4 else None
        self._mapped = self.mapping is not None
        if self._mapped and self._cells is not None:
            self._map = self.vertex_map

    @_ti.func
    def cell_indices(self, i):
        ids = self.cells[i]
        if _ti.static(self._mapped):
            for k in _ti.static(range(4)):
                ids[k] = self._map[ids[k]]
        return ids

    @property
    def cells(self):
        if self._cells is None:
            raise ValueError("a triangle mesh has no tetrahedra")
        return self._cells

    @_cached_property
    def vertex_map(self):
        return _field(_np.arange(self.count) if self.mapping is None else self.mapping)

    @_cached_property
    def vertex_cells(self):
        # Stable counting order within each vertex row, including isolated vertices.
        corners = self.elements.ravel()
        counts = _np.bincount(corners, minlength=self.count)
        offsets = _np.r_[0, counts.cumsum()]
        incident = _np.argsort(corners, kind="stable") // self.elements.shape[1]
        return _field(offsets), _field(incident)

    @_cached_property
    def _tet_faces(self):
        # Induced boundary of an oriented simplex. Group by unordered logical
        # triples, never by storage rows or (possibly coincident) coordinates.
        if self.elements.shape[1] != 4:
            raise ValueError("boundary triangles require tetrahedra")
        local = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]
        oriented = self.elements[:, local].reshape(-1, 3)
        _, first, counts = _np.unique(_np.sort(oriented, axis=1), axis=0, return_index=True, return_counts=True)
        if _np.any(counts > 2):
            raise ValueError("non-manifold face with more than two incident cells")
        return oriented[first], first // 4, counts

    @_cached_property
    def faces(self):
        if self.elements.shape[1] == 3:
            n = len(self.elements)
            return _Surface(self, self.elements, _np.arange(n), _np.full(n, -1))
        vertices, cells, _ = self._tet_faces
        return _Surface(self, vertices, _np.arange(len(vertices)), cells)

    @_cached_property
    def boundary(self):
        vertices, cells, counts = self._tet_faces
        ids = _np.flatnonzero(counts == 1)
        if not len(ids):
            raise ValueError("tetrahedra have no boundary triangles")
        return _Surface(self, vertices[ids], ids, cells[ids])


@_ti.func
def _segment(p, a, b, dtype: _ti.template()):
    # Two incident triangles can traverse their common edge in opposite
    # directions. Use identical arithmetic for the point in either winding.
    flip = a.x > b.x or (a.x == b.x and (a.y > b.y or (a.y == b.y and a.z > b.z)))
    start, end = _ti.select(flip, b, a), _ti.select(flip, a, b)
    ab = end - start
    length2 = ab.dot(ab)
    t = _ti.cast(0.0, dtype)
    if length2 > 0.0:
        t = _ti.max(0.0, _ti.min(1.0, (p - start).dot(ab) / length2))
    point = _ti.select(t == 1.0, end, start + t * ab)
    return point, _ti.select(flip, t, 1.0 - t), _ti.select(flip, 1.0 - t, t)


@_ti.func
def _edges(p, a, b, c, dtype: _ti.template() = _ti.f32):
    # Original winding fixes the result for non-unique degenerate weights.
    point, u, v = _segment(p, a, b, dtype)
    weights = _ti.Vector([u, v, 0.0])
    best = (p - point).norm_sqr()
    q, v, w = _segment(p, b, c, dtype)
    d2 = (p - q).norm_sqr()
    if d2 < best:
        best, point = d2, q
        weights = _ti.Vector([0.0, v, w])
    q, w, u = _segment(p, c, a, dtype)
    if (p - q).norm_sqr() < best:
        point = q
        weights = _ti.Vector([u, 0.0, w])
    return point, weights


@_ti.func
def _split(x):
    # Retain twelve significant bits. Products of two high parts are exact.
    high = _ti.Vector([0.0, 0.0, 0.0])
    for k in _ti.static(range(3)):
        high[k] = _ti.bit_cast(_ti.bit_cast(x[k], _ti.i32) & -4096, _ti.f32)
    return high, x - high


@_ti.func
def _split_difference(a, origin, delta):
    # Subtract the quantized coordinates in parts. Splitting only the
    # already rounded delta loses bits on rotated or translated inputs.
    h, _ = _split(delta)
    ah, al = _split(a)
    oh, ol = _split(origin)
    coarse = (ah - oh) - h
    for k in _ti.static(range(3)):
        coarse[k] = _ti.bit_cast(_ti.bit_cast(coarse[k], _ti.i32) & -2, _ti.f32)
    return h, coarse + (al - ol)


@_ti.func
def _cross_parts(a, da, b, db):
    major = a.cross(b)
    minor = a.cross(db) + da.cross(b) + da.cross(db)
    # A bit boundary keeps fast-math from folding the correction back
    # into the large products. Discard at most one ULP of the correction.
    for k in _ti.static(range(3)):
        minor[k] = _ti.bit_cast(_ti.bit_cast(minor[k], _ti.i32) & -2, _ti.f32)
    return major + minor


@_ti.func
def closest_point_triangle(p, a, b, c):
    """Closest point, weights in input order and squared distance (vec3f).

    Rotate the origin opposite a longest edge to minimize the product
    of incident edge lengths in the cross product. Project directly in
    the interior so tangential reconstruction error cannot inflate a gap.
    Zero computed area falls back to AB, BC, CA (first wins exact ties).
    """
    q, _risk = _project_triangle(p, a, b, c, False)
    return q


@_ti.func
def _project_triangle(p, a, b, c, filtered: _ti.template()):
    x, y, z = (b - c).norm_sqr(), (a - c).norm_sqr(), (a - b).norm_sqr()
    origin, left, right = a, b, c
    pivot = 0
    if y > x and y >= z:
        origin, left, right = b, c, a
        pivot = 1
    elif z > x and z > y:
        origin, left, right = c, a, b
        pivot = 2
    e, f, r = left - origin, right - origin, p - origin
    n = e.cross(f)
    area2 = n.dot(n)
    # The altitude relative to the longest side controls cancellation.
    # Keep the ordinary path free of split products.
    longest = _ti.max(x, y, z)
    hard = area2 < (longest * (1.0 / 256.0)) ** 2
    v, w = 0.0, 0.0
    risk = hard or area2 == 0.0
    if hard and not _ti.static(filtered):
        eh, el = _split_difference(left, origin, e)
        fh, fl = _split_difference(right, origin, f)
        rh, rl = _split_difference(p, origin, r)
        n = _cross_parts(eh, el, fh, fl)
        area2 = n.dot(n)
        if area2 > 0.0:
            v = _cross_parts(rh, rl, fh, fl).dot(n) / area2
            w = _cross_parts(eh, el, rh, rl).dot(n) / area2
    weights = _ti.Vector([0.0, 0.0, 0.0])
    point = origin
    inside = False
    if not hard and area2 > 0.0:
        # Remove the component along the longer basis vector before
        # resolving the coefficient of the shorter one.
        if e.norm_sqr() < f.norm_sqr():
            w = e.cross(r).dot(n) / area2
            v = (r - w * f).cross(f).dot(n) / area2
        else:
            v = r.cross(f).dot(n) / area2
            w = e.cross(r - v * e).dot(n) / area2
    if area2 > 0.0:
        u = 1.0 - v - w
        if _ti.static(filtered):
            # Test before the fallback to closed segments loses the side.
            risk = risk or _ti.abs(_ti.min(u, v, w)) <= 4e-6
        if u >= 0.0 and v >= 0.0 and w >= 0.0:
            weights = _ti.Vector([u, v, w])
            if pivot == 1:
                weights = weights.zxy
            elif pivot == 2:
                weights = weights.yzx
            residual = r
            if hard:
                residual = r - v * e - w * f
            point = p - n * (residual.dot(n) / area2)
            inside = True
    if not inside:
        point, weights = _edges(p, a, b, c)
    # Keep the rounded point inside its exact vertex bounds, including
    # projections on a coordinate plane and rounded segment endpoints.
    lo, hi = _ti.min(a, b, c), _ti.max(a, b, c)
    point = _ti.min(hi, _ti.max(lo, point))
    return _ti.Struct(point=point, weights=weights, distance_squared=(p - point).norm_sqr()), risk


@_ti.func
def _project64(p, a, b, c):
    q, x, y, z = _ti.cast(p, _ti.f64), _ti.cast(a, _ti.f64), _ti.cast(b, _ti.f64), _ti.cast(c, _ti.f64)
    e, f, r = y - x, z - x, q - x
    n = e.cross(f)
    area = n.dot(n)
    gap, weights = _ti.Vector.zero(_ti.f64, 3), _ti.Vector.zero(_ti.f64, 3)
    inside = False
    if area > 0.0:
        v, w = r.cross(f).dot(n) / area, e.cross(r).dot(n) / area
        if v >= 0.0 and w >= 0.0 and v + w <= 1.0:
            weights = _ti.Vector([1.0 - v - w, v, w])
            gap = n * (n.dot(r) / area)
            inside = True
    if not inside:
        point, weights = _edges(q, x, y, z, _ti.f64)
        gap = q - point
    return weights, gap, gap.dot(gap)


@_ti.func
def _empty_hit(radius, mixed: _ti.template() = False):
    if _ti.static(mixed):
        bound = _ti.cast(_ti.math.inf, _ti.f64)
        if radius >= 0.0:
            bound = _ti.cast(radius, _ti.f64) ** 2
        zero = _ti.Vector([0.0, 0.0, 0.0])
        return _ti.Struct(index=-1, face=-1, point=zero, weights=zero, distance_squared=bound, resolved=True)
    limit = _ti.math.inf
    if radius >= 0.0:
        limit = radius * radius
    zero = _ti.Vector([0.0, 0.0, 0.0])
    return _ti.Struct(index=-1, face=-1, point=zero, weights=zero, distance_squared=limit)


@_ti.func
def _finish_hit(hit):
    if hit.index < 0:
        hit.distance_squared = _ti.math.inf
    return _ti.Struct(
        index=hit.index,
        face=hit.face,
        point=hit.point,
        weights=hit.weights,
        distance_squared=_ti.cast(hit.distance_squared, _ti.f32),
    )


@_ti.func
def _ray_hit(t_max):
    return _ti.Struct(
        index=-1,
        face=-1,
        t=_ti.cast(t_max, _ti.f32),
        resolved=False,
        front_facing=False,
        weights=_ti.Vector([0.0, 0.0, 0.0]),
    )


@_ti.func
def _finish_ray(hit):
    if hit.index < 0:
        hit.t = _ti.math.inf
    # Do not expose the traversal's refinement state on the public hit.
    return _ti.Struct(
        index=hit.index,
        face=hit.face,
        t=hit.t,
        front_facing=hit.front_facing,
        weights=hit.weights,
    )


@_ti.func
def _ray_depth(num, den):
    # Positive denominator. Normalize using integers, then emit the 23
    # fraction bits. Keep the side of the rounded value for closed tests.
    t, side = 0.0, 0
    if num != 0:
        r = _ti.abs(num)
        exp = 127
        while r < den:
            r *= 2
            exp -= 1
        while r >= 2 * den:
            den *= 2
            exp += 1
        r -= den
        bits = 0
        k = 0
        while k < 23:
            r *= 2
            bits *= 2
            if r >= den:
                r -= den
                bits += 1
            k += 1
        if r != 0:
            side = 1
            if 2 * r > den or (2 * r == den and (bits & 1) != 0):
                bits += 1
                side = -1
        t = _ti.bit_cast((exp << 23) + bits, _ti.f32)
        if num < 0:
            t, side = -t, -side
    return t, side


@_ti.func
def _lattice_ray(o, d, a, b, c, lo, hi):
    # Change units by an exact power of two. Never snap geometry.
    # Coordinates and direction < 2^13, origin < 2^28. Edge differences
    # < 2^14, offsets < 2^29, hence every determinant < 6 * 2^57.
    peak = _ti.max(_ti.abs(a), _ti.abs(b), _ti.abs(c), _ti.abs(o), _ti.abs(d)).max()
    exp = _ti.bit_cast(peak, _ti.i32) >> 23
    scale = _ti.bit_cast((266 - _ti.max(28, _ti.min(240, exp))) << 23, _ti.f32)
    a, b, c, d, o = a * scale, b * scale, c * scale, d * scale, o * (scale * 32768.0)
    ia, ib, ic, idr, io = (
        _ti.cast(a, _ti.i32),
        _ti.cast(b, _ti.i32),
        _ti.cast(c, _ti.i32),
        _ti.cast(d, _ti.i32),
        _ti.cast(o, _ti.i32),
    )
    fits = (
        exp >= 28
        and exp <= 240
        and (ia == a).all()
        and (ib == b).all()
        and (ic == c).all()
        and (idr == d).all()
        and (io == o).all()
    )
    ok, front, t = False, False, 0.0
    weights = _ti.Vector([0.0, 0.0, 0.0])
    if fits:
        e, f, r, v = (
            _ti.cast(ib - ia, _ti.i64),
            _ti.cast(ic - ia, _ti.i64),
            _ti.cast(io - ia * 32768, _ti.i64),
            _ti.cast(-idr, _ti.i64),
        )
        n = e.cross(f)
        det = n.dot(v) * 32768
        front = det > 0
        if det != 0:
            sign = _ti.select(front, 1, -1)
            det = det * sign
            u = e.cross(r).dot(v) * sign
            w = r.cross(f).dot(v) * sign
            if u >= 0 and w >= 0 and u + w <= det:
                t, side = _ray_depth(n.dot(r) * sign, det)
                ok = (lo < t or (lo == t and side >= 0)) and (t < hi or (hi == t and side <= 0))
                weights = _ti.cast(_ti.Vector([det - u - w, w, u]), _ti.f32) / _ti.cast(det, _ti.f32)
    return fits, ok, t, weights, front


def _integer_rays():
    if _ti.cfg.arch == _ti.vulkan:
        return bool(_ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"))
    return _ti.lang.misc.is_extension_supported(_ti.cfg.arch, _ti.extension.data64)


def _double_rays():
    if _ti.cfg.arch == _ti.vulkan:
        return bool(_ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"))
    return _ti.lang.misc.is_extension_supported(_ti.cfg.arch, _ti.extension.data64)


def _ray_policy(mode="r4", *, i64=True, f64=True):
    """Resolve once at specialization. Masks can only disable native arithmetic."""
    if mode not in ("r4", "mixed", "full"):
        raise ValueError("unknown ray precision")
    fp = mode != "r4" and f64 and _double_rays()
    force = fp and mode == "full"
    return int(i64 and not force and _integer_rays()) | (2 if fp else 0) | (4 if force else 0)


@_ti.func
def _triple(a, b, c):
    # A small determinant need not be zero. Split in powers of 2^15.
    # For lossless digits each coefficient is a sum of <= 18 signed
    # products of three 15-bit integers, hence exact in binary64.
    value = a.cross(b).dot(c)
    peak = _ti.max(_ti.abs(a), _ti.abs(b), _ti.abs(c)).max()
    if _ti.abs(value) <= 2.0e-14 * peak * peak * peak and peak > 0.0:
        exp = _ti.bit_cast(_ti.cast(peak, _ti.f32), _ti.i32) >> 23
        if 20 <= exp and exp <= 240:
            scale = _ti.cast(_ti.bit_cast((267 - exp) << 23, _ti.f32), _ti.f64)
            base = _ti.cast(32768.0, _ti.f64)
            x, y, z = a * scale, b * scale, c * scale
            h, k, m = _ti.floor(x), _ti.floor(y), _ti.floor(z)
            u, v, w = (x - h) * base, (y - k) * base, (z - m) * base
            if (u == _ti.floor(u)).all() and (v == _ti.floor(v)).all() and (w == _ti.floor(w)).all():
                hh = h.cross(k)
                hl = h.cross(v) + u.cross(k)
                ll = u.cross(v)
                # Integer barriers prevent reassociation across digits.
                # Cancellation to zero requires each prefix to fit exactly.
                first = _ti.floor(hh.dot(m) * base + (hh.dot(w) + hl.dot(m)))
                second = _ti.floor(first * base + (hl.dot(w) + ll.dot(m)))
                unit = scale * base
                value = (second * base + ll.dot(w)) / (unit * unit * unit)
    return value


@_ti.func
def _wide_ray(o, d, a, b, c, lo, hi):
    # Promote before every subtraction, including the shared-edge tests.
    va, vb, vc = _ti.cast(a, _ti.f64), _ti.cast(b, _ti.f64), _ti.cast(c, _ti.f64)
    p, v = _ti.cast(o, _ti.f64), _ti.cast(d, _ti.f64)
    ra, rb, rc = va - p, vb - p, vc - p
    e, f = vb - va, vc - va
    values = _ti.Vector.zero(_ti.f64, 7)
    j = 0
    while j < 7:
        x, y, z = e, f, v
        if j == 1:
            x, y = rb, rc
        elif j == 2:
            x, y = rc, ra
        elif j == 3:
            x, y = ra, rb
        elif j == 4:
            z = ra - _ti.cast(lo, _ti.f64) * v
        elif j == 5:
            z = ra - _ti.cast(hi, _ti.f64) * v
        elif j == 6:
            # The denominator and numerator must use the same cancellation
            # handling, including when zero is interior to the interval.
            z = ra
        values[j] = _triple(x, y, z)
        j += 1
    den = values[0]
    front = den < 0.0
    sign = _ti.select(front, -1.0, 1.0)
    edges = _ti.Vector([values[1], values[2], values[3]])
    valid = (
        den != 0.0 and lo <= hi and (sign * edges).min() >= 0.0 and sign * values[4] >= 0.0 and sign * values[5] <= 0.0
    )
    t = 0.0
    weights = _ti.Vector([0.0, 0.0, 0.0])
    if valid:
        weights = _ti.cast(edges / den, _ti.f32)
        t = _ti.cast(values[6] / den, _ti.f32)
        if values[4] == 0.0:
            t = _ti.cast(lo, _ti.f32)
        elif values[5] == 0.0:
            t = _ti.cast(hi, _ti.f32)
        valid = (_ti.bit_cast(t, _ti.i32) & 0x7F800000) != 0x7F800000 and lo <= t and t <= hi
    return valid, t, weights, front


@_ti.func
def _ray_dispatch(o, direction, va, vb, vc, lo, hi, policy: _ti.template()):
    # Shear in the dominant direction. Keep the original coordinates for
    # uncertain edge, parallel and endpoint tests only.
    e, f, d = vb - va, vc - va, direction
    normal = e.cross(f)
    facing = normal.dot(d)
    error_scale = 4e-6 * _ti.abs(e).max() * _ti.abs(f).max()
    uncertain = _ti.abs(facing) <= error_scale * _ti.abs(d).max()
    a, b, c = va - o, vb - o, vc - o
    if _ti.abs(d.x) > _ti.abs(d.z) and _ti.abs(d.x) >= _ti.abs(d.y):
        a, b, c, d, normal = a.yzx, b.yzx, c.yzx, d.yzx, normal.yzx
    elif _ti.abs(d.y) > _ti.abs(d.z):
        a, b, c, d, normal = a.zxy, b.zxy, c.zxy, d.zxy, normal.zxy
    valid, front = False, False
    t = 0.0
    weights = _ti.Vector([0.0, 0.0, 0.0])
    if d.z != 0.0 and facing != 0.0:
        z = _ti.Vector([a.z, b.z, c.z])
        x = _ti.Vector([a.x, b.x, c.x]) - (d.x / d.z) * z
        y = _ti.Vector([a.y, b.y, c.y]) - (d.y / d.z) * z
        edges = x.cross(y)
        edge_scale = _ti.abs(x).max() * _ti.abs(y).max()
        if _ti.abs(edges).min() < edge_scale * (1.0 / 4096.0):
            xh, xl = _split(x)
            yh, yl = _split(y)
            edges = _cross_parts(xh, xl, yh, yl)
        det = edges.sum()
        if _ti.static(policy & 2):
            # Include projected zeros and cancellation in the shear even
            # when the tentative f32 test would have rejected this face.
            spread = _ti.max(_ti.abs(a), _ti.abs(b), _ti.abs(c))
            sx = spread.x + _ti.abs(d.x / d.z) * spread.z
            sy = spread.y + _ti.abs(d.y / d.z) * spread.z
            uncertain = uncertain or det == 0.0 or _ti.abs(edges).min() <= 4.0e-6 * sx * sy
        else:
            uncertain = uncertain or _ti.abs(edges).min() <= 4.0e-6 * edge_scale
        if det != 0.0 and (edges.min() >= 0.0 or edges.max() <= 0.0):
            weights = edges / det
            # Fixed plane anchor for reversed winding and cyclic orders.
            anchor = _ti.select(a.z <= b.z, a, b)
            anchor = _ti.select(c.z < anchor.z, c, anchor)
            t = normal.dot(anchor) / facing
            if z.min() == z.max():
                t = z[0] / d.z
            front = facing < 0.0
            # Test the plane residual before division. Grazing incidence
            # magnifies even small errors in the numerator.
            margin = error_scale * (_ti.abs(anchor).max() + _ti.abs(t * d.z))
            uncertain = uncertain or _ti.min(_ti.abs(lo - t), _ti.abs(hi - t)) * _ti.abs(facing) <= margin
            valid = lo <= t and t <= hi
    refined = False
    if _ti.static(policy & 4):
        uncertain = True
    if _ti.static(policy & 1):
        if uncertain:
            refined, ok, depth, w, side = _lattice_ray(o, direction, va, vb, vc, lo, hi)
            if refined:
                valid, t, weights, front = ok, depth, w, side
    if _ti.static(policy & 2):
        if uncertain and not refined:
            valid, t, weights, front = _wide_ray(o, direction, va, vb, vc, lo, hi)
    return valid, t, weights, front, uncertain, refined


@_ti.func
def _ray_test(o, direction, va, vb, vc, lo, hi):
    return _ray_dispatch(o, direction, va, vb, vc, lo, hi, _ti.static(_ray_policy()))


@_ti.func
def _ray_triangle(o, d, a, b, c, lo, hi):
    valid, t, weights, front, _, _ = _ray_test(o, d, a, b, c, lo, hi)
    return valid, t, weights, front


@_ti.data_oriented
class _Surface:
    """Compact face table. Query indices are local, face IDs refer to all faces."""

    def __init__(self, topology, vertices, source_face, source_cell):
        self.count = len(vertices)
        self._vertex_count = topology.count
        self.vertices = _field(vertices)
        self.source_face = _field(source_face)
        self._policy = _ray_policy()
        self._contact64 = False
        self.source_cell = _field(source_cell)
        self._mapped = topology.mapping is not None
        self._map = topology.vertex_map if self._mapped else None

    @_ti.func
    def indices(self, i):
        """Return the three physical storage rows in winding order."""
        ids = self.vertices[i]
        if _ti.static(self._mapped):
            for k in _ti.static(range(3)):
                ids[k] = self._map[ids[k]]
        return ids

    def _with_ray_precision(self, mode, *, i64=True, f64=True):
        """Experimental static specialization sharing connectivity, maps and attributes."""
        view = _copy(self)
        view._policy = _ray_policy(mode, i64=i64, f64=f64)
        return view

    def _with_contact_precision(self, *, f64=True):
        """Opt in to filtered closest-point decisions without changing the result type."""
        view = _copy(self)
        view._contact64 = bool(f64 and _double_rays())
        return view

    def build_bvh(self, positions):
        """Build and fit one mutable index. Refit after changing positions."""
        return _BVH(self, positions)

    @_ti.func
    def _support(self, ids, w):
        # Canonical ID pair for a segment or a repeated ID for a vertex.
        return _ti.Vector([_ti.select(w > 0, ids, self._vertex_count).min(), _ti.select(w > 0, ids, -1).max()])

    @_ti.func
    def _consider_mixed(self, p, positions: _ti.template(), i, hit, count: _ti.template() = False):
        ids = self.indices(i)
        q, risk = _project_triangle(p, positions[ids[0]], positions[ids[1]], positions[ids[2]], True)
        d2 = q.distance_squared
        best = _ti.cast(hit.distance_squared, _ti.f32)
        # Local f32 gap uncertainty includes rounding the point in world
        # coordinates. This only schedules work, never relaxes the radius.
        # First-order sensitivity of squared distance is componentwise.
        # Tangential coordinates should not dominate an almost normal gap.
        gap32 = p - q.point
        scale = _ti.abs(gap32).dot(_ti.abs(p))
        close = _ti.abs(d2 - best) <= 1e-6 * (d2 + scale + 1e-6 * p.norm_sqr())
        shared = False
        if close and not risk and not hit.resolved and q.weights.min() == 0.0 and hit.weights.min() == 0.0:
            # Both candidates projected onto the same closed feature.
            # Canonical segment arithmetic already gives the same point.
            if (hit.point == q.point).all():
                shared = (self._support(ids, q.weights) == self._support(self.indices(hit.index), hit.weights)).all()
        wide = risk or (close and not shared)
        dist = hit.distance_squared
        source = self.source_face[i]
        wins = d2 < best or (shared and source < hit.face)
        # Resolve a provisional incumbent too, using one copy of the slow
        # path. Retain the unrounded squared gap until the query returns.
        if wide:
            incumbent = not hit.resolved
            while True:
                j = _ti.select(incumbent, hit.index, i)
                rows = self.indices(j)
                w, gap, value = _project64(p, positions[rows[0]], positions[rows[1]], positions[rows[2]])
                point = _ti.cast(_ti.cast(p, _ti.f64) - gap, _ti.f32)
                weights = _ti.cast(w, _ti.f32)
                if _ti.static(count):
                    hit.wide += 1
                if incumbent:
                    hit.point, hit.weights, hit.distance_squared = point, weights, value
                    hit.resolved = True
                    incumbent = False
                else:
                    q.point, q.weights, dist = point, weights, value
                    break
            wins = dist < hit.distance_squared or (
                dist == hit.distance_squared and (hit.index < 0 or source < hit.face)
            )
        elif wins:
            dist = _ti.cast(d2, _ti.f64)
        if wins:
            hit.index, hit.face, hit.resolved = i, source, wide
            hit.point, hit.weights, hit.distance_squared = q.point, q.weights, dist
        return hit

    @_ti.func
    def _consider(self, p, positions: _ti.template(), i, hit):
        if _ti.static(self._contact64):
            return self._consider_mixed(p, positions, i, hit)
        ids = self.indices(i)
        q = closest_point_triangle(p, positions[ids[0]], positions[ids[1]], positions[ids[2]])
        d2, source = q.distance_squared, self.source_face[i]
        if d2 < hit.distance_squared or (d2 == hit.distance_squared and (hit.index < 0 or source < hit.face)):
            hit.index, hit.face = i, source
            hit.point, hit.weights = q.point, q.weights
            hit.distance_squared = d2
        return hit

    @_ti.func
    def closest_point(self, p, positions: _ti.template(), max_distance=-1.0):
        """Scan sequentially per query. A nonnegative radius is inclusive."""
        hit = _empty_hit(max_distance, _ti.static(self._contact64))
        i = 0
        while i < self.count:
            hit = self._consider(p, positions, i, hit)
            i += 1
        return _finish_hit(hit)

    @_ti.func
    def _tie_depth(self, o, d, positions: _ti.template(), i, fallback, lo, hi):
        ids = self.indices(i)
        a, b, c = (
            _ti.cast(positions[ids[0]], _ti.f64),
            _ti.cast(positions[ids[1]], _ti.f64),
            _ti.cast(positions[ids[2]], _ti.f64),
        )
        n = (b - a).cross(c - a)
        den = n.dot(_ti.cast(d, _ti.f64))
        depth = fallback
        if den != 0.0:
            refined = _ti.cast(n.dot(a - _ti.cast(o, _ti.f64)) / den, _ti.f32)
            if lo <= refined and refined <= hi:
                depth = refined
        return depth

    @_ti.func
    def _ray_candidate(self, o, d, positions: _ti.template(), i, lo, hi, hit):
        ids = self.indices(i)
        valid, t, w, front, resolved, _integer = _ray_dispatch(
            o,
            d,
            positions[ids[0]],
            positions[ids[1]],
            positions[ids[2]],
            lo,
            hi,
            _ti.static(self._policy),
        )
        source = self.source_face[i]
        if _ti.static(self._policy & 2):
            # Opposite winding can perturb a fast depth by a few ulps.
            # Compare the same rounded f32 representation for both finalists.
            if valid and hit.index >= 0 and _ti.abs(t - hit.t) <= 8.0e-6 * _ti.max(_ti.abs(t), _ti.abs(hit.t)):
                # A plain plane quotient can undo an exact endpoint or an
                # integer decision. Only provisional depths need refinement.
                if not resolved:
                    t = self._tie_depth(o, d, positions, i, t, lo, hi)
                    resolved = True
                if not hit.resolved:
                    hit.t = self._tie_depth(o, d, positions, hit.index, hit.t, lo, hi)
                    hit.resolved = True
        if valid and (hit.index < 0 or t < hit.t or (t == hit.t and source < hit.face)):
            hit.index, hit.face, hit.t = i, source, t
            hit.weights, hit.front_facing = w, front
            if _ti.static(self._policy & 2):
                hit.resolved = resolved
        return hit

    @_ti.func
    def ray_cast(self, origin, direction, positions: _ti.template(), t_min, t_max):
        """Nearest double-sided hit on origin + t * direction in [t_min,t_max]."""
        hit = _ray_hit(t_max)
        i = 0
        while i < self.count:
            hit = self._ray_candidate(origin, direction, positions, i, t_min, t_max, hit)
            i += 1
        return _finish_ray(hit)

    @_ti.func
    def occluded(self, origin, direction, positions: _ti.template(), t_min, t_max):
        """Whether any opaque face intersects the closed segment, either winding."""
        i = 0
        hit = _ray_hit(t_max)
        while i < self.count and hit.index < 0:
            hit = self._ray_candidate(origin, direction, positions, i, t_min, t_max, hit)
            i += 1
        return hit.index >= 0

    @_ti.func
    def interpolate(self, hit, values: _ti.template()):
        """Gather a scalar or vector vertex attribute using the hit's weights."""
        ids = self.indices(hit.index)
        w = hit.weights
        return w[0] * values[ids[0]] + w[1] * values[ids[1]] + w[2] * values[ids[2]]

    @_ti.func
    def scatter_add(self, hit, value, output: _ti.template()):
        """Accumulate the transpose of interpolation into caller-owned storage."""
        ids = self.indices(hit.index)
        for k in _ti.static(range(3)):
            output[ids[k]] += hit.weights[k] * value


def _morton_order(centers):
    """Stable 30-bit Morton sort. Equal keys keep the surface table order."""
    low = centers.min(axis=0)
    # Keep the three axes in the same units. Scaling each axis to fill
    # the cube tears apart neighbours on a shallow, wrinkled surface.
    span = (centers.max(axis=0) - low).max()
    coords = ((centers - low) * (1023 / (span or 1))).astype(_np.uint32)
    x = (coords | (coords << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    x = (x | (x << 2)) & 0x09249249
    keys = x[:, 0] | (x[:, 1] << 1) | (x[:, 2] << 2)
    return _np.argsort(keys, kind="stable").astype(_np.int32)


@_ti.data_oriented
class _BVH:
    """Complete binary heap. Nodes [1,n) are branches, [n,2n) are leaves.

    There is one mutable set of bounds. Always submit refit(x) before
    querying another binding or after a write to x, even at the same address.
    """

    def __init__(self, surface, positions):
        self.surface = surface
        self._n = surface.count
        self.depth = (self._n - 1).bit_length()
        # Both the heap index and the pending-sibling mask fit signed i32.
        if self.depth > 30:
            raise ValueError("BVH exceeds the 30-level i32 traversal limit")
        self._validate(positions)
        self._order = _ti.field(_ti.i32, shape=self._n)
        self._lo = _ti.Vector.field(3, _ti.f32, shape=2 * self._n)
        self._hi = _ti.Vector.field(3, _ti.f32, shape=2 * self._n)
        self.rebuild(positions)

    def _validate(self, positions):
        if not isinstance(positions, (_ti.Field, _ti.Ndarray)):
            raise TypeError("BVH requires device positions, e.g. mesh.positions")
        _positions(positions, self.surface._vertex_count)

    def rebuild(self, positions, *, method="host"):
        """Reorder leaves in place using host sorting or a native device sort."""
        self._validate(positions)
        if method == "device":
            self._rebuild_device(positions)
            return
        if method != "host":
            raise ValueError("BVH rebuild method must be 'host' or 'device'")
        ids = self.surface.vertices.to_numpy()
        if self.surface._mapped:
            ids = self.surface._map.to_numpy()[ids]
        centers = positions.to_numpy()[ids].mean(axis=1, dtype=_np.float64)
        order = _morton_order(centers)
        # The deepest leaves occur first in a left-to-right traversal.
        self._order.from_numpy(_np.roll(order, (1 << self.depth) - self._n))
        self.refit(positions)

    def _rebuild_device(self, positions):
        methods = {
            _ti.cpu: "cpu_native",
            _ti.cuda: "cuda_device",
            _ti.vulkan: "vulkan_native_radix_u32",
        }
        if _ti.cfg.arch not in methods:
            raise RuntimeError("device BVH rebuild requires a native CPU, CUDA or Vulkan sort")
        if not hasattr(self, "_sort_workspace"):
            self._keys = _ti.field(_ti.u32, shape=self._n)
            self._rows = _ti.field(_ti.i32, shape=self._n)
            self._sort_workspace = _ti.algorithms.SortWorkspace(max_items=self._n)
        # The old order is always a permutation. Fit it first to obtain
        # the current spatial extent without a host bounds reduction.
        self.refit(positions)
        if isinstance(positions, _ti.Ndarray):
            self._encode_array(positions)
        else:
            self._encode_field(positions)
        _ti.algorithms.sort(
            self._keys,
            self._rows,
            method=methods[_ti.cfg.arch],
            workspace=self._sort_workspace,
        )
        self._install_order()
        self.refit(positions)

    @_ti.kernel
    def _encode_array(self, positions: _ti.types.ndarray(_ti.types.vector(3, _ti.f32), 1)):
        self._encode(positions)

    @_ti.kernel
    def _encode_field(self, positions: _ti.template()):
        self._encode(positions)

    @_ti.func
    def _encode(self, positions: _ti.template()):
        for i in range(self._n):
            ids = self.surface.indices(i)
            center = (positions[ids[0]] + positions[ids[1]] + positions[ids[2]]) / 3.0
            span = (self._hi[1] - self._lo[1]).max()
            coords = (center - self._lo[1]) * (1023.0 / _ti.max(span, 1e-30))
            x = _ti.cast(_ti.min(1023.0, _ti.max(0.0, coords)), _ti.i32)
            x = (x | (x << 16)) & 0x030000FF
            x = (x | (x << 8)) & 0x0300F00F
            x = (x | (x << 4)) & 0x030C30C3
            x = (x | (x << 2)) & 0x09249249
            self._keys[i] = _ti.cast(x[0] | (x[1] << 1) | (x[2] << 2), _ti.u32)
            self._rows[i] = i

    @_ti.kernel
    def _install_order(self):
        for i in range(self._n):
            self._order[(i + (1 << self.depth) - self._n) % self._n] = self._rows[i]

    def append_refit(self, builder, positions):
        """Append refit after the last position writer and before any query.

        Pass a graph vec3f Ndarray argument shared with the query kernels,
        or a fixed vec3f Field. The tree must outlive the compiled graph.
        """
        if isinstance(positions, _ti.Field):
            self._validate(positions)

            @_ti.kernel
            def fit_field():
                self._fit(positions)

            builder.dispatch(fit_field)
        else:
            builder.dispatch(self._fit_array, positions)

    def refit(self, positions):
        """Submit a full device refit. No position readback or identity cache."""
        self._validate(positions)
        if isinstance(positions, _ti.Ndarray):
            self._fit_array(positions)
        else:
            self._fit_field(positions)

    @_cached_property
    def _fit_array(self):
        # A closure gives JIT and Graph the same one-argument kernel.
        @_ti.kernel
        def fit(positions: _ti.types.ndarray(_ti.types.vector(3, _ti.f32), 1)):
            self._fit(positions)

        return fit

    @_ti.kernel
    def _fit_field(self, positions: _ti.template()):
        self._fit(positions)

    @_ti.func
    def _fit(self, positions: _ti.template()):
        for i in range(self._n):
            ids = self.surface.indices(self._order[i])
            a, b, c = positions[ids[0]], positions[ids[1]], positions[ids[2]]
            self._lo[i + self._n] = _ti.min(a, b, c)
            self._hi[i + self._n] = _ti.max(a, b, c)
        # Separate outer loops give a device-wide dependency between levels.
        for level in _ti.static(range(self.depth)):
            for i in range(
                1 << (self.depth - 1 - level),
                _ti.static(min(self._n, 1 << (self.depth - level))),
            ):
                self._lo[i] = _ti.min(self._lo[2 * i], self._lo[2 * i + 1])
                self._hi[i] = _ti.max(self._hi[2 * i], self._hi[2 * i + 1])

    @_ti.func
    def _lower(self, node, p):
        d = _ti.max(self._lo[node] - p, p - self._hi[node], 0.0)
        # The primitive clamps its rounded point to this box. Round the
        # pruning bound down to accommodate contraction of the three squares.
        return d.norm_sqr() * (1.0 - 8.0 * 1.1920928955078125e-7)

    @_ti.func
    def _bound(self, node, p, d, t_min, ray: _ti.template()):
        if _ti.static(not ray):
            return self._lower(node, p)
        low, high = self._lo[node], self._hi[node]
        near, far = _ti.cast(t_min, _ti.f32), _ti.math.inf
        valid = True
        for k in _ti.static(range(3)):
            if d[k] == 0.0:
                if p[k] < low[k] or p[k] > high[k]:
                    valid = False
            else:
                a, b = (low[k] - p[k]) / d[k], (high[k] - p[k]) / d[k]
                enter, leave = _ti.min(a, b), _ti.max(a, b)
                # Expand only traversal bounds. Triangle acceptance always
                # checks the caller's original closed interval.
                near = _ti.max(near, enter - _ti.abs(enter) * 1e-6)
                far = _ti.min(far, leave + _ti.abs(leave) * 1e-6)
        return _ti.select(valid and near <= far, near, _ti.math.inf)

    @_ti.func
    def ray_cast(self, origin, direction, positions: _ti.template(), t_min, t_max):
        """Use the current refit to find the smallest accepted ray parameter."""
        hit = _ray_hit(t_max)
        hit = self._walk(origin, positions, hit, True, direction, t_min)
        return _finish_ray(hit)

    @_ti.func
    def closest_point(self, p, positions: _ti.template(), max_distance=-1.0):
        """Query positions used in the last refit. Same contract as the scan."""
        hit = _empty_hit(max_distance, _ti.static(self.surface._contact64))
        hit = self._walk(p, positions, hit, False, p, 0.0)
        return _finish_hit(hit)

    @_ti.func
    def occluded(self, origin, direction, positions: _ti.template(), t_min, t_max):
        """Test opaque visibility using the current refit. Stop at the first blocker."""
        hit = self._walk(origin, positions, _ray_hit(t_max), True, direction, t_min, True)
        return hit.index >= 0

    @_ti.func
    def _walk(
        self,
        p,
        positions: _ti.template(),
        hit,
        ray: _ti.template(),
        d,
        t_min,
        any_hit: _ti.template() = False,
        count: _ti.template() = False,
    ):
        best, t_max = 0.0, 0.0
        if _ti.static(ray):
            best = hit.t
            t_max = hit.t
        else:
            best = _ti.cast(hit.distance_squared, _ti.f32)
        nodes, leaves = 0, 0
        node, pending = 1, 0
        while node > 0:
            if _ti.static(count):
                nodes += 1
            ascend = True
            if node < self._n:
                left, right = node * 2, node * 2 + 1
                dl, dr = self._bound(left, p, d, t_min, ray), self._bound(right, p, d, t_min, ray)
                if _ti.min(dl, dr) <= best:
                    # One bit per descent says whether to try the sibling
                    # on return. Its index is recovered from the heap.
                    pending = pending * 2 + _ti.cast(_ti.max(dl, dr) <= best, _ti.i32)
                    node = _ti.select(dl <= dr, left, right)
                    ascend = False
            else:
                i = self._order[node - self._n]
                if _ti.static(count):
                    leaves += 1
                if _ti.static(ray):
                    hit = self.surface._ray_candidate(p, d, positions, i, t_min, t_max, hit)
                    if _ti.static(any_hit):
                        if hit.index >= 0:
                            break
                    best = hit.t
                    if _ti.static(self.surface._policy & 2):
                        if hit.index >= 0 and not hit.resolved:
                            # Keep potential tie finalists reachable. The
                            # actual segment passed to each leaf is unchanged.
                            best = _ti.min(t_max, best + 8.0e-6 * _ti.abs(best))
                else:
                    hit = self.surface._consider(p, positions, i, hit)
                    best = _ti.cast(hit.distance_squared, _ti.f32)
            if ascend:
                while node > 1:
                    if pending & 1:
                        pending -= 1
                        node = node ^ 1
                        # A nearer sibling may have tightened the bound.
                        if self._bound(node, p, d, t_min, ray) <= best:
                            break
                    node = node >> 1
                    pending = pending >> 1
                if node == 1:
                    node = 0
        if _ti.static(count):
            return hit, nodes, leaves
        return hit


@_ti.kernel
def _copy_connectivity(model: _ti.template(), order: _ti.template(), out: _ti.types.ndarray(_ti.i32, 2)):
    # MeshTaichi owns patch offsets, ghosts and l2g. Never reshape patch-local
    # relation buffers as a global table, even for fixed-arity relations.
    if _ti.static(order == 3):
        for cell in model.cells:
            for j in _ti.static(range(4)):
                out[cell.id, j] = cell.verts[j].id
    else:
        for face in model.faces:
            for j in _ti.static(range(3)):
                out[face.id, j] = face.verts[j].id
