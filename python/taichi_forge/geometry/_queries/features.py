"""Local-space closest features. Both segment parameters use closed endpoints."""

import taichi_forge as _ti

from .._core.capabilities import use_f64_projection
from .triangle import _segment, closest_point_triangle


@_ti.func
def closest_point_segment(p, a, b, precision: _ti.template() = "f32"):
    """Project onto closed AB in f32 or native f64. A collapsed segment selects t=0."""
    if _ti.static(use_f64_projection(precision)):
        return _segment_projection(p, a, b, _ti.f64)
    else:
        return _segment_projection(p, a, b, _ti.f32)


@_ti.func
def _segment_projection(p, a, b, real: _ti.template()):
    q = _ti.cast(p, real)
    point, _, t = _segment(q, _ti.cast(a, real), _ti.cast(b, real), real)
    delta = q - point
    return _ti.Struct(point=point, t=t, delta=delta, distance_squared=delta.norm_sqr())


@_ti.func
def closest_segments(a, b, c, d):
    """Witnesses on AB and CD. Use the midpoint of a parallel overlap."""
    u, v, r = b - a, d - c, c - a
    x, y = u.dot(u), v.dot(v)
    n = u.cross(v)
    area = n.dot(n)
    s, t = 0.0, 0.0
    if x > 0 and y > 0:
        # A contracted product difference can leave a roundoff-sized cross
        # even for identical directions (sin(angle) <= 2**-23).
        resolved = area > (2.0**-46) * x * y
        if not resolved:
            # A small angle need not imply cancellation. Resolve the crossing
            # if the component products are at most 64 times the cross in norm.
            terms = abs(u.yzx * v.zxy) + abs(u.zxy * v.yzx)
            resolved = area > (2.0**-12) * terms.norm_sqr()
        if resolved:
            s = r.cross(v).dot(n) / area
            t = r.cross(u).dot(n) / area
            if not (0 <= s and s <= 1 and 0 <= t and t <= 1):
                # Clamp the first line parameter, then project onto CD.
                # If t reaches an endpoint its projection fixes the final s.
                # Comparing edge distances loses small differences under a common gap.
                s = _ti.math.clamp(s, 0.0, 1.0)
                t = _ti.math.clamp((s * u - r).dot(v) / y, 0.0, 1.0)
                s = _ti.math.clamp((r + t * v).dot(u) / x, 0.0, 1.0)
        else:
            start, end = u.dot(r) / x, u.dot(d - a) / x
            lo, hi = _ti.max(0.0, _ti.min(start, end)), _ti.min(1.0, _ti.max(start, end))
            # For a disjoint pair clamping selects the nearest end of AB.
            s = _ti.math.clamp((lo + hi) * 0.5, 0.0, 1.0)
            t = _ti.math.clamp((s * u - r).dot(v) / y, 0.0, 1.0)
    elif x > 0:
        s = _ti.math.clamp(u.dot(r) / x, 0.0, 1.0)
    elif y > 0:
        t = _ti.math.clamp(-v.dot(r) / y, 0.0, 1.0)
    first, second = a + s * u, c + t * v
    return _ti.Struct(first=first, second=second, s=s, t=t, distance_squared=(first - second).norm_sqr())


@_ti.func
def closest_segment_box(a, b, half_extents):
    """Segment vs closed solid AABB centered at zero. Return the representative midpoint."""
    h = segment_box_interval(a, b, half_extents)
    return _ti.Struct(first=h.first, second=h.second, t=h.t, distance_squared=h.distance_squared)


@_ti.func
def segment_box_interval(a, b, half_extents):
    """Return the minimizing [lower, upper] on AB and its midpoint witnesses.

    The solid box is centered at zero with nonnegative half extents.
    A zero gap does not measure penetration depth.
    """
    u = b - a
    left = 0.0
    best, t = _ti.math.inf, 0.0
    lower, upper = 0.0, 0.0
    # At most six slab crossings. A while loop keeps this recurrence serial
    # even when the function is called at kernel root.
    while left < 1.0:
        right = 1.0
        for k in _ti.static(range(3)):
            if u[k] != 0.0:
                for sign in _ti.static((-1, 1)):
                    cut = (sign * half_extents[k] - a[k]) / u[k]
                    if left < cut and cut < right:
                        right = cut
        middle = 0.5 * (left + right)
        p = a + middle * u
        active = _ti.select(_ti.abs(p) > half_extents, u, 0.0)
        den = active.dot(active)
        trial = middle
        if den > 0:
            target = _ti.math.clamp(p, -half_extents, half_extents)
            trial = _ti.math.clamp(active.dot(target - a) / den, left, right)
        q = a + trial * u
        value = (q - _ti.math.clamp(q, -half_extents, half_extents)).norm_sqr()
        if value < best or (value == best and den == 0.0):
            best, t = value, trial
            lower, upper = trial, trial
            if den == 0.0:
                lower, upper = left, right
        left = right
    first = a + t * u
    second = _ti.math.clamp(first, -half_extents, half_extents)
    return _ti.Struct(first=first, second=second, t=t, lower=lower, upper=upper, distance_squared=(first - second).norm_sqr())


@_ti.func
def triangle_sphere(a, b, c, radius):
    """Signed gap with the sphere at zero. Normal points in the triangle's separating direction."""
    h = closest_point_triangle(_ti.math.vec3(0.0), a, b, c)
    length = _ti.sqrt(h.distance_squared)
    normal = (b - a).cross(c - a)
    if length > 0:
        normal = h.point / length
    elif normal.norm_sqr() > 0:
        normal = normal.normalized()
    else:
        normal = _ti.math.vec3(1, 0, 0)
    return _ti.Struct(
        valid=radius > 0, gap=length - radius, first=h.point, second=radius * normal, weights=h.weights, normal=normal
    )


@_ti.func
def triangle_box(a, b, c, half_extents):
    """Signed gap between a triangle and a solid local box. Check valid before use."""
    # The Minkowski difference is a polytope. Its facet normals come
    # from either face set or a pair of edges. For overlap, translate
    # the triangle by the shortest separating vector before finding witnesses.
    depth = _ti.math.inf
    normal = _ti.math.vec3(0.0)
    basis = _ti.Matrix.identity(_ti.f32, 3)
    edges = _ti.Matrix.rows([b - a, c - b, a - c])
    j = 0
    while j < 13:
        axis = (b - a).cross(c - a)
        if j < 3:
            axis = basis[j, :]
        elif j < 12:
            axis = edges[j // 3 - 1, :].cross(basis[j % 3, :])
        if axis.norm_sqr() > 0:
            axis = axis.normalized()
            radius = _ti.abs(axis).dot(half_extents)
            x, y, z = axis.dot(a), axis.dot(b), axis.dot(c)
            plus, minus = radius - _ti.min(x, y, z), radius + _ti.max(x, y, z)
            if _ti.min(plus, minus) < depth:
                depth = _ti.min(plus, minus)
                normal = _ti.select(plus <= minus, axis, -axis)
        j += 1
    shift = _ti.max(0.0, depth) * normal
    verts = _ti.Matrix.rows([a + shift, b + shift, c + shift])
    weights, second = _ti.math.vec3(0.0), _ti.math.vec3(0.0)
    best = _ti.math.inf
    j = 0
    while j < 11:
        # Edge vs solid box covers vertex-face and edge-edge features.
        # The remaining unique minimum is a box corner vs triangle interior.
        if j < 3:
            k = (j + 1) % 3
            edge = closest_segment_box(verts[j, :], verts[k, :], half_extents)
            if edge.distance_squared < best:
                best, second = edge.distance_squared, edge.second
                weights = (1.0 - edge.t) * basis[j, :] + edge.t * basis[k, :]
        else:
            corner = half_extents
            for k in _ti.static(range(3)):
                if ((j - 3) >> k) & 1:
                    corner[k] = -corner[k]
            h = closest_point_triangle(corner, verts[0, :], verts[1, :], verts[2, :])
            if h.distance_squared < best:
                best, second, weights = h.distance_squared, corner, h.weights
        j += 1
    first = weights[0] * a + weights[1] * b + weights[2] * c
    gap = -depth
    valid = half_extents.min() > 0
    if depth < 0:
        gap = (first - second).norm()
        valid = valid and gap > 0
        if gap > 0:
            normal = (first - second) / gap
    else:
        scale = _ti.max(_ti.abs(a), _ti.abs(b), _ti.abs(c), half_extents).max()
        valid = valid and _ti.sqrt(best) <= 8e-6 * scale
    return _ti.Struct(valid=valid, gap=gap, normal=normal, first=first, second=second, weights=weights)
