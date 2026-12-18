"""Local, double-sided surface roots. Directions need not have unit length."""

import taichi_forge as _ti
from .._core.compensated import _finish_f32, _split
from .shapes import _unit


@_ti.func
def _slabs(o, d, lo, hi, pad: _ti.template()):
    a, b = -_ti.math.inf, _ti.math.inf
    na, nb = _ti.math.vec3(0.0), _ti.math.vec3(0.0)
    valid = (lo <= hi).all() and (d != 0).any()
    for j in _ti.static(range(3)):
        if d[j] == 0:
            if o[j] < lo[j] or o[j] > hi[j]:
                valid = False
        else:
            sign = _ti.select(d[j] > 0, 1.0, -1.0)
            x = (lo[j] - o[j]) / d[j]
            y = (hi[j] - o[j]) / d[j]
            left, right = _ti.min(x, y), _ti.max(x, y)
            if _ti.static(pad):
                # Outward allowance for subtraction and division (normal f32).
                left -= _ti.abs(left) * 8.0e-7
                right += _ti.abs(right) * 8.0e-7
            if left > a:
                a = left
                na = _ti.math.vec3(0.0)
                na[j] = -sign
            if right < b:
                b = right
                nb = _ti.math.vec3(0.0)
                nb[j] = sign
    return valid and a <= b, a, b, na, nb


@_ti.func
def ray_aabb_interval(o, d, lower, upper, t_min, t_max):
    """Conservative solid overlap for broad phase. Do not use the padded bounds as surface roots."""
    ok, a, b, _, _nb = _slabs(o, d, lower, upper, True)
    a, b = _ti.max(a, t_min), _ti.min(b, t_max)
    return _ti.Struct(valid=ok and a <= b, t_min=a, t_max=b)


@_ti.func
def ray_aabb_interval_inv(o, inverse, parallel, lower, upper, t_min, t_max):
    """Closed, unpadded slab interval for many boxes along one prepared ray.

    Supply finite reciprocal directions, using any finite placeholder on
    axes marked parallel by the caller. An all-parallel query is a point
    containment test. Inverted boxes and inverted query windows are empty.
    The returned interval is meaningful only on a hit. Use ray_aabb_interval
    when conservative broad-phase padding is required.
    """
    u = (lower - o) * inverse
    v = (upper - o) * inverse
    a = _ti.max(t_min, _ti.select(parallel, t_min, _ti.min(u, v)).max())
    b = _ti.min(t_max, _ti.select(parallel, t_max, _ti.max(u, v)).min())
    outside = (o < lower) | (o > upper)
    ok = (lower <= upper).all() and a <= b and not ((parallel != 0) & outside).any()
    return _ti.Struct(valid=ok, t_min=a, t_max=b)


@_ti.func
def _hit(valid, t, n):
    return _ti.Struct(valid=valid, t=_ti.select(valid, t, _ti.math.inf), normal=_ti.select(valid, n, 0.0))


@_ti.func
def ray_box(o, d, half_extents, t_min, t_max):
    """First box surface in a closed interval. A ray lying in a face can start on it."""
    ok, a, b, na, nb = _slabs(o, d, -half_extents, half_extents, False)
    t, n = a, na
    if t < t_min:
        t, n = b, nb
        if t_min <= b:
            for j in _ti.static(range(3)):
                if d[j] == 0 and _ti.abs(o[j]) == half_extents[j]:
                    t = t_min
                    n = _ti.math.vec3(0.0)
                    n[j] = _ti.select(o[j] > 0, 1.0, -1.0)
    return _hit(ok and half_extents.min() > 0 and t_min <= t and t <= t_max, t, n)


@_ti.func
def _surface_offset(o, r):
    # Snap all four components to the same binary grid. Near the surface
    # the leading squares and their sum fit exactly in the f32 significand.
    step = _ti.bit_cast(_ti.bit_cast(_ti.f32(r), _ti.i32) & -8388608, _ti.f32) * (2.0**-10)
    v = _ti.Vector([o[0], o[1], o[2], r])
    high = _ti.round(v / step) * step
    low = v - high
    major = high.xyz.dot(high.xyz) - high.w * high.w
    mixed = high.xyz.dot(low.xyz) - high.w * low.w
    minor = low.xyz.dot(low.xyz) - low.w * low.w
    # Keep reassociation from rebuilding dot(o, o) - r*r. The coarse
    # term already has a zero low bit. The second cut costs at most one ULP.
    major = _ti.bit_cast(_ti.bit_cast(major, _ti.i32) & -2, _ti.f32)
    linear = _ti.bit_cast(_ti.bit_cast(major + 2 * mixed, _ti.i32) & -2, _ti.f32)
    return linear + minor


@_ti.func
def _near_tangent_det(o, d, r):
    # Keep r*d and o cross d in two parts through the subtraction of
    # their squared lengths. Rounding either vector first loses the sign.
    r = _ti.f32(r)
    oh, ol = _split(o)
    dh, dl = _split(d)
    rh = _ti.bit_cast(_ti.bit_cast(r, _ti.i32) & -4096, _ti.f32)
    x, dx = dh * rh, dh * (r - rh) + dl * r
    p, q = oh.yzx * dh.zxy, -oh.zxy * dh.yzx
    dy = oh.cross(dl) + ol.cross(dh)
    for k in _ti.static(range(3)):
        x[k] = _finish_f32(x[k])
        dy[k] = _finish_f32(dy[k])
    dy += ol.cross(dl)
    peak = _ti.abs(d).max() * r
    step = _ti.bit_cast(_ti.bit_cast(peak, _ti.i32) & -8388608, _ti.f32) * (2.0 ** -10)
    a = _ti.round((x + dx) / step) * step
    b = _ti.round((p + q + dy) / step) * step
    u = (x - a) + dx
    # Subtract the grid value from the larger high product first so
    # an unrelated small product cannot be swallowed by that sum.
    left = _ti.abs(p) >= _ti.abs(q)
    v = _ti.select(left, p, q) - b
    for k in _ti.static(range(3)):
        v[k] = _finish_f32(v[k])
    v += _ti.select(left, q, p)
    for k in _ti.static(range(3)):
        v[k] = _finish_f32(v[k])
    v += dy
    major = _finish_f32(a.dot(a) - b.dot(b))
    linear = _finish_f32(major + 2 * (a.dot(u) - b.dot(v)))
    return linear + (u.dot(u) - v.dot(v))


@_ti.func
def _roots(o, d, r, source: _ti.template() = None, axes: _ti.template() = None):
    # a*t^2 + 2*b*t + c. Compute the discriminant from the
    # perpendicular offset and recover the smaller magnitude root by product.
    a, b, c = d.dot(d), o.dot(d), o.dot(o) - r * r
    radial, cross2 = a * r * r, o.cross(d).norm_sqr()
    det = radial - cross2
    if _ti.static(o.element_type() == _ti.f32 and d.element_type() == _ti.f32):
        # A well-conditioned discriminant does not imply an accurate c.
        if abs(c) <= (2.0**-8) * (r * r):
            if _ti.static(axes is None):
                c = _surface_offset(o, r)
            else:
                # Use the original coordinates before division by the axes.
                scale = axes.x
                c = _surface_offset(source * (scale / axes), scale) / (scale * scale)
        # Near tangency the cross-product error grows with the distance
        # along the ray. The filter only selects a compensated evaluation.
        bound = radial + cross2 + abs(b * r) * abs(d).max()
        if abs(det) <= 1.5e-6 * bound and radial > 0.0:
            det = _near_tangent_det(o, d, r)
    return _ti.math.stable.quadratic(a, b, c, det)


@_ti.func
def _round_hit(o, d, r, t_min, t_max, source: _ti.template() = None, axes: _ti.template() = None):
    a, b = _roots(o, d, r, source, axes)
    t = _ti.select(a < t_min, b, a)
    valid = r > 0 and t_min <= t and t <= t_max and t < _ti.math.inf
    n = _ti.math.vec3(0.0)
    if valid:
        n = _unit(o + t * d)
    return _hit(valid, t, n)


@_ti.func
def ray_sphere(o, d, radius, t_min, t_max):
    return _round_hit(o, d, radius, t_min, t_max)


@_ti.func
def ray_ellipsoid(o, d, radii, t_min, t_max):
    """Positive semi-axes. Transform the normal by the inverse transpose."""
    valid = radii.min() > 0
    axes = _ti.select(valid, radii, 1.0)
    h = _round_hit(o / axes, d / axes, 1.0, t_min, t_max, o, axes)
    return _hit(valid and h.valid, h.t, _unit(h.normal / axes))


@_ti.func
def _axial(o, d, r, h, t_min, t_max, rounded: _ti.template()):
    u, v = _ti.math.vec3(o.x, o.y, 0.0), _ti.math.vec3(d.x, d.y, 0.0)
    a, b = _roots(u, v, r)
    t = _ti.math.inf
    normal = _ti.math.vec3(0.0)
    for j in _ti.static(range(2)):
        root = [a, b][j]
        if t_min <= root and root <= t_max and root < t and _ti.abs(o.z + root * d.z) <= h:
            t = root
            normal = u + t * v
    # A side generator or a line in a planar cap can have a continuum of roots.
    p = o + t_min * d
    if v.norm_sqr() == 0 and u.norm_sqr() == r * r and _ti.abs(p.z) <= h and t_min <= t_max:
        t, normal = t_min, u
    if _ti.static(rounded):
        for sign in _ti.static((-1, 1)):
            w = o - _ti.math.vec3(0.0, 0.0, sign * h)
            x, y = _roots(w, d, r)
            for j in _ti.static(range(2)):
                root = [x, y][j]
                if t_min <= root and root <= t_max and root < t and sign * (w.z + root * d.z) >= 0:
                    t = root
                    normal = w + t * d
    else:
        for sign in _ti.static((-1, 1)):
            z = sign * h
            if d.z != 0:
                root = (z - o.z) / d.z
                if t_min <= root and root <= t_max and root < t and (u + root * v).norm_sqr() <= r * r:
                    t = root
                    normal = _ti.math.vec3(0.0, 0.0, sign)
            elif o.z == z and p.xy.norm_sqr() <= r * r and t_min <= t_max:
                t = t_min
                normal = _ti.math.vec3(0.0, 0.0, sign)
    valid = (d != 0).any() and t < _ti.math.inf and r > 0 and h >= 0
    if _ti.static(not rounded):
        valid = valid and h > 0
    return _hit(valid, t, _unit(normal))


@_ti.func
def ray_cylinder(o, d, radius, half_length, t_min, t_max):
    return _axial(o, d, radius, half_length, t_min, t_max, False)


@_ti.func
def ray_capsule(o, d, radius, half_length, t_min, t_max):
    return _axial(o, d, radius, half_length, t_min, t_max, True)
