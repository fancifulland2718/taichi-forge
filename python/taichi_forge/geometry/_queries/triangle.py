import taichi_forge as _ti

from .._core.capabilities import has_f64, has_i64, use_f64_projection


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
    minor = a.cross(db) + da.cross(b)
    # Finish cancellation of first-order terms before adding the much
    # smaller low-low product, even under shader reassociation.
    for k in _ti.static(range(3)):
        minor[k] = _ti.bit_cast(_ti.bit_cast(minor[k], _ti.i32) & -2, _ti.f32)
    minor += da.cross(db)
    # A bit boundary keeps fast-math from folding the correction back
    # into the large products. Discard at most one ULP of the correction.
    for k in _ti.static(range(3)):
        minor[k] = _ti.bit_cast(_ti.bit_cast(minor[k], _ti.i32) & -2, _ti.f32)
    return major + minor


@_ti.func
def triangle_plane_coordinates(p, a, b, c):
    """Orthogonal projection onto the unbounded plane of an ordered f32 triangle.

    Return signed barycentric weights, residual p-projection and the unnormalized
    normal. The caller owns containment, conditioning and distance tolerances.
    For zero computed area or nonfinite arithmetic, valid is false. Ignore the
    other fields in that case. No closest-edge fallback or clamping.
    """
    ab, ac, r = b - a, c - a, p - a
    normal = ab.cross(ac)
    area2 = normal.norm_sqr()
    weights = _ti.math.vec3(0.0)
    residual = _ti.math.vec3(0.0)
    valid = 0.0 < area2 < _ti.math.inf
    if valid:
        u = r.cross(ac).dot(normal) / area2
        v = ab.cross(r).dot(normal) / area2
        weights = _ti.math.vec3(1.0 - u - v, u, v)
        residual = r - u * ab - v * ac
        valid = (abs(weights) < _ti.math.inf).all() and (abs(residual) < _ti.math.inf).all()
    return _ti.Struct(valid=valid, weights=weights, residual=residual, normal=normal)


@_ti.func
def closest_point_triangle(p, a, b, c, precision: _ti.template() = "f32"):
    """Point, input-order weights, residual delta and squared distance.

    Select f32 (default) or native f64 at compile time. The interior
    residual is computed directly along the normal. In the f32 path:

    Rotate the origin opposite a longest edge to minimize the product
    of incident edge lengths in the cross product. Project directly in
    the interior so tangential reconstruction error cannot inflate a gap.
    Zero computed area falls back to AB, BC, CA (first wins exact ties).
    """
    if _ti.static(use_f64_projection(precision)):
        return _project64(p, a, b, c, with_point=True)
    else:
        x = _ti.cast(p, _ti.f32)
        q, _risk = _project_triangle(
            x, _ti.cast(a, _ti.f32), _ti.cast(b, _ti.f32), _ti.cast(c, _ti.f32), False
        )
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
    delta = _ti.math.vec3(0.0)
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
            if _ti.static(filtered):
                point = p - n * (residual.dot(n) / area2)
            else:
                # Scale before the dot product and keep the gap separate
                # from the rounded world-space witness.
                normal = n / abs(n).max()
                delta = normal * (residual.dot(normal) / normal.norm_sqr())
                point = p - delta
            inside = True
    if not inside:
        point, weights = _edges(p, a, b, c)
    # Keep the rounded point inside its exact vertex bounds, including
    # projections on a coordinate plane and rounded segment endpoints.
    lo, hi = _ti.min(a, b, c), _ti.max(a, b, c)
    point = _ti.min(hi, _ti.max(lo, point))
    if _ti.static(filtered):
        return _ti.Struct(point=point, weights=weights, distance_squared=(p - point).norm_sqr()), risk
    else:
        if not inside:
            delta = p - point
        return _ti.Struct(point=point, weights=weights, delta=delta, distance_squared=delta.norm_sqr()), risk


@_ti.func
def _project64(p, a, b, c, with_point: _ti.template() = False):
    q, x, y, z = _ti.cast(p, _ti.f64), _ti.cast(a, _ti.f64), _ti.cast(b, _ti.f64), _ti.cast(c, _ti.f64)
    e, f, r = y - x, z - x, q - x
    n = e.cross(f)
    area = n.dot(n)
    gap, weights = _ti.Vector.zero(_ti.f64, 3), _ti.Vector.zero(_ti.f64, 3)
    point = _ti.Vector.zero(_ti.f64, 3)
    inside = False
    if area > 0.0:
        v, w = r.cross(f).dot(n) / area, e.cross(r).dot(n) / area
        if v >= 0.0 and w >= 0.0 and v + w <= 1.0:
            weights = _ti.Vector([1.0 - v - w, v, w])
            gap = n * (n.dot(r) / area)
            if _ti.static(with_point):
                # Avoid cancellation in q - gap when q is far from the plane.
                point = x + v * e + w * f
            inside = True
    if not inside:
        point, weights = _edges(q, x, y, z, _ti.f64)
        gap = q - point
    if _ti.static(with_point):
        return _ti.Struct(point=point, delta=gap, weights=weights, distance_squared=gap.dot(gap))
    else:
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


def _ray_policy(mode="r4", *, i64=True, f64=True):
    """Resolve once at specialization. Masks can only disable native arithmetic."""
    if mode not in ("r4", "mixed", "full"):
        raise ValueError("unknown ray precision")
    fp = mode != "r4" and f64 and has_f64()
    force = fp and mode == "full"
    return int(i64 and not force and has_i64()) | (2 if fp else 0) | (4 if force else 0)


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
