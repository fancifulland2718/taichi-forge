"""Signed Euclidean distances and optional closest surface witnesses in local coordinates."""

import taichi_forge as _ti


@_ti.func
def _unit(v):
    n = _ti.math.vec3(1.0, 0.0, 0.0)
    if v.norm_sqr() > 0.0:
        n = v.normalized()
    return n


@_ti.func
def _result(p, phi, n, valid):
    point = p
    if valid:
        point = p - phi * n
    return _ti.Struct(valid=valid, distance=phi, point=point, normal=n)


@_ti.func
def sdf_sphere(p, radius):
    return _ti.select(radius > 0, p.norm() - radius, _ti.math.inf)


@_ti.func
def surface_sphere(p, radius):
    return _result(p, sdf_sphere(p, radius), _unit(p), radius > 0)


@_ti.func
def _radial(p, h):
    return p - _ti.math.vec3(0.0, 0.0, _ti.math.clamp(p.z, -h, h))


@_ti.func
def sdf_capsule(p, radius, half_length):
    """The endpoints of the axis are at z = +/- half_length."""
    return _ti.select(half_length >= 0, sdf_sphere(_radial(p, half_length), radius), _ti.math.inf)


@_ti.func
def surface_capsule(p, radius, half_length):
    return _result(
        p, sdf_capsule(p, radius, half_length), _unit(_radial(p, half_length)), radius > 0 and half_length >= 0
    )


@_ti.func
def _orthant(delta):
    return _ti.max(delta, 0.0).norm() + _ti.min(delta.max(), 0.0)


@_ti.func
def sdf_box(p, half_extents):
    """Euclidean outside the box, negative clearance inside."""
    return _ti.select(half_extents.min() > 0, _orthant(_ti.abs(p) - half_extents), _ti.math.inf)


@_ti.func
def surface_box(p, half_extents):
    q = _ti.abs(p) - half_extents
    n = _ti.math.vec3(1, 0, 0)
    if q.max() > 0:
        n = _unit(_ti.max(q, 0.0))
    elif q.y > q.x and q.y >= q.z:
        n = _ti.math.vec3(0, 1, 0)
    elif q.z > q.x and q.z > q.y:
        n = _ti.math.vec3(0, 0, 1)
    return _result(p, sdf_box(p, half_extents), _ti.select(p < 0, -n, n), half_extents.min() > 0)


@_ti.func
def sdf_cylinder(p, radius, half_length):
    """Closed cylinder with planar caps at z = +/- half_length."""
    delta = _ti.math.vec2(p.xy.norm() - radius, _ti.abs(p.z) - half_length)
    return _ti.select(radius > 0 and half_length > 0, _orthant(delta), _ti.math.inf)


@_ti.func
def surface_cylinder(p, radius, half_length):
    radial = _ti.math.vec3(p.x, p.y, 0.0)
    x, y = radial.norm() - radius, _ti.abs(p.z) - half_length
    n = _unit(radial)
    cap = _ti.math.vec3(0.0, 0.0, _ti.select(p.z < 0, -1.0, 1.0))
    if x > 0 and y > 0:
        n = _unit(x * n + y * cap)
    elif y > x:
        n = cap
    return _result(p, sdf_cylinder(p, radius, half_length), n, radius > 0 and half_length > 0)
