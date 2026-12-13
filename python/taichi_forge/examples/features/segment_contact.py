"""Closest witnesses on two closed segments, using device f64 on f32 input."""

import taichi_forge as ti
from taichi_forge.examples.features.linear_contact import _ordinary
from taichi_forge.geometry._queries import _segment


@ti.func
def _corners(p, q, r, s):
    # Difference of two segments. The first parameter varies fastest.
    a, b, c, d = [ti.cast([p, q, r, s][i], ti.f64) for i in ti.static(range(4))]
    return a - c, b - c, a - d, b - d


@ti.func
def _size(a, b, c, d):
    return ti.max(ti.abs(a), ti.abs(b), ti.abs(c), ti.abs(d)).max()


@ti.func
def _point(a, b, c, d, u, v):
    return (1.0 - v) * ((1.0 - u) * a + u * b) + v * ((1.0 - u) * c + u * d)


@ti.func
def _minimum_projection(a, b, c, d, n):
    return ti.min(a.dot(n), b.dot(n), c.dot(n), d.dot(n))


@ti.func
def _closest(a, b, c, d):
    # The boundary of the parameter square includes every rank-deficient
    # minimum, possibly with multiple equivalent parameterizations.
    zero = ti.Vector.zero(ti.f64, 3)
    u, v = ti.f64(0.0), ti.f64(0.0)
    best = a.dot(a)
    for i in ti.static(range(4)):
        x, y = [a, b, a, c][i], [c, d, b, d][i]
        point, _, w = _segment(zero, x, y, ti.f64)
        if point.dot(point) < best:
            best = point.dot(point)
            if ti.static(i < 2):
                u, v = ti.cast(i, ti.f64), w
            else:
                u, v = w, ti.cast(i - 2, ti.f64)

    # Solve the interior normal equations using oriented areas. With f32
    # inputs the unscaled products fit f64. Scale the normal by its largest
    # component before contraction. No absolute length or area cutoff.
    e, f = b - a, c - a
    cross = e.cross(f)
    peak = ti.abs(cross).max()
    interior = False
    n = zero
    if peak > 0.0:
        n = cross / peak
        den = n.dot(cross)
        i = f.cross(a).dot(n) / den
        j = a.cross(e).dot(n) / den
        if 0.0 < i < 1.0 and 0.0 < j < 1.0:
            trial = _point(a, b, c, d, i, j)
            if trial.norm() <= ti.sqrt(best) + _size(a, b, c, d) * ti.f64(2.0**-42):
                u, v = i, j
                interior = True

    gap = _point(a, b, c, d, u, v)
    distance = gap.norm()
    direction = gap
    if interior:
        direction = ti.select(n.dot(gap) < 0.0, -n, n)
    return u, v, distance, direction


@ti.func
def closest(p, q, r, s):
    """Return two affine parameters, points, distance and a separating direction.

    The normal points from RS to PQ. Use normal_valid before reading it.
    resolved checks a distance bound, not uniqueness of the parameters.
    """
    a, b, c, d = _corners(p, q, r, s)
    valid = True
    for k in ti.static(range(3)):
        valid = valid and _ordinary(p[k]) and _ordinary(q[k]) and _ordinary(r[k]) and _ordinary(s[k])
    u, v, distance, direction = _closest(a, b, c, d)
    guard = _size(a, b, c, d) * ti.f64(2.0**-42)
    normal = ti.Vector.zero(ti.f64, 3)
    lower = ti.f64(0.0)
    if direction.norm() > 0.0 and distance > guard:
        normal = direction / direction.norm()
        lower = ti.max(lower, _minimum_projection(a, b, c, d, normal))
    resolved = valid and distance <= lower + guard
    p64, q64, r64, s64 = [ti.cast([p, q, r, s][i], ti.f64) for i in ti.static(range(4))]
    return ti.Struct(
        u=u,
        v=v,
        first=(1.0 - u) * p64 + u * q64,
        second=(1.0 - v) * r64 + v * s64,
        distance=distance,
        normal=normal,
        normal_valid=resolved and lower > guard,
        resolved=resolved,
    )
