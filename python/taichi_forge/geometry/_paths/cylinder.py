"""Taut path on an infinite circular cylinder in guide-local coordinates."""

import taichi_forge as ti


@ti.func
def cylinder_path(a, b, radius, side, margin=1e-5):
    """Fixed side (+1 counterclockwise about local +Z or -1), no extra turns.

    The caller selects the wrapped branch and handles contact/release.
    margin is an angular exclusion near a change of winding.
    """
    x, y = ti.math.vec2(a.x, a.y), ti.math.vec2(b.x, b.y)
    u, v = x.norm(), y.norm()
    valid = False
    length, sweep = 0.0, 0.0
    first, last = ti.math.vec3(0), ti.math.vec3(0)
    ga, gb = ti.math.vec3(0), ti.math.vec3(0)
    if (
        (side == 1 or side == -1)
        and 0 < radius < ti.min(u, v)
        and 0 <= margin < ti.math.pi
    ):
        # Tangent radii built from unit vectors avoid subtracting polar angles.
        h = ti.sqrt((u - radius) * (u + radius))
        k = ti.sqrt((v - radius) * (v + radius))
        p = (radius * (x / u) + side * h * ti.math.vec2(-x.y / u, x.x / u)) / u
        q = (radius * (y / v) - side * k * ti.math.vec2(-y.y / v, y.x / v)) / v
        sweep = ti.atan2(side * (p.x * q.y - p.y * q.x), p.dot(q))
        if sweep < 0:
            sweep += 2 * ti.math.pi
        horizontal = h + radius * sweep + k
        dz = b.z - a.z
        length = ti.sqrt(horizontal**2 + dz**2)
        first = ti.math.vec3(radius * p.x, radius * p.y, a.z + dz * (h / horizontal))
        last = ti.math.vec3(radius * q.x, radius * q.y, b.z - dz * (k / horizontal))
        if margin < sweep < 2 * ti.math.pi - margin and 0 < length < ti.math.inf:
            valid = True
            s = side * horizontal / length
            ga = ti.math.vec3(s * p.y, -s * p.x, -dz / length)
            gb = ti.math.vec3(-s * q.y, s * q.x, dz / length)
    return ti.Struct(
        valid=valid,
        length=length,
        sweep=sweep,
        first=first,
        last=last,
        grad_a=ga,
        grad_b=gb,
        translation=-(ga + gb),
        rotation=-(a.cross(ga) + b.cross(gb)),
    )
