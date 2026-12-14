"""Conditional f32 hit derivatives. Selection, visibility and version ownership stay outside."""

import taichi_forge as ti

from .._core.corners import interpolate_corners
from .._core.support import scatter_add
from .hinge import OK, face

__all__ = [
    "CLIPPED",
    "GRAZING",
    "OK",
    "STALE",
    "THIN",
    "TRANSITION",
    "UNCERTAIN",
    "ZERO_DISTANCE",
    "attribute_jvp",
    "attribute_vjp",
    "contact_frame",
    "contact_jvp",
    "contact_vjp",
    "ray_frame",
    "ray_jvp",
    "ray_vjp",
    "scatter_positions",
]

# Exclusion bands for differentiation only. Never modify a value query.
UNCERTAIN, THIN, TRANSITION, ZERO_DISTANCE, GRAZING, CLIPPED, STALE = range(1, 8)
_MARGIN = 2.0**-15


@ti.func
def _basis(a, b, c):
    e, f = b - a, c - a
    m = face(a, b, c)
    size = ti.max(e.norm(), f.norm(), (e - f).norm())
    g = ti.Matrix.zero(ti.f32, 3, 3)
    good = m.status == OK and 2 * m.area > _MARGIN * size * size
    if good:
        u = f.cross(m.normal) / (2 * m.area)
        v = m.normal.cross(e) / (2 * m.area)
        g = ti.Matrix.rows([-u - v, u, v])
    return g, m.normal, size, good


@ti.func
def contact_frame(a, b, c, w, r, stamp, selected):
    """r = point - center (triangle_sphere.first). selected excludes known ties/misses.

    stamp is a caller-owned vec4i for world, geometry, query and attributes.
    Use the same immutable snapshot for selection and frame construction.
    """
    g, n, size, good = _basis(a, b, c)
    length = r.norm()
    status = OK
    count = 0
    x = ti.Matrix.rows([ti.math.vec3(0.0), b - a, c - a])
    q = x.transpose() @ w
    for i in ti.static(range(3)):
        if w[i] > _MARGIN:
            count += 1
        elif w[i] != 0.0 or r.dot(
            ti.Vector([x[i, 0], x[i, 1], x[i, 2]]) - q
        ) <= _MARGIN * size * ti.max(size, length):
            status = TRANSITION
    if count == 2:
        for i in ti.static(range(3)):
            if w[i] == 0.0:
                j, k = ti.static((i + 1) % 3, (i + 2) % 3)
                edge = ti.Vector([x[k, l] - x[j, l] for l in ti.static(range(3))])
                g = ti.Matrix.zero(ti.f32, 3, 3)
                if edge.norm_sqr() > 0.0:
                    for l in ti.static(range(3)):
                        g[k, l] = edge[l] / edge.norm_sqr()
                        g[j, l] = -g[k, l]
    elif count == 1:
        g = ti.Matrix.zero(ti.f32, 3, 3)
    if length <= _MARGIN * size:
        status = ZERO_DISTANCE
    if not good:
        status = THIN
    if not selected or count == 0:
        status = UNCERTAIN
    return ti.Struct(
        w=w,
        g=g,
        projector=x.transpose() @ g,
        r=r,
        length=length,
        feature=count,
        status=status,
        stamp=stamp,
    )


@ti.func
def ray_frame(a, b, c, w, t, d, lo, hi, stamp, selected):
    """t is the original ray parameter, not a length. Only interior branches."""
    g, n, size, good = _basis(a, b, c)
    status = OK
    dual = ti.math.vec3(0.0)
    if not selected:
        status = UNCERTAIN
    elif not good:
        status = THIN
    elif ti.abs(n.dot(d)) <= _MARGIN * d.norm():
        status = GRAZING
    elif w.min() <= _MARGIN:
        status = TRANSITION
    elif ti.min(t - lo, hi - t) * d.norm() <= _MARGIN * ti.max(
        size, ti.abs(t) * d.norm()
    ):
        status = CLIPPED
    else:
        dual = n / n.dot(d)
    return ti.Struct(w=w, g=g, t=t, d=d, dual=dual, status=status, stamp=stamp)


@ti.func
def _check(h, stamp):
    return ti.select((h.stamp == stamp).all(), h.status, STALE)


@ti.func
def contact_jvp(h, stamp, dx, dp, dr):
    """dx has three physical velocities as rows. dr is the radius rate."""
    status = _check(h, stamp)
    dw, dq, dn = ti.math.vec3(0.0), ti.math.vec3(0.0), ti.math.vec3(0.0)
    gap = 0.0
    if status == OK:
        n = h.r / h.length
        u = dx.transpose() @ h.w
        # Differentiate active tangency, including the rotation of the span.
        z = h.g.transpose() @ (dx @ h.r)
        slip = dp - u - z
        dw = h.g @ slip
        # P = X^T G is an orthogonal projector on the active span.
        dq = u + h.projector @ slip
        dl = n.dot(u - dp)
        dn = (dq - dp - n * n.dot(dq - dp)) / h.length
        gap = dl - dr
    return ti.Struct(status=status, weights=dw, point=dq, normal=dn, gap=gap)


@ti.func
def contact_vjp(h, stamp, weights, point, normal, gap):
    status = _check(h, stamp)
    dx = ti.Matrix.zero(ti.f32, 3, 3)
    dp, dr = ti.math.vec3(0.0), 0.0
    if status == OK:
        n = h.r / h.length
        v = (normal - n * n.dot(normal)) / h.length
        q = point + v
        slip = h.g.transpose() @ weights + h.projector.transpose() @ q
        dp = slip - v - gap * n
        dx = h.w.outer_product(point - dp) - (h.g @ slip).outer_product(h.r)
        dr = -gap
    return ti.Struct(status=status, x=dx, center=dp, radius=dr)


@ti.func
def ray_jvp(h, stamp, dx, do, dd):
    status = _check(h, stamp)
    dw, dq = ti.math.vec3(0.0), ti.math.vec3(0.0)
    dt = 0.0
    if status == OK:
        u = dx.transpose() @ h.w
        v = do + h.t * dd
        dt = h.dual.dot(u - v)
        dq = v + h.d * dt
        dw = h.g @ (dq - u)
    return ti.Struct(status=status, weights=dw, point=dq, t=dt)


@ti.func
def ray_vjp(h, stamp, weights, point, t):
    status = _check(h, stamp)
    dx = ti.Matrix.zero(ti.f32, 3, 3)
    do, dd = ti.math.vec3(0.0), ti.math.vec3(0.0)
    if status == OK:
        q = point + h.g.transpose() @ weights
        do = q - h.dual * (t + h.d.dot(q))
        dd = h.t * do
        dx = h.w.outer_product(point - do)
    return ti.Struct(status=status, x=dx, origin=do, direction=dd)


@ti.func
def attribute_jvp(ids, w, dw, values: ti.template(), rates: ti.template()):
    """Call on OK branches with independent corner IDs or physical IDs."""
    return interpolate_corners(ids, dw, values) + interpolate_corners(ids, w, rates)


@ti.func
def attribute_vjp(ids, w, seed, values: ti.template(), out: ti.template()):
    """Add vector attribute gradients and return the weight seed for the hit VJP."""
    adj = ti.math.vec3(0.0)
    for i in ti.static(range(3)):
        adj[i] = values[ids[i]].dot(seed)
    scatter_add(ids, w, seed, out)
    return adj


@ti.func
def scatter_positions(ids, dx, out: ti.template()):
    """Pass surface.indices(hit.index) once. Never substitute UV indices."""
    for i in ti.static(range(3)):
        out[ids[i]] += ti.Vector([dx[i, k] for k in ti.static(range(3))])
