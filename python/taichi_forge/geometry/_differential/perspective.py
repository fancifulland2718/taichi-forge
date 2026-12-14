"""Perspective division on a fixed, already clipped triangle."""

import taichi_forge as ti


@ti.func
def perspective(b, depth):
    """Convert screen barycentrics and positive clip w to material weights."""
    inv = ti.math.vec3(0)
    w = ti.math.vec3(0)
    valid = False
    if depth.min() > 0 and (abs(depth) < ti.math.inf).all():
        terms = b / depth
        total = terms.sum()
        if 0 < total < ti.math.inf:
            w = terms / total
            inv = (1.0 / depth) / total
            valid = (abs(inv) < ti.math.inf).all() and (abs(w) < ti.math.inf).all()
    return ti.Struct(valid=valid, weights=w, scale=inv, depth=depth)


@ti.func
def perspective_jvp(h, db, dz):
    dw = ti.math.vec3(0)
    if h.valid:
        u = h.scale * db - h.weights * (dz / h.depth)
        dw = u - h.weights * u.sum()
    return dw


@ti.func
def perspective_vjp(h, seed):
    db, dz = ti.math.vec3(0), ti.math.vec3(0)
    if h.valid:
        c = seed - h.weights.dot(seed)
        db, dz = h.scale * c, -h.weights * c / h.depth
    return db, dz
