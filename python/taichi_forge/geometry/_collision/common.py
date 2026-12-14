"""Shared closed-set statuses and feasible barycentric witnesses."""
import taichi_forge as ti

UNKNOWN, CLEAR, HIT = -1, 0, 1
_D3 = ti.types.vector(3, ti.f64)
_I3 = ti.types.vector(3, ti.i32)


@ti.func
def _feasible(w):
    # All three components and their sum are exactly representable.
    scale = ti.cast(2.0**44, ti.f64)
    i = ti.floor(ti.max(0.0, ti.min(1.0, w[1])) * scale)
    j = ti.min(scale - i, ti.floor(ti.max(0.0, ti.min(1.0, w[2])) * scale))
    return ti.Vector([scale - i - j, i, j]) / scale
