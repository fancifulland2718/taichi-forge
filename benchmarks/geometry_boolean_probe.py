"""Isolated Vulkan lowering probe. The production path keeps the candidate struct."""

import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _ray_triangle as _geo_ray_triangle

ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=False)
x = ti.Vector.field(3, ti.f32, shape=3)
x[1] = [1, 0, 0]
x[2] = [0, 1, 0]
s = ti.Mesh(x, [[0, 1, 2]]).faces
out = ti.field(ti.i32, shape=16)
o, d = ti.math.vec3(0.25, 0.25, 2.0), ti.math.vec3(0.0, 0.0, -2.0)


@ti.func
def blocks(i, hi):
    ids = s.indices(i)
    ok, _, _, _ = _geo_ray_triangle(o, d, x[ids[0]], x[ids[1]], x[ids[2]], 0.0, hi)
    return ok


@ti.kernel
def probe(hi: ti.f32):
    for j in range(16):
        i = 0
        found = False
        while i < s.count:
            if blocks(i, hi):
                found = True
                break
            i += 1
        out[j] = ti.cast(found, ti.i32)


probe(1.0)
assert out.to_numpy().all()
