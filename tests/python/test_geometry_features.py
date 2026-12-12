import numpy as np
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_closed_features():
    @ti.kernel
    def query() -> ti.types.vector(8, ti.f32):
        a, b = ti.math.vec3(-2, 0, 0), ti.math.vec3(2, 0, 0)
        c, d = ti.math.vec3(-1, 2, 0), ti.math.vec3(4, 2, 0)
        h = ti.geometry.closest_segments(a, b, c, d)
        g = ti.geometry.closest_segments(d, c, b, a)
        p = ti.geometry.closest_point_segment(a, c, c)
        k = ti.geometry.closest_segment_box(ti.math.vec3(-5, 3, 0), ti.math.vec3(3, 3, 0), ti.math.vec3(1))
        return ti.Vector([h.s, h.t, h.first.x, g.second.x, h.distance_squared, p.t, k.distance_squared, k.first.x])

    np.testing.assert_allclose(query().to_numpy(), [0.625, 0.3, 0.5, 0.5, 4, 0, 4, 0], atol=1e-6)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_signed_triangle_features():
    @ti.kernel
    def query(z: ti.f32) -> ti.types.vector(7, ti.f32):
        a, b, c = ti.math.vec3(-3, -3, z), ti.math.vec3(3, -3, z), ti.math.vec3(0, 4, z)
        h = ti.geometry.triangle_box(a, b, c, ti.math.vec3(0.5, 0.5, 0.125))
        q = ti.geometry.triangle_sphere(a, b, c, 0.25)
        err = h.first - h.second - h.normal * h.gap
        return ti.Vector([h.gap, q.gap, h.normal.z, err.norm(), h.weights.sum(), h.valid, q.valid])

    for z in (0.0625, 0.125, 0.75):
        np.testing.assert_allclose(query(z).to_numpy(), [z - 0.125, z - 0.25, 1, 0, 1, 1, 1], atol=2e-6)
