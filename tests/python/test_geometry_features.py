import numpy as np
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_resolved_shallow_segment_crossing():
    @ti.kernel
    def contact(x: ti.types.ndarray(ti.math.vec3, 2), y: ti.types.ndarray(ti.f32, 2)):
        for i in range(x.shape[0]):
            h = ti.geometry.closest_segments(x[i, 0], x[i, 1], x[i, 2], x[i, 3])
            y[i, 0], y[i, 1] = h.s, h.t
            y[i, 2], y[i, 3], y[i, 4] = h.first.x, h.second.x, h.distance_squared

    inputs, expected = [], []
    for h in (2.**-22, 2.**-23, 2.**-24, 2.**-28):
        for t in (-0.25, 0., 0.25, 0.5, 0.75, 1., 1.25):
            for z in (0., 0.5):
                points = np.array([[0, 0, 0], [1, 0, 0], [0, -t*h, z], [1, (1-t)*h, z]], np.float32)
                u = min(1., max(0., t))
                for order in ([0, 1, 2, 3], [0, 1, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]):
                    inputs.append(points[order])
                    expected.append([u if order[0] % 2 == 0 else 1-u, u if order[2] % 2 == 0 else 1-u,
                                     u, u, ((u-t)*h)**2 + z*z])
    for ends, result in (
        ((1, 1, 0, 4), (0, 0.25, 1, 1, 0)),
        ((0, 4, 1, 1), (0.25, 0, 1, 1, 0)),
        ((1, 1, 4, 4), (0, 0, 1, 4, 9)),
        ((0, 1, 4, 2), (1, 1, 1, 2, 1)),
        ((4, 2, 0, 1), (1, 1, 2, 1, 1)),
    ):
        inputs.append([[x, 0., 0.] for x in ends])
        expected.append(result)
    out = np.empty((len(inputs), 5), np.float32)
    contact(np.asarray(inputs, np.float32), out)
    np.testing.assert_allclose(out, expected, rtol=2e-6, atol=0)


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


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_oblique_parallel_witness():
    # Different rows prevent compile-time cancellation of the two products.
    @ti.kernel
    def contact(x: ti.types.ndarray(ti.math.vec3, 2), y: ti.types.ndarray(ti.f32, 2)):
        for i in range(x.shape[0]):
            h = ti.geometry.closest_segments(x[i, 0], x[i, 1], x[i, 2], x[i, 3])
            y[i, 0], y[i, 1], y[i, 2] = h.s, h.t, h.distance_squared
            # Apply a unit transverse force to the first segment by endpoint weights.
            force = ti.math.vec3(0.0, 1.0, 0.0)
            origin = (x[i, 0] + x[i, 1]) / 2.0
            m = (x[i, 0] - origin).cross((1.0 - h.s) * force) + (x[i, 1] - origin).cross(h.s * force)
            y[i, 3] = m.norm()

    x = np.zeros((512, 4, 3), np.float32)
    x[:, 1, :2] = np.random.default_rng(611).uniform(0.4, 1.0, (len(x), 2))
    x[:, 2, 2] = 1.0
    x[:, 3] = x[:, 2] + x[:, 1]
    y = np.empty((len(x), 4), np.float32)
    for order in ([0, 1, 2, 3], [3, 2, 0, 1], [1, 0, 3, 2]):
        contact(np.ascontiguousarray(x[:, order]), y)
        np.testing.assert_allclose(y, np.tile([0.5, 0.5, 1.0, 0.0], (len(x), 1)), atol=5e-7)
