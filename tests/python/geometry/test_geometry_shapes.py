import numpy as np
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_local_surfaces():
    # Field-backed inputs, including nonunique witnesses on the axis.
    points = ti.Vector.field(3, ti.f32, shape=8)
    points.from_numpy(
        np.array(
            [[0, 0, 0], [0, 0, -2], [3, 3, 0], [0.5, 0, 1], [0, 0, 1.25], [1e-7, 1e-7, 0], [0.3, -0.5, 0.1], [2, 0, 3]],
            np.float32,
        )
    )

    @ti.kernel
    def check(out: ti.types.ndarray(ti.f32, 2)):
        for i in points:
            p = points[i]
            a = ti.geometry.surface_sphere(p, 1.0)
            b = ti.geometry.surface_box(p, ti.math.vec3(1.0))
            c = ti.geometry.surface_capsule(p, 1.0, 1.0)
            d = ti.geometry.surface_cylinder(p, 1.0, 1.0)
            out[i, 0] = ti.geometry.sdf_sphere(a.point, 1.0)
            out[i, 1] = ti.geometry.sdf_box(b.point, ti.math.vec3(1.0))
            out[i, 2] = ti.geometry.sdf_capsule(c.point, 1.0, 1.0)
            out[i, 3] = ti.geometry.sdf_cylinder(d.point, 1.0, 1.0)
            for j in ti.static(range(4)):
                h = [a, b, c, d][j]
                out[i, 4 + j] = (
                    (p - h.point - h.distance * h.normal).norm()
                    + ti.abs(h.normal.norm() - 1.0)
                    + ti.cast(not h.valid, ti.f32)
                )
                out[i, 8 + j] = h.distance
            out[i, 12] = ti.geometry.sdf_capsule(p, 1.0, 0.0) - a.distance
            out[i, 13] = ti.geometry.sdf_cylinder(p, 1.0, 0.0)
            out[i, 14] = ti.cast(ti.geometry.surface_box(p, ti.math.vec3(0.0, 1.0, 1.0)).valid, ti.f32)

    y = np.empty((8, 15), np.float32)
    check(y)
    np.testing.assert_allclose(y[:, :8], 0, atol=1e-6)
    np.testing.assert_allclose(y[:, [12, 14]], 0, atol=1e-6)
    assert np.isposinf(y[:, 13]).all()
    np.testing.assert_allclose(y[0, 8:12], [-1] * 4)
    np.testing.assert_allclose(y[2, 9], np.sqrt(8), rtol=1e-6)
    np.testing.assert_allclose(y[4, 10:12], [-0.75, 0.25])
    np.testing.assert_allclose(y[7, 10:12], [np.sqrt(8) - 1, np.sqrt(5)], rtol=1e-6)
