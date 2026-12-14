import numpy as np
import taichi_forge as ti
from taichi_forge.geometry.experimental import segment_box_interval

from tests import test_utils
from tests.python.test_geometry import ARCHS


@test_utils.test(arch=ARCHS)
def test_capsule_support_arm():
    @ti.kernel
    def query(ax: ti.f32, bx: ti.f32) -> ti.types.vector(5, ti.f32):
        a, b = ti.math.vec3(ax, 0.1099, 0), ti.math.vec3(bx, 0.1099, 0)
        h = segment_box_interval(a, b, ti.math.vec3(0.3, 0.1, 0.1))
        j = ti.math.vec3(0.0, 1.0, 0.0)
        return ti.Vector(
            [
                h.lower,
                h.upper,
                ti.sqrt(h.distance_squared) - 0.01,
                h.second.cross(j).z,
                a.cross(j).z,
            ]
        )

    for x in (-0.2, 0.2):
        np.testing.assert_allclose(
            np.array(query(x, -x)), [0, 1, -0.0001, 0, x], atol=1e-7
        )
    np.testing.assert_allclose(
        np.array(query(-0.9, 0.6)), [0.4, 0.8, -0.0001, 0, -0.9], atol=2e-7
    )
