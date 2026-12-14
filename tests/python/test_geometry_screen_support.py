import numpy as np
import taichi_forge as ti
from taichi_forge.geometry import experimental as geo

from tests import test_utils
from tests.python.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_visibility_and_fixed_marker():
    # Current depths differ. Screen weights are all 1/3. The material row
    # (.5,.25,.25) must be carried into the old camera instead.
    x = np.array([[-0.12, -0.20, 1], [0.36, -0.20, 2], [-0.12, 0.60, 2]], "f")
    mesh = ti.Mesh(x, np.array([[0, 1, 2]], "i"))
    surface = mesh.faces
    prev = ti.Vector.field(3, ti.f32, shape=3)
    prev.from_numpy(
        np.column_stack([x[:, 0] + 0.08, x[:, 1], np.ones(3, "f")]).astype("f")
    )
    xyz = ti.Vector.field(3, ti.f32, shape=3)
    xyz.from_numpy(x)
    tree = surface.build_bvh(xyz)

    @ti.kernel
    def query() -> ti.types.vector(9, ti.f32):
        origin = ti.math.vec3(0)
        ray = ti.math.vec3(0, 0, 1)
        h = tree.ray_cast(origin, ray, xyz, 0.0, 3.0)
        screen = ti.math.vec3(1.0 / 3.0)
        w = geo.perspective(screen, ti.math.vec3(1, 2, 2)).weights
        ids = surface.indices(h.index)
        right = 100.0 * geo.interpolate(ids, w, prev)
        wrong = 100.0 * geo.interpolate(ids, screen, prev)
        material = surface.interpolate(h, xyz)
        sliding = tree.closest_point(ti.math.vec3(0.36, -0.2, 2.0), xyz)
        return ti.Vector(
            [
                right.x,
                right.y,
                wrong.x,
                wrong.y,
                (w - h.weights).norm(),
                (geo.interpolate(ids, w, xyz) - material).norm(),
                (sliding.weights - h.weights).norm(),
                ti.cast(tree.occluded(origin, ray, xyz, 0.0, 1.0), ti.f32),
                ti.cast(tree.occluded(origin, ray, xyz, 0.0, 2.0), ti.f32),
            ]
        )

    a = np.array(query())
    np.testing.assert_allclose(a[:6], [8, 0, 12, 20 / 3, 0, 0], atol=4e-6)
    assert a[6] > 0.5 and a[7] == 0 and a[8] == 1
