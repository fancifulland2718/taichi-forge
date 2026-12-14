import numpy as np
import taichi_forge as ti
from taichi_forge.geometry.experimental import GridRays, grid_rays

from tests import test_utils
from tests.python.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_sided_stencil():
    field = ti.field(ti.f32, shape=(3, 2, 2))
    x, y, _ = np.indices(field.shape)
    field.from_numpy((y + np.maximum(x - 1, 0) * 0.75).astype("f"))

    @ti.kernel
    def evaluate(side: ti.i32) -> ti.types.vector(4, ti.f32):
        st = ti.geometry.grid_stencil(
            ti.math.vec3(1.0, 0.5, 0.5),
            ti.math.vec3(0.0),
            ti.math.vec3(1.0),
            ti.math.ivec3(3, 2, 2),
            ti.math.ivec3(side, 0, 0),
        )
        h = ti.geometry.sample_grid(field, st, gradient=True)
        return ti.Vector([h.value, h.gradient.x, h.gradient.y, h.gradient.z])

    left, right = np.array(evaluate(-1)), np.array(evaluate(1))
    np.testing.assert_allclose(left, [0.5, 0, 1, 0])
    np.testing.assert_allclose(right, [0.5, 0.75, 1, 0])
    np.testing.assert_allclose(
        np.degrees(np.arccos(np.dot(left[1:], right[1:]) / np.linalg.norm(right[1:]))),
        36.86989765,
        atol=1e-5,
    )


@test_utils.test(arch=ARCHS, fast_math=False)
def test_thin_layer():
    x, y, _ = np.indices((2, 2, 2))
    f = ti.field(ti.f32, shape=(2, 2, 2))
    f.from_numpy(((x - 0.25) * (y - 0.75)).astype("f"))
    grid = GridRays(f, 0.0, 1.0, precision="f32")

    @ti.kernel
    def event(k: ti.i32) -> ti.math.vec2:
        h = grid.event(ti.math.vec3(0.0), ti.math.vec3(1.0), 0.0, 1.0, k)
        return ti.math.vec2(ti.cast(h.kind, ti.f32), h.t)

    np.testing.assert_allclose(np.array(event(0)), [grid_rays.EXIT, 0.25], atol=2e-7)
    np.testing.assert_allclose(np.array(event(1)), [grid_rays.ENTER, 0.75], atol=2e-7)
    assert event(2)[0] == grid_rays.MISS
