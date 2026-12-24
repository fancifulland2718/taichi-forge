"""Sample the same physical field across cell and face lattices."""

import numpy as np

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_staggered_grid_sampling():
    @ti.kernel
    def sample(
        values: ti.types.ndarray(ti.f32, 3),
        first: ti.math.vec3,
        spacing: ti.math.vec3,
        points: ti.types.ndarray(ti.math.vec3, 1),
        out: ti.types.ndarray(ti.f32, 2),
    ):
        for i in range(points.shape[0]):
            st = ti.geometry.grid_stencil(points[i], first, spacing, ti.math.ivec3(values.shape))
            s = ti.geometry.sample_grid(values, st, gradient=True)
            out[i, 0] = s.value
            for a in ti.static(range(3)):
                out[i, a + 1] = s.gradient[a]
            out[i, 4] = ti.cast(st.covered and s.valid and s.gradient_valid.min() == 1, ti.f32)

    # The origin is a cell corner. A face grid has one extra normal sample.
    origin = np.array([-1.25, 0.14, -3.0], np.float32)
    spacing = np.array([0.25, 0.4, 0.75], np.float32)
    cells = np.array([8, 9, 10])
    normals = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    starts = origin + (1 - normals.astype("f")) * (spacing * 0.5)
    indices = np.random.default_rng(13).integers(2, cells - 2, size=(16, 3)).astype("f")
    points = np.vstack([first + indices * spacing for first in starts])
    out = np.empty((len(points), 5), np.float32)

    for normal, first in zip(normals, starts):
        nodes = first + np.indices(cells + normal, dtype="f").transpose(1, 2, 3, 0) * spacing
        for slope in (np.zeros(3), np.array([2.0, -1.0, 0.5])):
            values = (1.0 + nodes @ slope).astype("f")
            sample(values, first, spacing, points, out)
            assert out[:, 4].all()
            np.testing.assert_allclose(out[:, 0], 1.0 + points @ slope, atol=2e-6)
            np.testing.assert_allclose(out[:, 1:4], np.broadcast_to(slope, (len(points), 3)), atol=3e-6)

        if normal.any():
            # Mislabeling a face field as centered leaves all dependencies
            # available but shifts its affine values by half a normal step.
            sample(values, starts[0], spacing, points, out)
            assert out[:, 4].all()
            error = out[:, 0] - (1.0 + points @ slope)
            np.testing.assert_allclose(error, -0.5 * (normal * spacing) @ slope, atol=2e-6)
