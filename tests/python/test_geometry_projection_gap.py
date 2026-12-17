import numpy as np

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_interior_gap_survives_world_point_rounding():
    @ti.kernel
    def sample(offset: ti.f32, h: ti.f32) -> ti.math.vec4:
        center = ti.math.vec3(offset)
        result = ti.geometry.closest_point_triangle(
            center + ti.math.vec3(h, 0, 0),
            center + ti.math.vec3(1, -1, 0),
            center + ti.math.vec3(0, 1, -1),
            center + ti.math.vec3(-1, 0, 1),
        )
        return ti.math.vec4(result.delta, result.distance_squared)

    for center in (1.5, 12., 96., 768., 6144.):
        for steps in (0, 1, -1, 2, -2, 3, -3, 9, -9):
            h = steps * float(np.spacing(np.float32(center)))
            out = sample(center, h).to_numpy()
            np.testing.assert_allclose(out, [h / 3] * 3 + [h*h / 3], atol=0, rtol=5.e-7)
