import numpy as np
import taichi_forge as ti

from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_principal_stretches_low_product_survives_cancellation():
    @ti.kernel
    def query(f: ti.types.matrix(3, 2, ti.f32)) -> ti.math.vec4:
        s = ti.geometry.principal_stretches(f)
        return ti.Vector([s.maximum, s.minimum, s.normal.z, ti.cast(s.valid, ti.f32)])

    for k in (11, 13, 15, 16, 20, 22):
        h = 2.**-k
        f = np.array([[1., 1. + h], [1. + h, 1. + 2 * h], [0., 0.]], np.float32)
        for sign in (-1, 1):
            large, small, nz, valid = query(f)
            assert valid == 1
            assert nz == sign
            np.testing.assert_allclose(large * small, h*h, rtol=2.e-6)
            f = f[:, ::-1].copy()
