"""Forward comparison masks must select primal and tangent lanes consistently."""

import numpy as np
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_vector_mask_and_matrix_inverse_forward():
    values = np.linspace(-0.25, 0.25, 11, dtype=np.float32)
    n = len(values)
    x = ti.field(ti.f32, shape=n, needs_dual=True)
    y = ti.field(ti.f32, shape=n, needs_dual=True)
    x.from_numpy(values)

    @ti.kernel
    def masked(mode: ti.template()):
        for i in range(n):
            v = ti.Vector([3.0, x[i]])
            if ti.static(mode == 0):
                y[i] = ti.cast((v < 4.0)[1], ti.f32) * x[i]
            elif ti.static(mode == 1):
                y[i] = ti.cast(v[1] < 4.0, ti.f32) * x[i]
            elif ti.static(mode == 2):
                y[i] = ti.select((v < 4.0).all() and (v > 2.0).any(), x[i], -x[i])
            else:
                a = ti.Matrix.identity(ti.f32, mode - 1)
                a[0, 1] = x[i]
                y[i] = a.inverse()[0, 1]

    for mode in range(5):
        with ti.ad.FwdMode(loss=y, param=x, seed=[1.0] * n):
            masked(mode)
        sign = 1 if mode < 3 else -1
        np.testing.assert_allclose(y.to_numpy(), sign * values, atol=1e-6)
        np.testing.assert_allclose(y.dual.to_numpy(), sign, atol=1e-6)
