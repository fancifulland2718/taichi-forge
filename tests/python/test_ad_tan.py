import numpy as np

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_tan_reverse_and_forward():
    values = np.array([-0.75, -0.25, 0, 0.25, 0.75], dtype=np.float32)
    seed = np.array([-2, 0.25, 0, 1, 3], dtype=np.float32)
    x = ti.field(ti.f32, shape=len(values), needs_grad=True, needs_dual=True)
    y = ti.field(ti.f32, shape=len(values), needs_grad=True, needs_dual=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def evaluate():
        for i in x:
            y[i] = ti.tan(x[i])

    @ti.kernel
    def reduce_sum():
        for i in y:
            loss[None] += y[i]

    x.from_numpy(values)
    with ti.ad.Tape(loss):
        evaluate()
        reduce_sum()
    reference = values.astype(np.float64)
    derivative = 1 / np.cos(reference) ** 2
    np.testing.assert_allclose(y.to_numpy(), np.tan(reference), rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(x.grad.to_numpy(), derivative, rtol=2e-6)

    with ti.ad.FwdMode(loss=y, param=x, seed=seed.tolist()):
        evaluate()
    np.testing.assert_allclose(y.dual.to_numpy(), derivative * seed, rtol=2e-6, atol=1e-7)
