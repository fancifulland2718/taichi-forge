"""Comparison masks and branch-local gradients in both AD modes."""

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


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_branch_output_seed_consumed_once():
    x = ti.field(ti.f32, shape=4, needs_grad=True)
    y = ti.field(ti.f32, shape=8, needs_grad=True)

    @ti.kernel
    def masked(shared: ti.template()):
        for i in range(4):
            if x[i] > 0:
                y[i] = x[i] * x[i]
            else:
                if ti.static(shared):
                    y[i] = 0
                else:
                    y[i + 4] = -x[i]

    x.from_numpy(np.array([-1, 2, -3, 4], np.float32))
    for shared in (True, False):
        x.grad.fill(0)
        y.grad.from_numpy(np.arange(1, 9, dtype=np.float32))
        masked(shared)
        masked.grad(shared)
        np.testing.assert_array_equal(x.grad.to_numpy(), [0, 8, 0, 32] if shared else [-5, 8, -7, 32])
        expected = [0, 0, 0, 0, 5, 6, 7, 8] if shared else [1, 0, 3, 0, 0, 6, 0, 8]
        np.testing.assert_array_equal(y.grad.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_integer_bit_view_selects_without_propagating_a_tangent():
    x = ti.field(ti.f32, shape=4, needs_grad=True, needs_dual=True)
    y = ti.field(ti.f32, shape=4, needs_grad=True, needs_dual=True)

    @ti.kernel
    def select_sign():
        for i in range(4):
            negative = ti.bit_cast(x[i], ti.i32) < 0
            y[i] = ti.select(negative, -x[i], x[i])

    x.from_numpy(np.array([-1., -0., 0., 1.], np.float32))
    y.grad.fill(1)
    select_sign()
    select_sign.grad()
    with ti.ad.FwdMode(loss=y, param=x, seed=[1.] * 4):
        select_sign()
    for grad in (x.grad, y.dual):
        np.testing.assert_array_equal(grad.to_numpy(), [-1, -1, 1, 1])
