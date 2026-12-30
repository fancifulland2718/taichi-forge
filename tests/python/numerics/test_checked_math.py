"""Scalar feedback and local acceptance. Global rejection belongs to the caller."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=True, offline_cache=False)
def test_feedback_with_rollback():
    state = ti.ndarray(ti.f32, (4, 2))
    delta = ti.ndarray(ti.f32, 4)
    state.from_numpy(np.array([[1, 0], [-1, 0], [1, 0], [2.**-26, 0]], np.float32))
    delta.from_numpy(np.array([2.**-26, -2.**-26, -2.**-26, 1], np.float32))

    @ti.kernel
    def advance(a: ti.types.ndarray(), d: ti.types.ndarray(), ceiling: ti.f32):
        for i in range(4):
            candidate, low = ti.math.compensated_add(a[i, 0], d[i], a[i, 1])
            a[i, 0], ok = ti.math.checked_update(a[i, 0], candidate, -ceiling, ceiling)
            if ok:
                a[i, 1] = low

    advance(state, delta, 2.)
    checkpoint = state.to_numpy()
    eps = 2.**-26
    np.testing.assert_array_equal(checkpoint, [[1, eps], [-1, -eps], [1, -eps], [1, eps]])
    advance(state, delta, 0.5)
    np.testing.assert_array_equal(state.to_numpy(), checkpoint)
    for _ in range(7):
        advance(state, delta, 2.)
    np.testing.assert_array_equal(state.to_numpy()[:3], [[1 + 8*eps, 0], [-1 - 8*eps, 0], [1 - 8*eps, 0]])


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_compensated_add_rejects_wider_feedback():
    @ti.kernel
    def invalid() -> ti.f64:
        x, low = ti.math.compensated_add(1., 0., ti.f64(0.))
        return x + low

    with pytest.raises(ti.TaichiCompilationError, match="expects f32"):
        invalid()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=True, offline_cache=False)
def test_reversing_increments_and_rejection_mask():
    eps = 2.**-26
    inputs = ti.ndarray(ti.f32, (4, 2))
    output = ti.ndarray(ti.f32, (4, 2))
    flag = ti.ndarray(ti.i32, ())

    @ti.kernel
    def run(x: ti.types.ndarray(), y: ti.types.ndarray(), rejected: ti.types.ndarray()):
        for i in range(4):
            # Only finite inputs enter the compensated addition. Classify
            # injected infinities directly, before arithmetic can form NaN.
            proposal = ti.Vector([x[i, 1], 0.])
            if i < 3:
                dx = ti.select(i == 1, ti.f32(2.**-60), ti.f32(2.**-26))
                first, carry = ti.math.compensated_add(x[i, 0], dx, 0.)
                value, low = ti.math.compensated_add(first, x[i, 1], carry)
                proposal = ti.Vector([value, low])
            kept, _ = ti.math.checked_update(ti.Vector([4., 5.]), proposal, -2., 2., rejected)
            y[i, 0], y[i, 1] = kept[0], kept[1]

    for inc, bits in ((0., 0), (3., 1), (np.nan, 2), (-np.inf, 3)):
        inputs.from_numpy(np.array([[1, -1], [-1, 1], [1, 1], [1, inc]], np.float32))
        flag.fill(0)
        run(inputs, output, flag)
        assert flag[None] == bits
        expected = [[eps, 0], [2.**-60, 0], [2, eps], [4, 5] if bits else [0, 0]]
        np.testing.assert_array_equal(output.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=True)
def test_normalize_small_carry_after_exact_cancellation():
    # Keep the incoming remainder dynamic, including values smaller than
    # one double-precision spacing of the main operand.
    data = np.array([[1, -1, 2.**-60], [-3, 3, -2.**-65], [1, 1, 2.**-26]], np.float32)
    source = ti.ndarray(ti.f32, data.shape)
    out = ti.ndarray(ti.f32, (len(data), 2))
    source.from_numpy(data)

    @ti.kernel
    def update(a: ti.types.ndarray(), dst: ti.types.ndarray()):
        for i in range(a.shape[0]):
            dst[i, 0], dst[i, 1] = ti.math.compensated_add(a[i, 0], a[i, 1], a[i, 2])

    update(source, out)
    np.testing.assert_array_equal(out.to_numpy(), [[2.**-60, 0], [-2.**-65, 0], [2, 2.**-26]])
