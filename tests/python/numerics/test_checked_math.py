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
