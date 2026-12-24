import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_readonly_fortran_input_with_return_value():
    @ti.kernel
    def reduce(source: ti.types.ndarray(ti.i32, ndim=2), out: ti.types.ndarray(ti.i32, ndim=2)) -> ti.i32:
        total = 0
        for i, j in source:
            out[i, j] = source[i, j] * 2
            total += source[i, j]
        return total

    backing = np.arange(12, dtype=np.int32).reshape((3, 4), order="F")
    source = backing.view()
    source.setflags(write=False)
    out = np.full_like(backing, -1)
    for _ in range(2):
        assert reduce(source, out) == int(backing.sum())
        np.testing.assert_array_equal(out, backing * 2)
        assert not source.flags.writeable
        backing += 10


@test_utils.test(arch=ti.cpu, debug=True, offline_cache=False)
def test_readonly_fortran_input_with_debug_assertions():
    @ti.kernel
    def copy(source: ti.types.ndarray(ti.i32, ndim=2), out: ti.types.ndarray(ti.i32, ndim=2)):
        for i, j in source:
            assert source[i, j] >= 0, "negative input"
            out[i, j] = source[i, j] * 2

    source = np.asfortranarray(np.arange(12, dtype=np.int32).reshape(3, 4))
    source.setflags(write=False)
    out = np.full_like(source, -1)
    for _ in range(2):
        copy(source, out)
        np.testing.assert_array_equal(out, source * 2)
        assert not source.flags.writeable


@pytest.mark.parametrize("order", ["C", "F"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_returning_writer_preserves_state_on_readonly_argument(order):
    state = ti.field(ti.i32, shape=())
    state[None] = 11

    @ti.kernel
    def update(source: ti.types.ndarray(ti.i32, ndim=2)) -> ti.i32:
        state[None] += 1
        source[0, 0] += 2
        return source[0, 0]

    backing = np.zeros((3, 2), dtype=np.int32, order=order)
    source = backing.view()
    source.setflags(write=False)
    for step in range(2):
        before = backing.copy()
        with pytest.raises(ti.TaichiRuntimeTypeError, match="read-only"):
            update(source)
        np.testing.assert_array_equal(backing, before)
        assert state[None] == 11 + step
        assert update(backing) == 2 * (step + 1)
        assert state[None] == 12 + step
