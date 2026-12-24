import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("order", ["C", "F"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_readonly_numpy_input_updates_separate_output(order):
    @ti.kernel
    def copy(source: ti.types.ndarray(ti.i32, ndim=2), out: ti.types.ndarray(ti.i32, ndim=2)):
        for i, j in source:
            out[i, j] = source[i, j] * 2

    backing = np.arange(12, dtype=np.int32).reshape((3, 4), order=order)
    source = backing.view()
    source.setflags(write=False)
    out = np.full_like(backing, -1)
    copy(source, out)
    np.testing.assert_array_equal(out, backing * 2)
    backing += 10
    copy(source=source, out=out)
    np.testing.assert_array_equal(out, backing * 2)
    assert not source.flags.writeable


@pytest.mark.parametrize("readonly_first", [True, False])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_readonly_fortran_view_shares_writable_alias(readonly_first):
    array = ti.types.ndarray(ti.i32, ndim=2)

    @ti.kernel
    def source_first(source: array, out: array):
        out[0, 0] += 5
        out[0, 1] = source[0, 0] + 2

    @ti.kernel
    def output_first(out: array, source: array):
        out[0, 0] += 5
        out[0, 1] = source[0, 0] + 2

    backing = np.zeros((3, 2), dtype=np.int32, order="F")
    source = backing.view()
    source.setflags(write=False)
    for expected in (5, 10):
        if readonly_first:
            source_first(source, backing)
        else:
            output_first(backing, source)
        assert backing[0, 0] == expected
        assert backing[0, 1] == expected + 2
        assert source[0, 1] == expected + 2
        assert not source.flags.writeable


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_readonly_fortran_input_inside_argpack_and_template():
    array = ti.types.ndarray(ti.i32, ndim=2)
    packed = ti.types.argpack(source=array, out=array)

    @ti.kernel
    def copy(scale: ti.template(), args: packed):
        for i, j in args.source:
            args.out[i, j] = args.source[i, j] * scale

    source = np.ones((3, 2), dtype=np.int32, order="F")
    source.setflags(write=False)
    out = np.zeros_like(source)
    copy(3, packed(source=source, out=out))
    np.testing.assert_array_equal(out, np.full((3, 2), 3))
    np.testing.assert_array_equal(source, np.ones((3, 2)))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_readonly_fortran_reduction_to_field():
    total = ti.field(ti.i32, shape=())

    @ti.kernel
    def reduce(source: ti.types.ndarray(ti.i32, ndim=2)):
        total[None] = 0
        for i, j in source:
            total[None] += source[i, j]

    source = np.arange(12, dtype=np.int32).reshape(3, 4, order="F")
    source.setflags(write=False)
    reduce(source)
    assert total[None] == 66
    reduce(source)
    assert total[None] == 66
    assert not source.flags.writeable


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("atomic", [True, False])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_known_write_to_readonly_numpy_preserves_other_state(order, atomic):
    state = ti.field(ti.i32, shape=())
    state[None] = 11

    @ti.kernel
    def update(source: ti.types.ndarray(ti.i32, ndim=2), out: ti.types.ndarray(ti.i32, ndim=2)):
        state[None] += 1
        out[0, 0] = 99
        if ti.static(atomic):
            source[0, 0] += 1
        else:
            source[0, 0] = 1

    backing = np.zeros((3, 2), dtype=np.int32, order=order)
    readonly = backing.view()
    readonly.setflags(write=False)
    out = np.full((3, 2), -1, dtype=np.int32)
    for state_value in (11, 12):
        before = backing.copy()
        output_before = out.copy()
        with pytest.raises(ti.TaichiRuntimeTypeError, match="read-only"):
            update(readonly, out)
        assert state[None] == state_value
        np.testing.assert_array_equal(backing, before)
        np.testing.assert_array_equal(out, output_before)
        # Corrected arguments must execute using the same kernel/session.
        update(backing, out)
        assert state[None] == state_value + 1
        assert out[0, 0] == 99
        assert backing[0, 0] == (state_value - 10 if atomic else 1)
    # Writability belongs to this invocation, not the cached specialization.
    backing.setflags(write=False)
    before = backing.copy()
    with pytest.raises(ti.TaichiRuntimeTypeError, match="read-only"):
        update(backing, out)
    assert state[None] == 13
    np.testing.assert_array_equal(backing, before)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_readonly_fortran_mmap_with_vector_elements(tmp_path):
    expected = np.asfortranarray(np.arange(6, dtype=np.int32).reshape(3, 2))
    path = tmp_path / "vectors.npy"
    np.save(path, expected)
    source = np.load(path, mmap_mode="r")
    out = np.zeros((3, 2), dtype=np.int32)

    @ti.kernel
    def copy(
        values: ti.types.ndarray(ti.types.vector(2, ti.i32), ndim=1),
        result: ti.types.ndarray(ti.types.vector(2, ti.i32), ndim=1),
    ):
        for i in values:
            result[i] = values[i] * 3

    copy(source, out)
    np.testing.assert_array_equal(out, expected * 3)
    np.testing.assert_array_equal(np.load(path), expected)
    assert not source.flags.writeable
