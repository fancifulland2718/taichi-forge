import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("view_kind", ["reshape", "columns"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_fortran_views_share_updates_during_call(view_kind):
    @ti.kernel
    def update(
        a: ti.types.ndarray(ti.i32, ndim=2),
        b: ti.types.ndarray(ti.i32, ndim=2),
        ai: ti.i32,
        aj: ti.i32,
        bi: ti.i32,
        bj: ti.i32,
    ):
        a[ai, aj] += 5
        b[bi, bj] += 2

    if view_kind == "reshape":
        base = np.zeros((2, 6), dtype=np.int32, order="F")
        view = base.reshape((3, 4), order="F")
        first, second = (1, 3), (1, 2)
    else:
        base = np.zeros((4, 6), dtype=np.int32, order="F")
        view = base[:, 2:5]
        first, second = (2, 3), (2, 1)
    assert view.flags.f_contiguous and np.shares_memory(base, view)
    for initial in (0, 11):
        base[first] = initial
        before = base.copy()
        update(base, view, *first, *second)
        before[first] += 7
        np.testing.assert_array_equal(base, before)
        assert view[second] == initial + 7


@test_utils.test(arch=ti.cpu, compile_tier="full", offline_cache=False)
def test_flat_alias_observes_whole_vector_store():
    vector_array = ti.types.ndarray(ti.types.vector(2, ti.i32), ndim=1)

    @ti.kernel
    def update(
        flat: ti.types.ndarray(ti.i32, ndim=1),
        vectors: vector_array,
        offset: ti.i32,
        index: ti.i32,
        component: ti.i32,
    ) -> ti.i32:
        flat[offset] += 5
        value = vectors[index]
        value[component] += 2
        vectors[index] = value
        return flat[offset]

    for order, count in (("F", 4), ("C", 5), ("F", 7), ("C", 4)):
        values = np.array(
            np.arange(count * 2).reshape(count, 2), order=order, dtype=np.int32
        )
        flat = values.ravel(order="K")
        offset = (2 * values.strides[0] + values.strides[1]) // values.itemsize
        expected = values.copy()
        expected[2, 1] += 7
        assert update(flat, values, offset, 2, 1) == expected[2, 1]
        np.testing.assert_array_equal(values, expected)


@test_utils.test(arch=ti.cpu, compile_tier="full", offline_cache=False)
def test_flat_alias_observes_whole_matrix_store():
    matrix_array = ti.types.ndarray(ti.types.matrix(2, 3, ti.i32), ndim=1)

    @ti.kernel
    def update(
        flat: ti.types.ndarray(ti.i32, ndim=1),
        matrices: matrix_array,
        offset: ti.i32,
        index: ti.i32,
        row: ti.i32,
        column: ti.i32,
    ) -> ti.i32:
        flat[offset] += 5
        value = matrices[index]
        value[row, column] += 2
        matrices[index] = value
        return flat[offset]

    for order, count in (("F", 4), ("C", 5), ("F", 7), ("C", 4)):
        values = np.array(
            np.arange(count * 6).reshape(count, 2, 3), order=order, dtype=np.int32
        )
        flat = values.ravel(order="K")
        for row, column in ((1, 2), (0, 1)):
            offset = (
                2 * values.strides[0]
                + row * values.strides[1]
                + column * values.strides[2]
            ) // values.itemsize
            expected = values.copy()
            expected[2, row, column] += 7
            assert (
                update(flat, values, offset, 2, row, column) == expected[2, row, column]
            )
            np.testing.assert_array_equal(values, expected)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_fortran_matrix_without_outer_axes():
    @ti.kernel
    def update(
        flat: ti.types.ndarray(ti.i32, ndim=1),
        matrix: ti.types.ndarray(ti.types.matrix(2, 3, ti.i32), ndim=0),
        row: ti.i32,
        column: ti.i32,
    ):
        flat[3] = 5
        matrix[None][row, column] += 2

    values = np.zeros((2, 3), dtype=np.int32, order="F")
    update(values.ravel(order="K"), values, 1, 1)
    expected = np.zeros_like(values)
    expected[1, 1] = 7
    np.testing.assert_array_equal(values, expected)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_fortran_matrix_alias_through_argpack():
    arguments = ti.types.argpack(
        flat=ti.types.ndarray(ti.i32, ndim=1),
        matrices=ti.types.ndarray(ti.types.matrix(2, 3, ti.i32), ndim=1),
    )

    @ti.kernel
    def update(increment: ti.template(), args: arguments):
        args.flat[22] = increment
        args.matrices[2][1, 2] += 2

    values = np.zeros((4, 2, 3), dtype=np.int32, order="F")
    packed = arguments(flat=values.ravel(order="K"), matrices=values)
    update(5, packed)
    assert values[2, 1, 2] == 7
    update(11, packed)
    assert values[2, 1, 2] == 13


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_fortran_matrix_alias_through_real_function():
    matrix_array = ti.types.ndarray(ti.types.matrix(2, 3, ti.i32), ndim=1)

    @ti.real_func
    def add(matrices: matrix_array, index: ti.i32, row: ti.i32, column: ti.i32):
        value = matrices[index]
        value[row, column] += 2
        matrices[index] = value

    @ti.kernel
    def update(
        flat: ti.types.ndarray(ti.i32, ndim=1),
        matrices: matrix_array,
        offset: ti.i32,
        row: ti.i32,
        column: ti.i32,
    ) -> ti.i32:
        flat[offset] += 5
        add(matrices, 2, row, column)
        return flat[offset]

    for order in ("F", "C", "F"):
        values = np.zeros((4, 2, 3), dtype=np.int32, order=order)
        offset = (
            2 * values.strides[0] + values.strides[1] + 2 * values.strides[2]
        ) // values.itemsize
        assert update(values.ravel(order="K"), values, offset, 1, 2) == 7
        assert values[2, 1, 2] == 7


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_readonly_alias_keeps_shared_staging_with_opaque_function_effects():
    array = ti.types.ndarray(ti.i32, ndim=2)

    @ti.real_func
    def read(source: array) -> ti.i32:
        return source[1, 1]

    @ti.kernel
    def update(source: array, output: array):
        output[1, 1] += 5
        output[2, 1] = read(source) + 2

    values = np.zeros((3, 2), dtype=np.int32, order="F")
    readonly = values.view()
    readonly.setflags(write=False)
    for expected in (5, 10):
        update(readonly, values)
        assert values[1, 1] == expected
        assert values[2, 1] == expected + 2
        assert not readonly.flags.writeable


@pytest.mark.parametrize("real,force", [(True, False), (False, True), (False, False)])
def test_fortran_whole_matrix_with_explicit_scalarization_options(real, force):
    ti.init(
        arch=ti.cpu,
        offline_cache=False,
        real_matrix_scalarize=real,
        force_scalarize_matrix=force,
    )
    try:
        matrix_array = ti.types.ndarray(ti.types.matrix(2, 3, ti.i32), ndim=1)

        @ti.kernel
        def copy(source: matrix_array, output: matrix_array):
            for i in source:
                output[i] = source[i] + 2

        source = np.arange(24, dtype=np.int32).reshape((4, 2, 3), order="F")
        output = np.zeros_like(source)
        copy(source, output)
        np.testing.assert_array_equal(output, source + 2)
    finally:
        ti.reset()


@test_utils.test(arch=ti.cpu, real_matrix_scalarize=False, force_scalarize_matrix=False)
def test_packed_staging_rejects_overlapping_layouts_before_launch():
    array = ti.types.ndarray(ti.i32, ndim=2)

    @ti.kernel
    def update(first: array, second: array):
        first[0, 0] += 5
        second[0, 0] += 2

    values = np.zeros((4, 3), dtype=np.int32, order="F")
    # Same address, dtype and shape, but a different component order.
    flat_view = values.ravel(order="K").reshape(values.shape)
    for args in ((values, flat_view), (flat_view, values), (values, values[:, 1:])):
        with pytest.raises(ti.TaichiRuntimeError, match="incompatible CPU staging layouts"):
            update(*args)
        np.testing.assert_array_equal(values, 0)
    update(values, values.view())
    assert values[0, 0] == 7
    update(values[:, :1], values[:, 1:])
    np.testing.assert_array_equal(values[0], [12, 2, 0])
