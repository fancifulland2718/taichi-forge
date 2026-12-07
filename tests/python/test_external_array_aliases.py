import gc
import weakref

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_compiling_kernel_releases_borrowed_array():
    @ti.func
    def increment(value):
        return value + 1

    @ti.kernel
    def update(values: ti.types.ndarray(ti.i32, ndim=1)):
        values[0] = increment(values[0])

    # A reusable specialization must not keep the first caller's storage
    # alive until Python next collects compiler reference cycles.
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        first = np.zeros(2, dtype=np.int32)
        ref = weakref.ref(first)
        update._primal.ensure_compiled(first)
        del first
        assert ref() is None
        second = np.full(4, 7, dtype=np.int32)
        update(second)
        assert second[0] == 8
    finally:
        if was_enabled:
            gc.enable()


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("separate_view", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_repeated_numpy_parameter_preserves_alias(order, separate_view):
    @ti.kernel
    def update(a: ti.types.ndarray(ti.i32, ndim=2), b: ti.types.ndarray(ti.i32, ndim=2)):
        # Serial operations make the required alias behavior unambiguous.
        a[0, 0] += 5
        b[0, 0] += 2

    values = np.zeros((3, 2), dtype=np.int32, order=order)
    alias = values.view() if separate_view else values
    update(values, alias)
    assert values[0, 0] == 7
    # A cached kernel must stage the current contents on every call.
    values[0, 0] = 11
    update(a=values, b=alias)
    assert values[0, 0] == 18


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_fortran_conversion_distinguishes_independent_storage():
    @ti.kernel
    def update(a: ti.types.ndarray(ti.i32, ndim=2), b: ti.types.ndarray(ti.i32, ndim=2)):
        a[0, 0] += 5
        b[0, 0] += 2

    first = np.zeros((3, 2), dtype=np.int32, order="F")
    second = np.full((3, 2), 10, dtype=np.int32, order="F")
    update(first, second)
    assert first[0, 0] == 5
    assert second[0, 0] == 12
    update(second, second.view())
    assert second[0, 0] == 19
    assert first[0, 0] == 5


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_fortran_alias_with_scalar_and_vector_annotations():
    @ti.kernel
    def update(
        scalars: ti.types.ndarray(ti.i32, ndim=2),
        vectors: ti.types.ndarray(ti.types.vector(2, ti.i32), ndim=1),
    ):
        scalars[0, 0] = 5
        vectors[0][0] += 2

    values = np.zeros((3, 2), dtype=np.int32, order="F")
    update(values, values.view())
    assert values[0, 0] == 7


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_fortran_alias_inside_argpack():
    array = ti.types.ndarray(ti.i32, ndim=2)
    arguments = ti.types.argpack(first=array, second=array)

    @ti.kernel
    def update(args: arguments):
        args.first[0, 0] = 5
        args.second[0, 0] += 2

    values = np.zeros((3, 2), dtype=np.int32, order="F")
    update(arguments(first=values, second=values.view()))
    assert values[0, 0] == 7
