import numpy as np
import pytest

from taichi_forge.lang import impl

import taichi_forge as ti
from tests import test_utils


@test_utils.test()
def test_fill_scalar_field():
    n = 4
    m = 7
    val = ti.field(ti.i32, shape=(n, m))

    val.fill(2)
    for i in range(n):
        for j in range(m):
            assert val[i, j] == 2

    @ti.kernel
    def fill_in_kernel(v: ti.i32):
        val.fill(v)

    fill_in_kernel(3)
    for i in range(n):
        for j in range(m):
            assert val[i, j] == 3


@test_utils.test()
def test_fill_matrix_field_with_scalar():
    n = 4
    m = 7
    val = ti.Matrix.field(2, 3, ti.i32, shape=(n, m))

    val.fill(2)
    for i in range(n):
        for j in range(m):
            assert (val[i, j] == 2).all()

    @ti.kernel
    def fill_in_kernel(v: ti.i32):
        val.fill(v)

    fill_in_kernel(3)
    for i in range(n):
        for j in range(m):
            assert (val[i, j] == 3).all()


@test_utils.test()
def test_fill_matrix_field_with_matrix():
    n = 4
    m = 7
    val = ti.Matrix.field(2, 3, ti.i32, shape=(n, m))

    mat = ti.Matrix([[0, 1, 2], [2, 3, 4]])
    val.fill(mat)
    for i in range(n):
        for j in range(m):
            assert (val[i, j] == mat).all()

    @ti.kernel
    def fill_in_kernel(v: ti.types.matrix(2, 3, ti.i32)):
        val.fill(v)

    mat = ti.Matrix([[4, 5, 6], [6, 7, 8]])
    fill_in_kernel(mat)
    for i in range(n):
        for j in range(m):
            assert (val[i, j] == mat).all()


@test_utils.test()
def test_fill_vector_field_recompile():
    a = ti.Vector.field(2, ti.i32, shape=3)
    a.fill(ti.Vector([0, 0]))
    # Packed native zero fills don't compile a kernel. A backend that needs
    # the helper should reuse the first call's specialization.
    compiled = impl.get_runtime().get_num_compiled_functions()
    a.fill(ti.Vector([0, 0]))
    assert impl.get_runtime().get_num_compiled_functions() == compiled


def _check_wide_fill(dtype, np_dtype, values):
    scalar = ti.field(dtype, shape=4)
    vector = ti.Vector.field(2, dtype, shape=4)
    matrix = ti.Matrix.field(2, 2, dtype, shape=4)

    @ti.kernel
    def typed(value: dtype):
        for i in scalar:
            scalar[i] = value

    for value in values:
        expected = np.full(4, value, dtype=np_dtype)
        for write in (scalar.fill, typed):
            scalar.fill(0)
            write(value)
            np.testing.assert_array_equal(scalar.to_numpy().view(np.uint64), expected.view(np.uint64))
        scalar.from_numpy(expected)
        np.testing.assert_array_equal(scalar.to_numpy().view(np.uint64), expected.view(np.uint64))

    for field, shape in ((vector, (2,)), (matrix, (2, 2))):
        for value in values:
            field.fill(np_dtype(value))
            expected = np.full((4, *shape), value, dtype=np_dtype)
            np.testing.assert_array_equal(field.to_numpy().view(np.uint64), expected.view(np.uint64))
            element = np.full(shape, value, dtype=np_dtype)
            element.flat[0] = 0
            field.fill(element.tolist())
            expected = np.broadcast_to(element, (4, *shape))
            np.testing.assert_array_equal(field.to_numpy().view(np.uint64), expected.view(np.uint64))

    # Changing the value must reuse the compiled dispatch without waiting or
    # transferring the field through a host staging array.
    runtime = ti.lang.impl.get_runtime()
    compiled = runtime.get_num_compiled_functions()
    before = runtime.prog._runtime_statistics_snapshot()
    for value in values[:2]:
        scalar.fill(np_dtype(value))
        vector.fill([0, np_dtype(value)])
        matrix.fill(value)
    after = runtime.prog._runtime_statistics_snapshot()
    assert runtime.get_num_compiled_functions() == compiled
    assert after["synchronization"]["program_syncs"] == before["synchronization"]["program_syncs"]
    for key in ("host_to_device_bytes", "device_to_host_bytes"):
        assert after["transfer"][key] == before["transfer"][key]


@pytest.mark.parametrize(
    "dtype,np_dtype,values",
    [
        (ti.f64, np.float64, [1 + 2**-38, 1 + 2**-23, 1 + 2**-24, 1 + 2**-52, 2**35 + .25, 1e-50, 1e40, -0.0]),
        (ti.i64, np.int64, [2**31 - 1, 2**31, -2**31, -2**31 - 1, 2**32, 2**54 + 3, -2**63]),
        (ti.u64, np.uint64, [2**31 - 1, 2**31, 2**32 - 1, 2**32, 2**60 + 3, 2**64 - 1]),
    ],
)
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_fill_64_bit_parameters(dtype, np_dtype, values):
    if ti.cfg.arch == ti.vulkan:
        cap = "spirv_has_float64" if dtype == ti.f64 else "spirv_has_int64"
        if not impl.get_runtime().prog.get_device_caps().get(cap):
            pytest.skip(f"Vulkan device lacks {cap}")
    _check_wide_fill(dtype, np_dtype, values)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], exclude=[(ti.vulkan, "Darwin")], offline_cache=False)
def test_fill_wide_sparse_and_zero_dimensional():
    if ti.cfg.arch == ti.vulkan and not impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan device lacks shaderFloat64")
    scalar = ti.field(ti.f64, shape=())
    vector = ti.Vector.field(2, ti.f64, shape=())
    sparse = ti.field(ti.f64)
    ti.root.pointer(ti.i, 2).dense(ti.i, 2).place(sparse)
    value = 1 + 2**-41
    sparse[1] = 2
    sparse.fill(value)
    scalar.fill(value)
    vector.fill([value, -value])
    np.testing.assert_array_equal(sparse.to_numpy(), [value, value, 0, 0])
    assert scalar.to_numpy().item() == value
    np.testing.assert_array_equal(vector.to_numpy(), [value, -value])
