import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def fail_to_create_field(case):
    if case == "scalar_offset":
        ti.field(ti.f32, shape=3, offset=(0, 0))
    elif case == "vector_order":
        ti.Vector.field(2, ti.f32, shape=(2, 3), order="ii")
    elif case == "matrix_offset_without_shape":
        ti.Matrix.field(2, 2, ti.f32, offset=(0,))
    elif case == "scalar_grad":
        ti.field(ti.i32, shape=2, needs_grad=True)
    elif case == "mixed_dual":
        ti.Vector.field(2, [ti.f32, ti.i32], shape=2, needs_dual=True)
    elif case == "matrix_dtype":
        ti.Matrix.field(2, 2, [[ti.f32, ti.f32], [ti.f32, object()]], shape=2)
    elif case == "matrix_compute_type":
        ti.Vector.field(2, [ti.i32, ti.f32], shape=2)
    elif case == "struct_dtype":
        ti.Struct.field(
            {"good": ti.types.vector(2, ti.f32), "bad": object()},
            shape=2,
            needs_grad=True,
            needs_dual=True,
        )
    elif case == "nested_struct_grad":
        record = ti.types.struct(good=ti.types.vector(2, ti.f32), bad=ti.i32)
        ti.Struct.field({"first": ti.f32, "nested": record}, shape=2, needs_grad=True)
    elif case == "scalar_shape":
        ti.field(ti.f32, shape=(2, 0))
    elif case == "ordered_vector_shape":
        ti.Vector.field(2, ti.f32, shape=(2, 0), order="ij")
    elif case == "struct_shape":
        ti.Struct.field({"x": ti.f32}, shape=(2, 0))
    elif case == "offset_type":
        ti.field(ti.f32, shape=2, offset=(object(),))
    else:
        raise AssertionError(case)


@pytest.mark.parametrize(
    "case",
    [
        "scalar_offset",
        "vector_order",
        "matrix_offset_without_shape",
        "scalar_grad",
        "mixed_dual",
        "matrix_dtype",
        "matrix_compute_type",
        "struct_dtype",
        "nested_struct_grad",
        "scalar_shape",
        "ordered_vector_shape",
        "struct_shape",
        "offset_type",
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_failed_field_factory_preserves_running_and_pending_fields(case):
    old = ti.field(ti.i32, shape=())
    old[None] = 41

    @ti.kernel
    def advance():
        old[None] += 1

    advance()
    # Pending valid declarations must survive as well as materialized data.
    pending = ti.Vector.field(2, ti.f32, shape=2, needs_grad=True, needs_dual=True)
    runtime = ti.lang.impl.get_runtime()
    registrations = tuple(
        tuple(getattr(runtime, name)) for name in ("global_vars", "grad_vars", "dual_vars", "matrix_fields")
    )
    root = ti.lang.impl._root_fb
    children = tuple(root.root._get_children())
    with pytest.raises((ValueError, TypeError, RuntimeError, ti.TaichiCompilationError)):
        fail_to_create_field(case)

    assert ti.lang.impl.get_runtime() is runtime
    # Compare identity, since Expr.__eq__ creates a DSL expression.
    for name, before in zip(("global_vars", "grad_vars", "dual_vars", "matrix_fields"), registrations):
        assert [id(v) for v in getattr(runtime, name)] == [id(v) for v in before]
    assert [child._id for child in root.root._get_children()] == [child._id for child in children]
    advance()
    assert old[None] == 43
    pending.fill(2)
    pending.grad.fill(3)
    pending.dual.fill(4)
    np.testing.assert_array_equal(pending.to_numpy(), np.full((2, 2), 2))
    np.testing.assert_array_equal(pending.grad.to_numpy(), np.full((2, 2), 3))
    np.testing.assert_array_equal(pending.dual.to_numpy(), np.full((2, 2), 4))
    fresh = ti.Struct.field({"x": ti.f32, "tag": ti.i32}, shape=2)
    fresh.x.fill(5)
    fresh.tag.fill(7)
    assert fresh.x[0] == 5 and fresh.tag[0] == 7


@test_utils.test(arch=ti.cpu, materialize_fast_path=False, offline_cache=False)
def test_failed_factory_keeps_successful_unplaced_declaration():
    pending = ti.field(ti.f32, needs_grad=True)
    with pytest.raises(ti.TaichiRuntimeError):
        fail_to_create_field("scalar_grad")

    @ti.kernel
    def fill():
        for i in pending:
            pending[i] = i + 1

    with pytest.raises(RuntimeError, match="not placed"):
        fill()
    ti.root.dense(ti.i, 2).place(pending, pending.grad)
    fill()
    np.testing.assert_array_equal(pending.to_numpy(), [1, 2])


@test_utils.test(arch=ti.cpu)
def test_field_preparation_retains_integer_protocol_and_ordered_layout():
    class Index:
        def __index__(self):
            return 2

    values = ti.Matrix.field(
        2,
        2,
        [[ti.f32, ti.f32], [ti.f32, ti.f32]],
        shape=(np.int64(3), Index()),
        offset=(np.int32(-1), Index()),
        order="ji",
        layout=ti.Layout.SOA,
    )

    @ti.kernel
    def fill():
        for i, j in values:
            values[i, j] = ti.Matrix([[i + j, 1.5], [2.5, i - j]])

    fill()
    assert values.shape == (3, 2)
    assert values[-1, 2][0, 0] == 1
    assert values[-1, 2][0, 1] == 1.5
    assert values[1, 3][1, 1] == -2


@test_utils.test(arch=ti.cpu, require=ti.extension.quant_basic)
def test_field_preparation_retains_mixed_storage_types_with_shared_compute_type():
    # Storage types may differ: reuse the native compute-type rule rather
    # than requiring all component dtypes to be identical in Python.
    values = ti.Vector.field(2, [ti.types.quant.int(8), ti.types.quant.int(16)])
    packed = ti.BitpackedFields(max_num_bits=32)
    packed.place(values)
    ti.root.dense(ti.i, 2).place(packed)

    @ti.kernel
    def fill():
        for i in values:
            values[i] = ti.Vector([i + 3, i + 1024])

    fill()
    assert list(values[1]) == [4, 1025]


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_field_creation_failure_inside_autodiff_keeps_computation_usable():
    x = ti.field(ti.f32, shape=(), needs_grad=True, needs_dual=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True, needs_dual=True)
    x[None] = 3

    @ti.kernel
    def energy():
        loss[None] = x[None] * x[None]

    with ti.ad.Tape(loss):
        with pytest.raises(RuntimeError, match="same compute type"):
            fail_to_create_field("matrix_compute_type")
        energy()
    assert loss[None] == 9
    assert x.grad[None] == 6
    with ti.ad.FwdMode(loss=loss, param=x, seed=[1]):
        with pytest.raises(ValueError, match="Invalid data type"):
            fail_to_create_field("struct_dtype")
        energy()
    assert loss[None] == 9
    assert loss.dual[None] == 6
