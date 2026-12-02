"""Public ndarray annotations must describe both owned and external arrays."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def _external_array(values, provider):
    if provider == "torch":
        return pytest.importorskip("torch").from_numpy(values)
    return values


@pytest.mark.parametrize("alias", [float, int])
def test_builtin_annotation_follows_runtime_defaults(alias):
    ti.reset()
    annotation = ti.types.ndarray(alias, ndim=1)

    @ti.kernel
    def increment(values: annotation):
        for i in values:
            values[i] += 1

    try:
        # Reuse the same declaration across initialization and reset. Concrete
        # ti.f32/ti.i32 declarations remain concrete; only Python aliases follow
        # the runtime's defaults.
        for fp, ip in ((ti.f64, ti.i64), (ti.f32, ti.i32)):
            ti.init(arch=ti.cpu, default_fp=fp, default_ip=ip, offline_cache=False)
            dtype = fp if alias is float else ip
            np_dtype = {ti.f64: np.float64, ti.f32: np.float32, ti.i64: np.int64, ti.i32: np.int32}[dtype]
            expected = np.array([2, 5, 9], dtype=np_dtype)
            owned = ti.ndarray(dtype, shape=3)
            owned.from_numpy(expected)
            increment(owned)
            np.testing.assert_array_equal(owned.to_numpy(), expected + 1)
            other_dtype = {ti.f64: ti.f32, ti.f32: ti.f64, ti.i64: ti.i32, ti.i32: ti.i64}[dtype]
            wrong = ti.ndarray(other_dtype, shape=3)
            with pytest.raises(TypeError, match=r"Expect element type .* for argument values"):
                increment(wrong)
            ti.reset()
    finally:
        ti.reset()


@pytest.mark.parametrize("alias,np_dtype", [(float, np.float64), (int, np.int64)])
@pytest.mark.parametrize("provider", ["numpy", "torch"])
@test_utils.test(arch=ti.cpu, default_fp=ti.f64, default_ip=ti.i64)
def test_external_builtin_dtype_alias(alias, np_dtype, provider):
    @ti.kernel
    def increment(values: ti.types.ndarray(alias, ndim=1)):
        for i in values:
            values[i] += 1

    values = _external_array(np.array([2, 5, 9], dtype=np_dtype), provider)
    increment(values)
    increment(values)
    np.testing.assert_array_equal(values, [4, 7, 11])

    wrong = _external_array(np.array([2, 5, 9], dtype=np.float32 if alias is float else np.int32), provider)
    with pytest.raises(ValueError, match=r"argument values.*required array has dtype="):
        increment(wrong)
    np.testing.assert_array_equal(wrong, [2, 5, 9])


@pytest.mark.parametrize("ndim,shape", [(0, ()), (1, (3,))])
@pytest.mark.parametrize("provider", ["numpy", "torch"])
@test_utils.test(arch=ti.cpu)
def test_external_rank_without_dtype(ndim, shape, provider):
    @ti.kernel
    def increment(values: ti.types.ndarray(ndim=ndim)):
        for index in ti.grouped(values):
            values[index] += 1

    valid = _external_array(np.zeros(shape, dtype=np.int32), provider)
    increment(valid)
    np.testing.assert_array_equal(valid, np.ones(shape, dtype=np.int32))
    invalid = _external_array(np.zeros((2, 3), dtype=np.int32), provider)
    with pytest.raises(ValueError, match=rf"argument values.*required array has ndim={ndim}"):
        increment(invalid)
    np.testing.assert_array_equal(invalid, np.zeros_like(invalid))


@pytest.mark.parametrize("element_shape", [(3,), (2, 3)])
@pytest.mark.parametrize("provider", ["numpy", "torch"])
@test_utils.test(arch=ti.cpu)
def test_external_tensor_dtype_checked_after_successful_call(element_shape, provider):
    dtype = ti.types.vector(3, ti.f32) if len(element_shape) == 1 else ti.types.matrix(2, 3, ti.f32)

    @ti.kernel
    def increment(values: ti.types.ndarray(dtype, ndim=1)):
        for i in values:
            values[i] += 1

    valid = _external_array(np.zeros((4,) + element_shape, dtype=np.float32), provider)
    increment(valid)
    np.testing.assert_array_equal(valid, np.ones_like(valid))
    invalid = _external_array(np.zeros(valid.shape, dtype=np.float64), provider)
    with pytest.raises(ValueError, match=r"argument values.*required array has dtype=f32.*dtype=f64"):
        increment(invalid)
    np.testing.assert_array_equal(invalid, np.zeros_like(invalid))


@test_utils.test(arch=ti.cpu)
def test_external_partial_matrix_shape_keeps_fixed_extent():
    @ti.kernel
    def increment(values: ti.types.ndarray(ti.types.matrix(2, None), ndim=1)):
        for i in values:
            values[i] += 1

    # An unspecified scalar dtype and column count stay polymorphic.
    for columns, dtype in ((3, np.float32), (4, np.int32)):
        valid = np.zeros((5, 2, columns), dtype=dtype)
        increment(valid)
        np.testing.assert_array_equal(valid, np.ones_like(valid))
    invalid = np.zeros((5, 3, 4), dtype=np.float32)
    with pytest.raises(ValueError, match=r"argument values.*required element_shape="):
        increment(invalid)
    np.testing.assert_array_equal(invalid, np.zeros_like(invalid))


@test_utils.test(arch=ti.cpu)
def test_legacy_element_shape_and_untyped_copy_remain_supported():
    @ti.kernel
    def increment(values: ti.types.ndarray(element_shape=(3,), ndim=1)):
        for i in values:
            values[i] += 1

    source = np.arange(12, dtype=np.float64).reshape(4, 3)
    increment(source)
    np.testing.assert_array_equal(source, np.arange(12).reshape(4, 3) + 1)
    # Copy APIs use untyped inputs and still convert dtype. Kernel annotation
    # validation must not turn from_numpy() into an exact-dtype-only operation.
    owned = ti.Vector.ndarray(3, ti.f32, shape=4)
    field = ti.Vector.field(3, ti.f32, shape=4)
    owned.from_numpy(source)
    field.from_numpy(source)
    np.testing.assert_array_equal(owned.to_numpy(), source.astype(np.float32))
    np.testing.assert_array_equal(field.to_numpy(), source.astype(np.float32))


@test_utils.test(arch=ti.cpu)
def test_untyped_data_oriented_particle_input():
    # Reduced from taichi_elements' MPMSolver.seed_from_external_array:
    # callers supply NumPy positions and the kernel builds vector field values.
    @ti.data_oriented
    class Particles:
        def __init__(self):
            self.positions = ti.Vector.field(3, ti.f32, shape=4)

        @ti.kernel
        def load(self, positions: ti.types.ndarray()):
            for i in self.positions:
                self.positions[i] = ti.Vector([positions[i, 0], positions[i, 1], positions[i, 2]])

    particles = Particles()
    for dtype in (np.float32, np.float64):
        source = np.arange(12, dtype=dtype).reshape(4, 3) * 0.25
        particles.load(source)
        np.testing.assert_array_equal(particles.positions.to_numpy(), source.astype(np.float32))


@pytest.mark.parametrize("use_tape", [False, True])
@test_utils.test(arch=ti.cpu, default_fp=ti.f64)
def test_external_builtin_dtype_alias_with_gradients(use_tape):
    torch = pytest.importorskip("torch")

    @ti.kernel
    def squared_norm(values: ti.types.ndarray(float, ndim=1), loss: ti.types.ndarray(float, ndim=1)):
        for i in values:
            loss[0] += values[i] * values[i]

    values = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64, requires_grad=True)
    loss = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    if use_tape:
        with ti.ad.Tape(loss):
            squared_norm(values, loss)
    else:
        squared_norm(values, loss)
        # Forge deliberately allocates external gradients only when needed.
        assert values.grad is None and loss.grad is None
        loss.grad = torch.ones_like(loss)
        squared_norm.grad(values, loss)
    torch.testing.assert_close(loss.detach(), torch.tensor([14.0], dtype=torch.float64))
    torch.testing.assert_close(values.grad, 2 * values.detach())
