"""External coefficients in field-based JVPs, shared by CPU and GPU AD."""
import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("source", ["numpy", "ndarray"])
@pytest.mark.parametrize("tier", ["fast", "full"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_forward_external_coefficients_jvp(source, tier):
    x = ti.field(ti.f32, shape=4, needs_dual=True)
    loss = ti.field(ti.f32, shape=(), needs_dual=True)
    values = np.array([0.2, -0.4, 0.7, 1.1], np.float32)
    direction = np.array([1, -2, 0.5, 3], np.float32)

    @ti.func
    def term(value, coefficient):
        return ti.sin(value * coefficient) + value * value * coefficient

    @ti.kernel(opt_level=tier)
    def evaluate(coefficients: ti.types.ndarray(ti.f32, 1)):
        for i in coefficients:
            loss[None] += term(x[i], coefficients[i])

    if source == "ndarray":
        coefficients = ti.ndarray(ti.f32, 4, needs_grad=True)
        coefficients.grad.fill(37)  # Reverse adjoints must not become duals.
    for scale in (1.0, -0.5):
        data = scale * np.array([2, -1, 0.5, 3], np.float32)
        if source == "numpy":
            coefficients = data.copy()
            coefficients.setflags(write=False)
        else:
            coefficients.from_numpy(data)
        x.from_numpy(values)
        loss[None] = 0
        with ti.ad.FwdMode(loss=loss, param=x, seed=direction):
            evaluate(coefficients)
        expected = np.sum(np.sin(values * data) + values**2 * data)
        expected_jvp = np.sum((np.cos(values * data) * data + 2 * values * data) * direction)
        assert loss[None] == pytest.approx(expected, rel=2e-5)
        assert loss.dual[None] == pytest.approx(expected_jvp, rel=2e-5)

        # Independent directional finite difference through the primal kernel.
        samples = []
        epsilon = 1e-3
        for sign in (-1, 1):
            x.from_numpy(values + sign * epsilon * direction)
            loss[None] = 0
            evaluate(coefficients)
            samples.append(loss[None])
        assert (samples[1] - samples[0]) / (2 * epsilon) == pytest.approx(expected_jvp, rel=2e-3, abs=1e-3)
        if source == "ndarray":
            np.testing.assert_array_equal(coefficients.to_numpy(), data)
            np.testing.assert_array_equal(coefficients.grad.to_numpy(), np.full(4, 37))
        else:
            np.testing.assert_array_equal(coefficients, data)


@pytest.mark.parametrize("matrix", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_forward_external_tensor_coefficients(matrix):
    x = ti.field(ti.f32, shape=(), needs_dual=True)
    loss = ti.field(ti.f32, shape=3, needs_dual=True)
    dtype = ti.types.matrix(2, 2, ti.f32) if matrix else ti.types.vector(4, ti.f32)
    coefficients = ti.ndarray(dtype, 3)
    values = np.arange(1, 13, dtype=np.float32).reshape((3, 2, 2) if matrix else (3, 4))
    coefficients.from_numpy(values)
    x[None] = 2

    @ti.kernel
    def evaluate(c: ti.types.ndarray(dtype, 1), component: ti.i32):
        for i in range(3):
            local = c[i] * x[None]
            if ti.static(matrix):
                loss[i] = local.sum() + c[i][component // 2, component % 2] * x[None] ** 2
            else:
                loss[i] = local.sum() + c[i][component] * x[None] ** 2

    flat = values.reshape(3, 4)
    for component in (0, 3):
        with ti.ad.FwdMode(loss=loss, param=x, seed=[-0.5]):
            evaluate(coefficients, component)
        np.testing.assert_allclose(loss.to_numpy(), 2 * flat.sum(axis=1) + 4 * flat[:, component])
        np.testing.assert_allclose(loss.dual.to_numpy(), -0.5 * (flat.sum(axis=1) + 4 * flat[:, component]))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_forward_passive_external_boundaries():
    x = ti.field(ti.f32, shape=(), needs_dual=True)
    loss = ti.field(ti.f32, shape=2, needs_dual=True)
    x[None] = -2
    c = ti.ndarray(ti.f32, 2)
    c.from_numpy(np.array([0, 2], np.float32))

    @ti.kernel
    def evaluate(c: ti.types.ndarray(ti.f32, 1)):
        loss[0] = x[None] + ti.sqrt(c[0])
        loss[1] = x[None] ** c[1]

    with ti.ad.FwdMode(loss=loss, param=x):
        evaluate(c)
    np.testing.assert_allclose(loss.to_numpy(), [-2, 4])
    np.testing.assert_allclose(loss.dual.to_numpy(), [1, -4])


@pytest.mark.parametrize("atomic", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_forward_external_intermediate_is_not_silently_constant(atomic):
    x = ti.field(ti.f32, shape=(), needs_dual=True)
    loss = ti.field(ti.f32, shape=(), needs_dual=True)
    intermediate = ti.ndarray(ti.f32, 1)
    x[None], loss[None], intermediate[0] = 2, 19, 7

    @ti.kernel
    def evaluate(a: ti.types.ndarray(ti.f32, 1)):
        for i in range(1):
            if ti.static(atomic):
                a[i] += x[None]
            else:
                a[i] = x[None]
            loss[None] += a[i] ** 2

    with pytest.raises(RuntimeError, match="Forward-mode autodiff.*external array.*dual"):
        with ti.ad.FwdMode(loss=loss, param=x):
            evaluate(intermediate)
    assert (x[None], loss[None], intermediate[0]) == (2, 19, 7)
    # A failed derivative compilation must leave ordinary primal use available.
    evaluate(intermediate)
    assert intermediate[0] == (9 if atomic else 2)
    assert loss[None] == (100 if atomic else 23)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_forward_external_integer_indices_and_outputs():
    x = ti.field(ti.f32, shape=2, needs_dual=True)
    loss = ti.field(ti.f32, shape=(), needs_dual=True)
    indices = ti.ndarray(ti.i32, 3)
    counts = ti.ndarray(ti.i32, 3)
    indices.from_numpy(np.array([1, 0, 1], np.int32))
    x.from_numpy(np.array([2, 3], np.float32))

    @ti.kernel
    def evaluate(indices: ti.types.ndarray(ti.i32, 1), counts: ti.types.ndarray(ti.i32, 1)):
        for i in indices:
            counts[i] = 0
            counts[i] += 1
            loss[None] += x[indices[i]] * (counts[i] + 1)

    with ti.ad.FwdMode(loss=loss, param=x, seed=[1, -1]):
        evaluate(indices, counts)
    assert loss[None] == 16
    assert loss.dual[None] == -2
    np.testing.assert_array_equal(counts.to_numpy(), [1, 1, 1])
