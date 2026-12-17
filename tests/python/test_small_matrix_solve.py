import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def _require_precision(dtype):
    if dtype == ti.f64 and ti.cfg.arch == ti.vulkan:
        if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
            pytest.skip("Vulkan device lacks shaderFloat64")


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("dtype,fp,exponent", [(ti.f32, np.float32, 80), (ti.f64, np.float64, 600)])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False, debug=False)
def test_scaled_small_inverse(n, dtype, fp, exponent):
    _require_precision(dtype)

    @ti.kernel
    def run(inputs: ti.types.ndarray(dtype, 3), output: ti.types.ndarray(dtype, 3)):
        for i in range(inputs.shape[0]):
            a = ti.Matrix([[inputs[i, r, c] for c in ti.static(range(n))] for r in ti.static(range(n))])
            inv = a.inverse()
            for r, c in ti.static(ti.ndrange(n, n)):
                output[i, r, c] = inv[r, c]

    identity = np.eye(n, dtype=fp)
    high, low = fp(2.0**exponent), fp(2.0**-exponent)
    # A common scale would lose the smaller row before forming the minors.
    mixed = np.roll(np.diag([high, low] + [fp(1)] * (n - 2)), 1, axis=0)
    dense = identity + fp(0.25) * np.roll(identity, 1, axis=0)
    values = np.stack([high * identity, low * identity, mixed, high * dense, low * dense, 0 * identity])
    output = np.empty_like(values)
    run(values, output)
    np.testing.assert_array_equal(output[0], low * identity)
    np.testing.assert_array_equal(output[1], high * identity)
    for a, inv in zip(values[:-1], output[:-1]):
        np.testing.assert_allclose(a @ inv, identity, rtol=0, atol=8 * np.finfo(fp).eps)
    assert np.isnan(output[-1]).all()


@pytest.mark.parametrize("n", [1, 5, 9, 16, 32])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_pivoted_solve_and_inverse(n, dtype):
    _require_precision(dtype)
    np_dtype = np.float32 if dtype == ti.f32 else np.float64
    rng = np.random.default_rng(318)
    values = rng.normal(size=(n, n)) * 0.2 + np.eye(n) * (n + 1)
    values = np.roll(values, 1, axis=0).astype(np_dtype)
    # Require a row exchange rather than relying on nonzero diagonal entries.
    if n > 1:
        values[0, 0] = 0
    rhs = rng.normal(size=n).astype(np_dtype)
    solution = np.zeros(n, dtype=np_dtype)
    inv = np.zeros((n, n), dtype=np_dtype)

    @ti.kernel
    def run(
        a: ti.types.ndarray(dtype=dtype, ndim=2),
        b: ti.types.ndarray(dtype=dtype, ndim=1),
        x: ti.types.ndarray(dtype=dtype, ndim=1),
        result: ti.types.ndarray(dtype=dtype, ndim=2),
    ):
        local_a = ti.Matrix([[a[i, j] for j in ti.static(range(n))] for i in ti.static(range(n))])
        local_b = ti.Vector([b[i] for i in ti.static(range(n))])
        local_x = ti.solve(local_a, local_b, dt=dtype)
        local_inv = local_a.inverse()
        for i in range(n):
            x[i] = local_x[i]
            for j in range(n):
                result[i, j] = local_inv[i, j]

    run(values, rhs, solution, inv)
    tolerance = 3e-6 if dtype == ti.f32 else 2e-12
    np.testing.assert_allclose(solution, np.linalg.solve(values, rhs), rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(inv, np.linalg.inv(values), rtol=tolerance, atol=tolerance)
    residual = np.linalg.norm(values @ solution - rhs, np.inf)
    scale = np.linalg.norm(values, np.inf) * np.linalg.norm(solution, np.inf) + np.linalg.norm(rhs, np.inf)
    assert residual / scale < tolerance
    np.testing.assert_allclose(values @ inv, np.eye(n), rtol=tolerance, atol=tolerance)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_batched_solve_is_local_and_four_by_four_boundary():
    output = ti.ndarray(ti.f32, shape=(8, 4))

    @ti.kernel
    def run(output: ti.types.ndarray(dtype=ti.f32, ndim=2)):
        for batch in range(8):
            a = ti.Matrix([[0.0, 2.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 4.0, 0.0], [0.0, 0.0, 0.0, 5.0]])
            b = ti.Vector([2.0, 3.0, 4.0, 5.0]) * (batch + 1)
            x = ti.solve(a, b)
            for i in range(4):
                output[batch, i] = x[i]

    run(output)
    np.testing.assert_allclose(output.to_numpy(), np.repeat(np.arange(1, 9)[:, None], 4, axis=1))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, debug=False, fast_math=False)
def test_singular_large_inverse_returns_nan():
    @ti.kernel
    def run() -> ti.f32:
        a = ti.Matrix.zero(ti.f32, 5, 5)
        return a.inverse()[0, 0]

    assert np.isnan(run())


@test_utils.test(arch=ti.cpu, offline_cache=False, debug=True)
def test_singular_large_solve_debug_assertion():
    @ti.kernel
    def run() -> ti.f32:
        a = ti.Matrix.zero(ti.f32, 9, 9)
        b = ti.Vector.zero(ti.f32, 9)
        return ti.solve(a, b)[0]

    with pytest.raises(ti.TaichiAssertionError, match="Matrix is singular"):
        run()


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=ti.cpu, debug=True, fast_math=False, offline_cache=False)
def test_two_by_two_singular_pivot_warning(dtype, capfd):
    @ti.kernel
    def run(a: dtype, b: dtype, c: dtype, d: dtype) -> ti.types.vector(2, dtype):
        return ti.solve(ti.Matrix([[a, b], [c, d]]), ti.Vector([1, 1]), dtype)

    for matrix, pivot in [((0, 1, 0, 1), "First"), ((1, 0, 0, 0), "Last"), ((1, 1, 1, 1), "Last")]:
        np.testing.assert_array_equal(run(*matrix).to_numpy(), [0, 0])
        assert f"Matrix is singular in linear solve. {pivot} pivot is zero" in capfd.readouterr().out
    # The warning must leave the runtime usable, including a required row swap.
    np.testing.assert_array_equal(run(0, 1, 1, 0).to_numpy(), [1, 1])
    assert "singular" not in capfd.readouterr().out


@pytest.mark.parametrize("n", [3, 9])
@test_utils.test(arch=ti.cpu)
def test_host_inverse_preserves_input_and_pivots(n):
    values = np.roll(np.diag(np.arange(1, n + 1, dtype=np.float64)), 1, axis=0)
    matrix = ti.Matrix(values)
    result = matrix.inverse().to_numpy()
    np.testing.assert_allclose(result, np.linalg.inv(values))
    np.testing.assert_array_equal(matrix.to_numpy(), values)


@test_utils.test(arch=ti.cpu)
def test_large_solve_rejects_nonsquare_and_rhs_shape():
    @ti.kernel
    def nonsquare():
        a = ti.Matrix.zero(ti.f32, 4, 5)
        b = ti.Vector.zero(ti.f32, 4)
        print(ti.solve(a, b))

    @ti.kernel
    def wrong_rhs():
        a = ti.Matrix.identity(ti.f32, 5)
        b = ti.Matrix.zero(ti.f32, 5, 2)
        print(ti.solve(a, b))

    with pytest.raises(ti.TaichiCompilationError, match="Only square matrix"):
        nonsquare()
    with pytest.raises(ti.TaichiCompilationError, match="must be a vector"):
        wrong_rhs()
