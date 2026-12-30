import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def _vector(values, dtype=ti.f32):
    np_dtype = np.float64 if dtype == ti.f64 else np.float32
    values = np.asarray(values, dtype=np_dtype)
    result = ti.ndarray(dtype=dtype, shape=values.size)
    result.from_numpy(values)
    return result


def _fixed_csr(matrix, dtype):
    np_dtype = np.float64 if dtype == ti.f64 else np.float32
    matrix = np.asarray(matrix, dtype=np_dtype)
    rows, cols = matrix.shape
    row_offsets = [0]
    column_indices = []
    values = []
    for row in range(rows):
        for column in range(cols):
            if matrix[row, column] != 0:
                column_indices.append(column)
                values.append(matrix[row, column])
        row_offsets.append(len(values))
    offsets_array = ti.ndarray(ti.i32, shape=len(row_offsets))
    columns_array = ti.ndarray(ti.i32, shape=len(column_indices))
    values_array = ti.ndarray(dtype, shape=len(values))
    offsets_array.from_numpy(np.asarray(row_offsets, dtype=np.int32))
    columns_array.from_numpy(np.asarray(column_indices, dtype=np.int32))
    values_array.from_numpy(np.asarray(values, dtype=np_dtype))
    pattern = ti.linalg.SparsePattern.csr(
        rows, cols, offsets_array, columns_array
    )
    return pattern.matrix(values_array)


@test_utils.test(arch=ti.cpu, offline_cache=False)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_provider_neutral_minres_fixed_csr_reuses_workspace_and_generation(dtype):
    experimental = ti.linalg.experimental
    matrix_host = np.asarray(
        [
            [4.0, 1.0, 0.0, 0.0],
            [1.0, -3.0, 0.5, 0.0],
            [0.0, 0.5, 2.0, 1.0],
            [0.0, 0.0, 1.0, -2.0],
        ],
        dtype=np.float64 if dtype == ti.f64 else np.float32,
    )
    matrix = _fixed_csr(matrix_host, dtype)
    operator = ti.linalg.LinearOperator.from_sparse_matrix(
        matrix,
        traits=ti.linalg.OperatorTraits(
            self_adjoint=True, positive_definite=False, singular=False
        ),
    )
    exact = np.asarray(
        [1.0, -0.5, 2.0, 0.25],
        dtype=np.float64 if dtype == ti.f64 else np.float32,
    )
    rhs = _vector(matrix_host @ exact, dtype)
    plan = experimental.SolvePlan(
        operator, method="minres", max_iterations=20, atol=1e-10, rtol=1e-6
    )

    first = plan.solve(rhs)
    second = plan.solve(rhs)
    assert first.converged and second.converged
    np.testing.assert_allclose(
        second.solution.to_numpy(),
        exact,
        rtol=2e-5 if dtype == ti.f32 else 2e-12,
        atol=2e-5 if dtype == ti.f32 else 2e-12,
    )
    stats = plan.statistics()
    assert stats["identity"]["method"] == "minres"
    assert stats["identity"]["preconditioner_method"] == "identity"
    assert stats["identity"]["operator_action_provider"] == "forge_cpu_native"
    assert stats["operations"]["solve_calls"] == 2
    assert stats["operations"]["workspace_reuses"] == 1
    assert stats["operations"]["operator_generation_pins"] == 2
    assert stats["resources"]["persistent_vector_count"] == 9
    assert stats["resources"]["transient_solver_workspace_bytes"] == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_provider_neutral_minres_compiled_kernel_and_terminal_contracts():
    experimental = ti.linalg.experimental
    topology = ti.ndarray(ti.i32, shape=1)
    topology.from_numpy(np.asarray([0], dtype=np.int32))
    numeric = _vector([2.0, 1.0, 1.0, -1.0])

    @ti.kernel
    def symmetric_indefinite(
        active_size: ti.i32,
        topology_data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        numeric_data: ti.types.ndarray(dtype=ti.f32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        y[0] = numeric_data[0] * x[0] + numeric_data[1] * x[1]
        y[1] = numeric_data[2] * x[0] + numeric_data[3] * x[1]

    operator = ti.linalg.LinearOperator.from_kernel(
        symmetric_indefinite,
        2,
        topology,
        numeric=numeric,
        traits=ti.linalg.OperatorTraits(
            self_adjoint=True, positive_definite=False, singular=False
        ),
    )
    exact = np.asarray([1.5, -0.25], dtype=np.float32)
    rhs = _vector(np.asarray([[2.0, 1.0], [1.0, -1.0]]) @ exact)
    plan = experimental.SolvePlan(
        operator, method="minres", max_iterations=8, atol=1e-6
    )
    result = plan.solve(rhs)
    assert result.converged
    np.testing.assert_allclose(result.solution.to_numpy(), exact, atol=2e-5)
    assert plan.statistics()["identity"]["operator_action_provider"] == (
        "forge_compiled_taichi_kernel"
    )

    assert plan.statistics()["resources"]["persistent_vector_count"] == 11
    # Both compiled actions can share a single pair of staging ndarrays.
    inverse = ti.linalg.LinearOperator.from_kernel(
        symmetric_indefinite,
        2,
        topology,
        numeric=_vector([0.5, 0.0, 0.0, 1.0]),
        traits=ti.linalg.OperatorTraits.spd(),
    )
    custom = ti.linalg.SolvePlan(
        operator, method="minres", preconditioner=inverse, max_iterations=8, atol=1e-6
    )
    del inverse
    result = custom.solve(rhs)
    assert result.converged
    np.testing.assert_allclose(result.solution.to_numpy(), exact, atol=2e-5)
    assert custom.statistics()["resources"]["persistent_vector_count"] == 11

    exact_initial = _vector(exact)
    initial = plan.solve(rhs, initial_guess=exact_initial)
    assert initial.converged and initial.iterations == 0
    zero = plan.solve(_vector([0.0, 0.0]))
    assert zero.converged and zero.iterations == 0
    limited = experimental.SolvePlan(
        operator, method="minres", max_iterations=0, atol=1e-8
    ).solve(rhs)
    assert limited.reached_max_iterations and limited.iterations == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_provider_neutral_minres_trait_and_preconditioner_gates():
    experimental = ti.linalg.experimental
    matrix = _fixed_csr(np.diag([1.0, -2.0]).astype(np.float32), ti.f32)
    unknown = ti.linalg.LinearOperator.from_sparse_matrix(matrix)
    with pytest.raises(RuntimeError, match="self_adjoint=True"):
        experimental.SolvePlan(unknown, method="minres")

    singular = ti.linalg.LinearOperator.from_sparse_matrix(
        matrix,
        traits=ti.linalg.OperatorTraits(self_adjoint=True, singular=True),
    )
    with pytest.raises(RuntimeError, match="minimum-length"):
        experimental.SolvePlan(singular, method="minres")

    valid = ti.linalg.LinearOperator.from_sparse_matrix(
        matrix,
        traits=ti.linalg.OperatorTraits(
            self_adjoint=True, positive_definite=False, singular=False
        ),
    )
    with pytest.raises(RuntimeError, match="self_adjoint=True"):
        experimental.SolvePlan(valid, method="minres", preconditioner=unknown)
    explicit = experimental.SolvePlan(
        valid, method="minres", preconditioner=ti.linalg.identity(2)
    )
    assert explicit.solve(_vector([1.0, -2.0])).converged


def _indices(values):
    result = ti.ndarray(ti.i32, shape=len(values))
    result.from_numpy(np.array(values, dtype=np.int32))
    return result


def _cpu_fixed(dense, dtype, method):
    if method == "jacobi":
        return _fixed_csr(dense, dtype)
    pattern = ti.linalg.SparsePattern.bsr(
        2, 2, 2, _indices([0, 2, 4]), _indices([0, 1, 0, 1])
    )
    return pattern.matrix(_vector(_packed_values(dense, method), dtype))


def _packed_values(dense, method):
    if method == "block_jacobi":
        dense = dense.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3)
    return dense.reshape(-1)


def _cpu_plan(matrix, method, **options):
    operator = ti.linalg.LinearOperator.from_sparse_matrix(
        matrix, traits=ti.linalg.OperatorTraits(self_adjoint=True, positive_definite=False, singular=False)
    )
    return ti.linalg.SolvePlan(operator, method="minres", preconditioner=method, **options)


def _indefinite():
    # SPD diagonal blocks, nonsymmetric off-diagonal block and its transpose.
    return np.array([[4, 1, 7, 0.5], [1, 2, -0.5, 5], [7, -0.5, 5, 0.5], [0.5, 5, 0.5, 3]], dtype=np.float64)


@pytest.mark.parametrize("method", ["jacobi", "block_jacobi"])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_minres_builtin_reuses_workspace_and_refreshes(method, dtype):
    dense = _indefinite()
    matrix = _cpu_fixed(dense, dtype, method)
    rtol = 2e-5 if dtype == ti.f32 else 1e-12
    plan = _cpu_plan(matrix, method, max_iterations=16, atol=0, rtol=rtol)
    exact = np.array([1.25, -0.5, 0.25, 2.0])
    guess = _vector([0.5, 0.25, 0.0, -1.0], dtype)
    output = _vector(np.zeros(4), dtype)
    applications = 0
    for step in range(3):
        if step == 2:
            dense[0, 0] += 1
            dense[3, 3] += 2
            matrix.update_values(_vector(_packed_values(dense, method), dtype))
        rhs = _vector(dense @ exact, dtype)
        result = plan.solve(rhs, initial_guess=guess, out=output)
        assert result.converged
        applications += result.iterations + 1
        values = output.to_numpy()
        np.testing.assert_allclose(values, exact, rtol=5 * rtol, atol=5 * rtol)
        residual = np.linalg.norm(dense @ values - rhs.to_numpy())
        assert residual <= result.effective_tolerance * 1.1
        assert result.residual_norm == pytest.approx(residual, abs=4e-6 if dtype == ti.f32 else 1e-14)

    stats = plan.statistics()
    assert stats["identity"]["preconditioner_method"] == method
    assert stats["identity"]["preconditioner_behavior"] == "fixed_linear"
    assert stats["resources"]["preconditioner_ownership_scope"] == "solve_plan"
    assert stats["resources"]["persistent_vector_count"] == 9
    itemsize = 4 if dtype == ti.f32 else 8
    assert stats["resources"]["persistent_vector_reserved_bytes"] == 9 * 4 * itemsize
    assert stats["resources"]["transient_solver_workspace_bytes"] == 0
    operations = stats["operations"]
    assert operations["workspace_reuses"] == 2
    assert operations["preconditioner_apply_calls"] == applications
    assert operations["preconditioner_setup_calls"] == 1
    assert operations["preconditioner_update_successes"] == 1
    assert operations["preconditioner_generation_pins"] >= 3


@pytest.mark.parametrize("method", ["jacobi", "block_jacobi"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_minres_invalid_diagonal_refresh_is_recoverable(method):
    dense = _indefinite()
    bad = dense.copy()
    if method == "jacobi":
        bad[0, 0] = -4
    else:
        bad[0, 1] = bad[1, 0] = 5
    with pytest.raises(RuntimeError, match="positive"):
        _cpu_plan(_cpu_fixed(bad, ti.f64, method), method)
    matrix = _cpu_fixed(dense, ti.f64, method)
    with pytest.raises(RuntimeError, match="requires (CSR|BSR)"):
        _cpu_plan(matrix, "block_jacobi" if method == "jacobi" else "jacobi")
    plan = _cpu_plan(matrix, method, max_iterations=12, atol=1e-10)
    rhs = _vector(dense @ np.ones(4), ti.f64)
    assert plan.solve(rhs).converged
    matrix.update_values(_vector(_packed_values(bad, method), ti.f64))
    with pytest.raises(RuntimeError, match="positive"):
        plan.solve(rhs)
    matrix.update_values(_vector(_packed_values(dense, method), ti.f64))
    assert plan.solve(rhs).converged


@pytest.mark.parametrize("method", ["jacobi", "block_jacobi"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_minres_preconditioned_terminal_contracts(method):
    dense = _indefinite()
    matrix = _cpu_fixed(dense, ti.f64, method)
    plan = _cpu_plan(matrix, method, max_iterations=0, atol=1e-12)
    rhs = _vector(dense @ np.ones(4), ti.f64)
    assert plan.solve(rhs).reached_max_iterations
    assert plan.solve(rhs, initial_guess=_vector(np.ones(4), ti.f64)).converged
    assert plan.solve(_vector(np.zeros(4), ti.f64)).converged
    assert plan.statistics()["operations"]["preconditioner_apply_calls"] == 0


@pytest.mark.parametrize("method", ["jacobi", "block_jacobi"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_minres_scaled_system_checks_original_residual(method):
    # Congruence scaling preserves inertia. A small preconditioned
    # residual alone is not a certificate for the original system.
    scale = np.array([1.0, 8.0, 32.0, 128.0])
    dense = scale[:, None] * _indefinite() * scale
    matrix = _cpu_fixed(dense, ti.f64, method)
    rhs = _vector([1, -1, 2, 3], ti.f64)
    limited = _cpu_plan(matrix, method, max_iterations=1, atol=1e-10).solve(rhs)
    assert limited.reached_max_iterations and limited.iterations == 1
    assert limited.residual_norm == pytest.approx(np.linalg.norm(dense @ limited.solution.to_numpy() - rhs.to_numpy()))
    plan = _cpu_plan(matrix, method, max_iterations=16, atol=1e-10, rtol=0)
    result = plan.solve(rhs)
    assert result.converged
    assert np.linalg.norm(dense @ result.solution.to_numpy() - rhs.to_numpy()) <= 1e-10


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_minres_fixed_spd_action_on_indefinite_system(dtype):
    # A has negative diagonal entries. Apply the positive inverse of |A|.
    diagonal = np.array([-1.0, 4.0, -16.0, 64.0])
    matrix = _fixed_csr(np.diag(diagonal), dtype)
    inverse = _fixed_csr(np.diag(1.0 / np.abs(diagonal)), dtype)
    action = ti.linalg.aslinearoperator(inverse, traits=ti.linalg.OperatorTraits.spd())
    tol = 2e-5 if dtype == ti.f32 else 1e-12
    solver = _cpu_plan(matrix, action, max_iterations=2, atol=0.0, rtol=tol)
    exact = np.array([1.0, -0.25, 0.5, 0.125])
    guess = _vector([0.5, 0.5, 0.0, -0.25], dtype)
    for scale in (1.0, 2.0):
        if scale != 1:
            matrix.update_values(_vector(scale * diagonal, dtype))
            inverse.update_values(_vector(1 / np.abs(scale * diagonal), dtype))
        rhs = _vector(scale * diagonal * exact, dtype)
        result = solver.solve(rhs, initial_guess=guess)
        assert result.converged and result.iterations == 2
        residual = np.linalg.norm(scale * diagonal * result.solution.to_numpy() - rhs.to_numpy())
        assert residual <= result.effective_tolerance
        assert result.residual_norm == pytest.approx(residual, abs=tol)
    stats = solver.statistics()
    assert stats["identity"]["preconditioner_method"] == "linear_operator"
    assert stats["operations"]["preconditioner_apply_calls"] == 6
    assert stats["operations"]["preconditioner_numeric_generation_changes"] >= 1
    assert stats["resources"]["persistent_vector_count"] == 9


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_minres_compiled_preconditioner_lifecycle():
    @ti.kernel
    def multiply(
        count: ti.i32,
        topology: ti.types.ndarray(dtype=ti.i32, ndim=1),
        numeric: ti.types.ndarray(dtype=ti.f32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for i in range(count):
            y[i] = numeric[i] * x[topology[i]]

    action = ti.linalg.LinearOperator.from_kernel(
        multiply, 2, _indices([0, 1]), numeric=_vector([0.25, 0.5]),
        traits=ti.linalg.OperatorTraits.spd(),
    )
    target = ti.linalg.aslinearoperator(
        _fixed_csr(np.diag([4.0, -2.0]), ti.f32),
        traits=ti.linalg.OperatorTraits(self_adjoint=True, singular=False),
    )
    plan = ti.linalg.PreconditionerPlan(target, action).setup()
    solver = ti.linalg.SolvePlan(target, method="minres", preconditioner=plan, atol=1e-5)
    rhs = _vector([8.0, 2.0])
    assert solver.solve(rhs).converged
    pinned = plan.pin()
    action.update_numeric(
        _vector([0.125, 0.25]), expected_topology_version=1, expected_numeric_version=1,
    )
    with pytest.raises(RuntimeError, match="stale"):
        solver.solve(rhs)
    plan.update()
    np.testing.assert_allclose(pinned.apply(rhs).to_numpy(), [2.0, 1.0])
    np.testing.assert_allclose(plan.apply(rhs).to_numpy(), [1.0, 0.5])
    result = solver.solve(rhs)
    assert result.converged
    np.testing.assert_allclose(result.solution.to_numpy(), [2.0, -1.0], atol=1e-5)
    assert solver.statistics()["resources"]["persistent_vector_count"] == 11


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_minres_fixed_action_rejects_incompatible_plans():
    target = ti.linalg.identity(2)
    action = ti.linalg.identity(2)

    def build(preconditioner):
        return ti.linalg.SolvePlan(target, method="minres", preconditioner=preconditioner)

    with pytest.raises(RuntimeError, match="same dtype"):
        build(ti.linalg.identity(2, ti.f64))
    with pytest.raises(RuntimeError, match="map the operator range"):
        build(ti.linalg.identity(3))
    with pytest.raises(RuntimeError, match="different target"):
        build(ti.linalg.PreconditionerPlan(ti.linalg.identity(2), action).setup())
    with pytest.raises(RuntimeError, match="fixed_linear"):
        build(ti.linalg.PreconditionerPlan(target, action, behavior="variable_linear").setup())
    with pytest.raises(RuntimeError, match="positive_definite=True"):
        build(ti.linalg.aslinearoperator(
            _fixed_csr(np.diag([1.0, -1.0]), ti.f32),
            traits=ti.linalg.OperatorTraits(self_adjoint=True, positive_definite=False),
        ))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_minres_invalid_action_product_reports_breakdown():
    # An incorrect SPD attestation must not turn a negative norm into success.
    action = ti.linalg.aslinearoperator(
        _fixed_csr(np.diag([-1.0, 1.0]), ti.f32), traits=ti.linalg.OperatorTraits.spd()
    )
    solver = ti.linalg.SolvePlan(ti.linalg.identity(2), method="minres", preconditioner=action)
    result = solver.solve(_vector([1.0, 0.0]))
    assert result.breakdown and not result.converged
    assert result.residual_norm == 1.0
