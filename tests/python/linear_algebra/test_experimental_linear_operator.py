import threading

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.lang import impl
from tests import test_utils


def _vector(values):
    values = np.asarray(values, dtype=np.float32)
    result = ti.ndarray(ti.f32, shape=values.size)
    result.from_numpy(values)
    return result


def _fixed_diagonal(values):
    values = np.asarray(values, dtype=np.float32)
    size = values.size
    row_offsets = ti.ndarray(ti.i32, shape=size + 1)
    column_indices = ti.ndarray(ti.i32, shape=size)
    numeric = ti.ndarray(ti.f32, shape=size)
    row_offsets.from_numpy(np.arange(size + 1, dtype=np.int32))
    column_indices.from_numpy(np.arange(size, dtype=np.int32))
    numeric.from_numpy(values)
    pattern = ti.linalg.SparsePattern.csr(
        size, size, row_offsets, column_indices
    )
    return pattern.matrix(numeric)


def _fixed_csr(dense):
    dense = np.asarray(dense, dtype=np.float32)
    rows, columns = dense.shape
    row_offsets = ti.ndarray(ti.i32, shape=rows + 1)
    column_indices = ti.ndarray(ti.i32, shape=rows * columns)
    numeric = ti.ndarray(ti.f32, shape=rows * columns)
    row_offsets.from_numpy(
        np.arange(0, rows * columns + 1, columns, dtype=np.int32)
    )
    column_indices.from_numpy(
        np.tile(np.arange(columns, dtype=np.int32), rows)
    )
    numeric.from_numpy(dense.reshape(-1))
    return ti.linalg.SparsePattern.csr(rows, columns, row_offsets, column_indices).matrix(numeric)


def _kernel_identity(size):
    topology = ti.ndarray(ti.i32, shape=1)
    topology.fill(0)

    @ti.kernel
    def apply_identity(
        active_size: ti.i32,
        topology_data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for index in range(active_size):
            y[index] = x[index]

    return ti.linalg.LinearOperator.from_kernel(apply_identity, size, topology, traits=ti.linalg.OperatorTraits.spd())


def _kernel_diagonal(values):
    values = np.asarray(values, dtype=np.float32)
    topology = ti.ndarray(ti.i32, shape=1)
    topology.fill(0)
    numeric = ti.ndarray(ti.f32, shape=values.size)
    numeric.from_numpy(values)

    @ti.kernel
    def apply_diagonal(
        active_size: ti.i32,
        topology_data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        numeric_data: ti.types.ndarray(dtype=ti.f32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for index in range(active_size):
            y[index] = numeric_data[index] * x[index]

    return ti.linalg.LinearOperator.from_kernel(
        apply_diagonal,
        values.size,
        topology,
        numeric=numeric,
        traits=ti.linalg.OperatorTraits.spd(),
    )


def test_cuda_device_convergent_capabilities_are_provider_specific():
    from taichi_forge.linalg._runtime import _cuda_device_convergent_status

    capability = {
        "driver_version_eligible": True,
        "conditional_graph_symbols_loaded": True,
        "device_setter_lowering_compiled": True,
        "general_device_setter_lowering_compiled": True,
        "runtime_path_compiled": True,
        "cublas_workspace_symbol_loaded": False,
    }

    stored_available, stored_reason, stored_prerequisites = (
        _cuda_device_convergent_status(capability, "stored")
    )
    assert not stored_available
    assert stored_reason == "cublas_user_workspace_symbol_not_loaded"
    assert "cuBLAS user-workspace support" in stored_prerequisites

    kernel_available, kernel_reason, kernel_prerequisites = (
        _cuda_device_convergent_status(capability, "kernel")
    )
    assert kernel_available
    assert kernel_reason == "none"
    assert all("cuBLAS" not in item for item in kernel_prerequisites)

    capability["general_device_setter_lowering_compiled"] = False
    kernel_available, kernel_reason, _ = _cuda_device_convergent_status(
        capability, "kernel"
    )
    assert not kernel_available
    assert kernel_reason == "cuda_conditional_setter_lowering_not_compiled"


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_experimental_identity_composition_and_apply():
    experimental = ti.linalg.experimental
    identity = ti.linalg.identity(4)
    values = _vector([1.0, -2.0, 3.0, 0.5])

    np.testing.assert_allclose(
        identity.apply(values).to_numpy(), values.to_numpy()
    )
    np.testing.assert_allclose(
        identity.adjoint().apply(values).to_numpy(), values.to_numpy()
    )
    np.testing.assert_allclose(
        (2.0 * identity + identity).apply(values).to_numpy(),
        3.0 * values.to_numpy(),
    )
    np.testing.assert_allclose(
        (2.0 * identity).compose(identity).apply(values).to_numpy(),
        2.0 * values.to_numpy(),
    )

    blocks = ti.linalg.block_diagonal(
        (ti.linalg.identity(2), ti.linalg.identity(3))
    )
    block_input = _vector([1.0, 2.0, -3.0, 4.0, 5.0])
    np.testing.assert_allclose(
        blocks.apply(block_input).to_numpy(), block_input.to_numpy()
    )
    assert identity.shape == (4, 4)
    assert identity.dtype == ti.f32
    assert identity.capabilities.adjoint_apply
    assert identity.traits["positive_definite"]["value"]
    with pytest.raises(TypeError):
        identity.traits["positive_definite"]["value"] = False

    f64_identity = ti.linalg.identity(4, dtype=ti.f64)
    f64_values = ti.ndarray(ti.f64, shape=4)
    f64_values.from_numpy(np.asarray([1.0, -2.0, 3.0, 0.5], dtype=np.float64))
    f64_composed = (2.0 * f64_identity + f64_identity).compose(f64_identity)
    np.testing.assert_allclose(
        f64_composed.apply(f64_values).to_numpy(),
        3.0 * f64_values.to_numpy(),
        rtol=1.0e-12,
    )
    assert f64_composed.capabilities.persistent_workspace


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_fixed_layout_block_diagonal_uses_direct_subranges():
    blocks = ti.linalg.block_diagonal((_kernel_identity(2), _kernel_identity(3)))
    source_values = np.asarray([1.0, 2.0, -3.0, 4.0, 5.0], np.float32)
    source = _vector(source_values)
    np.testing.assert_allclose(blocks.apply(source).to_numpy(), source_values)
    assert blocks.capabilities.dense_storage_operands
    assert blocks.capabilities.dense_storage_affine_operands


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_fixed_layout_block_diagonal_is_a_recordable_solveplan_operator_and_preconditioner():
    diagonal = np.asarray([2.0, 4.0, 3.0, 5.0, 7.0], np.float32)
    operator = ti.linalg.block_diagonal(
        (_kernel_diagonal(diagonal[:2]), _kernel_diagonal(diagonal[2:]))
    )
    preconditioner = ti.linalg.block_diagonal(
        (
            _kernel_diagonal(1.0 / diagonal[:2]),
            _kernel_diagonal(1.0 / diagonal[2:]),
        )
    )
    options = {}
    if impl.current_cfg().arch in (ti.cuda, ti.vulkan):
        options["execution_policy"] = "device_convergent"
    plan = ti.linalg.experimental.SolvePlan(
        operator,
        method="pcg",
        preconditioner=preconditioner,
        max_iterations=8,
        atol=1e-6,
        **options,
    )
    expected = np.asarray([0.5, -1.0, 2.0, 1.5, -0.25], np.float32)
    rhs = _vector(diagonal * expected)
    gpu = impl.current_cfg().arch in (ti.cuda, ti.vulkan)
    if gpu:
        assert plan.prepare_telemetry("summary") is plan
    submission = plan.submit(rhs, telemetry="summary" if gpu else False)
    result = submission.result()
    assert result.converged
    assert result.iterations == 1
    np.testing.assert_allclose(
        result.solution.to_numpy(), expected, rtol=2e-5, atol=2e-5
    )
    stats = plan.statistics()
    if gpu:
        assert stats["submission"]["execution_path"] == "cached_graph_submission"
        assert stats["submission"]["graphs_materialized"] == 1
        telemetry = submission.telemetry()
        assert telemetry.gpu_duration_ns is None
        assert telemetry.gpu_timestamp_status == "disabled_by_mode"


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_experimental_cg_and_bicgstab_reuse_plans():
    experimental = ti.linalg.experimental
    operator = 2.0 * ti.linalg.identity(4)
    rhs = _vector([2.0, -4.0, 6.0, 1.0])
    expected = rhs.to_numpy() / 2.0

    cg = experimental.SolvePlan(
        operator, method="cg", max_iterations=8, atol=1e-6
    )
    first = cg.solve(rhs)
    second = cg.solve(rhs)
    assert first.converged and second.converged
    np.testing.assert_allclose(second.solution.to_numpy(), expected)
    cg_stats = cg.statistics()
    assert cg_stats["operations"]["solve_calls"] == 2
    assert cg_stats["operations"]["workspace_reuses"] == 1

    bicgstab = experimental.SolvePlan(
        operator, method="bicgstab", max_iterations=8, atol=1e-6
    )
    result = bicgstab.solve(rhs)
    assert result.converged
    np.testing.assert_allclose(result.solution.to_numpy(), expected)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_experimental_bicgstab_fixed_linear_right_preconditioner():
    experimental = ti.linalg.experimental
    dense = np.asarray(
        [[40.0, 2.0, 0.0], [-3.0, 5.0, 1.0], [0.0, -1.0, 0.5]],
        dtype=np.float32,
    )
    inverse_action = np.diag(1.0 / np.diag(dense)).astype(np.float32)
    inverse_action[0, 1] = np.float32(-0.01)
    operator = ti.linalg.aslinearoperator(_fixed_csr(dense))
    preconditioner = ti.linalg.aslinearoperator(
        _fixed_csr(inverse_action),
        traits=ti.linalg.OperatorTraits(self_adjoint=False, singular=False),
    )
    exact = np.asarray([0.75, -1.25, 2.0], dtype=np.float32)
    plan = experimental.SolvePlan(
        operator,
        method="bicgstab",
        preconditioner=preconditioner,
        max_iterations=12,
        atol=2e-5,
    )

    first = plan.solve(_vector(dense @ exact))
    second = plan.solve(_vector(dense @ exact))
    assert first.converged and second.converged
    assert first.breakdown_reason == "none"
    np.testing.assert_allclose(
        second.solution.to_numpy(), exact, rtol=3e-5, atol=3e-5
    )
    stats = plan.statistics()
    assert stats["identity"]["preconditioning_side"] == "right"
    assert stats["identity"]["preconditioner_method"] == "linear_operator"
    assert stats["identity"]["preconditioner_behavior"] == "fixed_linear"
    assert stats["identity"]["last_breakdown_reason"] == "none"
    assert stats["operations"]["preconditioner_apply_calls"] > 0
    assert stats["operations"]["preconditioner_update_noops"] == 2
    assert stats["resources"]["persistent_vector_count"] == 10
    assert stats["resources"]["transient_solver_workspace_bytes"] == 0


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_experimental_kernel_traits_numeric_update_and_cg():
    experimental = ti.linalg.experimental
    size = 4
    topology = ti.ndarray(ti.i32, shape=size)
    numeric = _vector([2.0, 3.0, 5.0, 7.0])
    topology.from_numpy(np.arange(size, dtype=np.int32))

    @ti.kernel
    def diagonal(
        active_size: ti.i32,
        topology_data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        numeric_data: ti.types.ndarray(dtype=ti.f32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for index in range(active_size):
            y[index] = numeric_data[index] * x[topology_data[index]]

    unknown = ti.linalg.LinearOperator.from_kernel(
        diagonal, size, topology, numeric=numeric
    )
    with pytest.raises(RuntimeError, match="self_adjoint=True"):
        experimental.SolvePlan(unknown, method="cg")

    operator = ti.linalg.LinearOperator.from_kernel(
        diagonal,
        size,
        topology,
        numeric=numeric,
        traits=ti.linalg.OperatorTraits.spd(),
    )
    exact = np.asarray([0.5, -1.0, 2.0, 1.5], dtype=np.float32)
    rhs = _vector(numeric.to_numpy() * exact)
    plan = experimental.SolvePlan(operator, max_iterations=16)
    capabilities = plan.execution_capabilities()
    batching = capabilities["automatic_solver_batching"]
    if impl.current_cfg().arch == ti.cpu:
        assert capabilities["default_execution_policy"] == (
            "host_each_iteration"
        )
        assert not batching["selected"] and not batching["qualified"]
    elif impl.current_cfg().arch == ti.cuda:
        assert capabilities["default_execution_policy"] == (
            "host_check_every_k"
        )
        assert capabilities["bounded_convergent"]["supported"]
        assert capabilities["device_convergent"]["provider_qualified"]
        assert not capabilities["device_convergent"][
            "automatic_selection_qualified"
        ]
        assert batching["selected"] and batching["qualified"]
        assert not capabilities["automatic_solver_replay"]["selected"]
    else:
        assert capabilities["default_execution_policy"] == (
            "device_convergent"
        )
        assert not batching["selected"] and batching["qualified"]
        assert capabilities["automatic_solver_replay"]["selected"]
        assert capabilities["automatic_solver_replay"]["qualified"]
        assert capabilities["automatic_solver_replay"]["primitive"] == (
            "vulkan_structured_graph"
        )
        assert capabilities["device_convergent"][
            "automatic_selection_qualified"
        ]
    result = plan.solve(rhs)
    if impl.current_cfg().arch == ti.cuda:
        stats = plan.statistics()
        assert stats["identity"]["solver_execution_policy"] == (
            "host_check_every_k"
        )
        assert stats["operations"]["solver_chunk_direct_submissions"] > 0
        if capabilities["device_convergent"]["supported"]:
            assert capabilities["device_convergent"]["qualification_scope"] == (
                "explicit_only"
            )
            assert capabilities["device_convergent"][
                "automatic_selection_unavailable_reason"
            ] == "compiled_kernel_graph_krylov_not_latency_qualified"
            device_plan = experimental.SolvePlan(
                operator,
                max_iterations=16,
                execution_policy="device_convergent",
            )
            device_result = device_plan.solve(rhs)
            device_stats = device_plan.statistics()
            assert device_result.converged
            assert device_stats["identity"]["solver_execution_policy"] == (
                "device_convergent"
            )
            assert device_stats["identity"]["solver_control_path"] == (
                "generic_structured_graph"
            )
            assert device_stats["identity"]["reduction_strategy"] == (
                "block_shared_two_stage"
            )
            assert device_stats["resources"]["reduction_partial_count"] == 1
            assert device_stats["resources"]["reduction_workspace_bytes"] == 8
            assert device_stats["operations"]["host_scalar_readbacks"] == 1
            device_initial = device_plan.solve(
                rhs, initial_guess=_vector(exact)
            )
            assert device_initial.converged and device_initial.iterations == 0
    elif impl.current_cfg().arch == ti.vulkan:
        stats = plan.statistics()
        assert stats["identity"]["solver_execution_policy"] == (
            "device_convergent"
        )
        assert stats["identity"]["solver_control_path"] == (
            "generic_structured_graph"
        )
        assert stats["identity"]["backend_family"] == "vulkan"
        assert stats["operations"]["host_scalar_readbacks"] == 1
    assert result.converged
    np.testing.assert_allclose(result.solution.to_numpy(), exact, rtol=2e-4)

    exact_initial = plan.solve(rhs, initial_guess=_vector(exact))
    assert exact_initial.converged and exact_initial.iterations == 0

    if impl.current_cfg().arch == ti.cuda:
        zero_budget_options = {}
        if capabilities["device_convergent"]["supported"]:
            zero_budget_options["execution_policy"] = "device_convergent"
        zero_budget = experimental.SolvePlan(
            operator, max_iterations=0, atol=1e-12, **zero_budget_options
        ).solve(rhs)
        assert zero_budget.reached_max_iterations
        assert zero_budget.iterations == 0

    updated = _vector([4.0, 6.0, 10.0, 14.0])
    operator.update_numeric(
        updated,
        expected_topology_version=1,
        expected_numeric_version=1,
    )
    np.testing.assert_allclose(
        operator.apply(_vector(np.ones(size))).to_numpy(), updated.to_numpy()
    )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_recordable_operator_scale_sum_compose_and_workspace_reuse():
    size = 8
    topology = ti.ndarray(ti.i32, shape=size)
    topology.from_numpy(np.arange(size, dtype=np.int32))
    diagonal = _vector(np.linspace(1.5, 3.25, size, dtype=np.float32))

    @ti.kernel
    def diagonal_apply(
        active_size: ti.i32,
        topology_data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        numeric_data: ti.types.ndarray(dtype=ti.f32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for index in range(active_size):
            y[index] = numeric_data[index] * x[topology_data[index]]

    base = ti.linalg.LinearOperator.from_kernel(
        diagonal_apply,
        size,
        topology,
        numeric=diagonal,
        traits=ti.linalg.OperatorTraits.spd(),
    )
    composed = (2.0 * base + base).compose(base)
    values = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    source = _vector(values)
    output = ti.ndarray(ti.f32, shape=size)
    expected = 3.0 * diagonal.to_numpy() ** 2 * values

    composed.apply(source, out=output)
    composed.apply(source, out=output)
    np.testing.assert_allclose(output.to_numpy(), expected, rtol=2e-5)

    input_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "input", ti.f32, ndim=1)
    output_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output", ti.f32, ndim=1)
    builder = ti.graph.GraphBuilder()
    builder.append_native(composed.graph_action(input_arg, output_arg))
    graph = builder.compile()
    graph.run({"input": source, "output": output})
    first_memory = graph.execution_stats().memory
    graph.run({"input": source, "output": output})
    second_memory = graph.execution_stats().memory
    np.testing.assert_allclose(output.to_numpy(), expected, rtol=2e-5)
    assert first_memory.transient_temporary_bytes == size * 8
    assert first_memory.temporary_plan_materialized
    assert first_memory.temporary_arena_allocations == 1
    assert second_memory.temporary_arena_allocations == 1
    assert second_memory.temporary_arena_reuses >= 1

    second_values = values + 0.25
    second_source = _vector(second_values)
    first_async_output = ti.ndarray(ti.f32, shape=size)
    second_async_output = ti.ndarray(ti.f32, shape=size)
    first_ticket = graph.submit({"input": source, "output": first_async_output})
    second_ticket = graph.submit(
        {"input": second_source, "output": second_async_output}
    )
    first_ticket.wait()
    second_ticket.wait()
    np.testing.assert_allclose(first_async_output.to_numpy(), expected, rtol=2e-5)
    np.testing.assert_allclose(
        second_async_output.to_numpy(),
        3.0 * diagonal.to_numpy() ** 2 * second_values,
        rtol=2e-5,
    )
    async_memory = graph.execution_stats().memory
    assert 1 <= async_memory.temporary_arena_allocations <= 2
    assert async_memory.temporary_arena_slots <= 2

    rebound_diagonal = 1.25 * diagonal.to_numpy()
    base.update_numeric(
        _vector(rebound_diagonal),
        expected_topology_version=1,
        expected_numeric_version=1,
    )
    graph.run({"input": source, "output": output})
    np.testing.assert_allclose(
        output.to_numpy(),
        3.0 * rebound_diagonal**2 * values,
        rtol=2e-5,
    )

    spd_composition = 0.5 * base + 0.5 * base
    exact = np.sin(np.linspace(0.1, 1.1, size, dtype=np.float32))
    plan = ti.linalg.experimental.SolvePlan(
        spd_composition,
        method="cg",
        max_iterations=32,
        atol=1e-5,
    )
    if impl.current_cfg().arch in (ti.cuda, ti.vulkan):
        capabilities = plan.execution_capabilities()
        assert not capabilities["bounded_convergent"]["supported"]
        assert capabilities["device_convergent"]["supported"]
        assert capabilities["device_convergent"]["automatic_selection_qualified"]
        with pytest.raises(
            RuntimeError, match="require the qualified device_convergent"
        ):
            ti.linalg.experimental.SolvePlan(
                spd_composition,
                method="cg",
                max_iterations=32,
                atol=1e-5,
                execution_policy="host_check_every_k",
                check_interval=4,
            )
    if (
        impl.current_cfg().arch in (ti.cuda, ti.vulkan)
        and not plan.execution_capabilities()["device_convergent"]["supported"]
    ):
        pytest.skip("recordable structured Graph control is unavailable")
    result = plan.solve(_vector(rebound_diagonal * exact))
    assert result.converged
    np.testing.assert_allclose(result.solution.to_numpy(), exact, rtol=3e-3)
    if impl.current_cfg().arch in (ti.cuda, ti.vulkan):
        stats = plan.statistics()
        assert stats["identity"]["solver_execution_policy"] == ("device_convergent")
        assert stats["operations"]["host_scalar_readbacks"] == 1


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_recordable_weighted_sum_flattens_dispatches_and_workspace():
    size = 12
    topology = ti.ndarray(ti.i32, shape=size)
    topology.from_numpy(np.arange(size, dtype=np.int32))
    diagonal = _vector(np.linspace(1.0, 2.0, size, dtype=np.float32))

    @ti.kernel
    def diagonal_apply(
        active_size: ti.i32,
        topology_data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        numeric_data: ti.types.ndarray(dtype=ti.f32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for index in range(active_size):
            y[index] = numeric_data[index] * x[topology_data[index]]

    base = ti.linalg.LinearOperator.from_kernel(
        diagonal_apply,
        size,
        topology,
        numeric=diagonal,
        traits=ti.linalg.OperatorTraits.spd(),
    )
    weighted = 0.25 * base + (0.5 * base + 0.75 * base)
    input_arg = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "weighted_input", ti.f32, ndim=1
    )
    output_arg = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "weighted_output", ti.f32, ndim=1
    )
    executable = weighted.graph_action(input_arg, output_arg).compile()

    assert executable.debug_info["dispatch_count"] == 5
    assert sum(
        requirement.bytes for requirement in executable.temporary_requirements
    ) == size * 4

    builder = ti.graph.GraphBuilder()
    builder.append_native(weighted.graph_action(input_arg, output_arg))
    graph = builder.compile()
    values = np.linspace(-2.0, 3.0, size, dtype=np.float32)
    source = _vector(values)
    output = ti.ndarray(ti.f32, shape=size)
    graph.run({"weighted_input": source, "weighted_output": output})
    np.testing.assert_allclose(
        output.to_numpy(),
        1.5 * diagonal.to_numpy() * values,
        rtol=2e-5,
    )
    memory = graph.execution_stats().memory
    assert memory.transient_temporary_bytes == size * 4
    assert memory.temporary_arena_allocations == 1


@test_utils.test(
    arch=ti.vulkan,
    kernel_profiler=True,
    offline_cache=False,
)
def test_vulkan_graph_krylov_falls_back_when_runtime_mode_disables_replay():
    size = 4
    topology = ti.ndarray(ti.i32, shape=size)
    topology.from_numpy(np.arange(size, dtype=np.int32))

    @ti.kernel
    def identity(
        active_size: ti.i32,
        topology_data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for index in range(active_size):
            y[index] = x[topology_data[index]]

    operator = ti.linalg.LinearOperator.from_kernel(
        identity,
        size,
        topology,
        traits=ti.linalg.OperatorTraits.spd(),
    )
    plan = ti.linalg.experimental.SolvePlan(
        operator,
        method="cg",
        max_iterations=8,
        atol=1e-6,
    )
    capabilities = plan.execution_capabilities()
    assert capabilities["default_execution_policy"] == "host_check_every_k"
    assert not capabilities["device_convergent"]["supported"]
    assert capabilities["device_convergent"]["unsupported_reason"] == (
        "vulkan_runtime_mode_disables_graph_replay"
    )
    graph_capabilities = ti.graph.structured_control_capabilities()[
        "device_control"
    ]
    assert graph_capabilities["rhi_primitive_qualified"]
    assert not graph_capabilities["runtime_path_qualified"]
    assert graph_capabilities["qualified_strategies"] == ()
    assert plan.solve(_vector(np.ones(size, dtype=np.float32))).converged
    with pytest.raises(
        RuntimeError,
        match="vulkan_runtime_mode_disables_graph_replay",
    ):
        ti.linalg.experimental.SolvePlan(
            operator,
            method="cg",
            max_iterations=8,
            atol=1e-6,
            execution_policy="device_convergent",
        )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_experimental_stored_jacobi_pcg():
    experimental = ti.linalg.experimental
    diagonal = np.asarray([2.0, 3.0, 5.0, 7.0], dtype=np.float32)
    matrix = _fixed_diagonal(diagonal)
    operator = ti.linalg.aslinearoperator(
        matrix, traits=ti.linalg.OperatorTraits.spd()
    )
    exact = np.asarray([0.5, -1.0, 2.0, 1.5], dtype=np.float32)
    plan = experimental.SolvePlan(
        operator,
        method="pcg",
        preconditioner="jacobi",
        max_iterations=8,
        atol=1e-6,
    )
    result = plan.solve(_vector(diagonal * exact))
    assert result.converged
    np.testing.assert_allclose(result.solution.to_numpy(), exact, rtol=2e-4)
    updated_diagonal = diagonal * 2.0
    updated_values = _vector(updated_diagonal)
    operator.update_numeric(updated_values)
    repeated = plan.solve(_vector(updated_diagonal * exact))
    assert repeated.converged
    np.testing.assert_allclose(repeated.solution.to_numpy(), exact, rtol=2e-4)
    stats = plan.statistics()
    assert stats["identity"]["preconditioner_method"] == "jacobi"
    assert stats["operations"]["solve_calls"] == 2
    assert stats["operations"]["workspace_reuses"] == 1


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_experimental_bounded_convergent_stored_cg_contract():
    experimental = ti.linalg.experimental
    size = 24
    dense = np.diag(np.full(size, 3.0, dtype=np.float32))
    dense += np.diag(np.full(size - 1, -1.0, dtype=np.float32), 1)
    dense += np.diag(np.full(size - 1, -1.0, dtype=np.float32), -1)
    matrix = _fixed_csr(dense)
    operator = ti.linalg.aslinearoperator(
        matrix, traits=ti.linalg.OperatorTraits.spd()
    )
    exact = np.sin(np.linspace(0.1, 2.4, size, dtype=np.float32))
    rhs = _vector(dense @ exact)
    plan = experimental.SolvePlan(
        operator,
        method="cg",
        max_iterations=64,
        atol=1e-5,
        execution_policy="bounded_convergent",
        check_interval=16,
        bounded_mode="portable",
    )

    capabilities = plan.execution_capabilities()
    bounded = capabilities["bounded_convergent"]
    assert bounded["supported"]
    assert capabilities["execution_policies"]["bounded_convergent"]
    assert bounded["chunk_schedule"] == (1, 1, 2, 4, 8, 16)

    first = plan.solve(rhs)
    first_solution = first.solution.to_numpy().copy()
    second = plan.solve(rhs)
    assert first.converged and second.converged
    assert first.iterations == second.iterations
    assert first.solution is not second.solution
    np.testing.assert_allclose(first.solution.to_numpy(), first_solution)
    np.testing.assert_allclose(
        second.solution.to_numpy(), exact, rtol=3e-3, atol=3e-3
    )
    stats = plan.statistics()
    identity = stats["identity"]
    operations = stats["operations"]
    resources = stats["resources"]
    default_binding = stats["default_solution_binding"]
    assert not default_binding["enabled"]
    assert not default_binding["workspace_allocated"]
    assert default_binding["workspace_builds"] == 0
    assert default_binding["workspace_reuses"] == 0
    assert default_binding["result_copies"] == 0
    assert default_binding["return_ownership"] == "independent_result"
    assert default_binding["disabled_reason"] == (
        "independent_result_requires_allocation"
    )
    assert default_binding["fast_path"] == "pass_explicit_out"
    assert identity["requested_solver_execution_policy"] == (
        "bounded_convergent"
    )
    assert identity["bounded_mode"] == "portable"
    assert not identity["bounded_native_upgrade_used"]
    assert resources["solver_replay_opaque_bytes"] is None

    arch = impl.current_cfg().arch
    if arch == ti.cpu:
        assert bounded["primitive"] == "native_cpu_solver_loop"
        assert identity["solver_execution_policy"] == ("host_each_iteration")
        assert identity["bounded_control_path"] == "native_cpu_solver_loop"
        assert operations["solver_chunk_submissions"] == 0
        assert operations["convergence_observations"] == 0
        assert operations["last_logical_iterations"] == second.iterations
        assert operations["last_executed_iterations"] == second.iterations
        assert not operations["last_convergence_observation_boundaries"]
    else:
        expected_primitive = (
            "cuda_graph_chunked_host_check"
            if arch == ti.cuda
            else "vulkan_command_chunked_host_check"
        )
        assert bounded["primitive"] == expected_primitive
        assert identity["solver_execution_policy"] == ("host_check_every_k")
        assert identity["bounded_control_path"] == expected_primitive
        assert identity["bounded_chunk_limit"] == 16
        assert "1,1,2,4,8,16" in identity["bounded_chunk_schedule"]
        assert operations["solver_chunk_submissions"] > 0
        assert operations["convergence_observations"] == (
            operations["solver_chunk_submissions"] + operations["solve_calls"]
        )
        assert operations["executed_iterations"] >= (
            operations["logical_iterations"]
        )
        assert operations["wasted_iterations"] <= 30
        assert identity["solver_graph_enabled"]
        assert resources["solver_replay_executable_count"] > 0
        assert operations["last_logical_iterations"] == second.iterations
        assert operations["last_executed_iterations"] >= second.iterations
        boundaries = operations["last_convergence_observation_boundaries"]
        assert boundaries[0] == 0
        assert boundaries[-1] == operations["last_executed_iterations"]
        assert all(
            left < right for left, right in zip(boundaries, boundaries[1:])
        )
        assert all(
            right - left <= identity["bounded_chunk_limit"]
            for left, right in zip(boundaries, boundaries[1:])
        )
        if arch == ti.vulkan:
            assert identity["control_readback_strategy"] == (
                "batched_rhi_readback"
            )
            assert (
                operations["host_readback_batches"]
                == operations["host_synchronizations"]
            )
            assert (
                operations["host_readback_batches"]
                < operations["host_scalar_readbacks"]
            )

    if arch == ti.cuda and bounded["native_upgrade_available"]:
        native_plan = experimental.SolvePlan(
            operator,
            method="cg",
            max_iterations=64,
            atol=1e-5,
            execution_policy="bounded_convergent",
            check_interval=16,
            bounded_mode="native_required",
        )
        native_out = ti.ndarray(ti.f32, shape=size)
        native_result = native_plan.solve(rhs, out=native_out)
        assert native_result.converged
        native_stats = native_plan.statistics()
        native_identity = native_stats["identity"]
        native_operations = native_stats["operations"]
        assert native_identity["bounded_native_upgrade_used"]
        assert native_identity["solver_execution_policy"] == (
            "device_convergent"
        )
        assert native_identity["bounded_control_path"] == (
            "cuda_conditional_graph"
        )
        assert native_operations["last_logical_iterations"] == (
            native_result.iterations
        )
        assert native_operations["last_executed_iterations"] == (
            native_result.iterations
        )
        assert native_operations[
            "last_convergence_observation_boundaries"
        ] == [
            0,
            native_result.iterations,
        ]
        assert native_stats["resources"]["solver_replay_executable_count"] == 1

        updated_dense = 1.25 * dense
        operator.update_numeric(_vector(updated_dense.reshape(-1)))
        rebound_result = native_plan.solve(
            _vector(updated_dense @ exact), out=native_out
        )
        assert rebound_result.converged
        np.testing.assert_allclose(
            rebound_result.solution.to_numpy(),
            exact,
            rtol=3e-3,
            atol=3e-3,
        )
        rebound_stats = native_plan.statistics()
        assert rebound_stats["operations"]["solver_chunk_builds"] == 1
        assert rebound_stats["operations"]["solver_chunk_rebinds"] >= 1
        assert (
            rebound_stats["operations"]["last_logical_iterations"]
            == rebound_result.iterations
        )
        assert (
            rebound_stats["operations"]["last_executed_iterations"]
            == rebound_result.iterations
        )
    else:
        with pytest.raises(RuntimeError, match="native_required.*unsupported"):
            experimental.SolvePlan(
                operator,
                method="cg",
                max_iterations=8,
                atol=1e-5,
                execution_policy="bounded_convergent",
                bounded_mode="native_required",
            )


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_batched_control_readback_disable_fallback(monkeypatch):
    monkeypatch.setenv("TI_VULKAN_SOLVER_BATCHED_READBACK", "0")
    size = 24
    dense = np.diag(np.full(size, 3.0, dtype=np.float32))
    dense += np.diag(np.full(size - 1, -1.0, dtype=np.float32), 1)
    dense += np.diag(np.full(size - 1, -1.0, dtype=np.float32), -1)
    operator = ti.linalg.aslinearoperator(
        _fixed_csr(dense), traits=ti.linalg.OperatorTraits.spd()
    )
    exact = np.sin(np.linspace(0.1, 2.4, size, dtype=np.float32))
    plan = ti.linalg.experimental.SolvePlan(
        operator,
        method="cg",
        max_iterations=64,
        atol=1e-5,
        execution_policy="bounded_convergent",
        check_interval=16,
        bounded_mode="portable",
    )
    output = ti.ndarray(ti.f32, shape=size)
    result = plan.solve(_vector(dense @ exact), out=output)

    assert result.converged
    assert result.iterations < 64
    np.testing.assert_allclose(output.to_numpy(), exact, rtol=3e-3, atol=3e-3)
    stats = plan.statistics()
    identity = stats["identity"]
    operations = stats["operations"]
    assert identity["control_readback_strategy"] == ("per_scalar_rhi_readback")
    assert (
        operations["host_readback_batches"]
        == operations["host_scalar_readbacks"]
    )
    assert operations["host_synchronizations"] == (
        operations["host_readback_batches"]
        + operations["convergence_observations"]
        + operations["solve_calls"]
    )


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_conditional_graph_runtime_disable_fallback(monkeypatch):
    experimental = ti.linalg.experimental
    size = 24
    dense = np.diag(np.full(size, 3.0, dtype=np.float32))
    dense += np.diag(np.full(size - 1, -1.0, dtype=np.float32), 1)
    dense += np.diag(np.full(size - 1, -1.0, dtype=np.float32), -1)
    operator = ti.linalg.aslinearoperator(
        _fixed_csr(dense), traits=ti.linalg.OperatorTraits.spd()
    )
    exact = np.sin(np.linspace(0.1, 2.4, size, dtype=np.float32))
    rhs = _vector(dense @ exact)
    probe = experimental.SolvePlan(
        operator, method="cg", max_iterations=64, atol=1e-5
    )
    if not probe.execution_capabilities()["device_convergent"]["supported"]:
        pytest.skip("CUDA conditional Graph is unavailable on this driver")

    monkeypatch.setenv("TI_CUDA_SOLVER_CONDITIONAL_GRAPH", "0")
    fallback = experimental.SolvePlan(
        operator,
        method="cg",
        max_iterations=64,
        atol=1e-5,
    )
    fallback_result = fallback.solve(rhs)
    assert fallback_result.converged
    fallback_stats = fallback.statistics()
    fallback_identity = fallback_stats["identity"]
    fallback_operations = fallback_stats["operations"]
    assert fallback_identity["requested_solver_execution_policy"] == (
        "bounded_convergent"
    )
    assert not fallback_identity["bounded_native_upgrade_used"]
    assert fallback_identity["bounded_control_path"] == (
        "cuda_graph_chunked_host_check_fallback"
    )
    assert fallback_identity["bounded_native_upgrade_unavailable_reason"] == (
        "cuda_conditional_graph_disabled"
    )
    assert fallback_operations["last_logical_iterations"] == (
        fallback_result.iterations
    )
    assert fallback_operations["last_executed_iterations"] >= (
        fallback_result.iterations
    )
    assert (
        fallback_operations["last_convergence_observation_boundaries"][-1]
        == fallback_operations["last_executed_iterations"]
    )

    required = experimental.SolvePlan(
        operator,
        method="cg",
        max_iterations=64,
        atol=1e-5,
        execution_policy="bounded_convergent",
        bounded_mode="native_required",
    )
    with pytest.raises(
        RuntimeError,
        match="conditional Graph path is unavailable: "
        "cuda_conditional_graph_disabled",
    ):
        required.solve(rhs)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_conditional_graph_jacobi_pcg_early_stop():
    size = 32
    dense = np.diag(np.full(size, 3.0, dtype=np.float32))
    dense += np.diag(np.full(size - 1, -1.0, dtype=np.float32), 1)
    dense += np.diag(np.full(size - 1, -1.0, dtype=np.float32), -1)
    operator = ti.linalg.aslinearoperator(
        _fixed_csr(dense), traits=ti.linalg.OperatorTraits.spd()
    )
    exact = np.sin(np.linspace(0.1, 2.4, size, dtype=np.float32))
    plan = ti.linalg.experimental.SolvePlan(
        operator,
        method="pcg",
        preconditioner="jacobi",
        max_iterations=64,
        atol=1e-5,
        execution_policy="bounded_convergent",
        bounded_mode="auto",
    )
    if not plan.execution_capabilities()["device_convergent"]["supported"]:
        pytest.skip("CUDA conditional Graph is unavailable on this driver")
    result = plan.solve(_vector(dense @ exact))
    assert result.converged
    assert result.iterations < 64
    np.testing.assert_allclose(
        result.solution.to_numpy(), exact, rtol=3e-3, atol=3e-3
    )
    stats = plan.statistics()
    assert stats["identity"]["method"] == "pcg_jacobi"
    assert stats["identity"]["bounded_control_path"] == (
        "cuda_conditional_graph"
    )
    assert stats["operations"]["last_logical_iterations"] == (
        result.iterations
    )
    assert stats["operations"]["last_executed_iterations"] == (
        result.iterations
    )
    assert stats["operations"]["last_convergence_observation_boundaries"] == [
        0,
        result.iterations,
    ]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_conditional_graph_independent_plans_concurrent_replay():
    experimental = ti.linalg.experimental
    size = 64
    dense = np.diag(np.full(size, 3.0, dtype=np.float32))
    dense += np.diag(np.full(size - 1, -1.0, dtype=np.float32), 1)
    dense += np.diag(np.full(size - 1, -1.0, dtype=np.float32), -1)
    operator = ti.linalg.aslinearoperator(
        _fixed_csr(dense), traits=ti.linalg.OperatorTraits.spd()
    )
    exact = np.sin(np.linspace(0.1, 2.4, size, dtype=np.float32))
    rhs = _vector(dense @ exact)
    plans = [
        experimental.SolvePlan(
            operator,
            method="cg",
            max_iterations=64,
            atol=1e-5,
            execution_policy="bounded_convergent",
            bounded_mode="auto",
        )
        for _ in range(2)
    ]
    if not plans[0].execution_capabilities()["device_convergent"]["supported"]:
        pytest.skip("CUDA conditional Graph is unavailable on this driver")
    outputs = [ti.ndarray(ti.f32, shape=size) for _ in plans]
    for plan, output in zip(plans, outputs):
        assert plan.solve(rhs, out=output).converged

    start = threading.Barrier(2)
    failures = []
    observed_iterations = [[], []]

    def replay(index):
        try:
            start.wait(timeout=10)
            for _ in range(4):
                result = plans[index].solve(rhs, out=outputs[index])
                assert result.converged
                observed_iterations[index].append(result.iterations)
        except BaseException as exc:
            failures.append(exc)

    threads = [
        threading.Thread(target=replay, args=(index,)) for index in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert all(not thread.is_alive() for thread in threads), "solve deadlocked"
    if failures:
        raise failures[0]
    ti.sync()
    for iterations, output, plan in zip(observed_iterations, outputs, plans):
        assert len(iterations) == 4
        assert len(set(iterations)) == 1
        np.testing.assert_allclose(
            output.to_numpy(), exact, rtol=3e-3, atol=3e-3
        )
        stats = plan.statistics()
        assert stats["identity"]["bounded_control_path"] == (
            "cuda_conditional_graph"
        )
        assert stats["resources"]["solver_replay_executable_count"] == 1
        assert stats["operations"][
            "last_convergence_observation_boundaries"
        ] == [
            0,
            iterations[-1],
        ]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_bounded_convergent_respects_iteration_budget():
    size = 24
    dense = np.diag(np.full(size, 3.0, dtype=np.float32))
    dense += np.diag(np.full(size - 1, -1.0, dtype=np.float32), 1)
    dense += np.diag(np.full(size - 1, -1.0, dtype=np.float32), -1)
    operator = ti.linalg.aslinearoperator(
        _fixed_csr(dense), traits=ti.linalg.OperatorTraits.spd()
    )
    exact = np.sin(np.linspace(0.1, 2.4, size, dtype=np.float32))
    plan = ti.linalg.experimental.SolvePlan(
        operator,
        method="cg",
        max_iterations=3,
        atol=1e-12,
        execution_policy="bounded_convergent",
        bounded_mode="auto",
    )
    result = plan.solve(_vector(dense @ exact))
    assert not result.converged
    assert result.reached_max_iterations
    assert result.termination_reason == "max_iterations"
    assert result.iterations == 3
    operations = plan.statistics()["operations"]
    assert operations["last_logical_iterations"] == 3
    assert operations["last_executed_iterations"] == 3
    boundaries = operations["last_convergence_observation_boundaries"]
    if impl.current_cfg().arch == ti.cpu:
        assert not boundaries
    else:
        assert boundaries[0] == 0
        assert boundaries[-1] == 3


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_experimental_fixed_linear_operator_pcg():
    experimental = ti.linalg.experimental
    size = 4
    topology = ti.ndarray(ti.i32, shape=size)
    topology.from_numpy(np.arange(size, dtype=np.int32))
    diagonal = _vector([2.0, 3.0, 5.0, 7.0])
    inverse = _vector(1.0 / diagonal.to_numpy())

    @ti.kernel
    def diagonal_apply(
        active_size: ti.i32,
        topology_data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        numeric_data: ti.types.ndarray(dtype=ti.f32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for index in range(active_size):
            y[index] = numeric_data[index] * x[topology_data[index]]

    traits = ti.linalg.OperatorTraits.spd()
    operator = ti.linalg.LinearOperator.from_kernel(
        diagonal_apply, size, topology, numeric=diagonal, traits=traits
    )
    preconditioner = ti.linalg.LinearOperator.from_kernel(
        diagonal_apply, size, topology, numeric=inverse, traits=traits
    )
    exact = np.asarray([0.5, -1.0, 2.0, 1.5], dtype=np.float32)
    rhs = _vector(diagonal.to_numpy() * exact)
    plan = experimental.SolvePlan(
        operator,
        method="pcg",
        preconditioner=preconditioner,
        max_iterations=8,
        atol=1e-5,
    )
    capabilities = plan.execution_capabilities()
    batching = capabilities["automatic_solver_batching"]
    if impl.current_cfg().arch == ti.cuda:
        assert capabilities["default_execution_policy"] == (
            "host_check_every_k"
        )
        assert capabilities["bounded_convergent"]["supported"]
        assert not capabilities["device_convergent"][
            "automatic_selection_qualified"
        ]
        assert batching["selected"] and batching["qualified"]
        assert not capabilities["automatic_solver_replay"]["selected"]
    elif impl.current_cfg().arch == ti.vulkan:
        assert capabilities["default_execution_policy"] == (
            "device_convergent"
        )
        assert not batching["selected"] and batching["qualified"]
        assert capabilities["automatic_solver_replay"]["selected"]
        assert capabilities["device_convergent"][
            "automatic_selection_qualified"
        ]
    else:
        assert not batching["selected"] and not batching["qualified"]

    first = plan.solve(rhs)
    second = plan.solve(rhs)
    assert first.converged and second.converged
    np.testing.assert_allclose(second.solution.to_numpy(), exact, rtol=2e-4)
    stats = plan.statistics()
    assert stats["identity"]["preconditioner_method"] == "linear_operator"
    assert stats["identity"]["preconditioner_behavior"] == "fixed_linear"
    assert stats["operations"]["preconditioner_apply_calls"] > 0
    assert stats["operations"]["preconditioner_update_noops"] == 2
    assert stats["resources"]["external_preconditioner"]
    if impl.current_cfg().arch == ti.cuda:
        assert (
            stats["identity"]["solver_execution_policy"]
            == "host_check_every_k"
        )
        if capabilities["device_convergent"]["supported"]:
            device_plan = experimental.SolvePlan(
                operator,
                method="pcg",
                preconditioner=preconditioner,
                max_iterations=8,
                atol=1e-5,
                execution_policy="device_convergent",
            )
            device_result = device_plan.solve(rhs)
            device_stats = device_plan.statistics()
            assert device_result.converged
            assert (
                device_stats["identity"]["solver_execution_policy"]
                == "device_convergent"
            )
            assert device_stats["identity"]["solver_control_path"] == (
                "generic_structured_graph"
            )
            assert device_stats["operations"]["host_scalar_readbacks"] == 1
            assert device_stats["operations"]["wasted_iterations"] == 0
    elif impl.current_cfg().arch == ti.vulkan:
        assert (
            stats["identity"]["solver_execution_policy"]
            == "device_convergent"
        )
        assert stats["identity"]["solver_control_path"] == (
            "generic_structured_graph"
        )
        assert stats["operations"]["host_scalar_readbacks"] == 2
        assert stats["operations"]["wasted_iterations"] == 14
        assert stats["operations"]["executed_iterations"] == 16
        assert stats["operations"]["logical_iterations"] == 2
        assert stats["operations"]["last_executed_iterations"] == 8
        assert stats["operations"]["last_logical_iterations"] == 1
    if impl.current_cfg().arch == ti.cuda:
        assert stats["resources"]["cublas_device_pointer_mode"]
    if impl.current_cfg().arch == ti.vulkan:
        assert (
            stats["identity"]["solver_execution_policy"]
            == "device_convergent"
        )
        assert stats["operations"]["solver_chunk_submissions"] == 2

    operator.update_numeric(
        _vector(2.0 * diagonal.to_numpy()),
        expected_topology_version=1,
        expected_numeric_version=1,
    )
    updated_rhs = _vector(2.0 * diagonal.to_numpy() * exact)
    if impl.current_cfg().arch == ti.vulkan:
        rebound = plan.solve(updated_rhs)
        assert rebound.converged
        np.testing.assert_allclose(
            rebound.solution.to_numpy(), exact, rtol=2e-4
        )
    elif impl.current_cfg().arch == ti.cuda and capabilities[
        "device_convergent"
    ]["supported"]:
        rebound = device_plan.solve(updated_rhs)
        assert rebound.converged
        np.testing.assert_allclose(
            rebound.solution.to_numpy(), exact, rtol=2e-4
        )
        with pytest.raises(RuntimeError, match="generation"):
            plan.solve(updated_rhs)
    else:
        with pytest.raises(RuntimeError, match="generation"):
            plan.solve(updated_rhs)


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_experimental_host_check_cg_pcg_observation_boundaries():
    diagonal = np.arange(1, 9, dtype=np.float32)
    operator = ti.linalg.aslinearoperator(
        _fixed_diagonal(diagonal), traits=ti.linalg.OperatorTraits.spd()
    )
    rhs = _vector(np.ones_like(diagonal))
    # CG exhausts a partial final chunk. Jacobi PCG stops logically after
    # one step, but its first host observation spans more than 16 steps.
    for method, interval, budget, boundaries in (
        ("cg", 3, 5, [0, 3, 5]),
        ("pcg", 17, 19, [0, 17]),
    ):
        plan = ti.linalg.experimental.SolvePlan(
            operator,
            method=method,
            preconditioner="jacobi" if method == "pcg" else None,
            max_iterations=budget,
            atol=1e-5,
            execution_policy="host_check_every_k",
            check_interval=interval,
        )
        result = plan.solve(rhs)
        solution = result.solution.to_numpy()
        if method == "cg":
            assert result.reached_max_iterations and result.iterations == budget
        else:
            assert result.converged and result.iterations == 1
            np.testing.assert_allclose(solution, 1.0 / diagonal, atol=1e-6)
        assert result.residual_norm == pytest.approx(
            np.linalg.norm(1.0 - diagonal * solution), rel=2e-5, abs=2e-6
        )
        stats = plan.statistics()
        assert stats["identity"]["solver_execution_policy"] == "host_check_every_k"
        assert stats["identity"]["host_check_interval"] == interval
        operations = stats["operations"]
        assert operations["last_logical_iterations"] == result.iterations
        assert operations["last_executed_iterations"] == boundaries[-1]
        assert operations["last_convergence_observation_boundaries"] == boundaries
        assert operations["convergence_observations"] == len(boundaries)


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_experimental_host_check_interval_validation():
    operator = ti.linalg.aslinearoperator(
        _fixed_diagonal([1.0, 2.0]), traits=ti.linalg.OperatorTraits.spd()
    )
    solve_plan = ti.linalg.experimental.SolvePlan
    policy = "host_check_every_k"
    assert solve_plan(operator, execution_policy=policy).check_interval == 4
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(RuntimeError, match="check_interval"):
            solve_plan(operator, execution_policy=policy, check_interval=invalid)
    for method in ("minres", "bicgstab"):
        with pytest.raises(RuntimeError, match="K=4 or K=8"):
            solve_plan(operator, method=method, execution_policy=policy, check_interval=3)
    with pytest.raises(RuntimeError, match="check_interval == restart"):
        solve_plan(operator, method="gmres", execution_policy=policy, check_interval=3)
    with pytest.raises(RuntimeError, match="check_interval"):
        solve_plan(operator, execution_policy="bounded_convergent", check_interval=3)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_experimental_host_check_cg_chunk_contract():
    experimental = ti.linalg.experimental
    size = 24
    topology = ti.ndarray(ti.i32, shape=size)
    topology.from_numpy(np.arange(size, dtype=np.int32))
    diagonal_host = np.resize(
        np.asarray([2.0, 3.0, 5.0], dtype=np.float32), size
    )
    diagonal = _vector(diagonal_host)

    @ti.kernel
    def diagonal_apply(
        active_size: ti.i32,
        topology_data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        numeric_data: ti.types.ndarray(dtype=ti.f32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for index in range(active_size):
            y[index] = numeric_data[index] * x[topology_data[index]]

    operator = ti.linalg.LinearOperator.from_kernel(
        diagonal_apply,
        size,
        topology,
        numeric=diagonal,
        traits=ti.linalg.OperatorTraits.spd(),
    )
    exact = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    rhs = _vector(diagonal_host * exact)
    host_result = experimental.SolvePlan(
        operator, max_iterations=16, atol=1e-6
    ).solve(rhs)
    assert host_result.converged
    for check_interval in (4, 8):
        plan = experimental.SolvePlan(
            operator,
            max_iterations=16,
            atol=1e-6,
            execution_policy="host_check_every_k",
            check_interval=check_interval,
        )
        result = plan.solve(rhs)
        assert result.converged
        assert result.iterations == host_result.iterations
        assert result.residual_norm == pytest.approx(
            host_result.residual_norm, rel=2e-5, abs=2e-7
        )
        np.testing.assert_allclose(
            result.solution.to_numpy(), exact, rtol=2e-4, atol=2e-4
        )
        stats = plan.statistics()
        operations = stats["operations"]
        assert operations["host_scalar_reductions"] == 0
        assert operations["host_scalar_readbacks"] == (
            1 + operations["solver_chunk_direct_submissions"]
        )
        assert operations["operator_apply_calls"] == (
            1 + operations["executed_iterations"]
        )
        assert operations["executed_iterations"] >= result.iterations
        assert operations["wasted_iterations"] <= check_interval - 1
        assert stats["identity"]["solver_scalar_location"] == "device"
        assert not stats["identity"]["solver_graph_enabled"]
        assert stats["resources"]["persistent_scalar_reserved_bytes"] == 92

        zero = plan.solve(_vector(np.zeros(size, dtype=np.float32)))
        assert zero.converged and zero.iterations == 0

    operator.update_numeric(
        _vector(-diagonal_host),
        expected_topology_version=1,
        expected_numeric_version=1,
    )
    breakdown_plan = experimental.SolvePlan(
        operator,
        max_iterations=8,
        atol=1e-6,
        execution_policy="host_check_every_k",
        check_interval=4,
    )
    breakdown = breakdown_plan.solve(rhs)
    assert breakdown.breakdown and breakdown.iterations == 0
    breakdown_stats = breakdown_plan.statistics()["operations"]
    assert breakdown_stats["logical_iterations"] == 0
    assert breakdown_stats["executed_iterations"] == 4


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_experimental_host_check_relative_cg_chunk_contract():
    experimental = ti.linalg.experimental
    size = 24
    topology = ti.ndarray(ti.i32, shape=size)
    topology.from_numpy(np.arange(size, dtype=np.int32))
    diagonal_host = np.resize(
        np.asarray([2.0, 3.0, 5.0], dtype=np.float32), size
    )
    diagonal = _vector(diagonal_host)

    @ti.kernel
    def diagonal_apply(
        active_size: ti.i32,
        topology_data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        numeric_data: ti.types.ndarray(dtype=ti.f32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for index in range(active_size):
            y[index] = numeric_data[index] * x[topology_data[index]]

    operator = ti.linalg.LinearOperator.from_kernel(
        diagonal_apply,
        size,
        topology,
        numeric=diagonal,
        traits=ti.linalg.OperatorTraits.spd(),
    )
    exact = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    rhs_host = diagonal_host * exact
    rhs = _vector(rhs_host)
    relative_tolerance = 1e-5

    for check_interval in (4, 8):
        plan = experimental.SolvePlan(
            operator,
            max_iterations=16,
            atol=0.0,
            rtol=relative_tolerance,
            execution_policy="host_check_every_k",
            check_interval=check_interval,
        )
        result = plan.solve(rhs)
        assert result.converged
        np.testing.assert_allclose(
            result.solution.to_numpy(), exact, rtol=2e-4, atol=2e-4
        )
        stats = plan.statistics()
        identity = stats["identity"]
        operations = stats["operations"]
        chunks = operations["solver_chunk_direct_submissions"]
        expected_reference = np.linalg.norm(rhs_host)
        assert identity["solver_execution_policy"] == "host_check_every_k"
        assert identity["host_check_interval"] == check_interval
        assert identity["relative_tolerance"] == pytest.approx(
            relative_tolerance
        )
        assert identity["last_relative_reference_norm"] == pytest.approx(
            expected_reference, rel=2e-5
        )
        assert identity["last_effective_tolerance"] == pytest.approx(
            relative_tolerance * expected_reference, rel=2e-5
        )
        assert operations["operator_apply_calls"] == (
            1 + operations["executed_iterations"]
        )
        assert operations["executed_iterations"] >= result.iterations
        assert operations["wasted_iterations"] <= check_interval - 1
        assert operations["host_synchronizations"] == 2 + chunks
        assert operations["host_scalar_readbacks"] == 7 + 2 * chunks
        assert not identity["solver_graph_enabled"]
        assert (
            identity["solver_replay_unavailable_reason"]
            == "provider_not_record_composable"
        )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_experimental_graph_provider_apply_and_cg():
    experimental = ti.linalg.experimental
    size = 4
    topology = ti.ndarray(ti.i32, shape=size)
    numeric = _vector([2.0, 3.0, 5.0, 7.0])
    workspace = _vector(np.zeros(size, dtype=np.float32))
    topology.from_numpy(np.arange(size, dtype=np.int32))

    @ti.kernel
    def diagonal(
        active_size: ti.i32,
        topology_data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        numeric_data: ti.types.ndarray(dtype=ti.f32, ndim=1),
        x: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for index in range(active_size):
            y[index] = numeric_data[index] * x[topology_data[index]]

    @ti.kernel
    def finish(
        active_size: ti.i32,
        temporary: ti.types.ndarray(dtype=ti.f32, ndim=1),
        y: ti.types.ndarray(dtype=ti.f32, ndim=1),
    ):
        for index in range(active_size):
            y[index] = temporary[index]

    active_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "active_size", ti.i32)
    topology_arg = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "topology", ti.i32, ndim=1
    )
    numeric_arg = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "numeric", ti.f32, ndim=1
    )
    input_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "input", ti.f32, ndim=1)
    output_arg = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "output", ti.f32, ndim=1
    )
    workspace_arg = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "workspace", ti.f32, ndim=1
    )
    builder = ti.graph.GraphBuilder()
    builder.dispatch(
        diagonal,
        active_arg,
        topology_arg,
        numeric_arg,
        input_arg,
        workspace_arg,
    )
    builder.dispatch(finish, active_arg, workspace_arg, output_arg)
    graph = builder.compile()
    operator = ti.linalg.LinearOperator.from_graph(
        graph,
        size,
        fixed_i32={"active_size": size},
        topology={"topology": topology},
        numeric={"numeric": numeric},
        workspace={"workspace": workspace},
        traits=ti.linalg.OperatorTraits.spd(),
    )
    exact = np.asarray([0.5, -1.0, 2.0, 1.5], dtype=np.float32)
    np.testing.assert_allclose(
        operator.apply(_vector(exact)).to_numpy(),
        numeric.to_numpy() * exact,
    )
    plan = experimental.SolvePlan(operator, max_iterations=16)
    capabilities = plan.execution_capabilities()
    batching = capabilities["automatic_solver_batching"]
    if impl.current_cfg().arch == ti.cpu:
        assert not batching["selected"] and not batching["qualified"]
    else:
        assert batching["selected"] and batching["qualified"]
        assert batching["provider_execution"] == (
            "compiled_graph_plan_per_apply"
        )
        assert not capabilities["automatic_solver_replay"]["selected"]
    result = plan.solve(_vector(numeric.to_numpy() * exact))
    assert result.converged
    np.testing.assert_allclose(result.solution.to_numpy(), exact, rtol=2e-4)
    expected_execution = (
        "explicit_sequence"
        if impl.current_cfg().arch == ti.cpu
        else "compiled_graph"
    )
    assert operator.execution_kind == expected_execution
    if impl.current_cfg().arch != ti.cpu:
        stats = plan.statistics()
        assert stats["identity"]["solver_execution_policy"] == (
            "host_check_every_k"
        )
        assert stats["identity"]["operator_execution_kind"] == (
            "compiled_graph"
        )
        assert stats["operations"]["operator_compiled_graph_submissions"] > 0
        path = stats["identity"]["operator_backend_execution_path"]
        if impl.current_cfg().arch == ti.cuda:
            assert path in ("cuda_exact_replay", "cuda_patched_replay")
        else:
            assert path == "vulkan_replay"
        assert stats["operations"]["operator_backend_replays"] == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_experimental_operator_rejects_alias_and_runtime_reset():
    experimental = ti.linalg.experimental
    operator = ti.linalg.identity(3)
    plan = experimental.SolvePlan(operator, max_iterations=4, atol=1e-6)
    values = _vector([1.0, 2.0, 3.0])
    with pytest.raises(RuntimeError, match="aliasing"):
        operator.apply(values, out=values)

    ti.reset()
    ti.init(arch=ti.cpu, enable_fallback=False, offline_cache=False)
    with pytest.raises(RuntimeError, match="after ti.reset"):
        operator.apply(_vector([1.0, 2.0, 3.0]))
    with pytest.raises(RuntimeError, match="after ti.reset"):
        plan.solve(_vector([1.0, 2.0, 3.0]))
