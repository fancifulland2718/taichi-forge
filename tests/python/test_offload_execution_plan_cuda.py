import json
import re

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge._lib import core as ti_core
from taichi_forge.lang import impl
from taichi_forge.lang._offload_execution_plan import (
    _OffloadExecutionPlan,
    _bind_offload_execution_plan,
)
from tests import test_utils


@pytest.mark.parametrize("artifact_format", ["bc", "ptx"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_aot_graph_keeps_distinct_launch_only_entries(tmp_path, artifact_format):
    count = 8193

    @ti.kernel
    def stages(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(count):
            out[i] = i + 2
        for i in range(out.shape[0]):
            out[i] *= 5

    values = ti.ndarray(ti.i32, shape=count)
    from taichi_forge.graph._graph import _kernel_task_manifests, gen_cpp_kernel

    argument = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.i32, ndim=1)
    baseline = _OffloadExecutionPlan.from_task_manifests(
        _kernel_task_manifests(gen_cpp_kernel(stages, [argument]))
    )
    fixed, dynamic = tuple(task for task in baseline.tasks if task.task_kind == "range_for")
    baseline = baseline.replace_task(fixed.task_index, workgroup_size=64)
    plans = tuple(
        baseline.replace_task(fixed.task_index, range_work_per_thread_target=work)
        .replace_task(dynamic.task_index, grid_residency_waves=waves)
        for waves, work in ((1, 2), (2, 4))
    )
    assert plans[0].compilation_identity == plans[1].compilation_identity
    builder = ti.graph.GraphBuilder()
    for plan in plans:
        builder.dispatch(_bind_offload_execution_plan(stages, plan), argument)
    graph = builder.compile()
    module = ti.aot.Module(artifact_format=artifact_format)
    module.add_graph("both", graph)
    execution = json.loads(module.add_execution_plan("both_execution", graph).to_json())
    entries = [operation["entry"] for operation in execution["operations"]]
    assert len(entries) == 2 and len(set(entries)) == 2
    assert len(module._exported_kernels) == 2
    module.save(str(tmp_path))
    assert json.loads((tmp_path / "aot_metadata.json").read_text())["schema_version"] == 23
    # LLVM metadata.json is a diagnostic TextSerializer dump, not JSON.
    diagnostic = (tmp_path / "metadata.json").read_text()
    requests = re.findall(
        r'"requested_grid_residency_waves": (\d+),\s*'
        r'"requested_range_work_per_thread_target": (\d+)', diagnostic
    )
    expected = sorted(
        (str(task.grid_residency_waves or 0), str(task.range_work_per_thread_target))
        for plan in plans for task in plan.materialized_tasks
    )
    assert sorted(requests) == expected
    # Exporting both selected policies must leave the shared source baseline.
    assert all(task.requested_grid_residency_waves is None
               and task.requested_range_work_per_thread_target == 1
               for task in stages.task_manifest(values))

    keys = (
        "cuda_grid_residency_resolution_calls",
        "cuda_grid_residency_resolution_failures",
        "cuda_grid_residency_last_requested_waves",
        "cuda_grid_residency_last_baseline_grid",
        "cuda_grid_residency_last_resolved_grid",
        "cuda_grid_residency_last_active_blocks_per_multiprocessor",
        "cuda_grid_residency_last_multiprocessor_count",
        "cuda_range_coarsening_resolution_calls",
        "cuda_range_coarsening_resolution_failures",
        "cuda_range_coarsening_last_work_per_thread_target",
        "cuda_range_coarsening_last_baseline_grid",
        "cuda_range_coarsening_last_resolved_grid",
    )

    def telemetry():
        return {key: int(ti_core.query_int64(key)) for key in keys}

    expected_values = (np.arange(count, dtype=np.int32) + 2) * 5
    with ti.aot.borrow_runtime() as runtime:
        loaded = runtime.load_module(tmp_path)
        output = runtime.ndarray("i32", count)
        for entry, (waves, work) in zip(entries, ((1, 2), (2, 4))):
            before = telemetry()
            kernel = loaded.kernel(entry)
            kernel(output)
            runtime.wait()
            cold = telemetry()
            for prefix in ("cuda_grid_residency", "cuda_range_coarsening"):
                assert cold[prefix + "_resolution_calls"] == before[prefix + "_resolution_calls"] + 1
                assert cold[prefix + "_resolution_failures"] == before[prefix + "_resolution_failures"]
            assert cold["cuda_grid_residency_last_requested_waves"] == waves
            assert cold["cuda_range_coarsening_last_work_per_thread_target"] == work
            assert cold["cuda_range_coarsening_last_resolved_grid"] == min(
                cold["cuda_range_coarsening_last_baseline_grid"],
                (count + 64 * work - 1) // (64 * work),
            )
            assert cold["cuda_grid_residency_last_resolved_grid"] == min(
                cold["cuda_grid_residency_last_baseline_grid"],
                cold["cuda_grid_residency_last_active_blocks_per_multiprocessor"]
                * cold["cuda_grid_residency_last_multiprocessor_count"] * waves,
            )
            np.testing.assert_array_equal(np.frombuffer(output.read(), dtype=np.int32), expected_values)
            # Preparing capture after an ordinary launch uses the same entry's
            # cold resolution; repeated capture replays must stay warm.
            with kernel.prepare(output) as prepared:
                assert telemetry() == cold
                prepared()
                prepared()
                runtime.wait()
                assert telemetry() == cold
                np.testing.assert_array_equal(np.frombuffer(output.read(), dtype=np.int32), expected_values)
        warm = telemetry()
        with loaded.graph("both").prepare({"out": output}) as prepared:
            prepared()
            prepared()
            runtime.wait()
            assert telemetry() == warm
        with loaded.prepare_execution("both_execution", {"out": output}) as prepared:
            prepared()
            runtime.wait()
            assert telemetry() == warm
        np.testing.assert_array_equal(np.frombuffer(output.read(), dtype=np.int32), expected_values)

        from taichi_forge_runtime.aot import AotError

        # The checksum binds binary task requests; changing only the declared
        # reader version must still fail before registering a selected entry.
        metadata_path = tmp_path / "aot_metadata.json"
        metadata = json.loads(metadata_path.read_text())
        for old_schema in (8, 22):
            metadata["schema_version"] = old_schema
            metadata_path.write_text(json.dumps(metadata))
            with pytest.raises(AotError, match="task layout requires schema 23"):
                runtime.load_module(tmp_path)
            assert telemetry() == warm


@test_utils.test(arch=ti.cuda, offline_cache=False, kernel_profiler=True)
def test_task_indexed_plan_materializes_two_distinct_range_tasks():
    count = 1 << 20
    values = ti.ndarray(ti.i32, shape=count)

    @ti.kernel
    def two_stage(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(count):
            out[i] = i * 2
        for i in range(count):
            out[i] = out[i] * 3 + 1

    baseline = _OffloadExecutionPlan.from_task_manifests(
        two_stage.task_manifest(values)
    )
    range_indices = tuple(
        task.task_index for task in baseline.tasks if task.task_kind == "range_for"
    )
    assert len(range_indices) == 2
    plan = baseline.replace_task(
        range_indices[0],
        workgroup_size=64,
        range_work_per_thread_target=2,
    ).replace_task(
        range_indices[1],
        workgroup_size=256,
        range_work_per_thread_target=4,
    )
    bound = _bind_offload_execution_plan(two_stage, plan)
    report = bound.report(values)
    ranges = tuple(task for task in report.tasks if task.task_type == "range_for")

    assert tuple(task.selected_block_size for task in ranges) == (64, 256)
    assert tuple(task.requested_range_work_per_thread_target for task in ranges) == (
        2,
        4,
    )
    assert all(
        task.optimization_spec_id == plan.compilation_identity for task in report.tasks
    )

    before = int(ti_core.query_int64("cuda_range_coarsening_resolution_calls"))
    ti.profiler.clear_kernel_profiler_info()
    bound(values)
    ti.sync()
    after = int(ti_core.query_int64("cuda_range_coarsening_resolution_calls"))
    assert after == before + 1
    program = impl.get_runtime().prog
    program.sync_kernel_profiler()
    program.update_kernel_profiler()
    launches = tuple(
        record
        for record in program.get_kernel_profiler_records()
        if "two_stage" in record.name and "range_for" in record.name
    )
    assert tuple(record.block_size for record in launches) == (64, 256)
    assert tuple(record.grid_size for record in launches) == (
        min(ranges[0].selected_grid_size, count // (64 * 2)),
        min(ranges[1].selected_grid_size, count // (256 * 4)),
    )
    np.testing.assert_array_equal(
        values.to_numpy(), np.arange(count, dtype=np.int32) * 6 + 1
    )

    for _ in range(16):
        bound(values)
    ti.sync()
    assert int(ti_core.query_int64("cuda_range_coarsening_resolution_calls")) == after


@test_utils.test(arch=ti.cuda, offline_cache=False, kernel_profiler=True)
def test_offload_phase_fusion_materializes_one_task_with_exact_lineage():
    count = (1 << 18) + 17
    values = ti.ndarray(ti.i32, shape=count)

    @ti.kernel
    def three_phase(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(count):
            out[i] = i * 2 + 1
        for i in range(count):
            out[i] = out[i] * 3 - 4
        for i in range(count):
            out[i] = out[i] ^ 0x55AA

    baseline = _OffloadExecutionPlan.from_task_manifests(
        three_phase.task_manifest(values)
    )
    ranges = tuple(
        task.task_index for task in baseline.tasks if task.task_kind == "range_for"
    )
    assert len(ranges) == 3
    plan = baseline.with_fused_task_groups(ranges)
    bound = _bind_offload_execution_plan(three_phase, plan)
    report = bound.report(values)

    materialized_ranges = tuple(
        task for task in report.tasks if task.task_type == "range_for"
    )
    assert len(materialized_ranges) == 1
    assert len(plan.materialized_task_lineage[materialized_ranges[0].task_index]) == 3
    assert materialized_ranges[0].optimization_spec_id == plan.compilation_identity

    ti.profiler.clear_kernel_profiler_info()
    bound(values)
    ti.sync()
    expected = ((np.arange(count, dtype=np.int32) * 2 + 1) * 3 - 4) ^ 0x55AA
    np.testing.assert_array_equal(values.to_numpy(), expected)
    program = impl.get_runtime().prog
    program.sync_kernel_profiler()
    program.update_kernel_profiler()
    launches = tuple(
        record
        for record in program.get_kernel_profiler_records()
        if "three_phase" in record.name and "range_for" in record.name
    )
    assert len(launches) == 1


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_offload_phase_fusion_preserves_two_and_four_phase_results():
    count = (1 << 16) + 13
    values = ti.ndarray(ti.i32, shape=count)

    @ti.kernel
    def two_phase(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(count):
            out[i] = i * 5 + 2
        for i in range(count):
            out[i] = out[i] * 3 - 7

    @ti.kernel
    def four_phase(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(count):
            out[i] = i * 5 + 2
        for i in range(count):
            out[i] = out[i] * 3 - 7
        for i in range(count):
            out[i] = out[i] ^ 0x1357
        for i in range(count):
            out[i] = out[i] + i * 2

    cases = (
        (two_phase, lambda indices: (indices * 5 + 2) * 3 - 7, 2),
        (
            four_phase,
            lambda indices: (((indices * 5 + 2) * 3 - 7) ^ 0x1357) + indices * 2,
            4,
        ),
    )
    indices = np.arange(count, dtype=np.int32)
    for kernel, expected, phase_count in cases:
        baseline = _OffloadExecutionPlan.from_task_manifests(
            kernel.task_manifest(values)
        )
        ranges = tuple(
            task.task_index for task in baseline.tasks if task.task_kind == "range_for"
        )
        assert len(ranges) == phase_count
        plan = baseline.with_fused_task_groups(ranges)
        bound = _bind_offload_execution_plan(kernel, plan)
        report = bound.report(values)
        assert len(report.tasks) == 1
        assert len(plan.materialized_task_lineage) == 1
        assert len(plan.materialized_task_lineage[0]) == phase_count
        bound(values)
        ti.sync()
        np.testing.assert_array_equal(values.to_numpy(), expected(indices))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_offload_phase_fusion_fails_closed_for_cross_lane_dependency():
    count = 1 << 12
    source = ti.ndarray(ti.i32, shape=count)
    output = ti.ndarray(ti.i32, shape=count)

    @ti.kernel
    def shifted_read(
        data: ti.types.ndarray(dtype=ti.i32, ndim=1),
        out: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        for i in range(count):
            data[i] = i + 1
        for i in range(count):
            out[i] = data[(i + 1) % count]

    baseline = _OffloadExecutionPlan.from_task_manifests(
        shifted_read.task_manifest(source, output)
    )
    ranges = tuple(
        task.task_index for task in baseline.tasks if task.task_kind == "range_for"
    )
    assert len(ranges) == 2
    plan = baseline.with_fused_task_groups(ranges)
    with pytest.raises(RuntimeError, match="non-pointwise external access"):
        _bind_offload_execution_plan(shifted_read, plan).report(source, output)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_offload_phase_fusion_rejects_unproven_unequal_external_ranges():
    count = 1 << 12
    values = ti.ndarray(ti.i32, shape=count)

    @ti.kernel
    def mismatched_ranges(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(count):
            out[i] = i
        for i in range(count - 1):
            out[i] = out[i] + 1

    baseline = _OffloadExecutionPlan.from_task_manifests(
        mismatched_ranges.task_manifest(values)
    )
    ranges = tuple(
        task.task_index for task in baseline.tasks if task.task_kind == "range_for"
    )
    assert len(ranges) == 2
    plan = baseline.with_fused_task_groups(ranges)
    with pytest.raises(RuntimeError, match="unequal ranges require independent"):
        _bind_offload_execution_plan(mismatched_ranges, plan).report(values)


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize("first_count,second_count", [(12328, 49), (49, 12328)])
def test_unequal_field_initialization_preserves_bounds_and_serial_phases(
    first_count, second_count
):
    first = ti.field(ti.i32, shape=first_count + 7)
    second = ti.Vector.field(2, ti.i32, shape=second_count + 7)
    state = ti.field(ti.i32, shape=())

    @ti.kernel
    def initialize():
        state[None] += 1
        for i in range(3, first_count):
            first[i] = i * 2
        for i in range(1, second_count):
            second[i] = ti.Vector([i + 4, -i])
        state[None] += 7

    plan = _OffloadExecutionPlan.from_task_manifests(initialize.task_manifest())
    ranges = tuple(t.task_index for t in plan.tasks if t.task_kind == "range_for")
    assert len(ranges) == 2
    fused_plan = plan.with_fused_task_groups(ranges)
    fused = _bind_offload_execution_plan(initialize, fused_plan)
    report = fused.report()
    assert [t.task_type for t in report.tasks] == ["serial", "range_for", "serial"]
    fused_plan.validate_materialization(report.tasks)

    first.fill(-91)
    second.fill(-91)
    state[None] = 0
    for _ in range(3):
        fused()
    expected_first = np.full(first_count + 7, -91, np.int32)
    expected_first[3:first_count] = np.arange(3, first_count, dtype=np.int32) * 2
    expected_second = np.full((second_count + 7, 2), -91, np.int32)
    indices = np.arange(1, second_count, dtype=np.int32)
    expected_second[1:second_count] = np.stack((indices + 4, -indices), axis=1)
    np.testing.assert_array_equal(first.to_numpy(), expected_first)
    np.testing.assert_array_equal(second.to_numpy(), expected_second)
    assert state[None] == 24


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_unequal_field_initialization_rejects_alias_and_dependent_reads():
    first = ti.field(ti.i32, shape=513)
    second = ti.field(ti.i32, shape=513)

    @ti.kernel
    def aliased(a: ti.template(), b: ti.template()):
        for i in range(513):
            a[i] = i
        for i in range(19):
            b[i] = -i

    @ti.kernel
    def dependent():
        for i in range(513):
            first[i] = i
        for i in range(19):
            second[i] = first[i]

    for kernel, args, reason in (
        (aliased, (first, first), "same field in multiple phases"),
        (dependent, (), "global reads are not supported"),
    ):
        plan = _OffloadExecutionPlan.from_task_manifests(kernel.task_manifest(*args))
        ranges = tuple(t.task_index for t in plan.tasks if t.task_kind == "range_for")
        with pytest.raises(RuntimeError, match=reason):
            _bind_offload_execution_plan(
                kernel, plan.with_fused_task_groups(ranges)
            ).report(*args)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_offload_phase_fusion_keeps_dense_range_field_values_with_block_local_hint():
    count = 1 << 12
    values = ti.field(ti.i32, shape=count)

    @ti.kernel
    def block_staged_phases():
        ti.block_local(values)
        for i in range(count):
            values[i] = i * 2
        for i in range(count):
            values[i] = values[i] + 1

    baseline = _OffloadExecutionPlan.from_task_manifests(
        block_staged_phases.task_manifest()
    )
    ranges = tuple(
        task.task_index for task in baseline.tasks if task.task_kind == "range_for"
    )
    assert len(ranges) == 2
    plan = baseline.with_fused_task_groups(ranges)
    # block_local is a struct-for hint; lowering a range-for carries no BLS
    # allocation. The old failure came from dense GlobalPtr activation being
    # misclassified as an opaque side effect, not from actual shared storage.
    fused = _bind_offload_execution_plan(block_staged_phases, plan)
    report = fused.report()
    assert len(report.tasks) == 1
    fused()
    np.testing.assert_array_equal(
        values.to_numpy(), np.arange(count, dtype=np.int32) * 2 + 1
    )


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_task_indexed_plan_materializes_tls_only_for_selected_reduction_task():
    count = 1 << 16
    values = ti.ndarray(ti.i32, shape=count)
    total = ti.field(ti.i32, shape=())

    @ti.kernel
    def fill_then_reduce(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(count):
            out[i] = i % 17
        for i in range(count):
            total[None] += out[i]

    baseline = _OffloadExecutionPlan.from_task_manifests(
        fill_then_reduce.task_manifest(values)
    )
    ranges = tuple(task for task in baseline.tasks if task.task_kind == "range_for")
    assert len(ranges) == 2
    plan = baseline.replace_task(
        ranges[0].task_index,
        workgroup_size=128,
        thread_local="off",
    ).replace_task(
        ranges[1].task_index,
        workgroup_size=256,
        thread_local="on",
    )
    bound = _bind_offload_execution_plan(fill_then_reduce, plan)
    materialized = tuple(
        task for task in bound.task_manifest(values) if task.task_type == "range_for"
    )

    assert tuple(task.requested_thread_local_mode for task in materialized) == (
        "off",
        "on",
    )
    assert materialized[0].thread_local_bytes == 0
    assert materialized[1].thread_local_bytes > 0
    total[None] = 0
    bound(values)
    ti.sync()
    assert total[None] == int(np.sum(np.arange(count, dtype=np.int64) % 17))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_task_indexed_plan_fails_closed_for_missing_stale_and_source_owned_specs():
    values = ti.ndarray(ti.i32, shape=1 << 10)

    @ti.kernel
    def two_ranges(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in out:
            out[i] = i
        for i in out:
            out[i] += 1

    baseline = _OffloadExecutionPlan.from_task_manifests(
        two_ranges.task_manifest(values)
    )
    missing = _OffloadExecutionPlan(
        baseline.semantic_kernel_identity, baseline.tasks[:-1]
    )
    with pytest.raises(RuntimeError, match="topology mismatch"):
        _bind_offload_execution_plan(two_ranges, missing).report(values)

    @ti.kernel
    def different_kernel(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in out:
            out[i] = i * 3
        for i in out:
            out[i] += 7

    with pytest.raises(ValueError, match="topology does not match"):
        _bind_offload_execution_plan(different_kernel, baseline).report(values)

    @ti.kernel
    def source_owned(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        ti.loop_config(block_dim=128)
        for i in out:
            out[i] = i

    source_plan = _OffloadExecutionPlan.from_task_manifests(
        source_owned.task_manifest(values)
    )
    source_range = next(
        task for task in source_plan.tasks if task.task_kind == "range_for"
    )
    source_plan = source_plan.replace_task(source_range.task_index, workgroup_size=64)
    with pytest.raises(RuntimeError, match="source-owned block_dim"):
        _bind_offload_execution_plan(source_owned, source_plan).report(values)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_task_indexed_plan_survives_cuda_graph_capture_and_exact_replay():
    count = 1 << 16

    @ti.kernel
    def two_stage(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(count):
            out[i] = i + 2
        for i in range(count):
            out[i] *= 5

    probe = ti.ndarray(ti.i32, shape=count)
    baseline = _OffloadExecutionPlan.from_task_manifests(two_stage.task_manifest(probe))
    ranges = tuple(task for task in baseline.tasks if task.task_kind == "range_for")
    plan = baseline.replace_task(
        ranges[0].task_index,
        workgroup_size=64,
        range_work_per_thread_target=2,
    ).replace_task(
        ranges[1].task_index,
        workgroup_size=256,
        range_work_per_thread_target=4,
    )
    bound = _bind_offload_execution_plan(two_stage, plan)
    symbolic = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    before = int(ti_core.query_int64("cuda_range_coarsening_resolution_calls"))
    builder.dispatch(bound, symbolic)
    graph = builder.compile()
    output = ti.ndarray(ti.i32, shape=count)
    graph._graph_stats

    graph.run({"out": output})
    ti.sync()
    first = graph._graph_stats[0]
    resolved = int(ti_core.query_int64("cuda_range_coarsening_resolution_calls"))
    graph.run({"out": output})
    ti.sync()
    second = graph._graph_stats[0]

    assert resolved == before + 1
    assert (
        int(ti_core.query_int64("cuda_range_coarsening_resolution_calls")) == resolved
    )
    assert first["captures"] == 1
    assert second["exact_replays"] == 1
    assert second["last_path"] == "cuda_exact_replay"
    np.testing.assert_array_equal(
        output.to_numpy(), (np.arange(count, dtype=np.int32) + 2) * 5
    )
    manifests = tuple(
        task for task in graph.task_manifest() if task.task_type == "range_for"
    )
    assert tuple(task.selected_block_size for task in manifests) == (64, 256)
    assert tuple(task.requested_range_work_per_thread_target for task in manifests) == (
        2,
        4,
    )
    ti.reset()
    with pytest.raises(RuntimeError, match="before ti.reset|runtime.*invalid|retired"):
        graph.run({"out": output})
