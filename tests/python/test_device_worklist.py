import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge._lib import core as ti_core
from taichi_forge.lang import impl
from tests import test_utils


@ti.kernel
def _append_range(
    values: ti.types.ndarray(dtype=ti.i32, ndim=1),
    extent_state: ti.types.ndarray(dtype=ti.i32, ndim=1),
    generated: ti.types.ndarray(dtype=ti.i32, ndim=0),
    overflow: ti.types.ndarray(dtype=ti.i32, ndim=0),
    capacity: ti.i32,
    count: ti.i32,
):
    for i in range(count):
        ti.algorithms.device_worklist_append(
            values,
            extent_state,
            generated,
            overflow,
            capacity,
            i * 3 + 1,
        )


@ti.kernel
def _append_range_direct(
    values: ti.types.ndarray(dtype=ti.i32, ndim=1),
    extent_state: ti.types.ndarray(dtype=ti.i32, ndim=1),
    overflow: ti.types.ndarray(dtype=ti.i32, ndim=0),
    capacity: ti.i32,
    count: ti.i32,
):
    for i in range(count):
        ti.algorithms.device_worklist_append_direct(
            values,
            extent_state,
            overflow,
            capacity,
            i * 5 + 2,
        )


@ti.kernel
def _record_and_recycle_direct(
    produced_extent: ti.types.ndarray(dtype=ti.i32, ndim=1),
    history: ti.types.ndarray(dtype=ti.i32, ndim=1),
    history_index: ti.i32,
    recycled_extent: ti.types.ndarray(dtype=ti.i32, ndim=1),
    overflow: ti.types.ndarray(dtype=ti.i32, ndim=0),
    generation: ti.types.ndarray(dtype=ti.i32, ndim=0),
):
    history[history_index] = produced_extent[0]
    ti.algorithms.device_worklist_recycle_direct(recycled_extent, overflow, generation)


@ti.kernel
def _record_and_recycle_unique_direct(
    history: ti.types.ndarray(dtype=ti.i32, ndim=1),
    history_index: ti.i32,
    recycled_extent: ti.types.ndarray(dtype=ti.i32, ndim=1),
    live_extent: ti.types.ndarray(dtype=ti.i32, ndim=1),
    overflow: ti.types.ndarray(dtype=ti.i32, ndim=0),
    generation: ti.types.ndarray(dtype=ti.i32, ndim=0),
    unique_epoch: ti.types.ndarray(dtype=ti.i32, ndim=0),
):
    history[history_index] = live_extent[0]
    ti.algorithms.device_worklist_recycle_unique_direct(
        recycled_extent,
        live_extent,
        overflow,
        generation,
        unique_epoch,
    )


@ti.kernel
def _reset_dense_claim_table(
    claims: ti.types.ndarray(ndim=1),
    overflow: ti.types.ndarray(dtype=ti.i32, ndim=0),
    generation: ti.types.ndarray(dtype=ti.i32, ndim=0),
):
    for key in claims:
        ti.algorithms.device_dense_conflict_reset_slot(claims, key)
        if key == 0:
            ti.algorithms.device_dense_conflict_begin(overflow, generation)


@ti.kernel
def _produce_dense_claims(
    keys: ti.types.ndarray(dtype=ti.i32, ndim=1),
    priorities: ti.types.ndarray(dtype=ti.i32, ndim=1),
    claims: ti.types.ndarray(ndim=1),
    overflow: ti.types.ndarray(dtype=ti.i32, ndim=0),
    key_capacity: ti.i32,
    source_capacity: ti.i32,
    ordered_priority_min: ti.u32,
    priority_span: ti.u32,
    source_bits: ti.i32,
    maximize: ti.i32,
):
    for source in keys:
        ti.algorithms.device_dense_conflict_claim(
            claims,
            overflow,
            key_capacity,
            source_capacity,
            ordered_priority_min,
            priority_span,
            source_bits,
            maximize,
            keys[source],
            priorities[source],
            source,
        )


@ti.kernel
def _append_unique_candidates_direct(
    values: ti.types.ndarray(dtype=ti.i32, ndim=1),
    extent_state: ti.types.ndarray(dtype=ti.i32, ndim=1),
    overflow: ti.types.ndarray(dtype=ti.i32, ndim=0),
    capacity: ti.i32,
    unique_tags: ti.types.ndarray(dtype=ti.i32, ndim=1),
    unique_epoch: ti.types.ndarray(dtype=ti.i32, ndim=0),
    unique_key_capacity: ti.i32,
    candidates: ti.types.ndarray(dtype=ti.i32, ndim=1),
):
    for i in candidates:
        key = candidates[i]
        ti.algorithms.device_worklist_append_unique_direct(
            values,
            extent_state,
            overflow,
            capacity,
            unique_tags,
            unique_epoch,
            unique_key_capacity,
            key,
            key,
        )


@ti.kernel
def _expand_unique_frontier_direct(
    source_values: ti.types.ndarray(dtype=ti.i32, ndim=1),
    source_extent: ti.types.ndarray(dtype=ti.i32, ndim=1),
    target_values: ti.types.ndarray(dtype=ti.i32, ndim=1),
    target_extent: ti.types.ndarray(dtype=ti.i32, ndim=1),
    overflow: ti.types.ndarray(dtype=ti.i32, ndim=0),
    capacity: ti.i32,
    unique_tags: ti.types.ndarray(dtype=ti.i32, ndim=1),
    unique_epoch: ti.types.ndarray(dtype=ti.i32, ndim=0),
    unique_key_capacity: ti.i32,
):
    for i in range(64):
        if i < ti.device_extent_count(source_extent):
            key = source_values[i]
            for offset in ti.static(range(2)):
                emitted = key + offset
                ti.algorithms.device_worklist_append_unique_direct(
                    target_values,
                    target_extent,
                    overflow,
                    capacity,
                    unique_tags,
                    unique_epoch,
                    unique_key_capacity,
                    emitted,
                    emitted,
                )


@ti.kernel
def _copy_fixed_worklist_frontier(
    source_values: ti.types.ndarray(dtype=ti.i32, ndim=1),
    source_extent: ti.types.ndarray(dtype=ti.i32, ndim=1),
    output: ti.types.ndarray(dtype=ti.i32, ndim=1),
):
    for i in range(64):
        if i < ti.device_extent_count(source_extent):
            output[i] = source_values[i]


@ti.kernel
def _read_dense_claim_winners(
    claims: ti.types.ndarray(ndim=1),
    source_bits: ti.i32,
    winners: ti.types.ndarray(dtype=ti.i32, ndim=1),
):
    for key in winners:
        winners[key] = ti.algorithms.device_dense_conflict_winner_source(
            claims, key, source_bits
        )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_atomic_append_clamps_and_reports_overflow():
    capacity = 17
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    worklist.prepare_next()
    _append_range(*worklist.append_arguments(), capacity + 6)
    worklist.commit_next()

    snapshot = worklist.snapshot()
    assert snapshot.extent.count == capacity
    assert snapshot.extent.overflow
    assert snapshot.statistics.generated == capacity + 6
    assert snapshot.statistics.accepted == capacity
    assert snapshot.statistics.rejected == 6
    assert snapshot.statistics.winners == capacity
    assert snapshot.statistics.overflow
    np.testing.assert_array_equal(
        np.sort(snapshot.values),
        np.arange(capacity, dtype=np.int32) * 3 + 1,
    )
    report = worklist.execution_report()
    assert report.route == "not_attached"
    assert report.useful_count == capacity
    assert report.executed_count is None
    assert report.generated == capacity + 6
    assert report.overflow


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_atomic_append_count_boundaries():
    capacity = 9
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    for requested in (0, 1, capacity - 1, capacity, capacity + 1):
        worklist.prepare_next()
        _append_range(*worklist.append_arguments(), requested)
        worklist.commit_next()
        snapshot = worklist.snapshot()
        expected = min(requested, capacity)
        assert snapshot.extent.count == expected
        assert snapshot.extent.overflow == (requested > capacity)
        assert snapshot.statistics.generated == requested
        assert snapshot.statistics.accepted == expected
        assert snapshot.statistics.rejected == requested - expected
        assert snapshot.statistics.overflow == (requested > capacity)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_optional_telemetry_has_no_optional_state():
    capacity = 13
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32, telemetry=False)
    assert set(worklist.stats) == {"generated", "overflow", "generation"}
    memory = worklist.memory_report()
    assert memory["counter_bytes"] == 12
    assert memory["mandatory_counter_bytes"] == 12
    assert memory["optional_telemetry_bytes"] == 0
    assert not memory["telemetry_enabled"]

    worklist.prepare_next()
    _append_range(*worklist.append_arguments(), capacity + 3)
    worklist.commit_next()
    snapshot = worklist.snapshot()
    assert snapshot.extent.count == capacity
    assert snapshot.extent.overflow
    assert snapshot.statistics.generated == capacity + 3
    assert snapshot.statistics.accepted is None
    assert snapshot.statistics.rejected is None
    assert snapshot.statistics.conflicts is None
    assert snapshot.statistics.winners is None
    assert snapshot.statistics.generation == 1
    assert not snapshot.statistics.telemetry_available


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_graph_optional_telemetry_is_not_bound_or_written():
    capacity = 19
    produced = 11
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32, telemetry=False)
    args = worklist.graph_args("lean_frontier")
    assert args.accepted is None
    assert args.rejected is None
    assert args.conflicts is None
    assert args.winners is None
    with pytest.raises(ti.TaichiRuntimeError, match="telemetry was disabled"):
        args.observe(ti.graph.GraphBuilder())

    count_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    builder = ti.graph.GraphBuilder()
    builder.append_native(
        ti.algorithms.DeviceWorklistSequence(args).prepare_next(),
        admission="auto",
    )
    builder.dispatch(_append_range, *args.append_arguments(), count_arg)
    builder.append_native(
        ti.algorithms.DeviceWorklistSequence(args).finalize_next(),
        admission="auto",
    )
    graph = builder.compile()
    runtime_args = worklist.runtime_arguments("lean_frontier", include_capacity=True)
    assert not any(
        name in runtime_args
        for name in (
            "lean_frontier_accepted",
            "lean_frontier_rejected",
            "lean_frontier_conflicts",
            "lean_frontier_winners",
        )
    )
    runtime_args["count"] = produced
    graph.run(runtime_args)
    statistics = worklist.statistics()
    assert worklist.next_extent.snapshot().count == produced
    assert statistics.generated == produced
    assert statistics.generation == 1
    assert not statistics.telemetry_available
    physical = graph.physical_plan()
    assert physical["backend_recording_complete"]
    assert physical["loose_native_action_count"] == 0


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_direct_transition_elides_finalize_state():
    capacity = 17
    worklist = ti.algorithms.DeviceWorklist(
        capacity,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
    )
    memory = worklist.memory_report()
    assert memory["mandatory_counter_bytes"] == 8
    assert memory["counter_bytes"] == 8
    assert memory["transition_mode"] == "direct"
    assert set(worklist.stats) == {"overflow", "generation"}

    worklist.prepare_next()
    _append_range_direct(*worklist.append_arguments(), capacity + 5)
    worklist.commit_next()
    snapshot = worklist.snapshot()
    assert snapshot.extent.count == capacity
    assert snapshot.extent.overflow
    assert snapshot.statistics.generated is None
    assert snapshot.statistics.generation == 1
    np.testing.assert_array_equal(
        np.sort(snapshot.values),
        np.arange(capacity, dtype=np.int32) * 5 + 2,
    )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_graph_direct_transition_uses_one_helper():
    capacity = 29
    produced = 21
    worklist = ti.algorithms.DeviceWorklist(
        capacity,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
    )
    args = worklist.graph_args("direct_frontier")
    count_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    reset = ti.algorithms.DeviceWorklistSequence(args).prepare_next()
    with pytest.raises(ti.TaichiRuntimeError, match="do not use finalize_next"):
        ti.algorithms.DeviceWorklistSequence(args).finalize_next()
    builder = ti.graph.GraphBuilder()
    builder.append_native(reset, admission="auto")
    builder.dispatch(_append_range_direct, *args.append_arguments(), count_arg)
    graph = builder.compile()
    assert sum(node.source_native_count for node in graph._spec.nodes) == 1
    physical = graph.physical_plan()
    assert physical["backend_recording_complete"]
    assert physical["loose_native_action_count"] == 0

    runtime_args = worklist.runtime_arguments("direct_frontier", include_capacity=True)
    runtime_args["count"] = produced
    graph.run(runtime_args)
    assert worklist.next_extent.snapshot().count == produced
    assert worklist.statistics().generation == 1
    expected = np.arange(produced, dtype=np.int32) * 5 + 2
    np.testing.assert_array_equal(np.sort(worklist.next_values.to_numpy()[:produced]), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_fused_recycle_removes_per_level_prepare_dispatch():
    capacity = 23
    worklist = ti.algorithms.DeviceWorklist(
        capacity,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
    )
    history = ti.ndarray(ti.i32, shape=4)
    requested = [17, 9, 3, capacity + 4]
    expected = [17, 9, 3, capacity]

    for level, produced in enumerate(requested):
        _append_range_direct(*worklist.append_arguments(), produced)
        _record_and_recycle_direct(
            worklist.next_extent.state,
            history,
            level,
            *worklist.recycle_arguments(),
        )
        worklist.commit_recycled_next()
        assert worklist.extent.snapshot().count == expected[level]

    np.testing.assert_array_equal(history.to_numpy(), expected)
    assert worklist.statistics().generation == len(expected)
    assert worklist.statistics().overflow
    # The consumed front was recycled by the boundary kernel and is already
    # ready to receive the following level without prepare_next().
    assert worklist.next_extent.snapshot().count == 0


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_unique_direct_append_is_generation_scoped():
    capacity = 32
    key_capacity = 64
    worklist = ti.algorithms.DeviceWorklist(
        capacity,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
        unique_key_capacity=key_capacity,
    )
    candidates = ti.ndarray(ti.i32, shape=9)
    candidates.from_numpy(np.asarray([3, 3, 4, 7, 4, 7, 9, 9, 11], dtype=np.int32))

    worklist.prepare_next()
    _append_unique_candidates_direct(
        *worklist.unique_append_arguments(), candidates
    )
    worklist.commit_next()
    np.testing.assert_array_equal(
        np.sort(worklist.snapshot().values),
        np.asarray([3, 4, 7, 9, 11], dtype=np.int32),
    )

    candidates.from_numpy(np.asarray([4, 4, 5, 5, 7, 8, 8, 11, 11], dtype=np.int32))
    worklist.prepare_next()
    _append_unique_candidates_direct(
        *worklist.unique_append_arguments(), candidates
    )
    worklist.commit_next()
    snapshot = worklist.snapshot()
    np.testing.assert_array_equal(
        np.sort(snapshot.values),
        np.asarray([4, 5, 7, 8, 11], dtype=np.int32),
    )
    assert not snapshot.extent.overflow
    assert worklist.unique_epoch.to_numpy().item() == 2
    memory = worklist.memory_report()
    assert memory["unique_enabled"]
    assert memory["unique_key_capacity"] == key_capacity
    assert memory["unique_tag_bytes"] == key_capacity * 4 + 4


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_unique_fused_recycle_advances_epoch_and_generation():
    capacity = 32
    worklist = ti.algorithms.DeviceWorklist(
        capacity,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
        unique_key_capacity=capacity,
    )
    history = ti.ndarray(ti.i32, shape=3)
    candidates = ti.ndarray(ti.i32, shape=4)
    candidates.from_numpy(np.asarray([3, 3, 4, 5], dtype=np.int32))

    # The first transition needs explicit initialization.  Later transitions
    # reuse this existing globally ordered boundary kernel.
    worklist.prepare_next()
    for level in range(3):
        _append_unique_candidates_direct(
            *worklist.unique_append_arguments(), candidates
        )
        _record_and_recycle_unique_direct(
            history,
            level,
            *worklist.unique_recycle_arguments(),
        )
        worklist.commit_recycled_next()

    np.testing.assert_array_equal(history.to_numpy(), np.asarray([3, 3, 3]))
    assert worklist.statistics().generation == 4
    assert worklist.unique_epoch.to_numpy().item() == 4
    assert not worklist.statistics().overflow
    assert worklist.next_extent.snapshot().count == 0
    with pytest.raises(ti.TaichiRuntimeError, match="unique_recycle_arguments"):
        worklist.recycle_arguments()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_unique_fused_recycle_fails_closed_at_epoch_limit():
    worklist = ti.algorithms.DeviceWorklist(
        8,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
        unique_key_capacity=8,
    )
    history = ti.ndarray(ti.i32, shape=1)
    arguments = worklist.unique_recycle_arguments()
    arguments[3].fill(0x7FFFFFFF)
    arguments[4].fill(0x7FFFFFFF)
    _record_and_recycle_unique_direct(history, 0, *arguments)
    assert arguments[2].to_numpy().item() == 1
    assert arguments[0].to_numpy()[1] == 1
    assert arguments[1].to_numpy()[1] == 1
    assert arguments[3].to_numpy().item() == 0x7FFFFFFF
    assert arguments[4].to_numpy().item() == 0x7FFFFFFF


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_unique_direct_rejects_invalid_key_and_capacity():
    worklist = ti.algorithms.DeviceWorklist(
        4,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
        unique_key_capacity=8,
    )
    candidates = ti.ndarray(ti.i32, shape=6)
    candidates.from_numpy(np.asarray([0, 1, 2, 3, 4, 9], dtype=np.int32))
    worklist.prepare_next()
    _append_unique_candidates_direct(
        *worklist.unique_append_arguments(), candidates
    )
    worklist.commit_next()
    snapshot = worklist.snapshot()
    assert snapshot.extent.count == 4
    assert snapshot.extent.overflow
    assert snapshot.statistics.overflow
    worklist.prepare_next()
    propagated = worklist.next_extent.snapshot()
    assert propagated.count == 0
    assert propagated.overflow


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_graph_alternates_incremental_unique_frontiers():
    capacity = 64
    worklist = ti.algorithms.DeviceWorklist(
        capacity,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
        unique_key_capacity=capacity,
    )
    seed = np.asarray([4, 5, 6], dtype=np.int32)
    worklist.values.from_numpy(
        np.pad(seed, (0, capacity - seed.size), constant_values=0)
    )
    worklist.extent.set(seed.size)

    args = worklist.graph_args("active")
    source0, extent0, target0, target_extent0 = args.transition_arguments(0)
    source1, extent1, target1, target_extent1 = args.transition_arguments(1)
    builder = ti.graph.GraphBuilder()
    builder.append_native(
        ti.algorithms.DeviceWorklistSequence(args).prepare(target="next")
    )
    builder.dispatch_bounded(
        _expand_unique_frontier_direct,
        source0,
        extent0,
        target0,
        target_extent0,
        args.overflow,
        args.capacity,
        args.unique_tags,
        args.unique_epoch,
        args.unique_key_capacity,
        extent=extent0,
        capacity=capacity,
        block_dim=32,
    )
    builder.append_native(
        ti.algorithms.DeviceWorklistSequence(args).prepare(target="current")
    )
    builder.dispatch_bounded(
        _expand_unique_frontier_direct,
        source1,
        extent1,
        target1,
        target_extent1,
        args.overflow,
        args.capacity,
        args.unique_tags,
        args.unique_epoch,
        args.unique_key_capacity,
        extent=extent1,
        capacity=capacity,
        block_dim=32,
    )
    graph = builder.compile()
    graph.run(worklist.runtime_arguments("active", include_capacity=True))

    np.testing.assert_array_equal(
        np.sort(worklist.snapshot().values),
        np.asarray([4, 5, 6, 7, 8], dtype=np.int32),
    )
    assert worklist.unique_epoch.to_numpy().item() == 2
    assert not worklist.statistics().overflow
    physical = graph.physical_plan()
    assert physical["logical_submission_count"] == 1
    assert physical["logical_node_count"] == 1
    assert physical["physical_dispatch_count"] == 4
    assert physical["backend_recording_complete"]
    assert not physical["fragmented_native_plan"]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_fixed_graph_binding_removes_public_storage_args():
    capacity = 64
    worklist = ti.algorithms.DeviceWorklist(
        capacity,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
        unique_key_capacity=capacity,
    )
    seed = np.asarray([4, 5, 6], dtype=np.int32)
    worklist.values.from_numpy(
        np.pad(seed, (0, capacity - seed.size), constant_values=0)
    )
    worklist.extent.set(seed.size)

    builder = ti.graph.GraphBuilder()
    args = worklist.fixed_graph_args(builder, "fixed_active")
    source0, extent0, target0, target_extent0 = args.transition_arguments(0)
    source1, extent1, target1, target_extent1 = args.transition_arguments(1)
    builder.append_native(
        ti.algorithms.DeviceWorklistSequence(args).prepare(target="next")
    )
    builder.dispatch_bounded(
        _expand_unique_frontier_direct,
        source0,
        extent0,
        target0,
        target_extent0,
        args.overflow,
        args.capacity,
        args.unique_tags,
        args.unique_epoch,
        args.unique_key_capacity,
        extent=extent0,
        capacity=capacity,
        block_dim=32,
    )
    builder.append_native(
        ti.algorithms.DeviceWorklistSequence(args).prepare(target="current")
    )
    builder.dispatch_bounded(
        _expand_unique_frontier_direct,
        source1,
        extent1,
        target1,
        target_extent1,
        args.overflow,
        args.capacity,
        args.unique_tags,
        args.unique_epoch,
        args.unique_key_capacity,
        extent=extent1,
        capacity=capacity,
        block_dim=32,
    )
    graph = builder.compile()
    graph.run({})

    np.testing.assert_array_equal(
        np.sort(worklist.snapshot().values),
        np.asarray([4, 5, 6, 7, 8], dtype=np.int32),
    )
    definition = graph._spec.execution_definition
    assert definition["runtime_arg_count"] == 0
    assert definition["fixed_runtime_arg_count"] >= 9

    ti.sync()
    runtime_before = impl.get_runtime().prog._runtime_statistics_snapshot()["memory"]
    host_before = dict(ti_core.get_host_memory_pool_stats())
    device_before = dict(ti_core.get_device_memory_pool_stats())
    for _ in range(100):
        graph.run({})
    ti.sync()
    runtime_after = impl.get_runtime().prog._runtime_statistics_snapshot()["memory"]
    assert runtime_after == runtime_before
    assert dict(ti_core.get_host_memory_pool_stats()) == host_before
    assert dict(ti_core.get_device_memory_pool_stats()) == device_before

    with pytest.raises(ti.TaichiRuntimeError, match="workspace_lanes=1"):
        builder.compile(workspace_lanes=2)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_fixed_extent_is_visible_to_submission_telemetry():
    capacity = 64
    worklist = ti.algorithms.DeviceWorklist(
        capacity,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
    )
    seed = np.asarray([3, 5, 8], dtype=np.int32)
    worklist.values.from_numpy(
        np.pad(seed, (0, capacity - seed.size), constant_values=0)
    )
    worklist.extent.set(seed.size)

    builder = ti.graph.GraphBuilder()
    args = worklist.fixed_graph_args(builder, "fixed_probe")
    output_arg = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY,
        "fixed_probe_output",
        ti.i32,
        ndim=1,
    )
    builder.dispatch_bounded(
        _copy_fixed_worklist_frontier,
        args.current_values,
        args.current_extent,
        output_arg,
        extent=args.current_extent,
        capacity=capacity,
        block_dim=32,
        label="fixed-probe",
    )
    graph = builder.compile()
    output = ti.ndarray(ti.i32, shape=capacity)
    output.fill(-1)

    report = graph.submit(
        {"fixed_probe_output": output}, telemetry="summary"
    ).pipeline_report()

    bounded = report.stages[0].bounded_dispatches[0]
    assert bounded.count_name == "fixed_probe_current_extent"
    assert bounded.source_count == seed.size
    assert bounded.useful_count == seed.size
    assert not bounded.overflow
    assert bounded.snapshot_status == "ticket_device_snapshot"
    np.testing.assert_array_equal(output.to_numpy()[: seed.size], seed)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_fixed_graph_binding_rejects_wrong_front_parity():
    capacity = 32
    worklist = ti.algorithms.DeviceWorklist(
        capacity,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
        unique_key_capacity=capacity,
    )
    builder = ti.graph.GraphBuilder()
    args = worklist.fixed_graph_args(builder, "fixed_parity")
    source, source_extent, target, target_extent = args.transition_arguments(0)
    builder.append_native(
        ti.algorithms.DeviceWorklistSequence(args).prepare(target="next")
    )
    builder.dispatch_bounded(
        _expand_unique_frontier_direct,
        source,
        source_extent,
        target,
        target_extent,
        args.overflow,
        args.capacity,
        args.unique_tags,
        args.unique_epoch,
        args.unique_key_capacity,
        extent=source_extent,
        capacity=capacity,
        block_dim=32,
    )
    graph = builder.compile()
    graph.run({})
    worklist.commit_direct_transitions(1)
    with pytest.raises(ti.TaichiRuntimeError, match="front parity"):
        graph.run({})


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_fixed_graph_binding_completion_orders_async_reuse():
    capacity = 4096
    worklist = ti.algorithms.DeviceWorklist(
        capacity,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
        unique_key_capacity=capacity,
    )
    seed = np.arange(64, dtype=np.int32)
    worklist.values.from_numpy(
        np.pad(seed, (0, capacity - seed.size), constant_values=0)
    )
    worklist.extent.set(seed.size)
    builder = ti.graph.GraphBuilder()
    args = worklist.fixed_graph_args(builder, "fixed_async")
    source, source_extent, target, target_extent = args.transition_arguments(0)
    builder.append_native(
        ti.algorithms.DeviceWorklistSequence(args).prepare(target="next")
    )
    builder.dispatch_bounded(
        _expand_unique_frontier_direct,
        source,
        source_extent,
        target,
        target_extent,
        args.overflow,
        args.capacity,
        args.unique_tags,
        args.unique_epoch,
        args.unique_key_capacity,
        extent=source_extent,
        capacity=capacity,
        block_dim=128,
    )
    graph = builder.compile()
    first = graph.submit({})
    second = graph.submit({})
    first.wait()
    second.wait()
    stats = graph._instance.internal_storage_stats
    assert stats["exclusive"]
    snapshot = worklist.next_extent.snapshot()
    assert not snapshot.overflow
    assert snapshot.count == seed.size + 1
    np.testing.assert_array_equal(
        np.sort(worklist.next_values.to_numpy()[: snapshot.count]),
        np.arange(seed.size + 1, dtype=np.int32),
    )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_graph_unique_transition_propagates_source_overflow():
    capacity = 64
    worklist = ti.algorithms.DeviceWorklist(
        capacity,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
        unique_key_capacity=capacity,
    )
    worklist.values.from_numpy(np.arange(capacity, dtype=np.int32))
    worklist.extent.set(capacity + 1)

    args = worklist.graph_args("active")
    source, source_extent, target, target_extent = args.transition_arguments(0)
    builder = ti.graph.GraphBuilder()
    builder.append_native(
        ti.algorithms.DeviceWorklistSequence(args).prepare(target="next")
    )
    builder.dispatch_bounded(
        _expand_unique_frontier_direct,
        source,
        source_extent,
        target,
        target_extent,
        args.overflow,
        args.capacity,
        args.unique_tags,
        args.unique_epoch,
        args.unique_key_capacity,
        extent=source_extent,
        capacity=capacity,
        block_dim=32,
    )
    graph = builder.compile()
    graph.run(worklist.runtime_arguments("active", include_capacity=True))

    assert worklist.extent.snapshot().overflow
    assert worklist.next_extent.snapshot().count == 0
    assert worklist.next_extent.snapshot().overflow
    assert worklist.statistics().overflow
    physical = graph.physical_plan()
    assert physical["logical_node_count"] == 1
    assert physical["physical_dispatch_count"] == 2
    assert not physical["fragmented_native_plan"]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_atomic_append_rejects_capacity_mismatch():
    capacity = 11
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    worklist.prepare_next()
    arguments = list(worklist.append_arguments())
    arguments[-1] = capacity + 1
    _append_range(*arguments, 5)
    worklist.commit_next()

    snapshot = worklist.snapshot()
    assert snapshot.extent.count == 0
    assert snapshot.extent.overflow
    assert snapshot.statistics.generated == 0
    assert snapshot.statistics.accepted == 0
    assert snapshot.statistics.rejected == 0
    assert snapshot.statistics.overflow


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_stable_selection_stays_device_resident():
    capacity = 64
    count = 37
    values_host = np.arange(capacity, dtype=np.int32) * 5 + 2
    flags_host = ((np.arange(capacity) % 4) != 1).astype(np.int32)
    flags = ti.ndarray(ti.i32, shape=capacity)
    flags.from_numpy(flags_host)
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    worklist.values.from_numpy(values_host)
    worklist.extent.set(count)

    program = impl.get_runtime().prog
    before = program._runtime_statistics_snapshot()
    worklist.select(flags)
    after_enqueue = program._runtime_statistics_snapshot()
    assert after_enqueue["transfer"] == before["transfer"]
    for counter in ("program_syncs", "completion_waits"):
        assert after_enqueue["synchronization"][counter] == before["synchronization"][counter]

    expected = values_host[:count][flags_host[:count] != 0]
    snapshot = worklist.snapshot()
    np.testing.assert_array_equal(snapshot.values, expected)
    assert snapshot.statistics.generated == count
    assert snapshot.statistics.accepted == expected.size
    assert snapshot.statistics.rejected == count - expected.size
    assert snapshot.statistics.conflicts == 0
    assert snapshot.statistics.winners == expected.size
    assert not snapshot.statistics.overflow


@pytest.mark.parametrize(
    "policy,priorities,expected_values,expected_priorities",
    [
        (
            "first",
            None,
            np.array([11, 20, 35], dtype=np.int32),
            np.array([0, 0, 0], dtype=np.int32),
        ),
        (
            "min_priority",
            np.array([5, 2, 1, 2, 1, 0], dtype=np.int32),
            np.array([11, 22, 35], dtype=np.int32),
            np.array([2, 1, 0], dtype=np.int32),
        ),
        (
            "max_priority",
            np.array([5, 2, 1, 2, 1, 0], dtype=np.int32),
            np.array([11, 20, 35], dtype=np.int32),
            np.array([2, 5, 0], dtype=np.int32),
        ),
    ],
)
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_deterministic_keyed_claim(policy, priorities, expected_values, expected_priorities):
    capacity = 32
    count = 6
    keys_host = np.array([2, 1, 2, 1, 2, 3], dtype=np.int32)
    values_host = np.array([20, 11, 22, 13, 24, 35], dtype=np.int32)
    keys = ti.ndarray(ti.i32, shape=capacity)
    keys.from_numpy(np.pad(keys_host, (0, capacity - count)))
    priority_array = None
    if priorities is not None:
        priority_array = ti.ndarray(ti.i32, shape=capacity)
        priority_array.from_numpy(np.pad(priorities, (0, capacity - count)))
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    worklist.values.from_numpy(np.pad(values_host, (0, capacity - count)))
    worklist.extent.set(count)

    result = worklist.resolve_conflicts(
        keys,
        priorities=priority_array,
        policy=policy,
    )
    snapshot = worklist.snapshot()
    np.testing.assert_array_equal(result.keys.to_numpy()[:3], [1, 2, 3])
    np.testing.assert_array_equal(snapshot.values, expected_values)
    np.testing.assert_array_equal(result.priorities.to_numpy()[:3], expected_priorities)
    np.testing.assert_array_equal(result.ordinals.to_numpy()[:3], [1, 0 if policy != "min_priority" else 2, 5])
    assert snapshot.statistics.generated == count
    assert snapshot.statistics.accepted == 3
    assert snapshot.statistics.rejected == 3
    assert snapshot.statistics.conflicts == 3
    assert snapshot.statistics.winners == 3
    assert not snapshot.statistics.overflow


@pytest.mark.parametrize(
    "policy,priorities",
    [
        ("first", None),
        ("claim", np.array([3, 4, 1, 2, 1, 0], dtype=np.int32)),
        ("min_priority", np.array([3, 4, 1, 2, 1, 0], dtype=np.int32)),
        ("max_priority", np.array([3, 4, 1, 2, 1, 0], dtype=np.int32)),
    ],
)
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_dense_conflict_matches_radix(policy, priorities):
    capacity = 64
    count = 6
    key_capacity = 8
    keys_host = np.array([2, 1, 2, 1, 2, 3], dtype=np.int32)
    values_host = np.array([20, 11, 22, 13, 24, 35], dtype=np.int32)

    def resolve(strategy):
        keys = ti.ndarray(ti.i32, shape=capacity)
        keys.from_numpy(np.pad(keys_host, (0, capacity - count)))
        priority_array = None
        if priorities is not None:
            priority_array = ti.ndarray(ti.i32, shape=capacity)
            priority_array.from_numpy(np.pad(priorities, (0, capacity - count)))
        worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
        worklist.values.from_numpy(np.pad(values_host, (0, capacity - count)))
        worklist.extent.set(count)
        result = worklist.resolve_conflicts(
            keys,
            priorities=priority_array,
            policy=policy,
            strategy=strategy,
            key_capacity=key_capacity,
        )
        snapshot = worklist.snapshot()
        useful = snapshot.extent.count
        return (
            result,
            snapshot,
            result.keys.to_numpy()[:useful],
            result.priorities.to_numpy()[:useful],
            result.ordinals.to_numpy()[:useful],
            worklist.memory_report(),
        )

    dense = resolve("dense_atomic")
    radix = resolve("radix_grouped")
    assert dense[0].strategy == "dense_atomic"
    assert dense[0].sort_method is None
    assert dense[0].key_capacity == key_capacity
    assert radix[0].strategy == "radix_grouped"
    np.testing.assert_array_equal(dense[1].values, radix[1].values)
    np.testing.assert_array_equal(dense[2], radix[2])
    np.testing.assert_array_equal(dense[3], radix[3])
    np.testing.assert_array_equal(dense[4], radix[4])
    assert dense[1].statistics == radix[1].statistics
    assert dense[5]["workspace_bytes_peak"] < radix[5]["workspace_bytes_peak"]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_dense_winner_table_skips_compact_materialization():
    capacity = 32
    key_capacity = 8
    count = 6
    keys = ti.ndarray(ti.i32, shape=capacity)
    keys.from_numpy(
        np.pad(
            np.array([2, 1, 2, 1, 2, 3], dtype=np.int32),
            (0, capacity - count),
        )
    )
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32, telemetry=False)
    original = np.arange(capacity, dtype=np.int32) + 17
    worklist.values.from_numpy(original)
    worklist.extent.set(count)

    result = worklist.resolve_conflicts(
        keys,
        strategy="dense_atomic",
        key_capacity=key_capacity,
        output_shape="dense_winner_table",
    )
    assert result.output_shape == "dense_winner_table"
    assert result.extent is None
    assert result.values is None
    assert result.keys is None
    expected = np.full(key_capacity, 0x7FFFFFFF, dtype=np.int32)
    expected[[1, 2, 3]] = [1, 0, 5]
    np.testing.assert_array_equal(result.dense_winner_sources.to_numpy(), expected)
    assert worklist.extent.snapshot().count == count
    np.testing.assert_array_equal(worklist.values.to_numpy(), original)
    assert worklist.statistics().generation == 1
    assert not any(role == "dense_conflict_flags" for role, _dtype, _count in worklist.workspace._buffers)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_masked_dense_claim_skips_compact_and_gather():
    capacity = 32
    key_capacity = 8
    count = 6
    keys = ti.ndarray(ti.i32, shape=capacity)
    flags = ti.ndarray(ti.i32, shape=capacity)
    priorities = ti.ndarray(ti.i32, shape=capacity)
    ordinals = ti.ndarray(ti.i32, shape=capacity)
    keys.from_numpy(
        np.pad(
            np.array([2, 1, 2, 1, 2, 3], dtype=np.int32),
            (0, capacity - count),
        )
    )
    flags.from_numpy(np.pad(np.ones(count, dtype=np.int32), (0, capacity - count)))
    priorities.from_numpy(
        np.pad(
            np.array([5, 2, 1, 2, 1, 0], dtype=np.int32),
            (0, capacity - count),
        )
    )
    ordinals.from_numpy(np.arange(capacity, dtype=np.int32))
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32, telemetry=False, transition_mode="direct")

    result = worklist.resolve_conflicts_from_mask(
        keys,
        flags,
        priorities=priorities,
        ordinals=ordinals,
        policy="min_priority",
        key_capacity=key_capacity,
    )

    expected = np.full(key_capacity, 0x7FFFFFFF, dtype=np.int32)
    expected[[1, 2, 3]] = [1, 2, 5]
    np.testing.assert_array_equal(result.dense_winner_sources.to_numpy(), expected)
    statistics = worklist.statistics()
    assert statistics.generated is None
    assert statistics.generation == 1
    assert not statistics.overflow
    roles = {role for role, _dtype, _count in worklist.workspace._buffers}
    assert "dense_conflict_winner_table" in roles
    assert "compact_flags" not in roles
    assert "conflict_keys" not in roles
    assert worklist.workspace._scan_executors == {}


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_masked_dense_priority_uses_signed_order_and_source_tie():
    capacity = 16
    key_capacity = 4
    keys = ti.ndarray(ti.i32, shape=capacity)
    flags = ti.ndarray(ti.i32, shape=capacity)
    priorities = ti.ndarray(ti.i32, shape=capacity)
    keys.from_numpy(np.pad(np.array([0, 0, 1, 1, 2, 2], np.int32), (0, 10)))
    flags.from_numpy(np.pad(np.ones(6, np.int32), (0, 10)))
    priorities.from_numpy(
        np.pad(
            np.array(
                [0x7FFFFFFF, -0x80000000, -7, -7, 3, 9],
                np.int32,
            ),
            (0, 10),
        )
    )
    worklist = ti.algorithms.DeviceWorklist(
        capacity,
        ti.i32,
        telemetry=False,
        transition_mode="direct",
    )

    minimum = worklist.resolve_conflicts_from_mask(
        keys,
        flags,
        priorities=priorities,
        policy="min_priority",
        key_capacity=key_capacity,
    )
    expected_min = np.array([1, 2, 4, 0x7FFFFFFF], np.int32)
    np.testing.assert_array_equal(minimum.dense_winner_sources.to_numpy(), expected_min)
    expected_route = "portable_multi_pass" if impl.current_cfg().arch == ti.vulkan else "packed_priority_source_u64"
    assert minimum.arbitration_route == expected_route

    maximum = worklist.resolve_conflicts_from_mask(
        keys,
        flags,
        priorities=priorities,
        policy="max_priority",
        key_capacity=key_capacity,
    )
    expected_max = np.array([0, 2, 5, 0x7FFFFFFF], np.int32)
    np.testing.assert_array_equal(maximum.dense_winner_sources.to_numpy(), expected_max)
    assert maximum.arbitration_route == expected_route
    assert not worklist.statistics().overflow


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_masked_dense_claim_reports_active_invalid_key():
    capacity = 8
    keys = ti.ndarray(ti.i32, shape=capacity)
    flags = ti.ndarray(ti.i32, shape=capacity)
    keys.from_numpy(np.array([1, -1, 7, 0, 0, 0, 0, 0], dtype=np.int32))
    flags.from_numpy(np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int32))
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32, telemetry=False, transition_mode="direct")
    worklist.resolve_conflicts_from_mask(
        keys,
        flags,
        key_capacity=4,
    )
    assert worklist.statistics().overflow


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        ("min_priority", [1, 2, 4, -1]),
        ("max_priority", [0, 2, 5, -1]),
    ],
)
def test_dense_conflict_claim_table_fuses_bounded_priority_arbitration(
    policy, expected
):
    keys = ti.ndarray(ti.i32, shape=6)
    priorities = ti.ndarray(ti.i32, shape=6)
    winners = ti.ndarray(ti.i32, shape=4)
    keys.from_numpy(np.array([0, 0, 1, 1, 2, 2], dtype=np.int32))
    priorities.from_numpy(np.array([7, -8, -3, -3, 2, 9], dtype=np.int32))
    table = ti.algorithms.DenseConflictClaimTable(
        4,
        6,
        priority_range=(-8, 9),
        policy=policy,
    )

    assert table.storage_dtype == ti.u32
    assert table.route == "bounded_priority_source_u32"
    initial_generation = table.statistics().generation
    _reset_dense_claim_table(*table.reset_arguments)
    _produce_dense_claims(keys, priorities, *table.claim_arguments)
    _read_dense_claim_winners(*table.winner_arguments, winners)

    np.testing.assert_array_equal(winners.to_numpy(), np.array(expected, np.int32))
    statistics = table.statistics()
    assert statistics.generation == initial_generation + 1
    assert not statistics.overflow
    assert statistics.persistent_bytes == 4 * 4 + 8


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_dense_conflict_claim_table_reports_declared_domain_violation():
    keys = ti.ndarray(ti.i32, shape=3)
    priorities = ti.ndarray(ti.i32, shape=3)
    keys.from_numpy(np.array([0, -1, 2], dtype=np.int32))
    priorities.from_numpy(np.array([0, 0, 6], dtype=np.int32))
    table = ti.algorithms.DenseConflictClaimTable(
        2, 3, priority_range=(-5, 5)
    )

    _produce_dense_claims(keys, priorities, *table.claim_arguments)

    assert table.statistics().overflow


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_dense_conflict_claim_table_full_i32_priority_uses_u64():
    keys = ti.ndarray(ti.i32, shape=4)
    priorities = ti.ndarray(ti.i32, shape=4)
    winners = ti.ndarray(ti.i32, shape=2)
    keys.from_numpy(np.array([0, 0, 1, 1], dtype=np.int32))
    priorities.from_numpy(
        np.array([0x7FFFFFFF, -0x80000000, -1, -1], dtype=np.int32)
    )
    table = ti.algorithms.DenseConflictClaimTable(2, 4)

    assert table.storage_dtype == ti.u64
    assert table.route == "priority_source_u64"
    _produce_dense_claims(keys, priorities, *table.claim_arguments)
    _read_dense_claim_winners(*table.winner_arguments, winners)

    np.testing.assert_array_equal(winners.to_numpy(), np.array([1, 2], np.int32))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_dense_conflict_claim_table_vulkan_rejects_unbounded_u64_route():
    with pytest.raises(ti.TaichiRuntimeError, match="bounded priority_range"):
        ti.algorithms.DenseConflictClaimTable(4, 4)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_dense_conflict_claim_table_graph_abi_reuses_stable_storage():
    capacity = 8
    keys = ti.ndarray(ti.i32, shape=capacity)
    priorities = ti.ndarray(ti.i32, shape=capacity)
    winners = ti.ndarray(ti.i32, shape=4)
    keys.from_numpy(np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32))
    priorities.from_numpy(np.array([4, 1, 3, 3, -2, 2, 7, 6], dtype=np.int32))
    table = ti.algorithms.DenseConflictClaimTable(
        4, capacity, priority_range=(-2, 7)
    )
    claim_args = table.graph_args("fused_claim")
    keys_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "claim_keys", ti.i32, ndim=1)
    priorities_arg = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "claim_priorities", ti.i32, ndim=1
    )
    winners_arg = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "claim_winners", ti.i32, ndim=1
    )
    builder = ti.graph.GraphBuilder()
    builder.dispatch(_reset_dense_claim_table, *claim_args.reset_arguments)
    builder.dispatch(
        _produce_dense_claims,
        keys_arg,
        priorities_arg,
        *claim_args.claim_arguments,
    )
    builder.dispatch(
        _read_dense_claim_winners,
        *claim_args.winner_arguments,
        winners_arg,
    )
    graph = builder.compile()
    arguments = {
        "claim_keys": keys,
        "claim_priorities": priorities,
        "claim_winners": winners,
        **table.runtime_arguments("fused_claim"),
    }

    graph.run(arguments)
    first_generation = table.statistics().generation
    graph.run(arguments)

    np.testing.assert_array_equal(
        winners.to_numpy(), np.array([1, 2, 4, 7], dtype=np.int32)
    )
    assert table.statistics().generation == first_generation + 1


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_graph_dense_winner_table_is_device_resident():
    capacity = 24
    key_capacity = 6
    count = 7
    keys_host = np.array([4, 2, 4, 2, 4, 5, 1], dtype=np.int32)
    keys = ti.ndarray(ti.i32, shape=capacity)
    keys.from_numpy(np.pad(keys_host, (0, capacity - count)))
    winner_sources = ti.ndarray(ti.i32, shape=key_capacity)
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32, telemetry=False)
    worklist.extent.set(count)
    args = worklist.graph_args("dense_claim")
    keys_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dense_keys", ti.i32, ndim=1)
    winners_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dense_winners", ti.i32, ndim=1)
    sequence = ti.algorithms.DeviceWorklistSequence(args)
    sequence.resolve_conflict_winner_table(
        keys_arg,
        winners_arg,
        key_capacity=key_capacity,
    )
    builder = ti.graph.GraphBuilder()
    builder.append_native(sequence)
    graph = builder.compile()
    runtime_args = worklist.runtime_arguments("dense_claim")
    runtime_args.update(dense_keys=keys, dense_winners=winner_sources)
    graph.run(runtime_args)

    expected = np.full(key_capacity, 0x7FFFFFFF, dtype=np.int32)
    expected[[1, 2, 4, 5]] = [6, 1, 0, 5]
    np.testing.assert_array_equal(winner_sources.to_numpy(), expected)
    assert worklist.extent.snapshot().count == count
    assert worklist.statistics().generation == 1
    physical = graph.physical_plan()
    assert physical["fragmented_native_plan"]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_dense_conflict_reports_out_of_domain_key():
    capacity = 32
    keys = ti.ndarray(ti.i32, shape=capacity)
    keys.from_numpy(np.pad(np.array([0, 7, 2, -1], dtype=np.int32), (0, capacity - 4)))
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    worklist.values.from_numpy(np.arange(capacity, dtype=np.int32))
    worklist.extent.set(4)
    result = worklist.resolve_conflicts(
        keys,
        strategy="dense_atomic",
        key_capacity=4,
    )
    snapshot = worklist.snapshot()
    np.testing.assert_array_equal(result.keys.to_numpy()[:2], [0, 2])
    np.testing.assert_array_equal(snapshot.values, [0, 2])
    assert snapshot.statistics.generated == 4
    assert snapshot.statistics.accepted == 2
    assert snapshot.statistics.rejected == 2
    assert snapshot.statistics.overflow


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_conflict_strategy_and_sort_provider_are_separate():
    capacity = 32
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    keys = ti.ndarray(ti.i32, shape=capacity)
    with pytest.raises(ValueError, match="cannot be combined"):
        worklist.resolve_conflicts(keys, method="cpu_native", sort_method="auto")
    with pytest.raises(ValueError, match="requires key_capacity"):
        worklist.resolve_conflicts(keys, strategy="dense_atomic")
    with pytest.raises(ValueError, match="applies only to radix_grouped"):
        worklist.resolve_conflicts(
            keys,
            strategy="dense_atomic",
            key_capacity=4,
            sort_method="cpu_native",
        )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_auto_conflict_strategy_respects_small_cpu_crossover():
    capacity = 1024
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    keys = ti.ndarray(ti.i32, shape=capacity)
    result = worklist.resolve_conflicts(keys, key_capacity=64)
    if impl.current_cfg().arch == ti_core.Arch.x64:
        assert result.strategy == "radix_grouped"
    else:
        assert result.strategy == "dense_atomic"


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_graph_sequence_and_completion_observation(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    capacity = 48
    count = 31
    values_host = np.arange(capacity, dtype=np.int32) + 9
    flags_host = ((np.arange(capacity) % 3) == 0).astype(np.int32)
    flags = ti.ndarray(ti.i32, shape=capacity)
    flags.from_numpy(flags_host)
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    worklist.values.from_numpy(values_host)
    worklist.extent.set(count)

    args = worklist.graph_args("active")
    flags_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "flags", ti.i32, ndim=1)
    sequence = ti.algorithms.DeviceWorklistSequence(args)
    sequence.select(flags_arg)
    builder = ti.graph.GraphBuilder()
    builder.append_native(sequence)
    args.observe(builder, name="worklist")
    graph = builder.compile()
    runtime_args = worklist.runtime_arguments("active")
    runtime_args["flags"] = flags

    ticket = graph.submit(runtime_args)
    observed = ticket.observations()["worklist"]
    statistics = args.decode_observation(observed)
    expected = values_host[:count][flags_host[:count] != 0]
    assert observed["active_generated"] == count
    assert observed["active_accepted"] == expected.size
    assert observed["active_rejected"] == count - expected.size
    assert observed["active_conflicts"] == 0
    assert observed["active_winners"] == expected.size
    assert observed["active_overflow"] == 0
    assert statistics.generated == count
    assert statistics.accepted == expected.size
    assert not statistics.overflow
    assert worklist.next_extent.check() == expected.size
    np.testing.assert_array_equal(worklist.next_values.to_numpy()[: expected.size], expected)
    memory = graph.execution_stats().memory
    assert memory.observation_completion_attached
    assert memory.observation_readback_mode == (
        "completion_attached_pinned_copy"
        if impl.current_cfg().arch == ti_core.Arch.cuda
        else "completion_attached_host_visible"
    )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_graph_atomic_producer_uses_recorded_reset(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    capacity = 23
    produced = capacity + 4
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    args = worklist.graph_args("frontier")
    count_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    reset = ti.algorithms.DeviceWorklistSequence(args).prepare_next()
    finalize = ti.algorithms.DeviceWorklistSequence(args).finalize_next()
    builder = ti.graph.GraphBuilder()
    builder.append_native(reset)
    builder.dispatch(_append_range, *args.append_arguments(), count_arg)
    builder.append_native(finalize)
    args.observe(builder, name="frontier")
    graph = builder.compile()
    runtime_args = worklist.runtime_arguments("frontier", include_capacity=True)
    runtime_args["count"] = produced

    observed = graph.submit(runtime_args).observations()["frontier"]
    assert observed["frontier_generated"] == produced
    assert observed["frontier_accepted"] == capacity
    assert observed["frontier_rejected"] == produced - capacity
    assert observed["frontier_winners"] == capacity
    assert observed["frontier_overflow"] == 1
    assert worklist.next_extent.snapshot().overflow
    assert worklist.next_extent.snapshot().count == capacity


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_atomic_finalize_feeds_bounded_dispatch_and_report():
    capacity = 65
    produced = 19
    block_dim = 32

    @ti.kernel
    def consume(
        values: ti.types.ndarray(dtype=ti.i32, ndim=1),
        extent_state: ti.types.ndarray(dtype=ti.i32, ndim=1),
        output: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        ti.loop_config(block_dim=block_dim)
        for i in range(capacity):
            if i < ti.device_extent_count(extent_state):
                output[i] = values[i] * 2

    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    args = worklist.graph_args("bounded_frontier")
    count_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    output_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output", ti.i32, ndim=1)
    launch_state = worklist.next_extent.dispatch_state(block_dim)
    publication_state = launch_state if impl.current_cfg().arch == ti_core.Arch.vulkan else None
    reset = ti.algorithms.DeviceWorklistSequence(args).prepare_next()
    finalize = ti.algorithms.DeviceWorklistSequence(args).finalize_next(dispatch_state=publication_state)
    builder = ti.graph.GraphBuilder()
    builder.append_native(reset)
    builder.dispatch(_append_range, *args.append_arguments(), count_arg)
    builder.append_native(finalize)
    handle = builder.dispatch_bounded(
        consume,
        args.next_values,
        args.next_extent,
        output_arg,
        extent=args.next_extent,
        capacity=capacity,
        block_dim=block_dim,
        launch_state=publication_state,
    )
    graph = builder.compile()
    assert all(type(node).__name__ != "_CompiledNativeGraphNode" for node in graph._spec.nodes)
    assert sum(node.source_native_count for node in graph._spec.nodes) == 2
    output = ti.ndarray(ti.i32, shape=capacity)
    output.fill(-1)
    runtime_args = worklist.runtime_arguments("bounded_frontier", include_capacity=True)
    runtime_args.update(count=produced, output=output)
    graph.run(runtime_args)

    expected = (np.arange(produced, dtype=np.int32) * 3 + 1) * 2
    np.testing.assert_array_equal(np.sort(output.to_numpy()[:produced]), expected)
    report = worklist.execution_report(handle, target="next")
    assert report.useful_count == produced
    assert report.generated == produced
    assert report.accepted == produced
    assert report.overflow is False
    if impl.current_cfg().arch == ti_core.Arch.vulkan:
        assert handle.capabilities.producer_owned_launch_state
        assert handle.capabilities.preparation_dispatches == 0
        assert report.exact_physical_grid
        assert report.executed_count == block_dim
    elif impl.current_cfg().arch in (ti_core.Arch.x64, ti_core.Arch.arm64):
        assert not handle.capabilities.producer_owned_launch_state
        assert report.exact_physical_grid
        assert report.executed_count == produced
    else:
        assert not handle.capabilities.producer_owned_launch_state
        assert not report.exact_physical_grid
        assert handle.capabilities.logical_iteration_exact
        assert report.executed_count == produced


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_worklist_finalize_fuses_graph_owned_bounded_publication():
    capacity = 65
    block_dim = 32

    @ti.kernel
    def consume(
        extent_state: ti.types.ndarray(dtype=ti.i32, ndim=1),
        visited: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        ti.loop_config(block_dim=block_dim)
        for i in range(capacity):
            ti.atomic_add(visited[0], 1)
            if i < ti.device_extent_count(extent_state):
                ti.atomic_add(visited[1], 1)

    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    args = worklist.graph_args("vulkan_owned_frontier")
    count_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    first_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "first_visited", ti.i32, ndim=1)
    second_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "second_visited", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    builder.append_native(ti.algorithms.DeviceWorklistSequence(args).prepare_next())
    builder.dispatch(_append_range, *args.append_arguments(), count_arg)
    builder.append_native(ti.algorithms.DeviceWorklistSequence(args).finalize_next())
    handles = (
        builder.dispatch_bounded(
            consume,
            args.next_extent,
            first_arg,
            extent=args.next_extent,
            capacity=capacity,
            block_dim=block_dim,
        ),
        builder.dispatch_bounded(
            consume,
            args.next_extent,
            second_arg,
            extent=args.next_extent,
            capacity=capacity,
            block_dim=block_dim,
        ),
    )
    graph = builder.compile()

    assert all(type(node).__name__ == "_CompiledCGraphNode" for node in graph._spec.nodes)
    assert sum(node.source_native_count for node in graph._spec.nodes) == 2
    assert graph._spec.execution_definition["internal_storage_bytes"] == 16
    assert all(not handle.capabilities.producer_owned_launch_state for handle in handles)
    assert all(handle.capabilities.preparation_dispatches == 0 for handle in handles)
    assert [handle.workspace_bytes for handle in handles] == [16, 0]
    assert [handle.workspace_allocation_count for handle in handles] == [1, 0]

    first = ti.ndarray(ti.i32, shape=2)
    second = ti.ndarray(ti.i32, shape=2)
    runtime_args = worklist.runtime_arguments("vulkan_owned_frontier", include_capacity=True)
    runtime_args.update(count=0, first_visited=first, second_visited=second)
    for requested in (0, 1, 19, capacity, capacity + 7):
        runtime_args["count"] = requested
        first.fill(0)
        second.fill(0)
        graph.run(runtime_args)
        useful = min(requested, capacity)
        expected_lanes = (
            0
            if useful == 0
            else min(
                capacity,
                ((useful + block_dim - 1) // block_dim) * block_dim,
            )
        )
        for visited in (first, second):
            np.testing.assert_array_equal(visited.to_numpy(), np.array([expected_lanes, useful]))
    assert graph.execution_stats().memory.persistent_argument_bytes >= 16


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_bounded_publication_falls_back_across_intervening_dispatch():
    capacity = 17
    block_dim = 16

    @ti.kernel
    def preserve_extent(extent_state: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for _ in range(1):
            extent_state[0] = extent_state[0]

    @ti.kernel
    def consume(
        extent_state: ti.types.ndarray(dtype=ti.i32, ndim=1),
        visited: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        ti.loop_config(block_dim=block_dim)
        for i in range(capacity):
            if i < ti.device_extent_count(extent_state):
                ti.atomic_add(visited[0], 1)

    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    args = worklist.graph_args("vulkan_separated_frontier")
    visited_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "separated_visited", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    builder.append_native(ti.algorithms.DeviceWorklistSequence(args).finalize_next())
    builder.dispatch(preserve_extent, args.next_extent)
    handle = builder.dispatch_bounded(
        consume,
        args.next_extent,
        visited_arg,
        extent=args.next_extent,
        capacity=capacity,
        block_dim=block_dim,
    )
    graph = builder.compile()

    assert handle.capabilities.preparation_dispatches == 1
    assert handle.workspace_bytes == 12
    assert graph._spec.execution_definition["internal_storage_bytes"] == 12


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_bounded_publication_rechecks_intervening_writers(monkeypatch):
    monkeypatch.delenv("TI_GRAPH_VULKAN_BOUNDED_PACKET_POLICY", raising=False)
    capacity = 65
    block_dim = 32

    @ti.kernel
    def write_side(side: ti.types.ndarray(ti.i32, ndim=1), new_count: ti.i32):
        for _ in range(1):
            side[0] = new_count

    @ti.kernel
    def visit(state: ti.types.ndarray(ti.i32, ndim=1), hits: ti.types.ndarray(ti.i32, ndim=1)):
        ti.loop_config(block_dim=block_dim)
        for i in range(capacity):
            if i < ti.device_extent_count(state):
                hits[i] += 1

    work = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    ports = work.graph_args("gap")
    count = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    update = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "update", ti.i32)
    side, other, hits = (
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=1) for name in ("side", "other", "hits")
    )
    builder = ti.graph.GraphBuilder()
    builder.append_native(ti.algorithms.DeviceWorklistSequence(ports).prepare_next())
    builder.dispatch(_append_range, *ports.append_arguments(), count)
    builder.append_native(ti.algorithms.DeviceWorklistSequence(ports).finalize_next())
    builder.dispatch(write_side, side, update)
    builder.dispatch(write_side, other, update)
    for _ in range(2):
        builder.dispatch_bounded(
            visit, ports.next_extent, hits, extent=ports.next_extent, capacity=capacity, block_dim=block_dim
        )
    graph = builder.compile()
    output = ti.ndarray(ti.i32, shape=capacity)
    independent = ti.ndarray(ti.i32, shape=2)
    other_storage = ti.ndarray(ti.i32, shape=2)
    for step, (produced, replacement, alias) in enumerate(
        ((0, 11, None), (1, 65, "other"), (19, 0, None), (65, 1, "view"), (72, 0, None), (5, 7, None))
    ):
        output.fill(0)
        runtime = work.runtime_arguments("gap", include_capacity=True)
        runtime.update(count=produced, update=replacement, side=independent, other=other_storage, hits=output)
        if alias == "other":
            runtime["other"] = work.next_extent.state
        if alias == "view":
            runtime["side"] = ti.experimental.ndarray_view(work.next_extent.state)
        if step % 2:
            graph.submit(graph.bind(runtime)).wait()
        else:
            graph.run(runtime)
        expected = replacement if alias else min(produced, capacity)
        np.testing.assert_array_equal(output.to_numpy(), (np.arange(capacity) < expected) * 2)
        assert work.next_extent.snapshot().count == expected
        assert work.next_extent.snapshot().overflow == (produced > capacity)
        assert graph._graph_stats[0].get("publication_prepare_skips", 0) == int(alias is None)
        stats = graph.execution_stats()
        assert stats.compiled_task_count == stats.dispatch_count - int(alias is None)
        if not alias:
            assert independent.to_numpy()[0] == other_storage.to_numpy()[0] == replacement
        work.commit_next()
        assert work.extent.snapshot().count == expected


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_publication_keeps_current_reader_and_rebuilds_changed_grid(monkeypatch):
    monkeypatch.delenv("TI_GRAPH_VULKAN_BOUNDED_PACKET_POLICY", raising=False)
    capacity = 97

    @ti.kernel
    def record_count(state: ti.types.ndarray(ti.i32, ndim=1), log: ti.types.ndarray(ti.i32, ndim=1)):
        for _ in range(1):
            log[0] = ti.device_extent_count(state)

    def consumer(block):
        @ti.kernel
        def visit(state: ti.types.ndarray(ti.i32, ndim=1), counts: ti.types.ndarray(ti.i32, ndim=1)):
            ti.loop_config(block_dim=block)
            for i in range(capacity):
                ti.atomic_add(counts[0], 1)
                if i < ti.device_extent_count(state):
                    ti.atomic_add(counts[1], 1)

        return visit

    work = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    ports = work.graph_args("readers")
    count = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    log, first, second = (
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=1)
        for name in ("log", "first", "second")
    )
    builder = ti.graph.GraphBuilder()
    builder.append_native(ti.algorithms.DeviceWorklistSequence(ports).prepare_next())
    builder.dispatch(_append_range, *ports.append_arguments(), count)
    builder.append_native(ti.algorithms.DeviceWorklistSequence(ports).finalize_next())
    builder.dispatch(record_count, ports.next_extent, log)
    for block, output in ((32, first), (16, second)):
        builder.dispatch_bounded(
            consumer(block), ports.next_extent, output, extent=ports.next_extent, capacity=capacity, block_dim=block
        )
    graph = builder.compile()
    args = work.runtime_arguments("readers", include_capacity=True)
    args.update(log=ti.ndarray(ti.i32, shape=1), first=ti.ndarray(ti.i32, shape=2), second=ti.ndarray(ti.i32, shape=2))
    for n, telemetry in ((33, False), (1, "summary"), (0, False), (65, False)):
        args.update(count=n)
        args["first"].fill(0)
        args["second"].fill(0)
        ticket = graph.submit(args, telemetry=telemetry)
        ticket.wait()
        assert args["log"].to_numpy()[0] == n
        for block, key in ((32, "first"), (16, "second")):
            lanes = ((n + block - 1) // block) * block
            np.testing.assert_array_equal(args[key].to_numpy(), [lanes, n])
        assert graph._graph_stats[0].get("publication_prepare_skips", 0) == int(not telemetry)
        if telemetry:
            assert ticket.pipeline_report().bounded_dispatch_count == 2


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_worklist_publication_packet_fails_closed(monkeypatch):
    probe = dict(ti_core.cuda_bounded_dispatch_probe())
    if not probe["exact_device_grid_available"]:
        pytest.skip(probe["unavailable_reason"])
    monkeypatch.setenv("TI_CUDA_BOUNDED_DISPATCH_MODE", "device_update")
    monkeypatch.setenv("TI_GRAPH_CUDA_BOUNDED_UPDATE_POLICY", "per_node")
    capacity = 65
    block_dim = 32

    @ti.kernel
    def consume(
        extent_state: ti.types.ndarray(dtype=ti.i32, ndim=1),
        visited: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        ti.loop_config(block_dim=block_dim)
        for i in range(capacity):
            ti.atomic_add(visited[0], 1)
            if i < ti.device_extent_count(extent_state):
                ti.atomic_add(visited[1], 1)

    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    args = worklist.graph_args("owned_frontier")
    count_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    first_visited_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "first_visited", ti.i32, ndim=1)
    launch_state = worklist.next_extent.dispatch_state(block_dim)
    with pytest.raises(
        ti.TaichiRuntimeError,
        match="does not produce a consumer-owned dispatch packet",
    ):
        ti.algorithms.DeviceWorklistSequence(args).finalize_next(dispatch_state=launch_state)
    reset = ti.algorithms.DeviceWorklistSequence(args).prepare_next()
    finalize = ti.algorithms.DeviceWorklistSequence(args).finalize_next()
    builder = ti.graph.GraphBuilder()
    builder.append_native(reset)
    builder.dispatch(_append_range, *args.append_arguments(), count_arg)
    builder.append_native(finalize)
    with pytest.raises(
        ti.TaichiRuntimeError,
        match="does not consume producer-owned DeviceDispatchState",
    ):
        builder.dispatch_bounded(
            consume,
            args.next_extent,
            first_visited_arg,
            extent=args.next_extent,
            capacity=capacity,
            block_dim=block_dim,
            launch_state=launch_state,
        )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_worklist_finalize_preserves_exact_scheduler_lowering(monkeypatch):
    monkeypatch.setenv("TI_CPU_BOUNDED_DISPATCH_MODE", "exact_scheduler")
    capacity = 65

    @ti.kernel
    def consume(
        extent_state: ti.types.ndarray(dtype=ti.i32, ndim=1),
        visited: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        for i in range(capacity):
            ti.atomic_add(visited[0], 1)
            if i < ti.device_extent_count(extent_state):
                ti.atomic_add(visited[1], 1)

    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    args = worklist.graph_args("cpu_exact_frontier")
    count_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    visited_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "visited", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    builder.append_native(ti.algorithms.DeviceWorklistSequence(args).prepare_next())
    builder.dispatch(_append_range, *args.append_arguments(), count_arg)
    builder.append_native(ti.algorithms.DeviceWorklistSequence(args).finalize_next())
    handle = builder.dispatch_bounded(
        consume,
        args.next_extent,
        visited_arg,
        extent=args.next_extent,
        capacity=capacity,
    )
    graph = builder.compile()
    assert [type(node).__name__ for node in graph._spec.nodes] == ["_CompiledCGraphNode"]
    visited = ti.ndarray(ti.i32, shape=2)
    runtime_args = worklist.runtime_arguments("cpu_exact_frontier", include_capacity=True)
    runtime_args.update(count=19, visited=visited)
    graph.run(runtime_args)
    np.testing.assert_array_equal(visited.to_numpy(), np.array([19, 19]))
    report = worklist.execution_report(handle, target="next")
    assert report.exact_physical_grid
    assert report.executed_count == 19


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_graph_deterministic_claim_is_recordable():
    capacity = 24
    count = 7
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    values_host = np.array([90, 40, 71, 32, 83, 64, 55], dtype=np.int32)
    keys_host = np.array([4, 2, 4, 2, 4, 6, 5], dtype=np.int32)
    priorities_host = np.array([3, 4, 1, 2, 1, 0, 5], dtype=np.int32)
    worklist.values.from_numpy(np.pad(values_host, (0, capacity - count)))
    worklist.extent.set(count)
    keys = ti.ndarray(ti.i32, shape=capacity)
    priorities = ti.ndarray(ti.i32, shape=capacity)
    output_keys = ti.ndarray(ti.i32, shape=capacity)
    output_priorities = ti.ndarray(ti.i32, shape=capacity)
    output_ordinals = ti.ndarray(ti.i32, shape=capacity)
    keys.from_numpy(np.pad(keys_host, (0, capacity - count)))
    priorities.from_numpy(np.pad(priorities_host, (0, capacity - count)))

    args = worklist.graph_args("claims")
    keys_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "keys", ti.i32, ndim=1)
    priorities_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "priorities", ti.i32, ndim=1)
    output_keys_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output_keys", ti.i32, ndim=1)
    output_priorities_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output_priorities", ti.i32, ndim=1)
    output_ordinals_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output_ordinals", ti.i32, ndim=1)
    sequence = ti.algorithms.DeviceWorklistSequence(args)
    sequence.resolve_conflicts(
        keys_arg,
        output_keys_arg,
        output_priorities_arg,
        output_ordinals_arg,
        priorities=priorities_arg,
        policy="min_priority",
    )
    builder = ti.graph.GraphBuilder()
    builder.append_native(sequence)
    args.observe(builder, name="claims")
    graph = builder.compile()
    runtime_args = worklist.runtime_arguments("claims")
    runtime_args.update(
        keys=keys,
        priorities=priorities,
        output_keys=output_keys,
        output_priorities=output_priorities,
        output_ordinals=output_ordinals,
    )

    observed = None
    for _ in range(16):
        observed = graph.submit(runtime_args).observations()["claims"]
        np.testing.assert_array_equal(output_keys.to_numpy()[:4], [2, 4, 5, 6])
        np.testing.assert_array_equal(worklist.next_values.to_numpy()[:4], [32, 71, 55, 64])
        np.testing.assert_array_equal(output_priorities.to_numpy()[:4], [2, 1, 5, 0])
        np.testing.assert_array_equal(output_ordinals.to_numpy()[:4], [3, 2, 6, 5])
    assert observed["claims_generated"] == count
    assert observed["claims_accepted"] == 4
    assert observed["claims_conflicts"] == 3
    assert observed["claims_winners"] == 4


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_worklist_workspace_and_runtime_memory_are_stable():
    capacity = 96
    values = np.arange(capacity, dtype=np.int32)
    flags = ti.ndarray(ti.i32, shape=capacity)
    flags.from_numpy(np.ones(capacity, dtype=np.int32))
    worklist = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    worklist.values.from_numpy(values)
    worklist.extent.set(capacity)
    worklist.select(flags)
    worklist.commit_next()
    ti.sync()
    report_before = worklist.memory_report()
    assert report_before["total_bytes_current"] == (
        report_before["front_back_value_bytes"]
        + report_before["extent_bytes"]
        + report_before["counter_bytes"]
        + report_before["workspace_bytes_current"]
    )
    runtime_before = impl.get_runtime().prog._runtime_statistics_snapshot()["memory"]
    host_before = dict(ti_core.get_host_memory_pool_stats())
    device_before = dict(ti_core.get_device_memory_pool_stats())

    for iteration in range(32):
        worklist.extent.set(1 + iteration % capacity)
        worklist.select(flags)
    ti.sync()

    report_after = worklist.memory_report()
    assert report_after == report_before
    assert impl.get_runtime().prog._runtime_statistics_snapshot()["memory"] == runtime_before
    assert dict(ti_core.get_host_memory_pool_stats()) == host_before
    assert dict(ti_core.get_device_memory_pool_stats()) == device_before


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_worklist_rejects_stale_generation():
    worklist = ti.algorithms.DeviceWorklist(8, ti.i32)
    claims = ti.algorithms.DenseConflictClaimTable(
        8, 8, priority_range=(0, 7)
    )
    ti.reset()
    ti.init(arch=ti.cpu)
    with pytest.raises(ti.TaichiRuntimeError, match="stale"):
        worklist.prepare_next()
    with pytest.raises(ti.TaichiRuntimeError, match="stale"):
        claims.reset()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_latest_observations_never_replace_current_worklist_inputs(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    capacity = 65
    block_dim = 32

    @ti.kernel
    def consume(state: ti.types.ndarray(ti.i32, ndim=1), counts: ti.types.ndarray(ti.i32, ndim=1), step: ti.i32):
        ti.loop_config(block_dim=block_dim)
        for i in range(capacity):
            if i < ti.device_extent_count(state):
                ti.atomic_add(counts[step], 1)

    work = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    ports = work.graph_args("active")
    count = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    step = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "step", ti.i32)
    counts = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "counts", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    builder.append_native(ti.algorithms.DeviceWorklistSequence(ports).prepare_next())
    builder.dispatch(_append_range, *ports.append_arguments(), count)
    builder.append_native(ti.algorithms.DeviceWorklistSequence(ports).finalize_next())
    builder.dispatch_bounded(
        consume, ports.next_extent, counts, step, extent=ports.next_extent, capacity=capacity, block_dim=block_dim
    )
    ports.observe(builder, name="telemetry")
    graph = builder.compile()
    requests = [0, 19, 65, 72, 1, 33, 0] * 5
    exact = ti.ndarray(ti.i32, shape=len(requests))
    exact.fill(0)
    args = work.runtime_arguments("active", include_capacity=True)
    args["counts"] = exact
    args.update(step=0, count=requests[0])
    assert graph.poll_observations() is None
    with pytest.raises(ValueError, match="observations"):
        graph.submit(args, observations="lossy")
    off = graph.submit(args, observations=False)
    assert off.observations() == {}
    assert graph.execution_stats().memory.observation_arena_slots == 0
    args.update(step=1, count=requests[1])
    retained = graph.submit(args)
    for i in range(2, len(requests) - 1):
        args.update(step=i, count=requests[i])
        tail = graph.submit(args, observations="latest")
        assert tail.observations() == {}
    tail.wait()
    memory = graph.execution_stats().memory
    assert memory.observation_arena_slots == 2
    assert memory.observation_arena_waits == memory.observation_materializations == 0
    assert memory.observation_host_readback_bytes == 0
    # The marked result must retain its own version through a stalled observer.
    saved = ports.decode_observation(retained.observations()["telemetry"])
    assert saved.generated == saved.accepted == requests[1]
    assert not saved.overflow
    sample = graph.poll_observations()
    assert sample is not None
    observed = ports.decode_observation(sample.values["telemetry"])
    requested = requests[sample.index + 1]
    assert observed.generated == requested
    assert observed.accepted == min(requested, capacity)
    assert observed.rejected == max(0, requested - capacity)
    assert observed.overflow == (requested > capacity)
    assert graph.poll_observations() is None
    # When production catches up, recovery takes just the next submission.
    args.update(step=len(requests) - 1, count=requests[-1])
    last = graph.submit(args, observations="latest")
    last.wait()
    recovered = graph.poll_observations()
    assert recovered.index == len(requests) - 2
    assert recovered.workspace_lane == last.workspace_lane
    assert recovered.sequence == last.sequence
    assert ports.decode_observation(recovered.values["telemetry"]).generated == requests[-1]
    status = graph.latest_observation_stats()
    assert status["pending"] == 0
    assert status["delivered"] == 2
    assert status["skipped"] + status["superseded"] == len(requests) - 4
    np.testing.assert_array_equal(exact.to_numpy(), np.minimum(requests, capacity))


@pytest.mark.parametrize("policy,slots", [("auto", 2), ("auto", 6), ("reuse_consecutive", 2), ("per_consumer", 2)])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_worklist_publication_across_ordered_observations(monkeypatch, policy, slots):
    monkeypatch.setenv("TI_GRAPH_VULKAN_BOUNDED_PACKET_POLICY", policy)
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", str(slots))
    capacity = 65

    @ti.kernel
    def visit(state: ti.types.ndarray(ti.i32, ndim=1), hits: ti.types.ndarray(ti.i32, ndim=1)):
        ti.loop_config(block_dim=32)
        for i in range(capacity):
            if i < ti.device_extent_count(state):
                hits[i] += 1

    @ti.kernel
    def clear(value: ti.types.ndarray(ti.i32, ndim=0)):
        value[None] = -1

    work = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    ports = work.graph_args("observed")
    count = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    hits = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "hits", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    builder.append_native(ti.algorithms.DeviceWorklistSequence(ports).prepare_next())
    builder.dispatch(_append_range, *ports.append_arguments(), count)
    builder.append_native(ti.algorithms.DeviceWorklistSequence(ports).finalize_next())
    ports.observe(builder, name="publication")
    builder.observe(ports.accepted, name="before")
    handle = builder.dispatch_bounded(visit, ports.next_extent, hits, extent=ports.next_extent,
                                      capacity=capacity, block_dim=32)
    builder.dispatch(clear, ports.accepted)
    builder.observe(ports.accepted, name="after")
    graph = builder.compile()
    assert handle.capabilities.preparation_dispatches == int(policy != "auto")
    assert graph._spec.execution_definition["internal_storage_bytes"] == (16 if policy == "auto" else 12)
    assert (graph._instance._kind == "observation_replay") == (policy == "auto" and slots <= 4)
    args = work.runtime_arguments("observed", include_capacity=True)
    args["hits"] = ti.ndarray(ti.i32, shape=capacity)
    args["hits"].fill(0)
    records = []
    expected = np.zeros(capacity, dtype=np.int32)
    for i, n in enumerate((0, 1, 65, 73, 2, 0, 33, 17)):
        args["count"] = n
        ticket = graph.submit(graph.bind(args) if i % 2 else args, telemetry="summary" if i == 3 else False,
                              observations=i != 5)
        expected[:min(n, capacity)] += 1
        if i == 3:
            assert ticket.pipeline_report().bounded_dispatch_count == 1
        if i != 5:
            records.append((ticket, i + 1, n))
    ticket.wait()
    np.testing.assert_array_equal(args["hits"].to_numpy(), expected)
    graph.close()
    for ticket, generation, n in reversed(records):
        result = ticket.observations()
        stats = ports.decode_observation(result["publication"])
        assert (stats.generation, stats.generated, stats.accepted) == (generation, n, min(n, capacity))
        assert stats.overflow == (n > capacity)
        assert result["before"][ports.accepted.name] == min(n, capacity)
        assert result["after"][ports.accepted.name] == -1


@pytest.mark.parametrize("early,slots", [(True, 2), (False, 2), (False, 6)])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_observed_publication_respects_intervening_alias_and_block_change(monkeypatch, early, slots):
    monkeypatch.delenv("TI_GRAPH_VULKAN_BOUNDED_PACKET_POLICY", raising=False)
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", str(slots))
    capacity = 97

    @ti.kernel
    def write(side: ti.types.ndarray(ti.i32, ndim=1), replacement: ti.i32):
        side[0] = replacement

    @ti.kernel
    def visit(state: ti.types.ndarray(ti.i32, ndim=1), output: ti.types.ndarray(ti.i32, ndim=1),
              block: ti.template()):
        ti.loop_config(block_dim=block)
        for i in range(capacity):
            ti.atomic_add(output[0], 1)
            if i < ti.device_extent_count(state):
                ti.atomic_add(output[1], 1)

    work = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    ports = work.graph_args("ordered")
    builder = ti.graph.GraphBuilder()
    count, update = (ti.graph.Arg(ti.graph.ArgKind.SCALAR, name, ti.i32) for name in ("count", "update"))
    side, a, b = (ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=1) for name in ("side", "a", "b"))
    builder.append_native(ti.algorithms.DeviceWorklistSequence(ports).prepare_next())
    builder.dispatch(_append_range, *ports.append_arguments(), count)
    builder.append_native(ti.algorithms.DeviceWorklistSequence(ports).finalize_next())
    if early:
        ports.observe(builder, name="pub")
    builder.dispatch(write, side, update)
    handles = []
    for block, dest in ((32, a), (16, b)):
        handles.append(builder.dispatch_bounded(visit, ports.next_extent, dest, extent=ports.next_extent,
                                                capacity=capacity, block_dim=block, template_args={"block": block}))
        builder.observe(ports.generation, name=dest.name)
    if not early:
        ports.observe(builder, name="pub")
    graph = builder.compile()
    assert (graph._instance._kind == "observation_replay") == (slots <= 4)
    assert all(h.capabilities.preparation_dispatches == 1 for h in handles)
    independent = ti.ndarray(ti.i32, shape=2)
    args = work.runtime_arguments("ordered", include_capacity=True)
    args.update(a=ti.ndarray(ti.i32, shape=2), b=ti.ndarray(ti.i32, shape=2))
    held = []
    cases = ((0, 33, False), (1, 69, True), (98, 1, True), (17, 90, False),
             (34, 1, False), (97, 3, False), (1, 65, True), (64, 3, False))
    for i, (n, new, alias) in enumerate(cases):
        args.update(count=n, update=new, side=independent if not alias else
                    (work.next_extent.state if i == 1 else ti.experimental.ndarray_view(work.next_extent.state)))
        args["a"].fill(0)
        args["b"].fill(0)
        if i == 3:
            graph.run(args)
        elif i in (5, 6):
            graph.submit(args, observations=False).wait()
        else:
            assert graph.request_observation()
            ticket = graph.submit(graph.bind(args) if i % 2 else args, observations="exact_and_requested",
                                  telemetry="summary" if i == 4 else False)
            ticket.wait()
            if i == 4:
                assert ticket.pipeline_report().bounded_dispatch_count == 2
            result = graph.poll_observations().values
            assert ports.decode_observation(result["pub"]).accepted == min(n, capacity)
            assert result["a"] == result["b"] == {ports.generation.name: i + 1}
            held.append((ticket, result))
        skipped = sum(s.get("publication_prepare_skips", 0) for s in graph._graph_stats)
        assert skipped == int(not early and not alias and i != 4)
        if not alias:
            assert independent[0] == new
        expected = new if alias else n
        for block, key in ((32, "a"), (16, "b")):
            lanes = min(capacity, ((expected + block - 1) // block) * block)
            np.testing.assert_array_equal(args[key].to_numpy(), [lanes, expected])
    graph.close()
    for ticket, result in reversed(held):
        assert ticket.observations() == result


@pytest.mark.parametrize("slots", [1, 3, 6])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_entry_observes_prior_generation_across_guarded_publications(monkeypatch, slots):
    monkeypatch.setenv("TI_GRAPH_VULKAN_BOUNDED_PACKET_POLICY", "auto")
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", str(slots))
    capacity = 65

    @ti.kernel
    def write(side: ti.types.ndarray(ti.i32, ndim=1), value: ti.i32):
        side[0] = value

    @ti.kernel
    def visit(state: ti.types.ndarray(ti.i32, ndim=1), hits: ti.types.ndarray(ti.i32, ndim=1)):
        ti.loop_config(block_dim=32)
        for i in range(capacity):
            if i < ti.device_extent_count(state):
                hits[i] += 1

    work = [ti.algorithms.DeviceWorklist(capacity, ti.i32) for _ in range(2)]
    ports = [w.graph_args(f"front{i}") for i, w in enumerate(work)]
    builder = ti.graph.GraphBuilder()
    builder.observe(*(p.generation for p in ports), name="entry")
    builder.observe(*(p.accepted for p in ports), name="previous")
    args = {}
    sides = []
    for i, (w, p) in enumerate(zip(work, ports)):
        args.update(w.runtime_arguments(f"front{i}", include_capacity=True))
        count, replacement = (ti.graph.Arg(ti.graph.ArgKind.SCALAR, f"{k}{i}", ti.i32)
                              for k in ("count", "replacement"))
        side, hits = (ti.graph.Arg(ti.graph.ArgKind.NDARRAY, f"{k}{i}", ti.i32, ndim=1)
                      for k in ("side", "hits"))
        args[hits.name] = ti.ndarray(ti.i32, shape=capacity)
        sides.append(ti.ndarray(ti.i32, shape=2))
        builder.append_native(ti.algorithms.DeviceWorklistSequence(p).prepare_next())
        builder.dispatch(_append_range, *p.append_arguments(), count)
        builder.append_native(ti.algorithms.DeviceWorklistSequence(p).finalize_next())
        builder.dispatch(write, side, replacement)
        builder.dispatch_bounded(visit, p.next_extent, hits, extent=p.next_extent, capacity=capacity, block_dim=32)
        p.observe(builder, name=f"published{i}")
    graph = builder.compile()
    assert (graph._instance._kind == "observation_replay") == (slots <= 4)
    previous = [0, 0]
    held = []
    bound = None
    for step, alias in enumerate((None, 1, None, 0, None, 1, None)):
        counts = (1 + step, 0 if step % 2 else 71)
        for i in range(2):
            args[f"count{i}"] = counts[i]
            args[f"replacement{i}"] = 64 - i
            args[f"hits{i}"].fill(0)
            args[f"side{i}"] = sides[i] if i != alias else ti.experimental.ndarray_view(work[i].next_extent.state)
        if bound is None:
            bound = graph.bind(args)
        else:
            bound.replace(args)
        if step == 2:
            graph.submit(bound, observations=False).wait()
        else:
            assert graph.request_observation()
            if step == 3:
                before = graph.latest_observation_stats()
                with pytest.raises(RuntimeError):
                    graph.submit({}, observations="exact_and_requested")
                assert graph.latest_observation_stats() == before
            ticket = graph.submit(bound, observations="exact_and_requested")
            ticket.wait()
            values = graph.poll_observations().values
            assert values["entry"] == {p.generation.name: step for p in ports}
            assert values["previous"] == {p.accepted.name: n for p, n in zip(ports, previous)}
            for i, p in enumerate(ports):
                stats = p.decode_observation(values[f"published{i}"])
                assert (stats.generated, stats.generation) == (counts[i], step + 1)
            held.append((ticket, values))
        previous = [min(n, capacity) for n in counts]
        for i in range(2):
            n = previous[i] if i != alias else 64 - i
            np.testing.assert_array_equal(args[f"hits{i}"].to_numpy(), np.arange(capacity) < n)
        # Both regions share one binding proof. Never use a stale grid
        # from either publication when even one writer can alias.
        assert sum(s.get("publication_prepare_skips", 0) for s in graph._graph_stats) == (2 if alias is None else 0)
    graph.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("consumer", ["display", "required", "previous", "accumulate", "bounded", "atomic", "bounded_write"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_publication_tracks_private_observation_readers(monkeypatch, consumer):
    monkeypatch.setenv("TI_GRAPH_VULKAN_BOUNDED_PACKET_POLICY", "auto")
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    capacity = 65
    scalar = ti.types.ndarray(ti.i32, ndim=0)
    vector = ti.types.ndarray(ti.i32, ndim=1)

    @ti.kernel
    def write(side: vector):
        side[0] = 0

    @ti.kernel
    def visit(state: vector, hits: vector):
        ti.loop_config(block_dim=32)
        for i in range(capacity):
            if i < ti.device_extent_count(state):
                hits[i] += 1

    @ti.kernel
    def apply_meter(state: vector, hits: vector, meter: scalar):
        ti.loop_config(block_dim=32)
        for i in range(capacity):
            if i < ti.device_extent_count(state):
                if ti.static(consumer == "bounded"):
                    hits[i] = hits[i] + meter[None]
                elif ti.static(consumer == "atomic"):
                    hits[i] += meter[None]
                else:
                    ti.atomic_add(meter[None], 1)

    @ti.kernel
    def summarize(accepted: scalar, generation: scalar, meter: scalar):
        if ti.static(consumer == "accumulate"):
            if generation[None] == 1:
                meter[None] = 0
            meter[None] += accepted[None]
        else:
            meter[None] = 100 * generation[None] + accepted[None]

    @ti.kernel
    def record(meter: scalar, log: vector, generation: scalar):
        log[generation[None] - 1] = meter[None]

    work = ti.algorithms.DeviceWorklist(capacity, ti.i32)
    ports = work.graph_args("front")
    builder = ti.graph.GraphBuilder()
    meter = builder.private_ndarray("meter", ti.i32, ())
    count = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "count", ti.i32)
    side, hits, log = (ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, ti.i32, ndim=1) for k in ("side", "hits", "log"))
    if consumer == "previous":
        builder.observe(meter, name="previous")
    builder.append_native(ti.algorithms.DeviceWorklistSequence(ports).prepare_next())
    builder.dispatch(_append_range, *ports.append_arguments(), count)
    builder.append_native(ti.algorithms.DeviceWorklistSequence(ports).finalize_next())
    builder.dispatch(write, side)
    builder.dispatch_bounded(visit, ports.next_extent, hits, extent=ports.next_extent, capacity=capacity, block_dim=32)
    builder.dispatch(summarize, ports.accepted, ports.generation, meter)
    if consumer in ("bounded", "atomic", "bounded_write"):
        builder.dispatch_bounded(apply_meter, ports.next_extent, hits, meter,
                                 extent=ports.next_extent, capacity=capacity, block_dim=32)
    builder.observe(meter, ports.generation, name="current")
    if consumer == "required":
        builder.dispatch(record, meter, log, ports.generation)
    graph = builder.compile()
    assert graph._instance._kind == "observation_replay"
    assert graph._optional_snapshot_workspace == (consumer == "display")
    rotating = consumer in ("display", "required", "bounded")
    assert graph._slot_local_probes == rotating

    class Pending:
        waited = False

        def done(self):
            return self.waited

        def wait(self):
            self.waited = True

    pending = Pending()
    counts = (0, 70, 3, 32, 65, 1, 64, 33, 5)
    args = work.runtime_arguments("front", include_capacity=True)
    args["hits"] = ti.ndarray(ti.i32, shape=capacity)
    args["hits"].fill(0)
    if consumer == "required":
        args["log"] = ti.ndarray(ti.i32, shape=len(counts))
    independent = ti.ndarray(ti.i32, shape=2)
    view = ti.experimental.ndarray_view(work.next_extent.state)
    expected = []
    visits = np.zeros(capacity, dtype=np.int32)
    held = []
    for i, n in enumerate(counts):
        alias = i in (1, 3, 7)
        args.update(count=n, side=view if alias else independent)
        value = min(capacity, n)
        if not alias:
            visits[:value] += 1
        base = (expected[-1] if expected else 0) if consumer == "accumulate" else 100 * (i + 1)
        expected.append(base + value)
        if not alias and consumer in ("bounded", "atomic"):
            visits[:value] += expected[-1]
        if not alias and consumer == "bounded_write":
            expected[-1] += value
        capture = i in (2, 3, 5, 7, 8)
        if i == 2:
            # Deterministically exercise contention without relying on GPU
            # speed. Drain real work before installing a pending lease.
            ticket.wait()
            graph._instance._exclusive_internal_completion = pending
        fence = graph._instance._exclusive_internal_completion
        ticket = graph.submit(args, observations=capture, workspace_lane=0 if i == 6 else None)
        if i == 2:
            assert pending.waited != rotating
        if i == 3:
            ticket.wait()  # Idle readers can now borrow completed scratch.
        if i == 4 and consumer in ("required", "bounded"):
            assert not pending.waited
        if i == 6:
            assert pending.waited  # An explicit lane retains its original fence.
        if capture:
            held.append((ticket, i))
        elif consumer == "display" and i != 6:
            assert graph._instance._exclusive_internal_completion is fence
        stats = graph._graph_stats[0]
        assert stats.get("publication_prepare_skips", 0) == int(not alias)
        assert stats["snapshot_producer_skips"] == int(not capture and consumer == "display")
    ticket.wait()
    np.testing.assert_array_equal(args["hits"].to_numpy(), visits)
    if consumer == "required":
        np.testing.assert_array_equal(args["log"].to_numpy(), expected)
    graph.close()
    for ticket, i in reversed(held):
        values = ticket.observations()
        assert values["current"] == {"meter": expected[i], ports.generation.name: i + 1}
        if consumer == "previous":
            assert values["previous"] == {"meter": expected[i - 1]}
