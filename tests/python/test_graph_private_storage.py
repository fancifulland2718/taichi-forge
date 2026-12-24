import numpy as np

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_graph_builder_private_ndarray_is_instance_owned_and_not_public():
    size = 33

    @ti.kernel
    def stage(
        source: ti.types.ndarray(dtype=ti.i32, ndim=1),
        scratch: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        for i in source:
            scratch[i] = source[i] * 3

    @ti.kernel
    def consume(
        scratch: ti.types.ndarray(dtype=ti.i32, ndim=1),
        output: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        for i in output:
            output[i] = scratch[i] + 2

    source_arg = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "private_source", ti.i32, ndim=1
    )
    output_arg = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "private_output", ti.i32, ndim=1
    )
    builder = ti.graph.GraphBuilder()
    scratch_arg = builder.private_ndarray("private_scratch", ti.i32, size)
    builder.dispatch(stage, source_arg, scratch_arg)
    builder.dispatch(consume, scratch_arg, output_arg)
    graph = builder.compile(workspace_lanes=2)

    source = ti.ndarray(ti.i32, shape=size)
    output = ti.ndarray(ti.i32, shape=size)
    source.from_numpy(np.arange(size, dtype=np.int32))
    output.fill(0)
    graph.run({"private_source": source, "private_output": output})

    np.testing.assert_array_equal(
        output.to_numpy(), np.arange(size, dtype=np.int32) * 3 + 2
    )
    assert "private_scratch" not in graph._spec.runtime_arg_names
    assert graph._spec.internal_storage_bytes == size * 4
    assert len(graph._instance._internal_storages) == 1
    assert graph._instance._exclusive_internal_storage
    memory = graph.execution_stats().memory
    assert memory.persistent_internal_storage_bytes == size * 4
    assert memory.internal_storage_exclusive
    assert memory.workspace_lane_capacity == 2


def test_graph_owned_ndarray_is_a_provider_neutral_declaration():
    requirement = ti.graph.GraphOwnedNdarray(
        ti.f32, (7, 3), exclusive_submission=True
    )

    assert requirement.dtype == ti.f32
    assert requirement.shape == (7, 3)
    assert requirement.storage_bytes == 7 * 3 * 4
    assert requirement.exclusive_submission


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_appended_sequence_propagates_private_storage_ownership():
    size = 9

    @ti.kernel
    def initialize(scratch: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in scratch:
            scratch[i] = i + 4

    @ti.kernel
    def copy_out(
        scratch: ti.types.ndarray(dtype=ti.i32, ndim=1),
        output: ti.types.ndarray(dtype=ti.i32, ndim=1),
    ):
        for i in output:
            output[i] = scratch[i]

    output_arg = ti.graph.Arg(
        ti.graph.ArgKind.NDARRAY, "sequence_output", ti.i32, ndim=1
    )
    builder = ti.graph.GraphBuilder()
    sequence = builder.create_sequential()
    scratch_arg = sequence.private_ndarray(
        "sequence_scratch", ti.i32, size
    )
    sequence.dispatch(initialize, scratch_arg)
    sequence.dispatch(copy_out, scratch_arg, output_arg)
    builder.append(sequence)
    graph = builder.compile()
    output = ti.ndarray(ti.i32, shape=size)
    output.fill(0)

    bindings = graph.bind({"sequence_output": output})
    assert bindings.fast_path_qualified
    graph.run(bindings)
    graph.run(bindings)

    np.testing.assert_array_equal(
        output.to_numpy(), np.arange(size, dtype=np.int32) + 4
    )
    assert "sequence_scratch" not in graph._spec.runtime_arg_names
    assert graph._spec.internal_storage_bytes == size * 4
    # Public statistics are passive: do not expect disabled native debug
    # counters to measure replay. The published frame proves private-storage
    # reuse without enabling instrumentation on the production path.
    stats = graph.binding_statistics()
    assert stats["flattened_frame_builds"] == 1
    assert stats["version_fast_replays"] == 2
    assert stats["raw_replay_validations"] == 0


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_requested_snapshots_follow_the_acquired_workspace(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")

    @ti.kernel
    def stage(scratch: ti.types.ndarray(ti.i32, ndim=1), x: ti.types.ndarray(ti.i32, ndim=0)):
        scratch[0] = x[None]
        x[None] += 1

    @ti.kernel
    def finish(scratch: ti.types.ndarray(ti.i32, ndim=1), x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += scratch[0]

    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=0)
    builder = ti.graph.GraphBuilder()
    scratch = builder.private_ndarray("__ti_snapshot_0_destination_0", ti.i32, 1)
    builder.dispatch(stage, scratch, x)
    builder.observe(x, name="mid")
    builder.dispatch(finish, scratch, x)
    graph = builder.compile(workspace_lanes=2)
    a, b = (ti.ndarray(ti.i32, shape=()) for _ in range(2))
    a.fill(10)
    b.fill(80)
    held = graph.submit({"x": a}, workspace_lane=0)
    held.wait()
    assert graph.request_observation()
    # Lane zero is still protecting the exact result. A different workspace
    # may satisfy this same request without materializing the retained ticket.
    graph.submit({"x": a}, workspace_lane=0, observations="requested").wait()
    assert graph.latest_observation_stats()["request_pending"]
    fresh = graph.submit({"x": b}, workspace_lane=1, observations="requested")
    fresh.wait()
    sample = graph.poll_observations()
    assert sample.workspace_lane == 1 and sample.sequence == fresh.sequence
    assert sample.values == {"mid": {"x": 81}}
    assert graph.execution_stats().memory.observation_materializations == 1
    assert held.observations() == {"mid": {"x": 11}}
    assert a[None] == 43 and b[None] == 161
    assert graph.execution_stats().memory.observation_arena_waits == 0

    # Two independent one-slot arenas feed one display. Resolving the
    # newer lane must not invalidate the other lane's exact record.
    assert graph.request_observation()
    left = graph.submit({"x": a}, workspace_lane=0, observations="exact_and_requested")
    right = graph.submit({"x": b}, workspace_lane=1, observations="exact_and_latest")
    right.wait()
    sample = graph.poll_observations()
    assert (sample.workspace_lane, sample.sequence, sample.index) == (1, right.sequence, 4)
    assert sample.values == {"mid": {"x": 162}}
    assert right.observations() == sample.values
    assert graph.poll_observations() is None
    assert graph.latest_observation_stats()["superseded"] == 1
    assert left.observations() == {"mid": {"x": 44}}
    assert a[None] == 87 and b[None] == 323
    assert graph.execution_stats().memory.observation_materializations == 4
    if ti.lang.impl.current_cfg().arch in (ti.cuda, ti.vulkan):
        assert graph._instance_debug_info["kind"] == "observation_replay"
    graph.close()
