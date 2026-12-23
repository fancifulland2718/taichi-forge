import pytest

import taichi_forge as ti
from taichi_forge.graph import _graph as graph_impl
from tests import test_utils


def test_partial_graph_instance_retires_storage_before_observation_setup(monkeypatch):
    retired = []
    failure = ValueError("storage binding rejected")

    class Owner:
        def close(self):
            retired.append(self)

    owner = Owner()

    def fail_binding(instance, spec, key):
        instance._storage_owners = (owner,)
        raise failure

    monkeypatch.setattr(graph_impl._GraphInstance, "_initialize", fail_binding)
    with pytest.raises(ValueError) as caught:
        graph_impl._GraphInstance(None, None)
    assert caught.value is failure
    assert retired == [owner]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_observation_dense_scalar_bindings_are_cold_and_snapshots_are_independent(
    monkeypatch,
):
    # Capacity controls lazy admission; two live snapshots must not allocate
    # the entire ring or depend on the former arbitrary 64-slot ceiling.
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "65")
    padding = ti.field(ti.i32)
    counter, residual = ti.field(ti.i32), ti.field(ti.f32)
    fields = ti.FieldsBuilder()
    fields.dense(ti.i, 7).place(padding)
    fields.place(counter, residual)
    tree = fields.finalize()
    padding.fill(919)
    counter[None], residual[None] = 4, 8.0
    residual_view = ti.experimental.ndarray_view(residual)
    assert residual_view.descriptor.byte_offset != 0

    @ti.kernel
    def advance(
        c: ti.types.ndarray(ti.i32, ndim=0), r: ti.types.ndarray(ti.f32, ndim=0)
    ):
        c[None] += 1
        r[None] *= 0.5

    c = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "counter", ti.i32, ndim=0)
    r = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "residual", ti.f32, ndim=0)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(advance, c, r)
    builder.observe(c, r, name="tail")
    graph = builder.compile()
    binding = graph.bind({"counter": counter, "residual": residual_view})
    assert binding.fast_path_qualified, binding.statistics()
    assert counter[None] == 4 and residual[None] == 8.0
    before = ti.lang.impl.get_runtime().prog._graph_observation_staging_stats()
    first = graph.submit(binding)
    second = graph.submit(binding)
    memory = graph.execution_stats().memory
    assert memory.observation_arena_capacity == 65
    assert memory.observation_arena_slots == 2
    # Completion/snapshot storage is existing machinery: no host materialization
    # is needed to submit two independent snapshots of the same in-place state.
    assert graph.execution_stats().memory.observation_host_readback_bytes == 0
    assert second.observations() == {"tail": {"counter": 6, "residual": 2.0}}
    assert first.observations() == {"tail": {"counter": 5, "residual": 4.0}}
    after = ti.lang.impl.get_runtime().prog._graph_observation_staging_stats()
    for name in ("packed_batches", "direct_batches", "fallback_batches"):
        assert after[name] == before[name]

    def unexpected_validation(*args, **kwargs):
        raise AssertionError("Observation storage validation entered fixed replay")

    with monkeypatch.context() as patched:
        patched.setattr(
            graph_impl._CompiledObservationGraphNode,
            "validate_bindings",
            unexpected_validation,
        )
        assert graph.submit(binding).observations() == {
            "tail": {"counter": 7, "residual": 1.0}
        }
    revision = binding.revision
    wrong = ti.ndarray(ti.i32, (1,))
    with pytest.raises(RuntimeError, match="scalar ndarray"):
        binding.update(counter=wrong)
    assert binding.revision == revision
    assert graph.submit(binding).observations() == {
        "tail": {"counter": 8, "residual": 0.5}
    }
    assert all(padding[i] == 919 for i in range(7))
    tree.destroy()
    with pytest.raises(RuntimeError, match="retired|destroyed|generation"):
        graph.submit(binding)
    graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_observation_rejects_bad_storage_before_producer_submission():
    state = ti.ndarray(ti.i32, ())
    state.fill(17)

    @ti.kernel
    def mutate(value: ti.types.ndarray(ti.i32, ndim=0)):
        value[None] += 10

    arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "state", ti.i32, ndim=0)
    observed = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "observed", ti.f32, ndim=0)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(mutate, arg)
    builder.observe(observed)
    graph = builder.compile()
    wrong_dtype = ti.field(ti.i32, shape=())
    # Retain the traceback while synchronizing and retiring the Graph. A native
    # submission transaction must not remain alive through the failed frame.
    failures = []
    for execute in (graph.run, graph.submit):
        with pytest.raises(RuntimeError, match="dtype") as failure:
            execute({"state": state, "observed": wrong_dtype})
        failures.append(failure)
        ti.sync()
    assert state.to_numpy()[()] == 17
    graph.close()
    ti.reset()
    assert len(failures) == 2


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_observation_recipe_instances_own_their_execution_cache():
    # Mixed types, a full four-value batch and one tail; integer IDs must not
    # pass through a floating-point packing representation.
    dtypes = (ti.i32, ti.u32, ti.f32, ti.i32, ti.u32)
    fields = {
        f"value_{index}": ti.field(dtype, shape=())
        for index, dtype in enumerate(dtypes)
    }
    builder = ti.graph.GraphBuilder()
    builder.observe(
        *(
            ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=0)
            for name, dtype in zip(fields, dtypes)
        )
    )
    definition = builder.freeze()
    first, second = definition.materialize(), definition.materialize()
    first_node = first.executor._spec.observation_nodes[0]
    second_node = second.executor._spec.observation_nodes[0]
    assert first_node is not second_node
    assert first_node._jit_cache is not second_node._jit_cache
    first_binding = first.executor.bind(fields)
    second_binding = second.executor.bind(
        {name: ti.experimental.ndarray_view(value) for name, value in fields.items()}
    )
    expected = dict(zip(fields, (11, 0xFFFFFFFF, 0.5, -16777217, 7)))
    for name, value in fields.items():
        value[None] = expected[name]
    a = first.executor.submit(first_binding)
    fields["value_0"][None] = 29
    b = second.executor.submit(second_binding)
    assert a.observations() == {"observation": expected}
    assert b.observations() == {"observation": {**expected, "value_0": 29}}
    first.close()
    fields["value_0"][None] = 37
    assert second.executor.submit(second_binding).observations() == {
        "observation": {**expected, "value_0": 37}
    }
    second.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_latest_observation_saturation_preserves_ticket_and_last_reader(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")

    @ti.kernel
    def increment(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    @ti.kernel
    def consume_and_clear(x: ti.types.ndarray(ti.i32, ndim=0), result: ti.types.ndarray(ti.i32, ndim=0)):
        result[None] += x[None]
        x[None] = 0

    value = ti.ndarray(ti.i32, shape=())
    total = ti.ndarray(ti.i32, shape=())
    value.fill(40)
    total.fill(0)
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=0)
    result = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "result", ti.i32, ndim=0)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(increment, x)
    builder.observe(x, name="before_clear")
    builder.dispatch(consume_and_clear, x, result)
    graph = builder.compile()
    binding = graph.bind({"x": value, "result": total})
    saved = graph.submit(binding)
    saved.wait()
    skipped = graph.submit(binding, observations="latest")
    skipped.wait()
    assert graph.poll_observations() is None
    assert graph.latest_observation_stats()["skipped"] == 1
    assert graph.execution_stats().memory.observation_materializations == 0
    assert saved.observations() == {"before_clear": {"x": 41}}
    graph.submit(binding, observations="latest").wait()
    sample = graph.poll_observations()
    assert sample.index == 2 and sample.values == {"before_clear": {"x": 1}}
    graph.submit(binding, observations=False).wait()
    assert graph.poll_observations() is None
    assert total[None] == 44 and value[None] == 0
    assert graph.execution_stats().memory.observation_arena_waits == 0
    graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_close_retires_unpolled_latest_samples_without_consuming_tickets(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")

    @ti.kernel
    def increment(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    value = ti.ndarray(ti.i32, shape=())
    value.fill(10)
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=0)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(increment, x)
    builder.observe(x, name="snapshot")
    graph = builder.compile()
    binding = graph.bind({"x": value})
    exact = graph.submit(binding)
    graph.submit(binding, observations="latest")
    tail = graph.submit(binding, observations="latest")
    arena = graph._latest_instance._observation_arena
    assert graph.latest_observation_stats()["pending"] == 2
    graph.close()
    graph.close()
    tail.wait()
    assert arena.stats["materializations"] == 0
    assert sum(slot["state"] is not None for slot in arena._slots) == 1
    assert exact.observations() == {"snapshot": {"x": 11}}
    assert all(slot["state"] is None for slot in arena._slots)
    assert value[None] == 13


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_inline_observation_replay_respects_aliases_and_in_place_clear(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")

    @ti.kernel
    def update(value: ti.types.ndarray(ti.i32, ndim=0), amount: ti.i32):
        value[None] += amount

    @ti.kernel
    def clear(value: ti.types.ndarray(ti.i32, ndim=0)):
        value[None] = 0

    # Even a user-chosen name resembling the private slot must be independent.
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "__ti_snapshot_0_destination_0", ti.i32, ndim=0)
    y = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "y", ti.i32, ndim=0)
    amount = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "amount", ti.i32)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(update, x, amount)
    builder.observe(x, name="first")
    builder.dispatch(update, y, amount)
    builder.observe(x, y, name="second")
    builder.dispatch(clear, x)
    graph = builder.compile()
    assert graph._instance_debug_info["kind"] == "observation_replay"
    a, b = (ti.ndarray(ti.i32, shape=()) for _ in range(2))
    a.fill(0)
    b.fill(10)
    args = {x.name: a, "y": a, "amount": 3}
    first = graph.submit(graph.bind(args))
    args.update(y=b, amount=5)
    second = graph.submit(args)
    args.update(amount=1)
    skipped = graph.submit(args, observations="latest")
    skipped.wait()
    stats = graph.execution_stats()
    assert stats.cgraph_segment_count == 1
    assert stats.compiled_task_count == 3
    assert stats.segments[-1].last_path == "snapshot_skipped"
    assert graph.latest_observation_stats()["skipped"] == 1
    assert second.observations() == {"first": {x.name: 5}, "second": {x.name: 5, "y": 15}}
    assert first.observations() == {"first": {x.name: 3}, "second": {x.name: 6, "y": 6}}
    assert a[None] == 0 and b[None] == 16
    for step in range(1, 7):
        args.update(y=a, amount=step)
        graph.submit(args, observations="latest").wait()
        stats = graph.execution_stats()
        assert stats.cgraph_segment_count == 1
        assert stats.compiled_task_count == 5
        sample = graph.poll_observations()
        assert sample.values == {
            "first": {x.name: step},
            "second": {x.name: 2 * step, "y": 2 * step},
        }
        assert graph.submit(args, observations=False).observations() == {}
        assert graph.poll_observations() is None
    assert a[None] == 0
    assert len(graph._instance._backend_executable.capture_caches) == 2
    graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_requested_snapshot_survives_saturation_and_failure_then_stops(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")

    @ti.kernel
    def advance(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=0)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(advance, x)
    builder.observe(x, name="state")
    builder.dispatch(advance, x)
    graph = builder.compile()
    value = ti.ndarray(ti.i32, shape=())
    value.fill(0)
    binding = graph.bind({"x": value})
    for _ in range(6):
        idle = graph.submit(binding, observations="requested")
    idle.wait()
    assert graph.poll_observations() is None
    assert graph.execution_stats().memory.observation_arena_slots == 0
    assert value[None] == 12
    held = graph.submit(binding)
    held.wait()
    assert graph.request_observation()
    assert not graph.request_observation()
    graph.submit(binding, observations="requested").wait()
    assert graph.latest_observation_stats()["request_pending"]
    assert held.observations()["state"]["x"] == 13
    wrong = ti.ndarray(ti.i32, shape=2)
    with pytest.raises(RuntimeError, match="scalar ndarray"):
        graph.submit({"x": wrong}, observations="requested")
    graph.submit(binding, observations=False).wait()
    assert graph.latest_observation_stats()["request_pending"]
    captured = graph.submit(binding, observations="requested")
    # Stop asking. Unrequested invocations must neither allocate nor overwrite
    # the completed snapshot, even though there is only one available slot.
    for _ in range(16):
        tail = graph.submit(binding, observations="requested")
    tail.wait()
    assert captured.observations() == {}
    sample = graph.poll_observations()
    assert sample.index == 8 and sample.sequence == captured.sequence
    assert sample.values == {"state": {"x": 19}}
    assert value[None] == 52
    assert graph.poll_observations() is None
    stats = graph.latest_observation_stats()
    assert stats["submitted"] == 24 and stats["idle"] == 22
    assert not stats["request_pending"] and stats["skipped"] == 1
    assert stats["delivered"] == 1 and stats["pending"] == 0
    assert graph.request_observation()
    graph.submit(binding, observations="requested", telemetry="summary").wait()
    assert graph.poll_observations().values["state"]["x"] == 53
    memory = graph.execution_stats().memory
    assert memory.observation_arena_waits == 0
    assert memory.observation_materializations == 3
    graph.close()
    with pytest.raises(RuntimeError, match="closed"):
        graph.request_observation()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_exact_overflow_detaches_only_bytes_and_survives_copy_failure(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")

    @ti.kernel
    def bump(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    builder = ti.graph.GraphBuilder()
    dtypes = (ti.i32, ti.f32, ti.u32, ti.i32)
    ports = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, f"x{i}", dt, ndim=0) for i, dt in enumerate(dtypes)]
    args = {p.name: ti.ndarray(dt, shape=()) for p, dt in zip(ports, dtypes)}
    for value, initial in zip(args.values(), (-3, -0.25, 0xE0000001, 97)):
        value[None] = initial
    builder.dispatch(bump, ports[0])
    builder.observe(*ports, name="middle")
    builder.dispatch(bump, ports[0])
    builder.observe(ports[2], ports[0], name="end")
    graph = builder.compile()
    bound = graph.bind(args)
    arena = graph._instance._observation_arena
    first = graph.submit(bound)
    first.wait()

    def fail(*args, **kwargs):
        raise RuntimeError("injected packet failure")

    with monkeypatch.context() as m:
        m.setattr(arena, "_read_slot", fail)
        with pytest.raises(RuntimeError, match="injected packet"):
            graph.submit(bound)
    assert arena.stats["materializations"] == 0 and not first._observation._released
    assert args["x0"][None] == -1
    with monkeypatch.context() as m:
        m.setattr(arena, "_decode", fail)
        second = graph.submit(bound)
        second.wait()
    assert isinstance(first._observation._result, bytes)
    assert len(first._observation._result) == 24
    assert arena.stats["materializations"] == 1
    graph.close()
    assert second.observations()["end"] == {"x2": 0xE0000001, "x0": 1}
    changed = first.observations()
    changed["middle"]["x0"] = 88
    changed.clear()
    assert first.observations() == {
        "middle": {"x0": -2, "x1": -0.25, "x2": 0xE0000001, "x3": 97},
        "end": {"x2": 0xE0000001, "x0": -1},
    }
    assert arena.stats["host_readback_bytes"] == 48


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_latest_packet_retries_decode_without_copying_or_losing_wide_values(monkeypatch):
    @ti.kernel
    def decrement(x: ti.types.ndarray(ti.i64, ndim=0)):
        x[None] -= 1

    builder = ti.graph.GraphBuilder()
    dtypes = (ti.i64, ti.f32, ti.u64, ti.f64)
    ports = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, f"x{i}", dt, ndim=0) for i, dt in enumerate(dtypes)]
    args = {p.name: ti.ndarray(dt, shape=()) for p, dt in zip(ports, dtypes)}
    for value, initial in zip(args.values(), (-(2**60), 0.25, 2**63 + 3, 2.0 ** -40)):
        value[None] = initial
    builder.dispatch(decrement, ports[0])
    builder.observe(*ports)
    graph = builder.compile()
    arena = graph._instance._observation_arena
    ticket = graph.submit(args, observations="latest")
    ticket.wait()

    def fail(packet):
        raise MemoryError("decode")

    with monkeypatch.context() as m:
        m.setattr(arena, "_decode", fail)
        with pytest.raises(MemoryError, match="decode"):
            graph.poll_observations()
    assert graph.latest_observation_stats()["pending"] == 1
    sample = graph.poll_observations()
    assert sample.sequence == ticket.sequence
    assert sample.values["observation"] == {"x0": -(2**60) - 1, "x1": 0.25, "x2": 2**63 + 3, "x3": 2.0 ** -40}
    assert graph.poll_observations() is None
    assert arena.stats["materializations"] == 1 and arena.stats["host_readback_bytes"] == 28
    graph.close()


@pytest.mark.parametrize("policy", ["requested", "latest"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_exact_pressure_preserves_one_complete_display_across_slot_reuse(monkeypatch, policy):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")

    @ti.kernel
    def advance(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=0)
    y = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "y", ti.i32, ndim=0)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(advance, x)
    builder.observe(x, name="before")
    builder.dispatch(advance, y)
    builder.observe(x, y, name="after")
    graph = builder.compile()
    value = ti.ndarray(ti.i32, shape=())
    value.fill(0)
    bound = graph.bind({"x": value, "y": value})

    def snapshot(step):
        return {"before": {"x": 2 * step - 1}, "after": {"x": 2 * step, "y": 2 * step}}

    for _ in range(2):
        if policy == "requested":
            assert graph.request_observation()
        display = graph.submit(bound, observations=policy)
    first = graph.submit(bound)
    first.wait()
    baseline = graph.execution_stats().memory
    assert baseline.observation_materializations == 0
    second = graph.submit(bound)
    second.wait()
    full = graph.execution_stats().memory
    assert full.observation_materializations == 1
    assert full.persistent_observation_bytes == baseline.persistent_observation_bytes + 12
    assert graph.request_observation()
    graph.submit(bound, observations="requested").wait()
    assert graph.latest_observation_stats() == dict(
        submitted=3, idle=0, pending=1, skipped=1, delivered=0, superseded=1, request_pending=True,
    )
    sample = graph.poll_observations()
    assert sample.sequence == display.sequence and sample.index == 2
    assert sample.workspace_lane == display.workspace_lane and sample.values == snapshot(2)
    assert graph.poll_observations() is None
    assert graph.execution_stats().memory.persistent_observation_bytes == baseline.persistent_observation_bytes
    assert second.observations() == snapshot(4)
    resumed = graph.submit(bound, observations="requested")
    resumed.wait()
    assert graph.poll_observations().values == snapshot(6)
    assert first.observations() == snapshot(3)
    assert graph.execution_stats().memory.observation_host_readback_bytes == 48
    graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize("available", [False, True])
def test_mixed_admission_prefers_completed_discards_without_waiting(monkeypatch, available):
    class Fence:
        def done(self):
            return self.ready

        def wait(self):
            raise AssertionError("reclamation waited for a later discarded result")

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")

    @ti.kernel
    def step(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=0)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(step, x)
    builder.observe(x)
    graph = builder.compile()
    value = ti.ndarray(ti.i32, shape=())
    value.fill(0)
    bound = graph.bind({"x": value})
    display = graph.submit(bound, observations="latest")
    abandoned = graph.submit(bound)
    abandoned.wait()
    display.wait()
    # Delay only the observation fence, after actual device completion.
    state = abandoned._observation
    fence = Fence()
    fence.ready = False
    state._completion = fence
    del abandoned
    assert state._discarded and not state._released
    fence.ready = available
    saved = graph.submit(bound)
    assert state._released == available
    assert graph.execution_stats().memory.observation_materializations == int(not available)
    fence.ready = True
    assert graph.poll_observations().values == {"observation": {"x": 1}}
    assert saved.observations() == {"observation": {"x": 3}}
    assert graph.execution_stats().memory.observation_host_readback_bytes == 8
    graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_displaced_display_survives_failed_exact_and_retry_then_expires(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")

    @ti.kernel
    def step(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=0)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(step, x)
    builder.observe(x)
    graph = builder.compile()
    value = ti.ndarray(ti.i32, shape=())
    value.fill(0)
    args = {"x": value}
    graph.submit(args, observations="latest").wait()
    arena = graph._instance._observation_arena

    def fail(*args, **kwargs):
        raise RuntimeError("display copy")

    with monkeypatch.context() as m:
        m.setattr(arena, "_read_slot", fail)
        with pytest.raises(RuntimeError, match="display copy"):
            graph.submit(args)
    assert value[None] == 1 and arena.stats["materializations"] == 0
    assert graph.latest_observation_stats()["pending"] == 1
    with pytest.raises(RuntimeError, match="scalar ndarray"):
        graph.submit({"x": ti.ndarray(ti.i32, shape=2)})
    assert value[None] == 1 and arena.stats["materializations"] == 1
    # Synchronous and ticket-owned results do not consume the display.
    graph.run(args)
    assert graph.latest_observations() == {"observation": {"x": 2}}
    with monkeypatch.context() as m:
        m.setattr(arena, "_decode", fail)
        with pytest.raises(RuntimeError, match="display copy"):
            graph.poll_observations()
    assert graph.poll_observations().values == {"observation": {"x": 1}}
    assert arena.stats["materializations"] == 2

    # Many replacements without polling. Each new capture displaces the
    # previous saved packet, without accumulating an independent queue.
    for i in range(24):
        graph.submit(args, observations="latest")
        assert graph._latest_samples.packet_bytes == 0
        assert graph.submit(args).observations()["observation"]["x"] == 4 + 2 * i
        assert graph._latest_samples.packet_bytes == 4
        assert graph.latest_observation_stats()["pending"] == 1
    assert graph.latest_observation_stats()["superseded"] == 23
    assert graph.poll_observations().values == {"observation": {"x": 49}}
    assert graph.poll_observations() is None
    graph.close()


@pytest.mark.parametrize("case", ["replace", "full", "exact", "preserve", "copy_error", "decode_error"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_concurrent_ticket_read_does_not_serialize_independent_slots(monkeypatch, case):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")

    @ti.kernel
    def bump(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=0)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(bump, x)
    builder.observe(x, name="early")
    builder.dispatch(bump, x)
    builder.observe(x, name="late")
    graph = builder.compile()
    value = ti.ndarray(ti.i32, shape=())
    value.fill(0)
    bound = graph.bind({"x": value})
    arena = graph._instance._observation_arena
    first = graph.submit(bound)
    peer_display = case in ("replace", "preserve")
    peer = graph.submit(bound, observations="latest" if peer_display else True)
    peer.wait()
    first.wait()

    def expected(i):
        return {"early": {"x": 2 * i - 1}, "late": {"x": 2 * i}}

    entered, resume = threading.Event(), threading.Event()
    method = "_decode" if case == "decode_error" else "_read_slot"
    original = getattr(arena, method)

    def interrupt(*args, **kwargs):
        if not entered.is_set():
            entered.set()
            assert resume.wait(10), "submission blocked behind a ticket reader"
            if case.endswith("_error"):
                raise MemoryError("interrupted reader")
        return original(*args, **kwargs)

    requested = case in ("replace", "full", "decode_error")
    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(arena, method, interrupt)
        reader = pool.submit(first.observations)
        try:
            assert entered.wait(10)
            if requested:
                assert graph.request_observation()
            third = graph.submit(bound, observations="requested" if requested else True)
            third.wait()
            assert not reader.done()
            assert value[None] == 6
            if case == "full":
                assert graph.latest_observation_stats()["request_pending"]
                assert graph.poll_observations() is None
            elif requested:
                sample = graph.poll_observations()
                assert sample.sequence == third.sequence and sample.values == expected(3)
            else:
                assert third.observations() == expected(3)
                if peer_display:
                    assert graph.poll_observations().values == expected(2)
            if not peer_display:
                assert peer.observations() == expected(2)
        finally:
            resume.set()
        if case.endswith("_error"):
            with pytest.raises(MemoryError, match="interrupted reader"):
                reader.result()
        else:
            assert reader.result() == expected(1)
    if case == "full":
        graph.submit(bound, observations="requested").wait()
        assert graph.poll_observations().values == expected(4)
    assert not graph.latest_observation_stats()["request_pending"]
    graph.close()
    # A failed copy retains its slot, a failed decode retains its bytes.
    # Both can be retried after the peer has been reused and the graph closed.
    assert first.observations() == expected(1)
    first.observations()["early"].clear()
    assert first.observations() == expected(1)
    count = 2 if case == "replace" else 3
    assert arena.stats["materializations"] == count
    assert arena.stats["host_readback_bytes"] == count * 8


@pytest.mark.parametrize("failure", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_exact_pressure_wakes_on_nonoldest_copy_or_failure(monkeypatch, failure):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")

    @ti.kernel
    def bump(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=0)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(bump, x)
    builder.observe(x)
    graph = builder.compile()
    value = ti.ndarray(ti.i32, shape=())
    value.fill(0)
    bound = graph.bind({"x": value})
    first, second = graph.submit(bound), graph.submit(bound)
    first.wait()
    second.wait()
    arena = graph._instance._observation_arena
    copy = arena._read_slot
    entered = threading.Barrier(3, timeout=10)
    subscribed, finish = threading.Event(), threading.Event()
    progress = threading.Condition(arena._lock)
    wait = progress.wait

    def wait_for_copy():
        subscribed.set()
        assert wait(10), "missed slot release or retry notification"

    def read(slot, **kwargs):
        if not subscribed.is_set():
            entered.wait()
            if slot is first._observation._slot:
                assert finish.wait(10), "waited for oldest instead of available reader"
            else:
                assert subscribed.wait(10)
                if failure:
                    raise MemoryError("copy failed")
        return copy(slot, **kwargs)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        patch.setattr(arena, "_reader_progress", progress)
        patch.setattr(progress, "wait", wait_for_copy)
        patch.setattr(arena, "_read_slot", read)
        a, b = pool.submit(first.observations), pool.submit(second.observations)
        try:
            entered.wait()
            third = graph.submit(bound)
            assert third.observations()["observation"]["x"] == 3
            assert not a.done()
        finally:
            finish.set()
        if failure:
            with pytest.raises(MemoryError, match="copy failed"):
                b.result()
        else:
            assert b.result()["observation"]["x"] == 2
        assert a.result()["observation"]["x"] == 1
    graph.close()
    assert second.observations()["observation"]["x"] == 2
    assert arena.stats["materializations"] == 3
    assert arena.stats["host_readback_bytes"] == 12


def shared_counter(monkeypatch, capacity):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", str(capacity))

    @ti.kernel
    def bump(x: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 1

    x, y = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0) for name in ("x", "y")]
    builder = ti.graph.GraphBuilder()
    builder.dispatch(bump, x)
    builder.observe(y, name="before")
    builder.dispatch(bump, x)
    builder.observe(y, name="after")
    graph = builder.compile()
    value = ti.ndarray(ti.i32, shape=())
    value.fill(0)
    return graph, graph.bind({"x": value, "y": value}), value


def shared_values(i):
    return {"before": {"y": 2 * i - 1}, "after": {"y": 2 * i}}


@pytest.mark.parametrize("mode", ["requested", "latest"])
@pytest.mark.parametrize("copied", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_display_replacement_follows_first_possible_pinned_write(monkeypatch, mode, copied):
    graph, bound, value = shared_counter(monkeypatch, 1)
    first = graph.submit(bound, observations="latest")
    first.wait()
    arena = graph._instance._observation_arena
    assert graph.request_observation()
    before = graph.latest_observation_stats()
    if copied:
        original = arena._enqueue_slot

        def fail(slot):
            original(slot)
            raise RuntimeError("after readback")

        owner, method = arena, "_enqueue_slot"
    else:
        def fail(lease):
            raise RuntimeError("before readback")

        owner, method = graph_impl._GraphObservationArenaLease, "enqueue_tail_readback"

    with monkeypatch.context() as patch:
        patch.setattr(owner, method, fail)
        with pytest.raises(RuntimeError, match="readback"):
            graph.submit(bound, observations=mode)
    ti.sync()
    assert value[None] == 4 and arena.stats["materializations"] == 0
    assert graph.latest_observation_stats()["request_pending"]
    if copied:
        # Once a copy might have started, the old bytes are no longer safe.
        assert graph.poll_observations() is None
    else:
        assert graph.latest_observation_stats() == before
        old = graph.poll_observations()
        assert old.sequence == first.sequence and old.values == shared_values(1)
    graph.submit(bound, observations="requested").wait()
    assert graph.poll_observations().values == shared_values(3)
    assert graph.poll_observations() is None
    graph.close()


@pytest.mark.parametrize("mode", ["requested", "latest"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_rejected_display_preserves_full_slot_until_launch(monkeypatch, mode):
    graph, bound, value = shared_counter(monkeypatch, 1)
    first = graph.submit(bound, observations="latest")
    first.wait()
    arena = graph._instance._observation_arena
    assert graph.request_observation()
    before = graph.latest_observation_stats()
    assert before["pending"] == 1 and before["request_pending"]
    with pytest.raises(RuntimeError, match="Missing graph runtime arguments"):
        graph.submit({}, observations=mode)
    assert graph.latest_observation_stats() == before
    with pytest.raises(RuntimeError, match="scalar ndarray"):
        graph.submit({"x": value, "y": ti.ndarray(ti.i32, shape=2)}, observations=mode)
    assert graph.latest_observation_stats() == before
    assert value[None] == 2 and arena.stats["materializations"] == 0
    sample = graph.poll_observations()
    assert sample.sequence == first.sequence and sample.values == shared_values(1)
    graph.submit(bound, observations="requested").wait()
    assert not graph.latest_observation_stats()["request_pending"]
    # A successful replacement still reuses the only slot without copying.
    graph.submit(bound, observations="latest").wait()
    assert arena.stats["materializations"] == 1
    assert graph.latest_observation_stats()["superseded"] == 1
    assert graph.poll_observations().values == shared_values(3)
    assert graph.poll_observations() is None
    graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_invalid_runtime_names_leave_shared_packets_in_place(monkeypatch):
    from types import MappingProxyType

    graph, bound, value = shared_counter(monkeypatch, 2)
    older = graph.submit(bound, observations="exact_and_latest")
    newer = graph.submit(bound, observations="exact_and_latest")
    newer.wait()
    assert graph.request_observation()
    before = graph.latest_observation_stats()
    assert before["pending"] == 2
    arena = graph._instance._observation_arena
    validations = graph.binding_statistics()["raw_replay_validations"]

    def unexpected_copy(*args, **kwargs):
        raise AssertionError("invalid arguments displaced an unread exact result")

    with monkeypatch.context() as patch:
        patch.setattr(arena, "_read_slot", unexpected_copy)
        with pytest.raises(RuntimeError, match="Missing graph runtime arguments: y"):
            graph.submit(MappingProxyType({"x": value}), observations="exact_and_requested")
        with pytest.raises(RuntimeError, match="Unexpected graph runtime arguments: z"):
            graph.submit({"x": value, "y": value, "z": value})
        with pytest.raises(RuntimeError, match="expects a dict"):
            graph.submit(None, observations="exact_and_latest")
    assert graph.latest_observation_stats() == before
    assert graph.binding_statistics()["raw_replay_validations"] == validations + 3
    assert arena.stats["materializations"] == 0 and value[None] == 4

    # A valid retry must still preserve the older ticket and expose the
    # complete new sample. A failed attempt cannot consume the request.
    retry = graph.submit({"x": value, "y": value}, observations="exact_and_requested")
    retry.wait()
    assert graph.binding_statistics()["raw_replay_validations"] == validations + 4
    assert not graph.latest_observation_stats()["request_pending"]
    assert graph.poll_observations().values == shared_values(3)
    graph.close()
    for i, ticket in ((3, retry), (2, newer), (1, older)):
        assert ticket.observations() == shared_values(i)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_share_exact_packet_across_requested_display_and_alias_writes(monkeypatch):
    graph, bound, value = shared_counter(monkeypatch, 1)
    mode = "exact_and_requested"
    first = graph.submit(bound, observations=mode)
    assert graph.request_observation()
    assert not graph.request_observation()
    with pytest.raises(RuntimeError, match="scalar ndarray"):
        graph.submit({"x": value, "y": ti.ndarray(ti.i32, shape=2)}, observations=mode)
    assert graph.latest_observation_stats()["request_pending"]
    assert value[None] == 2
    second = graph.submit(bound, observations=mode, telemetry="summary")
    # A pure display cannot take a live shared ticket, even after completion.
    second.wait()
    graph.submit(bound, observations="latest").wait()
    assert graph.latest_observation_stats()["skipped"] == 1
    third = graph.submit(bound, observations=mode)
    third.wait()
    assert value[None] == 8
    second.observations()["before"].clear()
    sample = graph.poll_observations()
    assert sample.index == 2 and sample.sequence == second.sequence
    assert sample.workspace_lane == second.workspace_lane
    assert sample.values == shared_values(2)
    sample.values["after"].clear()
    assert graph.poll_observations() is None
    assert second.observations() == shared_values(2)
    stats = graph.latest_observation_stats()
    assert stats["submitted"] == 4 and stats["idle"] == 2 and stats["delivered"] == 1
    assert not stats["request_pending"] and not stats["pending"]
    assert first.observations() == shared_values(1)
    assert third.observations() == shared_values(4)
    assert graph.execution_stats().memory.observation_host_readback_bytes == 24
    graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_shared_latest_owners_can_retire_in_either_order(monkeypatch):
    graph, bound, value = shared_counter(monkeypatch, 3)
    mode = "exact_and_latest"
    older = graph.submit(bound, observations=mode)
    newer = graph.submit(bound, observations=mode)
    newer.wait()
    assert graph.poll_observations().values == shared_values(2)
    assert graph.latest_observation_stats()["superseded"] == 1
    assert newer.observations() == shared_values(2)
    # Release only the ticket. A later, exact-only burst must preserve the display.
    graph.submit(bound, observations=mode).wait()
    retained = [graph.submit(bound) for _ in range(6)]
    retained[-1].wait()
    assert graph.poll_observations().values == shared_values(3)
    assert graph.poll_observations() is None
    assert older.observations() == shared_values(1)
    last = graph.submit(bound, observations=mode)
    assert graph.latest_observation_stats()["pending"] == 1
    arena = graph._instance._observation_arena
    graph.close()
    assert last.observations() == shared_values(10)
    for i, ticket in enumerate(retained, 4):
        assert ticket.observations() == shared_values(i)
    assert arena.stats["materializations"] == 10
    assert arena.stats["host_readback_bytes"] == 80
    assert value[None] == 20


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_shared_copy_and_decode_retry_without_reexecuting(monkeypatch):
    graph, bound, value = shared_counter(monkeypatch, 1)
    ticket = graph.submit(bound, observations="exact_and_latest")
    ticket.wait()
    arena = graph._instance._observation_arena

    def fail(*args, **kwargs):
        raise MemoryError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(arena, "_read_slot", fail)
        with pytest.raises(MemoryError, match="interrupted"):
            graph.poll_observations()
        with pytest.raises(MemoryError, match="interrupted"):
            ticket.observations()
    with monkeypatch.context() as patch:
        patch.setattr(arena, "_decode", fail)
        with pytest.raises(MemoryError, match="interrupted"):
            graph.poll_observations()
        with pytest.raises(MemoryError, match="interrupted"):
            ticket.observations()
    assert graph.latest_observation_stats()["pending"] == 1
    assert graph.poll_observations().values == shared_values(1)
    assert ticket.observations() == shared_values(1)
    assert arena.stats["host_readback_bytes"] == 8
    assert value[None] == 2
    graph.close()


@pytest.mark.parametrize("replace", [True, False])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_display_bypasses_busy_exact_copy_of_same_packet(monkeypatch, replace):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    graph, bound, _ = shared_counter(monkeypatch, 2)
    first = graph.submit(bound, observations="exact_and_latest")
    first.wait()
    arena = graph._instance._observation_arena
    entered, resume = threading.Event(), threading.Event()
    original = arena._read_slot

    def slow_copy(*args, **kwargs):
        if not entered.is_set():
            entered.set()
            assert resume.wait(10), "display joined a busy ticket reader"
        return original(*args, **kwargs)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(arena, "_read_slot", slow_copy)
        reader = pool.submit(first.observations)
        try:
            assert entered.wait(10)
            assert graph.poll_observations() is None
            if replace:
                graph.submit(bound, observations="latest").wait()
                assert graph.poll_observations().values == shared_values(2)
            assert not reader.done()
        finally:
            resume.set()
        assert reader.result() == shared_values(1)
    if not replace:
        assert graph.poll_observations().values == shared_values(1)
    assert graph.poll_observations() is None
    assert arena.stats["materializations"] == 1 + int(replace)
    graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_shared_requires_attached_readback_before_launch(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_COMPLETION_ATTACHED_OBSERVATION", "0")
    graph, bound, value = shared_counter(monkeypatch, 1)
    for mode in ("exact_and_latest", "exact_and_requested"):
        with pytest.raises(RuntimeError, match="completion-attached"):
            graph.submit(bound, observations=mode)
    assert value[None] == 0
    assert graph.submit(bound).observations() == shared_values(1)
    graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_exact_read_can_finish_during_failed_display_decode(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    graph, bound, _ = shared_counter(monkeypatch, 1)
    ticket = graph.submit(bound, observations="exact_and_latest")
    ticket.wait()
    arena = graph._instance._observation_arena
    entered, resume = threading.Event(), threading.Event()
    original = arena._decode

    def interrupt_display(packet):
        if not entered.is_set():
            entered.set()
            assert resume.wait(10), "ticket joined display decoding"
            raise MemoryError("display interrupted")
        return original(packet)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(arena, "_decode", interrupt_display)
        display = pool.submit(graph.poll_observations)
        try:
            assert entered.wait(10)
            assert ticket.observations() == shared_values(1)
            assert arena._slots[0]["state"] is None
        finally:
            resume.set()
        with pytest.raises(MemoryError, match="display interrupted"):
            display.result()
    assert graph.poll_observations().values == shared_values(1)
    assert graph.poll_observations() is None
    assert arena.stats["materializations"] == 1
    graph.close()


@pytest.mark.parametrize("slots", [2, 5])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_leading_observations_precede_aliased_writes_and_cleanup(monkeypatch, slots):
    @ti.kernel
    def update(x: ti.types.ndarray(ti.i32, ndim=0), y: ti.types.ndarray(ti.i32, ndim=0)):
        x[None] += 2
        y[None] += 3

    @ti.kernel
    def clear(y: ti.types.ndarray(ti.i32, ndim=0)):
        y[None] = -1

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", str(slots))
    reserved = "__ti_snapshot_0_destination_0"
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, reserved, ti.i32, ndim=0)
    y = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "y", ti.i32, ndim=0)
    b = ti.graph.GraphBuilder()
    b.observe(x, name="begin")
    b.observe(y, name="input")
    b.dispatch(update, x, y)
    b.observe(x, y, name="ready")
    b.dispatch(clear, y)
    g = b.compile()
    assert (g._instance_debug_info["kind"] == "observation_replay") == (slots == 2)
    a, other = (ti.ndarray(ti.i32, shape=()) for _ in range(2))
    a.fill(7)
    other.fill(11)
    bound = g.bind({reserved: a, "y": other})
    held = []
    left, right = 7, 11
    for i in range(12):
        alias = i in (0, 1, 3, 6, 10)
        data = {reserved: a, "y": a} if alias else bound
        capture = i % 3 != 1
        ticket = g.submit(data, observations=capture)
        old = left if alias else right
        end = left + 5 if alias else left + 2
        if capture:
            held.append((ticket, {"begin": {reserved: left}, "input": {"y": old},
                                  "ready": {reserved: end, "y": end if alias else old + 3}}))
        if alias:
            left = -1
        else:
            left, right = end, -1
        stats = g.execution_stats()
        if slots == 2:
            assert stats.cgraph_segment_count == 1
            assert [n.kind for n in stats.segments] == ["observation", "observation", "cgraph", "observation"]
            assert stats.segments[0].last_path == ("asynchronous_snapshot" if capture else "snapshot_skipped")
            assert stats.compiled_task_count == (5 if capture else 2)
    ticket.wait()
    assert a[None] == left and other[None] == right
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected
