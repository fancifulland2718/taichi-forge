"""Sampling may omit an external reduction, never the loop or its inputs."""
import pytest

import taichi_forge as ti
from taichi_forge.graph._control_flow import _control
from taichi_forge.graph._execution import _instances, _snapshot_replay
from tests import test_utils

S = ti.types.ndarray(ti.i32, ndim=0)
V = ti.types.ndarray(ti.i32, ndim=1)


@ti.kernel
def initialize(x: V, counter: S):
    counter[None] = 0
    for i in x:
        x[i] = i


@ti.kernel
def evaluate(counter: S, limit: S, predicate: S):
    predicate[None] = int(counter[None] < limit[None])


@ti.kernel
def advance(x: V, counter: S):
    x[0] += 1
    counter[None] += 1


@ti.kernel
def measure(x: V, total: S):
    total[None] = 0
    for i in x:
        total[None] += x[i]


@ti.kernel
def consume(counter: S, x: V, result: S):
    result[None] = 10 * counter[None] + x[0]
    x[0] = -1


@ti.kernel
def consume_both(counter: S, x: V, total: S, result: S):
    result[None] = 10 * counter[None] + x[0] + total[None]
    x[0] = -1


@ti.kernel
def stage(counter: S, x: V):
    x[1] = counter[None] + 1


@ti.kernel
def clear(x: V, saved: S):
    saved[None] = x[1]
    x[1] = -3


@ti.kernel
def squared(total: S, score: S):
    score[None] = total[None] * total[None]


def build(control_reader=False, *, adaptive=False, current_reader=False, mixed=False, derived=False, embedded=False):
    builder = ti.graph.GraphBuilder()
    producer = builder.create_sequential() if embedded else builder
    args = {}

    def port(name, shape=()):
        args[name] = ti.ndarray(ti.i32, shape=shape)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=len(shape))

    def loop(name, x, counter, limit):
        predicate = port(name + "_predicate")
        condition = builder.create_sequential()
        condition.dispatch(evaluate, counter, limit, predicate)
        body = builder.create_sequential()
        body.dispatch(advance, x, counter)
        target = producer if name == "producer" else builder
        target.while_loop(condition, body, predicate=predicate, counter=counter, max_iterations=4,
                          control_inputs=(counter, limit), carried_state=(x, counter), name=name, masked_execution=adaptive)

    x, counter, limit = port("x", (2,)), port("counter"), port("limit")
    total = builder.private_ndarray("total", ti.i32, ())
    producer.dispatch(initialize, x, counter)
    loop("producer", x, counter, limit)
    if mixed:
        producer.dispatch(stage, counter, x)
    producer.dispatch(measure, x, total)
    if mixed:
        producer.dispatch(clear, x, port("saved"))
    if derived:
        score = builder.private_ndarray("score", ti.i32, ())
        producer.dispatch(squared, total, score)
    if embedded:
        builder.append(producer)
    if derived:
        builder.observe(score, counter, name="sample")
    else:
        builder.observe(total, counter, name="sample")
    if current_reader:
        builder.dispatch(consume_both, counter, x, total, port("result"))
    else:
        builder.dispatch(consume, counter, x, port("result"))
    if control_reader:
        y, visits = port("y", (2,)), port("visits")
        builder.dispatch(initialize, y, visits)
        loop("consumer", y, visits, total)
    return builder.compile(), args


@test_utils.test(arch=[ti.vulkan, ti.cuda], offline_cache=False)
def test_control_probe_respects_held_slots_and_exact_terminal_state(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")
    graph, args = build()
    bound = graph.bind(args)
    args["limit"].fill(2)
    held = graph.submit(bound)
    held.wait()
    fence = graph._instance._exclusive_internal_completion
    graph.request_observation()
    for limit in (0, 4, 8, 1):
        args["limit"].fill(limit)
        graph.submit(bound, observations="requested").wait()
        depth = min(limit, 4)
        assert args["result"][None] == 11 * depth
        assert args["x"][0] == -1
        assert args["producer_predicate"][None] == int(limit > 4)
        assert graph._instance._exclusive_internal_completion is fence
    prefix, _, reduction, capture, suffix = graph.execution_stats().segments
    assert prefix.last_path != "not_run"
    assert reduction.last_path == capture.last_path == "snapshot_skipped"
    assert reduction.compiled_task_count == 0
    assert suffix.last_path != "not_run" and suffix.compiled_task_count == 1
    assert graph.latest_observation_stats()["request_pending"]
    assert graph.execution_stats().memory.workspace_lane_acquisitions == 1
    assert held.observations()["sample"] == dict(total=3, counter=2)
    graph.submit(bound, observations="requested").wait()
    assert graph.poll_observations().values["sample"] == dict(total=2, counter=1)
    _, _, reduction, capture, suffix = graph.execution_stats().segments
    assert reduction.compiled_task_count == 2
    assert capture.last_path == "asynchronous_snapshot"
    assert suffix.compiled_task_count == 1
    graph.submit(bound, observations=False).wait()
    assert graph.execution_stats().memory.workspace_lane_acquisitions == 2
    graph.prepare_telemetry("summary")
    report = graph.submit(bound, observations=False, telemetry="summary").telemetry()
    assert report.regions[0].logical_iterations == 1
    _, _, reduction, capture, _ = graph.execution_stats().segments
    assert reduction.compiled_task_count == 2
    assert capture.last_path == "snapshot_skipped"
    assert graph.execution_stats().memory.workspace_lane_acquisitions == 3
    graph.close()


@test_utils.test(arch=[ti.vulkan, ti.cuda], offline_cache=False)
def test_second_condition_keeps_the_current_private_reduction():
    graph, args = build(control_reader=True)
    for i, limit in enumerate((3, 0, 2, 7, 1)):
        args["limit"].fill(limit)
        ticket = graph.submit(args, observations=i == 0)
        ticket.wait()
        if i == 0:
            assert ticket.observations()["sample"]["total"] == 4
        assert args["visits"][None] == min(limit + 1, 4)
        assert args["result"][None] == min(limit, 4) * 11
    assert graph.execution_stats().memory.workspace_lane_acquisitions == 5
    graph.close()


@pytest.mark.parametrize("reader", ["none", "step", "control"])
@test_utils.test(arch=[ti.vulkan, ti.cuda], offline_cache=False)
def test_mixed_segment_retains_both_writes_and_any_required_measurement(monkeypatch, reader):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")
    graph, args = build(mixed=True, current_reader=reader == "step", control_reader=reader == "control")
    bound = graph.bind(args)
    args["limit"].fill(2)
    held = graph.submit(bound)
    held.wait()
    fence = graph._instance._exclusive_internal_completion
    graph.request_observation()
    joined = bool(graph._instance._executable._cuda_submission_regions) and reader == "none"
    for limit in (4, 0, 7, 1):
        before = ti.runtime.stats().submission.graph_backend_submissions
        args["limit"].fill(limit)
        graph.submit(bound, observations="requested").wait()
        depth = min(limit, 4)
        total = 2 * depth + 1
        assert args["result"][None] == 11 * depth + (total if reader == "step" else 0)
        assert args["saved"][None] == depth + 1 and args["x"][1] == -3
        if reader == "control":
            assert args["visits"][None] == min(total, 4)
        if reader == "none":
            assert graph._instance._exclusive_internal_completion is fence
            segment = graph.execution_stats().segments[2]
            assert segment.last_path != "snapshot_skipped"
            if joined:
                assert ti.runtime.stats().submission.graph_backend_submissions == before + 1
                assert segment.last_path == graph.execution_stats().segments[1].last_path
                assert segment.compiled_task_count is None
            else:
                assert segment.compiled_task_count == 2
            assert graph._graph_stats[-2]["snapshot_producer_skips"] == 1
    assert graph.execution_stats().memory.workspace_lane_acquisitions == (1 if reader == "none" else 5)
    assert held.observations()["sample"] == dict(total=5, counter=2)
    before = ti.runtime.stats().submission.graph_backend_submissions
    graph.submit(bound, observations="requested").wait()
    assert graph.poll_observations().values["sample"] == dict(total=3, counter=1)
    if reader == "none":
        if joined:
            assert ti.runtime.stats().submission.graph_backend_submissions == before + 3
            caches = graph._spec.structured_while_roots[0]._native_region_caches
            assert caches[True] is not caches[False]
        else:
            assert graph.execution_stats().segments[2].compiled_task_count == 4
        graph.prepare_telemetry("summary")
        report = graph.submit(bound, observations=False, telemetry="summary").telemetry()
        assert report.regions[0].logical_iterations == 1
        assert graph._graph_stats[-2]["snapshot_producer_skips"] == 0
        assert graph.execution_stats().memory.workspace_lane_acquisitions == 3
        graph._spec.invalidate_runtime()
        graph.submit(bound, observations=False).wait()
        assert args["saved"][None] == 2
        assert graph.submit(bound).observations()["sample"] == dict(total=3, counter=1)
    graph.close()


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("current_reader", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_join_only_when_snapshot_is_absent(monkeypatch, current_reader, mixed):
    from taichi_forge.graph._graph import _cuda_structured_control_routes

    if len(_cuda_structured_control_routes()) != 2:
        pytest.skip("Both CUDA routes required")
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")
    graph, args = build(adaptive=True, current_reader=current_reader, mixed=mixed)
    def coverage(depth):
        return depth * (2 if mixed else 1) + 1

    bound = graph.bind(args)
    policy = graph._control_policy
    begin = policy.begin

    def trial(*args):
        serial = begin(*args)
        policy.masked = True
        return serial

    monkeypatch.setattr(policy, "begin", trial)
    args["limit"].fill(2)
    held = graph.submit(bound)
    held.wait()
    graph.request_observation()
    for limit in (0, 7, 1):
        args["limit"].fill(limit)
        before = ti.runtime.stats().submission.graph_backend_submissions
        graph.submit(bound, observations="requested").wait()
        assert ti.runtime.stats().submission.graph_backend_submissions == before + 1
        depth = min(limit, 4)
        assert args["result"][None] == 11 * depth + (coverage(depth) if current_reader else 0)
        assert args["x"][0] == -1
        if mixed:
            assert args["saved"][None] == depth + 1 and args["x"][1] == -3
        prefix, loop, reduction, copy, suffix = graph.execution_stats().segments
        assert prefix.last_path == loop.last_path == suffix.last_path
        assert loop.last_path.startswith("cuda_masked_")
        assert copy.last_path == "snapshot_skipped"
        assert reduction.last_path == (loop.last_path if current_reader or mixed else "snapshot_skipped")
    assert graph.execution_stats().memory.workspace_lane_acquisitions == (4 if current_reader else 1)
    assert held.observations()["sample"] == dict(total=coverage(2), counter=2)
    graph.submit(bound, observations="requested").wait()
    assert graph.poll_observations().values["sample"] == dict(total=coverage(1), counter=1)
    assert graph.execution_stats().segments[3].last_path == "asynchronous_snapshot"
    caches = graph._spec.structured_while_roots[0]._trial_masked_caches
    assert caches[True] is not caches[False]
    graph._spec.invalidate_runtime()
    args["limit"].fill(3)
    graph.submit(bound, observations=False).wait()
    assert args["result"][None] == 33 + (coverage(3) if current_reader else 0)
    assert graph.submit(bound).observations()["sample"] == dict(total=coverage(3), counter=3)
    graph.close()


@pytest.mark.parametrize("control_reader", [False, True])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_control_keeps_intermediate_only_when_another_loop_needs_it(control_reader):
    graph, args = build(mixed=True, derived=True, control_reader=control_reader)
    bound = graph.bind(args)
    for i, limit in enumerate((0, 1, 3, 7, 0, 2)):
        depth = min(limit, 4)
        args["limit"].fill(limit)
        total = 2 * depth + 1
        ticket = graph.submit(bound, observations=i in (0, 5))
        ticket.wait()
        if i in (0, 5):
            assert ticket.observations()["sample"] == dict(score=total * total, counter=depth)
        else:
            skips = sum(s.get("snapshot_producer_skips", 0) for s in graph._graph_stats)
            assert skips == (1 if control_reader else 2)
        if control_reader:
            assert args["visits"][None] == min(total, 4)
        assert args["saved"][None] == depth + 1 and args["x"][1] == -3
    assert graph.execution_stats().memory.workspace_lane_acquisitions == (6 if control_reader else 2)
    graph.close()


@pytest.mark.parametrize("reader", [False, True])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_embedded_loop_uses_ordered_children_for_probe_dependencies(reader, monkeypatch):
    from taichi_forge.graph import _graph

    graph, args = build(embedded=True, adaptive=True, mixed=True, derived=True, current_reader=reader)
    assert len(_graph._snapshot_only_dispatches(graph._spec)) == (1 if reader else 2)

    def forbid_host_control(*args, **kwargs):
        pytest.fail("Submitting an embedded device loop must not read its control scalar")

    monkeypatch.setattr(_control, "_control_scalar_values", forbid_host_control)
    with monkeypatch.context() as patch:
        patch.setattr(_snapshot_replay, "_compiled_dispatch_ir_nodes", lambda _, fallback: fallback)
        assert not _graph._snapshot_only_dispatches(graph._spec)
    bound = graph.bind(args)
    policy = graph._control_policy
    if policy is not None:
        monkeypatch.setattr(policy, "_order", (True,) + policy._order[1:])
    args["limit"].fill(2)
    held = graph.submit(bound)
    held.wait()
    for limit in (0, 7, 1):
        args["limit"].fill(limit)
        graph.submit(bound, observations=False).wait()
        depth = min(limit, 4)
        assert args["result"][None] == 11 * depth + (2 * depth + 1 if reader else 0)
        assert args["saved"][None] == depth + 1
        assert args["x"].to_numpy().tolist() == [-1, -3]
    stats = graph.execution_stats()
    assert stats.memory.workspace_lane_acquisitions == (4 if reader else 1)
    assert stats.segments[0].kind == "structured_sequence"
    assert stats.segments[0].last_path != "portable_host_control"
    if ti.lang.impl.current_cfg().arch == ti.vulkan:
        assert stats.segments[0].last_path == "native_dispatch"
    assert graph._graph_stats[2]["snapshot_producer_skips"] == (1 if reader else 2)
    assert held.observations()["sample"] == dict(score=25, counter=2)
    graph._spec.invalidate_runtime()
    assert graph.submit(bound).observations()["sample"] == dict(score=9, counter=1)
    graph.close()


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_control_probe_rotates_only_complete_private_chains(monkeypatch):
    class Busy:
        waits = 0

        def done(self):
            return bool(self.waits)

        def wait(self):
            self.waits += 1

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    for reader in (False, True):
        graph, args = build(embedded=True, mixed=True, derived=True, current_reader=reader)
        bound = graph.bind(args)
        instance = graph._instance
        args["limit"].fill(2)
        held = graph.submit(bound)
        held.wait()
        fence = instance._exclusive_internal_completion = Busy()
        for limit in (0, 7, 1, 4):
            args["limit"].fill(limit)
            graph.request_observation()
            ticket = graph.submit(bound, observations="requested")
            ticket.wait()
            depth = min(limit, 4)
            total = 2 * depth + 1
            assert graph.poll_observations().values["sample"] == dict(score=total**2, counter=depth)
            assert args["result"][None] == 11 * depth + (total if reader else 0)
            assert args["saved"][None] == depth + 1
            # The current reader consumes the new frame, without touching
            # the canonical one. It still makes measure mandatory on idle.
            assert fence.waits == 0
            assert instance._exclusive_internal_completion is fence
            assert sorted(value[None] for value in instance._fixed_runtime_args.values()) == [5, 25]
        assert held.observations()["sample"] == dict(score=25, counter=2)
        assert graph.execution_stats().memory.workspace_lane_acquisitions == 1
        args["limit"].fill(1)
        graph.submit(bound, observations=False).wait()
        rotates = reader and ti.lang.impl.current_cfg().arch == ti.vulkan
        assert fence.waits == int(reader and not rotates)
        assert args["result"][None] == 11 + (3 if reader else 0)
        assert graph.execution_stats().memory.workspace_lane_acquisitions == 1 + fence.waits
        assert sum(s.get("probe_reuses", 0) for s in instance._observation_arena._slots) == int(rotates)
        graph.close()


@test_utils.test(arch=[ti.cuda], offline_cache=False, debug=False)
def test_conditional_display_packs_before_cleanup_and_falls_back_once(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    graph, args = build(mixed=True, derived=True)
    bound = graph.bind(args)
    region = graph._instance._executable._probe_region
    if region is None:
        graph.close()
        pytest.skip("Requires CUDA conditional graph support")
    args["limit"].fill(3)
    for _ in range(3):
        before = ti.runtime.stats().submission.graph_backend_submissions
        ticket = graph.submit(bound, observations="latest")
        assert ti.runtime.stats().submission.graph_backend_submissions == before + 1
    ticket.wait()
    assert graph.poll_observations().values["sample"] == dict(score=49, counter=3)
    assert args["saved"][None] == 4 and args["result"][None] == 33
    assert args["x"].to_numpy().tolist() == [-1, -3]
    captures = [key for key in region.control._native_region_caches if isinstance(key, tuple)]
    assert len(captures) == 3

    class Decline:
        def jit_submit_bounded_cuda_region_cached(self, *args):
            return False

    class Failed:
        def jit_submit_bounded_cuda_region_cached(self, *args):
            raise RuntimeError("capture failed")

    args["limit"].fill(1)
    graph.request_observation()
    with monkeypatch.context() as patch:
        patch.setattr(region, "compiled_graph", Failed())
        with pytest.raises(RuntimeError, match="capture failed"):
            graph.submit(bound, observations="requested")
        assert graph.latest_observation_stats()["request_pending"]
        assert args["result"][None] == 33
        patch.setattr(region, "compiled_graph", Decline())
        graph.submit(bound, observations="requested").wait()
        assert graph.poll_observations().values["sample"] == dict(score=9, counter=1)
        assert args["result"][None] == 11 and args["saved"][None] == 2
    args["limit"].fill(7)
    graph.submit(bound, observations="latest").wait()
    assert graph.poll_observations().values["sample"] == dict(score=81, counter=4)
    assert args["producer_predicate"][None] == 1
    graph.close()


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_superseded_private_capture_cannot_recycle_a_busy_slot(monkeypatch):
    class Delayed:
        ready = False

        def done(self):
            return self.ready

        def wait(self):
            raise AssertionError("display submission must not wait for an old display")

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    graph, args = build(mixed=True, derived=True)
    if not graph._slot_local_probes:
        graph.close()
        pytest.skip("Requires slot-local control captures")
    bound = graph.bind(args)
    args["limit"].fill(2)
    held = graph.submit(bound)
    held.wait()
    instance = graph._instance
    original = instance._exclusive_internal_completion
    instance._exclusive_internal_completion = Delayed()

    def delay_display(limit):
        # The actual device work is complete. Delay only the visibility of
        # its fence, so reclaim order is deterministic on either backend.
        args["limit"].fill(limit)
        graph.submit(bound, observations="latest").wait()
        state = graph._latest_samples.pending[-1][-1]
        state._completion = Delayed()
        return state

    older = delay_display(0)
    args["limit"].fill(3)
    graph.submit(bound, observations="latest").wait()
    assert graph.poll_observations().values["sample"] == dict(score=49, counter=3)
    assert older._discarded and not older._released
    newer = delay_display(1)
    graph.request_observation()
    args["limit"].fill(4)
    graph.submit(bound, observations="requested").wait()
    assert args["result"][None] == 44
    assert graph.latest_observation_stats()["request_pending"]
    assert graph.poll_observations() is None
    assert not older._released and not newer._released

    older._completion.ready = True
    args["limit"].fill(0)
    fresh = graph.submit(bound, observations="requested")
    fresh.wait()
    sample = graph.poll_observations()
    assert sample.sequence == fresh.sequence and sample.values["sample"] == dict(score=1, counter=0)
    assert older._released and newer._discarded and not newer._released
    newer._completion.ready = True
    instance._exclusive_internal_completion = original
    assert held.observations()["sample"] == dict(score=25, counter=2)
    memory = graph.execution_stats().memory
    assert memory.observation_arena_slots == 3 and memory.observation_arena_waits == 0
    assert memory.workspace_lane_acquisitions == 1
    graph.close()


@pytest.mark.parametrize("budget,adaptive", [(0, False), (4, False), (4, True)])
@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_ordered_captures_straddle_one_loop_and_a_late_alias(monkeypatch, budget, adaptive):
    from taichi_forge.graph._graph import _cuda_structured_control_routes

    routes = _cuda_structured_control_routes()
    if "cuda_conditional_graph" not in routes or (adaptive and len(routes) != 2):
        pytest.skip("CUDA control routes unavailable")
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")

    @ti.kernel
    def finish(epoch: S, copy: S, result: S):
        copy[None] = result[None] + 7
        epoch[None] += 1

    builder = ti.graph.GraphBuilder()
    args = {}

    def port(name, shape=()):
        args[name] = ti.ndarray(ti.i32, shape=shape)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=len(shape))

    x, counter, limit, predicate = port("x", (2,)), port("counter"), port("limit"), port("predicate")
    epoch, result, copy = port("epoch"), port("result"), port("__ti_snapshot_0_destination_0")
    builder.dispatch(initialize, x, counter)
    # Five scalars occupy two physical pack dispatches. Force a collision
    # with the first generated name and reuse sources in later snapshots.
    builder.observe(epoch, counter, limit, result, copy, name="before")
    condition = builder.create_sequential()
    condition.dispatch(evaluate, counter, limit, predicate)
    body = builder.create_sequential()
    body.dispatch(advance, x, counter)
    builder.while_loop(condition, body, predicate=predicate, counter=counter, max_iterations=budget,
                       control_inputs=(counter, limit), carried_state=(x, counter), masked_execution=adaptive)
    builder.dispatch(consume, counter, x, result)
    builder.observe(epoch, counter, result, name="current")
    builder.dispatch(finish, epoch, copy, result)
    builder.observe(epoch, result, copy, name="after")
    graph = builder.compile()
    region = graph._instance._executable._probe_region
    assert region is not None
    if adaptive:
        begin = graph._control_policy.begin

        def choose(*inputs):
            serial = begin(*inputs)
            graph._control_policy.masked = masked
            return serial

        monkeypatch.setattr(graph._control_policy, "begin", choose)
    args["epoch"].fill(0)
    alias = "__ti_snapshot_0_destination_0"
    other = args[alias]
    held = []
    for index, value in enumerate((0, 9, 2, 0, 1, 8, 4)):
        same = bool(index % 2)
        args[alias] = args["result"] if same else other
        args[alias].fill(-5)
        args["result"].fill(-2)
        args["limit"].fill(value)
        depth = min(value, budget)
        result_value = 11 * depth
        final = result_value + 7 if same else result_value
        masked = adaptive and index in (1, 2, 3, 6)
        frame = graph.bind(args) if adaptive or index % 3 else args
        mode = True if index < 2 else "requested"
        if index % 2 == 0 and mode == "requested":
            graph.request_observation()
        before = ti.runtime.stats().submission.graph_backend_submissions
        ticket = graph.submit(frame, observations=mode)
        ticket.wait()
        assert ti.runtime.stats().submission.graph_backend_submissions == before + 1
        path = next(s.last_path for s in graph.execution_stats().segments if s.kind == "while")
        assert path.startswith("cuda_masked_") == masked
        assert args["result"][None] == final and args["epoch"][None] == index + 1
        assert args["predicate"][None] == int(value > budget)
        expected = {
            "before": {"epoch": index, "counter": 0, "limit": value, "result": -2, alias: -2 if same else -5},
            "current": {"epoch": index, "counter": depth, "result": result_value},
            "after": {"epoch": index + 1, "result": final, alias: result_value + 7},
        }
        if mode is True:
            held.append((ticket, expected))
        elif index % 2 == 0:
            sample = graph.poll_observations()
            assert sample.sequence == ticket.sequence and sample.values == expected
        else:
            assert graph.poll_observations() is None
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected
    assert graph.execution_stats().memory.observation_arena_slots == 3
    normal = region.control._native_region_caches
    trials = region.control._trial_masked_caches
    assert {k for k in normal.keys() | trials.keys() if isinstance(k, tuple)} == {("capture", i) for i in range(3)}
    if adaptive:
        assert trials[("capture", 2)] is not normal[("capture", 2)]
    graph.close()


@test_utils.test(arch=[ti.vulkan, ti.cuda], offline_cache=False)
def test_exact_probe_uses_free_slots_before_waiting_for_a_private_chain(monkeypatch):
    class Held:
        ready = False

        def done(self):
            return self.ready

        def wait(self):
            raise AssertionError("independent exact snapshot waited on the canonical workspace")

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    graph, args = build(mixed=True, derived=True)
    if not graph._slot_local_probes:
        graph.close()
        pytest.skip("Requires slot-local control captures")
    bound = graph.bind(args)
    args["limit"].fill(1)
    first = graph.submit(bound)
    first.wait()
    instance = graph._instance
    original = instance._exclusive_internal_completion
    fence = Held()
    instance._exclusive_internal_completion = fence
    try:
        args["limit"].fill(4)
        second = graph.submit(bound)
        second.wait()
        assert second._observation._slot["probe_bytes"] == 8
        args["limit"].fill(0)
        third = graph.submit(bound)
        third.wait()
        assert third._observation._slot is not second._observation._slot
        assert instance._exclusive_internal_completion is fence
        assert graph.request_observation()
        graph.submit(bound, observations="requested").wait()
        assert graph.latest_observation_stats()["request_pending"]
        assert second.observations()["sample"] == dict(score=81, counter=4)
        args["limit"].fill(3)
        graph.submit(bound, observations="requested").wait()
        assert graph.poll_observations().values["sample"] == dict(score=49, counter=3)
        assert instance._exclusive_internal_completion is fence
        assert graph.execution_stats().memory.workspace_lane_acquisitions == 1
    finally:
        instance._exclusive_internal_completion = original
    args["limit"].fill(2)
    # Exact pressure spills only the oldest result. Reading in reverse
    # must still return both the old and the new versions of that slot.
    fourth = graph.submit(bound)
    fifth = graph.submit(bound)
    for ticket in (fifth, fourth):
        assert ticket.observations()["sample"] == dict(score=25, counter=2)
    assert third.observations()["sample"] == dict(score=1, counter=0)
    assert first.observations()["sample"] == dict(score=9, counter=1)
    assert graph.execution_stats().memory.observation_arena_slots == 3
    graph.close()


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_current_reader_keeps_its_producer_after_slot_pressure(monkeypatch):
    class Busy:
        waits = 0

        def done(self):
            return bool(self.waits)

        def wait(self):
            self.waits += 1

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    graph, args = build(mixed=True, current_reader=True)
    assert graph._slot_local_probes and not graph._optional_snapshot_workspace
    bound = graph.bind(args)
    args["limit"].fill(1)
    first = graph.submit(bound)
    first.wait()
    instance = graph._instance
    busy = instance._exclusive_internal_completion = Busy()
    # A failed scratch allocation must not consume demand, leak the
    # reserved slot, or publish this step's mandatory side effect.
    from taichi_forge.graph import _graph

    def fail(*args):
        raise MemoryError("slot allocation failed")

    args["limit"].fill(7)
    graph.request_observation()
    with monkeypatch.context() as patch:
        patch.setattr(_instances, "_materialize_graph_internal_bindings", fail)
        with pytest.raises(MemoryError, match="slot allocation failed"):
            graph.submit(bound, observations="requested")
    assert graph.latest_observation_stats()["request_pending"]
    assert args["result"][None] == 14
    assert instance._exclusive_internal_completion is busy and not busy.waits
    second = graph.submit(bound)
    second.wait()
    assert second._observation._slot["probe_bytes"] == 4
    assert not busy.waits and instance._exclusive_internal_completion is busy
    assert args["result"][None] == 53
    # No free slot and the second completion is still outstanding.
    # Skip the display only and save the new zero-trip reduction.
    args["limit"].fill(0)
    with monkeypatch.context() as patch:
        delayed = Busy()
        patch.setattr(second._observation, "_completion", delayed)
        graph.submit(bound, observations="requested").wait()
        assert not delayed.waits
    assert busy.waits == 1 and args["result"][None] == 1
    stats = graph.latest_observation_stats()
    assert stats["request_pending"] and stats["skipped"] == 1
    assert second.observations()["sample"] == dict(total=9, counter=4)
    args["limit"].fill(3)
    graph.submit(bound, observations="requested").wait()
    assert args["result"][None] == 40
    assert graph.poll_observations().values["sample"] == dict(total=7, counter=3)
    assert first.observations()["sample"] == dict(total=3, counter=1)
    assert graph.execution_stats().memory.observation_arena_slots == 2
    graph.close()


@pytest.mark.parametrize("case", ["accumulate", "previous", "write", "alias"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_current_reader_requires_one_fresh_definition(monkeypatch, case):
    @ti.kernel
    def add(x: V, total: S):
        total[None] += x[0]

    @ti.kernel
    def copy(source: S, dest: S):
        dest[None] = source[None]

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    builder = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    counter, limit, predicate, result = (
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        for name in ("counter", "limit", "predicate", "result")
    )
    total = builder.private_ndarray("total", ti.i32, ())
    builder.dispatch(initialize, x, counter)
    condition, body = builder.create_sequential(), builder.create_sequential()
    condition.dispatch(evaluate, counter, limit, predicate)
    body.dispatch(advance, x, counter)
    builder.while_loop(condition, body, predicate=predicate, counter=counter, max_iterations=4,
                       control_inputs=(counter, limit), carried_state=(x, counter), name="produce")
    if case == "previous":
        builder.observe(total, name="before")
    builder.dispatch(add if case == "accumulate" else measure, x, total)
    builder.observe(total, name="after")
    if case == "write":
        builder.dispatch(add, x, total)
    if case == "alias":
        builder.dispatch(copy, total, total)
    builder.dispatch(copy, total, result)
    graph = builder.compile()
    assert not graph._slot_local_probes and not graph._optional_snapshot_workspace
    data = {k: ti.ndarray(ti.i32, shape=()) for k in ("counter", "limit", "predicate", "result")}
    data["x"] = ti.ndarray(ti.i32, shape=2)
    data["limit"].fill(2)
    graph._instance._fixed_runtime_args["total"].fill(10)
    bound = graph.bind(data)
    tickets = [graph.submit(bound) for _ in range(3)]
    for i, ticket in reversed(list(enumerate(tickets))):
        values = ticket.observations()
        assert values["after"]["total"] == (12 + 2 * i if case == "accumulate" else 3)
        if case == "previous":
            assert values["before"]["total"] == (10 if i == 0 else 3)
    assert data["result"][None] == {"accumulate": 16, "write": 5}.get(case, 3)
    graph.close()


@pytest.mark.parametrize("consumer", [False, "requested", "latest"])
@test_utils.test(arch=[ti.vulkan], offline_cache=False, debug=False)
def test_completed_scratch_is_independent_of_unread_packets(monkeypatch, consumer):
    class Busy:
        waits = 0

        def done(self):
            return bool(self.waits)

        def wait(self):
            self.waits += 1

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    graph, args = build(mixed=True, current_reader=True)
    bound = graph.bind(args)
    args["limit"].fill(2)
    first = graph.submit(bound)
    first.wait()
    instance = graph._instance
    canonical = instance._exclusive_internal_completion = Busy()
    args["limit"].fill(4)
    second = graph.submit(bound)
    second.wait()
    state = second._observation
    slot = state._slot
    before = graph.execution_stats().memory
    assert slot["probe_captures"] == 1
    args["limit"].fill(0)
    graph.submit(bound, observations=consumer).wait()
    assert args["result"][None] == 1
    assert slot["probe_reuses"] == 1 and not canonical.waits
    assert instance._exclusive_internal_completion is canonical
    assert slot["state"] is state and slot["probe"]["total"][None] == 1
    after = graph.execution_stats().memory
    assert after.observation_arena_slots == 2
    assert after.persistent_observation_bytes == before.persistent_observation_bytes
    assert after.observation_host_readback_bytes == before.observation_host_readback_bytes
    if consumer == "latest":
        assert graph.latest_observation_stats()["skipped"] == 1

    # Even after the ticket releases its packet, a new capture must
    # respect the independent unsampled use. Use the ordinary lane.
    outstanding = slot["probe_use"] = Busy()
    assert second.observations()["sample"] == dict(total=9, counter=4)
    args["limit"].fill(1)
    third = graph.submit(bound)
    third.wait()
    assert canonical.waits == 1 and not outstanding.waits
    assert slot["probe_captures"] == 1 and slot["probe_use"] is outstanding
    assert third.observations()["sample"] == dict(total=3, counter=1)
    assert args["result"][None] == 14
    graph.close()
    assert outstanding.waits == 1
    assert first.observations()["sample"] == dict(total=5, counter=2)


@pytest.mark.parametrize("derived", [False, True])
@test_utils.test(arch=[ti.vulkan], offline_cache=False, debug=False)
def test_downstream_loop_reads_the_current_frame_under_backpressure(monkeypatch, derived):
    class Pending:
        def done(self):
            return False

        def wait(self):
            pytest.fail("unexpected wait for the original frame")

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    graph, args = build(control_reader=True, mixed=True, embedded=True, derived=derived)
    assert graph._slot_local_probes and not graph._optional_snapshot_workspace
    bound = graph.bind(args)
    args["limit"].fill(2)
    first = graph.submit(bound)
    first.wait()
    instance = graph._instance
    original = instance._exclusive_internal_completion
    instance._exclusive_internal_completion = Pending()
    try:
        args["limit"].fill(1)
        second = graph.submit(bound)
        second.wait()
        assert args["visits"][None] == 3
        graph.request_observation()
        for limit in (0, 4, 1, 7, 0):
            args["limit"].fill(limit)
            graph.submit(bound, observations="requested").wait()
            depth = min(limit, 4)
            assert args["visits"][None] == min(2 * depth + 1, 4)
            assert args["consumer_predicate"][None] == int(2 * depth + 1 > 4)
            assert args["saved"][None] == depth + 1 and args["x"][1] == -3
        assert graph.latest_observation_stats()["request_pending"]
        assert second._observation._slot["probe_reuses"] == 5
        key = "score" if derived else "total"
        assert second.observations()["sample"] == {"counter": 1, key: 9 if derived else 3}
        graph.submit(bound, observations="requested").wait()
        assert graph.poll_observations().values["sample"] == {"counter": 0, key: 1}
        assert graph.execution_stats().memory.workspace_lane_acquisitions == 1
    finally:
        instance._exclusive_internal_completion = original
    graph.close()
    assert first.observations()["sample"] == {"counter": 2, key: 25 if derived else 5}


@pytest.mark.parametrize("terminal_only", [False, True])
@pytest.mark.parametrize("case", ["body_write", "previous", "opaque", "readonly"])
@test_utils.test(arch=[ti.vulkan], offline_cache=False, debug=False)
def test_loop_input_requires_proved_reads_after_a_fresh_definition(monkeypatch, case, terminal_only):
    from taichi_forge.graph import _graph

    @ti.kernel
    def update(counter: S, limit: S):
        counter[None] += 1
        limit[None] -= 1

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    builder = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    counter, predicate = (ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, ti.i32, ndim=0)
                          for k in ("counter", "predicate"))
    total = builder.private_ndarray("total", ti.i32, ())
    builder.dispatch(initialize, x, counter)
    if case != "previous":
        builder.dispatch(measure, x, total)
        if not terminal_only:
            builder.observe(total, name="sample")
    condition, body = builder.create_sequential(), builder.create_sequential()
    condition.dispatch(evaluate, counter, total, predicate)
    if case == "body_write":
        body.dispatch(update, counter, total)
    else:
        body.dispatch(advance, x, counter)
    builder.while_loop(condition, body, predicate=predicate, counter=counter, max_iterations=4,
                       control_inputs=(counter, total), carried_state=(counter,), name="downstream")
    if case == "previous":
        builder.dispatch(measure, x, total)
        if not terminal_only:
            builder.observe(total, name="sample")
    if terminal_only:
        builder.observe(counter, name="sample")
    with monkeypatch.context() as patch:
        if case == "opaque":
            original = _graph._snapshot_dispatch_effects

            def missing_effects(node):
                if "predicate" in node.recording_runtime_arg_names:
                    return _graph._recording_dispatch_ir_nodes(node, node.dispatch_count)
                return original(node)

            patch.setattr(_snapshot_replay, "_snapshot_dispatch_effects", missing_effects)
        graph = builder.compile()
    assert graph._slot_local_probes == (case == "readonly")
    graph._instance._fixed_runtime_args["total"].fill(2)
    args = dict(counter=ti.ndarray(ti.i32, shape=()), predicate=ti.ndarray(ti.i32, shape=()),
                x=ti.ndarray(ti.i32, shape=3))
    tickets = [graph.submit(args) for _ in range(3)]
    if terminal_only:
        expected = {"body_write": [2, 2, 2], "previous": [4, 4, 2]}.get(case, [3, 3, 3])
        assert [t.observations()["sample"] for t in reversed(tickets)] == [{"counter": n} for n in expected]
    else:
        assert [t.observations()["sample"]["total"] for t in reversed(tickets)] == (
            [7, 7, 5] if case == "previous" else [3, 3, 3]
        )
    assert args["counter"][None] == {"body_write": 2, "previous": 4}.get(case, 3)
    graph.close()


@pytest.mark.parametrize("accumulate", [False, True])
@test_utils.test(arch=[ti.vulkan], offline_cache=False, debug=False)
def test_unexported_reduction_chain_stays_live_with_optional_sibling(monkeypatch, accumulate):
    class Pending:
        def done(self):
            return False

        def wait(self):
            pytest.fail("the complete chain can run on the second frame")

    @ti.kernel
    def add(total: S, score: S):
        score[None] += total[None]

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    builder = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    counter, limit, predicate, result = (
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        for name in ("counter", "limit", "predicate", "result")
    )
    total, score, display = (builder.private_ndarray(k, ti.i32, ()) for k in ("total", "score", "display"))
    builder.dispatch(initialize, x, counter)
    condition, body = builder.create_sequential(), builder.create_sequential()
    condition.dispatch(evaluate, counter, limit, predicate)
    body.dispatch(advance, x, counter)
    builder.while_loop(condition, body, predicate=predicate, counter=counter, max_iterations=4,
                       control_inputs=(counter, limit), carried_state=(x, counter), name="produce")
    builder.dispatch(measure, x, total)
    builder.dispatch(add if accumulate else squared, total, score)
    builder.dispatch(measure, x, display)
    builder.dispatch(consume_both, counter, x, score, result)
    builder.observe(display, result, name="summary")
    graph = builder.compile()
    assert graph._slot_local_probes == (not accumulate)
    assert not graph._optional_snapshot_workspace
    args = {k: ti.ndarray(ti.i32, shape=()) for k in ("counter", "limit", "predicate", "result")}
    args["x"] = ti.ndarray(ti.i32, shape=2)
    bound = graph.bind(args)
    instance = graph._instance
    if accumulate:
        instance._fixed_runtime_args["score"].fill(0)
    held = []
    running = 0
    for i, limit_value in enumerate((1, 4, 0, 7, 2)):
        args["limit"].fill(limit_value)
        depth = min(limit_value, 4)
        total_value = depth + 1
        running += total_value
        want = 11 * depth + (running if accumulate else total_value ** 2)
        if i == 1 and not accumulate:
            original = instance._exclusive_internal_completion
            instance._exclusive_internal_completion = Pending()
        ticket = graph.submit(bound if i % 2 else args, observations=i < 2)
        ticket.wait()
        assert args["result"][None] == want and args["x"][0] == -1
        if i < 2:
            held.append((ticket, dict(display=total_value, result=want)))
        else:
            assert sum(s.get("snapshot_producer_skips", 0) for s in graph._graph_stats) == 1
    for ticket, expected in reversed(held):
        assert ticket.observations() == {"summary": expected}
    memory = graph.execution_stats().memory
    assert memory.workspace_lane_acquisitions == (5 if accumulate else 1)
    assert memory.observation_host_readback_bytes == 16
    if not accumulate:
        instance._exclusive_internal_completion = original
    graph.close()


@pytest.mark.parametrize("case", ["middle", "ends", "all", "previous", "alias", "increment", "partial", "effect", "opaque"])
@test_utils.test(arch=[ti.vulkan, ti.cuda], offline_cache=False, debug=False)
def test_repeated_private_reductions_preserve_each_reader(monkeypatch, case):
    from dataclasses import replace
    from taichi_forge.graph import _graph

    @ti.kernel
    def maybe(value: S, total: S):
        if value[None] > 0:
            total[None] = value[None] ** 2

    @ti.kernel
    def increment(value: S, total: S):
        total[None] += value[None]

    @ti.kernel
    def external(value: S, total: S, saved: S):
        total[None] = value[None] ** 2
        saved[None] += 1

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    builder = ti.graph.GraphBuilder()
    args = {}

    def port(name, shape=()):
        args[name] = ti.ndarray(ti.i32, shape=shape)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=len(shape))

    x, counter, limit, predicate = port("x", (2,)), port("counter"), port("limit"), port("predicate")
    total = builder.private_ndarray("total", ti.i32, ())
    builder.dispatch(initialize, x, counter)
    condition, body = builder.create_sequential(), builder.create_sequential()
    condition.dispatch(evaluate, counter, limit, predicate)
    body.dispatch(advance, x, counter)
    builder.while_loop(condition, body, predicate=predicate, counter=counter, max_iterations=4,
                       control_inputs=(counter, limit), carried_state=(x, counter), name="produce")
    if case == "previous":
        builder.observe(total, name="previous")
    builder.dispatch(measure, x, total)
    builder.observe(total, name="first")
    if case != "ends":
        builder.dispatch(squared, total, port("first_square"))
    if case == "effect":
        builder.dispatch(external, counter, total, port("effects"))
        args["effects"].fill(0)
    elif case == "alias":
        builder.dispatch(squared, total, total)
    else:
        op = {"partial": maybe, "increment": increment}.get(case, squared)
        builder.dispatch(op, counter, total)
    builder.observe(total, name="middle")
    if case in ("ends", "all"):
        builder.dispatch(squared, total, port("middle_square"))
    builder.dispatch(stage, counter, x)
    builder.dispatch(measure, x, total)
    builder.observe(total, name="last")
    if case != "ends":
        builder.dispatch(consume_both, counter, x, total, port("result"))
    with monkeypatch.context() as patch:
        if case == "opaque":
            effects = _graph._snapshot_dispatch_effects

            def unknown(node):
                return tuple(replace(ir, opaque=True) if any(e.resource == "total" for e in ir.effects) else ir
                             for ir in effects(node))

            patch.setattr(_snapshot_replay, "_snapshot_dispatch_effects", unknown)
        graph = builder.compile()
    can_rotate = ti.lang.impl.current_cfg().arch == ti.vulkan or graph._instance._executable._probe_region is not None
    assert graph._slot_local_probes == (can_rotate and case in ("ends", "middle", "all"))
    assert not graph._optional_snapshot_workspace
    graph._instance._fixed_runtime_args["total"].fill(9)
    bound = graph.bind(args)
    previous = 9
    held = []
    for i, n in enumerate((2, 0, 7, 1, 3, 0)):
        args["limit"].fill(n)
        depth = min(n, 4)
        first, last = depth + 1, 2 * depth + 1
        middle = {"partial": depth ** 2 if depth else first, "increment": first + depth,
                  "alias": first ** 2}.get(case, depth ** 2)
        capture = i in (0, 1, 4)
        ticket = graph.submit(bound if i % 2 else args, observations=capture)
        ticket.wait()
        if case != "ends":
            assert args["first_square"][None] == first ** 2
            assert args["result"][None] == 11 * depth + last and args["x"][0] == -1
        if case in ("ends", "all"):
            assert args["middle_square"][None] == middle ** 2
        if case == "effect":
            assert args["effects"][None] == i + 1
        # A pure segment disappears as a whole, while a mixed segment
        # keeps its mandatory commands in a shorter payload.
        skipped = graph._instance._executable.last_skipped
        skips = sum(node.dispatch_count - (payload.dispatch_count if payload else 0)
                    for node, payload in dict(skipped).items())
        assert skips == (0 if capture else {"middle": 1, "ends": 2, "previous": 1}.get(case, 0))
        if not capture and case == "ends":
            assert any(payload is None for payload in skipped.values())
            assert any(payload is not None for payload in skipped.values())
        if capture:
            expected = dict(first=dict(total=first), middle=dict(total=middle), last=dict(total=last))
            if case == "previous":
                expected["previous"] = dict(total=previous)
            held.append((ticket, expected))
        previous = last
    graph.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("kind", ["if", "switch"])
@pytest.mark.parametrize("use", ["read", "condition_write", "arm_write", "opaque", "previous"])
@test_utils.test(arch=ti.vulkan, offline_cache=False, debug=False)
def test_branch_condition_keeps_only_fresh_readonly_scalars_on_observation_slots(monkeypatch, kind, use):
    from taichi_forge.graph import _graph

    @ti.kernel
    def decide(total: S, flag: S, change: ti.template()):
        if ti.static(change):
            total[None] += 1
        flag[None] = total[None] % 2

    @ti.kernel
    def adjust(x: V, delta: ti.template()):
        for i in x:
            x[i] += delta

    @ti.kernel
    def write(x: V, total: S):
        for i in x:
            x[i] += 1
            if i == 0:
                total[None] += 1

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    b = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    flag = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "flag", ti.i32, ndim=0)
    total = b.private_ndarray("total", ti.i32, ())
    if use != "previous":
        b.dispatch(measure, x, total)
    b.observe(total, name="before")
    cond, yes, no = [b.create_sequential() for _ in range(3)]
    cond.dispatch(decide, total, flag, template_args={"change": use == "condition_write"})
    if use == "arm_write":
        yes.dispatch(write, x, total)
    else:
        yes.dispatch(adjust, x, template_args={"delta": 1})
    yes.dispatch(adjust, x, template_args={"delta": 2})
    no.dispatch(adjust, x, template_args={"delta": -1})
    if kind == "if":
        b.if_then_else(cond, yes, predicate=flag, control_inputs=(total,), else_region=no)
    else:
        b.switch(cond, (no, yes), selector=flag, control_inputs=(total,))
    if use == "previous":
        b.dispatch(measure, x, total)
    b.observe(total, flag, name="after")
    with monkeypatch.context() as patch:
        if use == "opaque":
            original = _graph._snapshot_dispatch_effects

            def missing(node):
                if "flag" in node.recording_runtime_arg_names:
                    return _graph._recording_dispatch_ir_nodes(node, node.dispatch_count)
                return original(node)

            patch.setattr(_snapshot_replay, "_snapshot_dispatch_effects", missing)
        graph = b.compile()
    assert graph._slot_local_probes == (use == "read")
    assert not graph._optional_snapshot_workspace
    if use == "read":
        assert set(graph._spec._probe_bindings) == {"total"}
    args = dict(x=ti.ndarray(ti.i32, shape=5), flag=ti.ndarray(ti.i32, shape=()))
    bound = graph.bind(args)
    graph._instance._fixed_runtime_args["total"].fill(2)
    args["x"].fill(7)
    value, previous = 7, 2
    tickets = []
    for step in range(13):
        before = previous if use == "previous" else 5 * value
        after = before + int(use == "condition_write")
        flag_value = after % 2
        value += 3 if flag_value else -1
        after += int(use == "arm_write" and flag_value)
        previous = 5 * value if use == "previous" else after
        mode = "exact_and_latest" if step < 9 else False
        ticket = graph.submit(bound if step % 2 else args, observations=mode)
        if mode:
            tickets.append((ticket, dict(before=dict(total=before), after=dict(total=previous, flag=flag_value))))
    ticket.wait()
    assert args["x"].to_numpy().tolist() == [value] * 5
    sample = graph.poll_observations()
    assert sample.sequence == tickets[-1][0].sequence and sample.values == tickets[-1][1]
    for exact, expected in reversed(tickets):
        assert exact.observations() == expected
    assert graph.execution_stats().memory.observation_host_readback_bytes == 9 * 12
    for slot in graph._instance._observation_arena._slots:
        if "probe" in slot:
            assert slot["probe_bytes"] == 4 and set(slot["probe"]) == {"total"}
    graph.close()


@pytest.mark.parametrize("kind", ["if", "switch"])
@pytest.mark.parametrize("access", ["fresh", "previous", "accumulate", "conditional", "arm", "before"])
@test_utils.test(arch=ti.vulkan, offline_cache=False, debug=False)
def test_private_branch_selector_needs_an_unconditional_fresh_decision(kind, access, monkeypatch):
    @ti.kernel
    def classify(active: S, flag: S, mode: ti.template()):
        if ti.static(mode == "previous"):
            # A read hidden in the short-circuit expression must block rotation.
            flag[None] = int(active[None] != 0 and flag[None] == 0)
        elif ti.static(mode == "conditional"):
            if active[None] > 0:
                flag[None] = 1
        elif ti.static(mode == "accumulate"):
            flag[None] = ti.select(active[None] == 0, flag[None], 1)
        else:
            flag[None] = ti.select(active[None] == 0, 0, 1)

    @ti.kernel
    def adjust(value: S, delta: ti.template()):
        value[None] += delta

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    b = ti.graph.GraphBuilder()
    active, value = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, n, ti.i32, ndim=0) for n in ("active", "value")]
    flag = b.private_ndarray("decision", ti.i32, ())
    if access == "before":
        b.observe(flag, name="old")
    cond, yes, no = [b.create_sequential() for _ in range(3)]
    cond.dispatch(classify, active, flag, template_args={"mode": access})
    yes.dispatch(adjust, value, template_args={"delta": 1})
    if access == "arm":
        yes.dispatch(adjust, flag, template_args={"delta": -1})
    no.dispatch(adjust, value, template_args={"delta": -1})
    if kind == "if":
        b.if_then_else(cond, yes, predicate=flag, else_region=no)
    else:
        b.switch(cond, [no, yes], selector=flag)
    b.observe(flag, value, name="after")
    graph = b.compile()
    assert graph._slot_local_probes == (access == "fresh")
    assert not graph._optional_snapshot_workspace
    graph._instance._fixed_runtime_args["decision"].fill(0)
    result = ti.ndarray(ti.i32, shape=())
    result.fill(0)
    frames = []
    for current in (0, 1):
        source = ti.ndarray(ti.i32, shape=())
        source.fill(current)
        frames.append(graph.bind(dict(active=source, value=result)))
    old = total = 0
    held = []
    for i, current in enumerate([1, 1, 0, 0, 1] * 5):
        if access == "previous":
            choice = current * (1 - old)
        elif access in ("accumulate", "conditional"):
            choice = max(current, old)
        else:
            choice = current
        total += 1 if choice else -1
        new = 0 if access == "arm" else choice
        capture = i % 4 != 3
        ticket = graph.submit(frames[current], observations="exact_and_latest" if capture else False)
        if capture:
            record = dict(after=dict(decision=new, value=total))
            if access == "before":
                record["old"] = dict(decision=old)
            held.append((ticket, record))
        old = new
    ticket.wait()
    assert result[None] == total
    assert graph.poll_observations().values == held[-1][1]
    graph.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("source", ["raw", "derived", "save_last", "body_write", "opaque_body"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_repeated_loop_input_keeps_only_the_consumed_definition(monkeypatch, source):
    from dataclasses import replace
    from taichi_forge.graph import _graph

    @ti.kernel
    def update(x: V, counter: S, total: S):
        x[0] += 1
        counter[None] += 1
        total[None] -= 1

    b = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    counter, predicate, result = (ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
                                  for name in ("counter", "predicate", "result"))
    total, score = (b.private_ndarray(k, ti.i32, ()) for k in ("total", "score"))

    def snapshot(name):
        b.dispatch(measure, x, total)
        b.dispatch(squared, total, score)
        b.observe(score, name=name)

    snapshot("before")
    check, body = b.create_sequential(), b.create_sequential()
    limit = score if source == "derived" else total
    check.dispatch(evaluate, counter, limit, predicate)
    if source == "body_write":
        body.dispatch(update, x, counter, total)
    else:
        body.dispatch(advance, x, counter)
    b.while_loop(check, body, predicate=predicate, counter=counter, max_iterations=5,
                 control_inputs=(counter, limit), carried_state=(counter, x))
    snapshot("after")
    if source == "save_last":
        b.dispatch(consume_both, counter, x, score, result)
    else:
        b.dispatch(consume, counter, x, result)

    with monkeypatch.context() as patch:
        if source == "opaque_body":
            effects = _graph._snapshot_dispatch_effects

            def obscure_body(node):
                commands = effects(node)
                if {"x", "predicate"} <= node.recording_runtime_arg_names:
                    return tuple(replace(ir, opaque=True) for ir in commands)
                return commands

            patch.setattr(_snapshot_replay, "_snapshot_dispatch_effects", obscure_body)
        g = b.compile()
    args = {k: ti.ndarray(ti.i32, shape=()) for k in ("counter", "predicate", "result")}
    args["x"] = ti.ndarray(ti.i32, shape=2)
    bound = g.bind(args)
    held = []
    for i, value in enumerate((1, 0, 1, 3, 2, 0)):
        args["x"].fill(value)
        args["counter"].fill(0)
        capture = i in (0, 3, 5)
        t = g.submit(bound if i % 2 else args, observations=capture)
        t.wait()
        raw = 2 * value
        visits = min(5, {"body_write": value, "derived": raw ** 2}.get(source, raw))
        final = (raw + visits) ** 2
        assert args["counter"][None] == visits and args["x"][0] == -1
        assert args["result"][None] == value + 11 * visits + (final if source == "save_last" else 0)
        if capture:
            held.append((t, dict(before=dict(score=raw ** 2), after=dict(score=final))))
        else:
            skipped = dict(g._instance._executable.last_skipped)
            omitted = sum(n.dispatch_count - (p.dispatch_count if p else 0) for n, p in skipped.items())
            assert omitted == {"raw": 3, "save_last": 1}.get(source, 2)
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("reader", ["none", "first", "both"])
@test_utils.test(arch=[ti.vulkan, ti.cuda], offline_cache=False, debug=False)
def test_fixed_snapshot_parameters_survive_control_and_slot_reuse(monkeypatch, reader):
    @ti.kernel
    def offset(x: V, total: S, shift: ti.i32):
        total[None] = shift
        for i in x:
            total[None] += x[i]

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    builder = ti.graph.GraphBuilder()
    args = {}

    def port(name, shape=()):
        args[name] = ti.ndarray(ti.i32, shape=shape)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=len(shape))

    x, counter, limit, predicate = port("x", (2,)), port("counter"), port("limit"), port("predicate")
    total = builder.private_ndarray("total", ti.i32, ())
    shift = builder.private_scalar("shift", ti.i32, -7)
    builder.dispatch(initialize, x, counter)
    condition, body = builder.create_sequential(), builder.create_sequential()
    condition.dispatch(evaluate, counter, limit, predicate)
    body.dispatch(advance, x, counter)
    builder.while_loop(condition, body, predicate=predicate, counter=counter, max_iterations=4,
                       control_inputs=(counter, limit), carried_state=(x, counter), name="solve")
    builder.dispatch(offset, x, total, shift)
    builder.observe(total, counter, name="first")
    if reader != "none":
        builder.dispatch(squared, total, port("score"))
    builder.dispatch(stage, counter, x)
    builder.dispatch(offset, x, total, shift)
    builder.observe(total, counter, name="last")
    if reader == "both":
        builder.dispatch(consume_both, counter, x, total, port("result"))
    else:
        builder.dispatch(consume, counter, x, port("result"))
    g = builder.compile()
    assert g._optional_snapshot_workspace == (reader == "none")
    assert set(g._spec._probe_bindings) == {"total"}
    bound = g.bind(args)
    held = []
    for i, n in enumerate((0, 3, 8, 2, 1, 5, 0, 4, 2, 8)):
        args["limit"].fill(n)
        depth = min(n, 4)
        first, last = depth - 6, 2 * depth - 6
        capture = i not in (1, 2, 6, 7)
        ticket = g.submit(args if i % 2 else bound, observations=capture)
        skipped = dict(g._instance._executable.last_skipped)
        count = sum(node.dispatch_count - (payload.dispatch_count if payload else 0)
                    for node, payload in skipped.items())
        assert count == (0 if capture else {"none": 2, "first": 1, "both": 0}[reader])
        if capture:
            held.append((ticket, dict(first=dict(total=first, counter=depth), last=dict(total=last, counter=depth))))
        ticket.wait()
        assert args["result"][None] == 11 * depth + (last if reader == "both" else 0)
        assert args["x"][0] == -1
        if reader != "none":
            assert args["score"][None] == first ** 2
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("kind", ["if", "switch", "ordered"])
@pytest.mark.parametrize("use", ["read", "write", "unknown", "previous", "both", "once", "segmented",
                                 "decision", "condition_write", "condition_unknown",
                                 "carry", "carry_shared", "carry_write", "carry_unknown"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_branch_arm_keeps_its_own_snapshot_version(monkeypatch, kind, use):
    from taichi_forge.graph import _graph

    @ti.kernel
    def choose(choice: S, flag: S):
        flag[None] = choice[None]

    @ti.kernel
    def choose_shared(choice: S, total: S, flag: S, write: ti.template()):
        if ti.static(write):
            total[None] += 1
        flag[None] = (choice[None] + total[None]) % 2

    @ti.kernel
    def advance_shared(y: V, counter: S, total: S, write: ti.template()):
        if ti.static(write):
            total[None] += 2
        y[0] += 1 + int(total[None] < 0)
        counter[None] += 1

    @ti.kernel
    def save(total: S, result: S):
        result[None] = total[None]

    @ti.kernel
    def other(total: S, result: S, write: ti.template()):
        if ti.static(write):
            total[None] += 5
        result[None] = -total[None]

    @ti.kernel
    def bump(x: V):
        for i in x:
            x[i] += 1

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    b = ti.graph.GraphBuilder()
    args = {}

    def port(name, shape=()):
        args[name] = ti.ndarray(ti.i32, shape=shape)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=len(shape))

    x, y = port("x", (3,)), port("y", (3,))
    flag, choice, result = port("flag"), port("choice"), port("result")
    total = b.private_ndarray("total", ti.i32, ())
    if use == "previous":
        b.observe(total, name="old")
    carried = use.startswith("carry")
    writes = use in ("write", "carry_write")
    b.dispatch(bump, x)
    if not carried:
        b.dispatch(measure, x, total)
        b.observe(total, name="first")
    cond, yes, no = (b.create_sequential() for _ in range(3))
    shared = use in ("decision", "condition_write", "condition_unknown", "carry_shared")
    if kind == "ordered":
        counter, limit, pred = port("counter"), port("limit"), port("pred")
        loop, body = b.create_sequential(), b.create_sequential()
        loop.dispatch(evaluate, counter, limit, pred)
        if shared:
            body.dispatch(advance_shared, y, counter, total, template_args=dict(write=use == "condition_write"))
        else:
            body.dispatch(advance, y, counter)
        cond.while_loop(loop, body, predicate=pred, counter=counter, max_iterations=2,
                        control_inputs=(counter, limit), carried_state=(y, counter))
    if shared:
        cond.dispatch(choose_shared, choice, total, flag,
                      template_args=dict(write=kind != "ordered" and use == "condition_write"))
    else:
        cond.dispatch(choose, choice, flag)
    yes.dispatch(save, total, result)
    no.dispatch(other, total, result, template_args=dict(write=writes))
    if kind == "if":
        b.if_then_else(cond, yes, predicate=flag, else_region=no)
    else:
        b.switch(cond, [yes], selector=flag, default_region=no)
    if carried:
        b.dispatch(measure, x, total)
        b.observe(total, name="first")
    b.dispatch(bump, y)
    if use != "once":
        b.dispatch(measure, x, total)
    b.observe(total, name="last")
    if use == "both":
        b.dispatch(save, total, port("saved"))

    with monkeypatch.context() as patch:
        if use == "segmented":
            patch.setattr(_snapshot_replay, "_vulkan_choice_recording", lambda spec: None)
        if use in ("unknown", "condition_unknown", "carry_unknown"):
            original = _graph._snapshot_dispatch_effects
            missing_name = "choice" if use == "condition_unknown" else "result"

            def missing(node):
                if missing_name in node.recording_runtime_arg_names:
                    return _graph._recording_dispatch_ir_nodes(node, node.dispatch_count)
                return original(node)

            patch.setattr(_snapshot_replay, "_snapshot_dispatch_effects", missing)
        g = b.compile()
    rotate = ti.lang.impl.current_cfg().arch == ti.vulkan and use in ("read", "both", "decision", "once")
    assert g._slot_local_probes == g._reuse_idle_probes == rotate
    assert not g._optional_snapshot_workspace

    class Busy:
        def done(self):
            return False

        def wait(self):
            raise AssertionError("a read-only arm must follow this step's independent counter")

    previous = 23
    g._instance._fixed_runtime_args["total"].fill(previous)
    args["x"].fill(0)
    args["y"].fill(0)
    bound = g.bind(args)
    held = []
    value = 0
    for i in range(11):
        take = i % 3 != 2
        alias = i in (1, 2, 4, 7, 9)
        args["choice"].fill(int(take if kind == "if" else not take))
        depth = 0
        if kind == "ordered":
            args["counter"].fill(0)
            args["limit"].fill(i % 4)
            depth = min(2, i % 4)
        capture = i in (0, 3, 5, 8, 10)
        t = g.submit(dict(args, y=args["x"]) if alias else bound, observations=capture)
        t.wait()
        if rotate and i == 0:
            # Keep the original fence busy across idle, exact, slot reuse
            # and a change between aliased and independent public inputs.
            original = g._instance._exclusive_internal_completion
            g._instance._exclusive_internal_completion = Busy()
        first = value + 3
        value = first + (3 + depth if alias else 0)
        if carried and alias:
            first += depth
        current = previous if carried else first
        if use == "condition_write":
            current += 2 * depth if kind == "ordered" else 1
        if shared and current % 2:
            take = not take
        assert args["result"][None] == (current if take else -current - 5 * writes)
        if kind == "ordered":
            assert args["counter"][None] == depth
        if use == "both":
            assert args["saved"][None] == value
        if capture:
            record = dict(first=dict(total=first), last=dict(total=first if use == "once" else value))
            if use == "previous":
                record["old"] = dict(total=previous)
            held.append((t, record))
        else:
            skips = g._instance._executable.last_skipped
            omitted = sum(n.dispatch_count - (p.dispatch_count if p else 0) for n, p in dict(skips).items())
            assert omitted == int(use in ("read", "decision", "segmented", "carry", "carry_shared"))
            if carried:
                assert g._instance._fixed_runtime_args["total"][None] == value
                assert "total" not in g._spec._fresh_snapshot_outputs
        previous = value
    if rotate:
        assert g.execution_stats().memory.workspace_lane_acquisitions == 1
        assert g._instance._fixed_runtime_args["total"][None] == 3
        g._instance._exclusive_internal_completion = original
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("use", ["ordered", "exclusive", "late", "explicit", "raise", "many"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_mixed_snapshot_workspace_keeps_the_last_exclusive_fence(monkeypatch, loop, use):
    @ti.kernel
    def integrate(x: V, step: S, history: V):
        if step[None] == 0:
            history[0] = 0
        history[0] += x[0] + 1
        history[1] = step[None]
        step[None] += 1

    class Pending:
        waits = 0

        def done(self):
            return bool(self.waits)

        def wait(self):
            self.waits += 1

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")
    b = ti.graph.GraphBuilder()
    args = {}

    def port(name, shape=()):
        args[name] = ti.ndarray(ti.i32, shape=shape)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=len(shape))

    x, counter, step, result = port("x", (2,)), port("counter"), port("step"), port("result")
    history = b.private_ndarray("history", ti.i32, 2, exclusive_submission=use == "exclusive")
    total = b.private_ndarray("total", ti.i32, ())
    score = b.private_ndarray("score", ti.i32, ())
    b.dispatch(initialize, x, counter)
    if loop:
        limit, pred = port("limit"), port("predicate")
        cond, body = b.create_sequential(), b.create_sequential()
        cond.dispatch(evaluate, counter, limit, pred)
        body.dispatch(advance, x, counter)
        b.while_loop(cond, body, predicate=pred, counter=counter, max_iterations=3,
                     control_inputs=(counter, limit), carried_state=(x, counter))
    b.dispatch(integrate, x, step, history)
    b.dispatch(measure, history, total)
    b.dispatch(squared, total, score)
    b.observe(score, step, name="display")
    if use == "late":
        b.dispatch(consume_both, counter, x, total, result)
    else:
        b.dispatch(consume, counter, x, result)
    # Keep a mandatory update of the ordered history after the display.
    b.dispatch(stage, counter, history)
    g = b.compile(workspace_lanes=2 if use == "many" else 1,
                  workspace_saturation="raise" if use == "raise" else "wait")
    assert g._optional_snapshot_workspace == (use in ("ordered", "explicit"))
    assert not g._reuse_idle_probes and not g._slot_local_probes
    bound = g.bind(args)
    args["step"].fill(0)
    if loop:
        args["limit"].fill(0)
    held = g.submit(bound)
    held.wait()
    instance = g._instance
    fence = instance._exclusive_internal_completion = Pending()
    assert g.request_observation()
    if use == "raise":
        with pytest.raises(RuntimeError, match="lanes are occupied"):
            g.submit(bound, observations=False)
        assert args["step"][None] == 1 and not fence.waits
    if use == "ordered":
        with pytest.raises(RuntimeError, match="Missing graph runtime arguments"):
            g.submit({}, observations="requested")
        assert args["step"][None] == 1 and instance._exclusive_internal_completion is fence
    if use == "raise":
        instance._exclusive_internal_completion = None
    accumulated = 1
    for i, limit_value in enumerate((4, 0, 2, 1), 1):
        if loop:
            args["limit"].fill(limit_value)
        depth = min(3, limit_value) if loop else 0
        accumulated += 1 + depth
        t = g.submit(bound if i % 2 else args, observations="requested",
                     workspace_lane=0 if use in ("explicit", "many") else None)
        t.wait()
        assert args["result"][None] == depth * 11 + (accumulated + i if use == "late" else 0)
        assert g.latest_observation_stats()["request_pending"]
        if use == "ordered":
            assert instance._exclusive_internal_completion is fence and not fence.waits
    assert g.execution_stats().memory.workspace_lane_acquisitions == (1 if use == "ordered" else 5)
    assert fence.waits == int(use not in ("ordered", "raise"))
    assert held.observations()["display"] == dict(score=1, step=1)
    # Private history is per instance. Keep the final reader on the
    # same lane as all prior steps when multiple lanes were configured.
    g.submit(bound, observations="requested", workspace_lane=0 if use == "many" else None).wait()
    assert g.poll_observations().values["display"] == dict(score=(accumulated + depth + 6) ** 2, step=6)
    assert fence.waits == int(use != "raise")
    g.close()


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("use", ["carry", "reader", "partial", "ordered", "silent"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_carried_scalar_keeps_the_next_steps_input(monkeypatch, loop, use):
    @ti.kernel
    def resume(total: S, x: V, counter: S, seen: S):
        seen[None] = total[None]
        x[0] = total[None] + 1
        x[1] = 1
        counter[None] = 0

    @ti.kernel
    def mark(other: V, counter: S):
        other[1] = counter[None] + 5

    @ti.kernel
    def reset_or_keep(x: V, total: S):
        if x[1] > 1:
            total[None] = x[0] + x[1]

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    b = ti.graph.GraphBuilder()
    data = {}

    def port(name, shape=()):
        data[name] = ti.ndarray(ti.i32, shape=shape)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=len(shape))

    x, other, counter = port("x", (2,)), port("other", (2,)), port("counter")
    total = b.private_ndarray("total", ti.i32, (), exclusive_submission=use != "ordered")
    score = b.private_ndarray("score", ti.i32, ())
    b.dispatch(resume, total, x, counter, port("seen"))
    if loop:
        limit, pred = port("limit"), port("predicate")
        cond, body = b.create_sequential(), b.create_sequential()
        cond.dispatch(evaluate, counter, limit, pred)
        body.dispatch(advance, x, counter)
        b.while_loop(cond, body, predicate=pred, counter=counter, max_iterations=3,
                     control_inputs=(counter, limit), carried_state=(x, counter))
    b.dispatch(measure, x, total)
    b.dispatch(squared, total, score)
    b.observe(score, name="display")
    if use == "reader":
        b.dispatch(squared, total, port("saved"))
    b.dispatch(mark, other, counter)
    b.dispatch(reset_or_keep if use == "partial" else measure, x, total)
    if use != "silent":
        b.observe(total, name="end")
    b.dispatch(clear, x, port("cleaned"))
    g = b.compile()
    assert not g._slot_local_probes and not g._reuse_idle_probes
    assert "total" not in g._spec._fresh_snapshot_outputs
    assert g._optional_snapshot_workspace == (use == "ordered")
    current = g._instance._fixed_runtime_args["total"]
    current.fill(7)
    previous = 7
    bound = g.bind(data)
    held = []
    for i in range(13):
        alias = i % 3 != 0
        capture = i in (0, 3, 8, 12)
        if loop:
            data["limit"].fill(i % 5)
        depth = min(3, i % 5) if loop else 0
        if i == 3:
            assert g.request_observation()
            with pytest.raises(RuntimeError, match="Missing graph runtime arguments"):
                g.submit({}, observations="requested")
            assert g.latest_observation_stats()["request_pending"] and current[None] == previous
        t = g.submit(dict(data, other=data["x"]) if alias else bound,
                     observations="requested" if i == 3 else capture)
        t.wait()
        first = previous + 2 + depth
        assert data["seen"][None] == previous and data["x"][1] == -3
        assert data["cleaned"][None] == 1 + (4 + depth) * alias
        if use == "reader":
            assert data["saved"][None] == first ** 2
        previous = first + (4 + depth) * alias
        assert current[None] == previous
        expected = dict(display=dict(score=first ** 2))
        if use != "silent":
            expected["end"] = dict(total=previous)
        if i == 3:
            assert g.poll_observations().values == expected
        elif capture:
            held.append((t, expected))
        else:
            omitted = sum(s.get("snapshot_producer_skips", 0) for s in g._graph_stats if isinstance(s, dict))
            assert omitted == (1 if use in ("reader", "partial") else 2)
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected
