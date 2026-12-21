"""Sampling may omit an external reduction, never the loop or its inputs."""
import pytest

import taichi_forge as ti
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


def build(control_reader=False, *, adaptive=False, current_reader=False):
    builder = ti.graph.GraphBuilder()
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
        builder.while_loop(condition, body, predicate=predicate, counter=counter, max_iterations=4,
                           control_inputs=(counter, limit), carried_state=(x, counter), name=name, masked_execution=adaptive)

    x, counter, limit = port("x", (2,)), port("counter"), port("limit")
    total = builder.private_ndarray("total", ti.i32, ())
    builder.dispatch(initialize, x, counter)
    loop("producer", x, counter, limit)
    builder.dispatch(measure, x, total)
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


@pytest.mark.parametrize("current_reader", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_join_only_when_snapshot_is_absent(monkeypatch, current_reader):
    from taichi_forge.graph._graph import _cuda_structured_control_routes

    if len(_cuda_structured_control_routes()) != 2:
        pytest.skip("Both CUDA routes required")
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")
    graph, args = build(adaptive=True, current_reader=current_reader)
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
        assert args["result"][None] == 11 * depth + (depth + 1 if current_reader else 0)
        assert args["x"][0] == -1
        prefix, loop, reduction, copy, suffix = graph.execution_stats().segments
        assert prefix.last_path == loop.last_path == suffix.last_path
        assert loop.last_path.startswith("cuda_masked_")
        assert copy.last_path == "snapshot_skipped"
        assert reduction.last_path == (loop.last_path if current_reader else "snapshot_skipped")
    assert graph.execution_stats().memory.workspace_lane_acquisitions == (4 if current_reader else 1)
    assert held.observations()["sample"] == dict(total=3, counter=2)
    graph.submit(bound, observations="requested").wait()
    assert graph.poll_observations().values["sample"] == dict(total=2, counter=1)
    assert graph.execution_stats().segments[3].last_path == "asynchronous_snapshot"
    caches = graph._spec.structured_while_roots[0]._trial_masked_caches
    assert caches[True] is not caches[False]
    graph._spec.invalidate_runtime()
    args["limit"].fill(3)
    graph.submit(bound, observations=False).wait()
    assert args["result"][None] == (37 if current_reader else 33)
    assert graph.submit(bound).observations()["sample"] == dict(total=4, counter=3)
    graph.close()
