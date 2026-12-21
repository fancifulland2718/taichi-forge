"""Only fresh, unobservable Graph-private reductions may disappear."""

import pytest

import taichi_forge as ti
from tests import test_utils


VECTOR = ti.types.ndarray(ti.i32, ndim=1)
SCALAR = ti.types.ndarray(ti.i32, ndim=0)


@ti.kernel
def _reset_sum(x: VECTOR, total: SCALAR):
    total[None] = 0
    for i in x:
        total[None] += x[i]


@ti.kernel
def _accumulate(x: VECTOR, total: SCALAR):
    for i in x:
        total[None] += x[i]


@ti.kernel
def _conditional(x: VECTOR, total: SCALAR):
    if x[0] < 0:
        total[None] = 0
    for i in x:
        total[None] += x[i]


@ti.kernel
def _mixed(x: VECTOR, total: SCALAR):
    total[None] = 0
    for i in x:
        total[None] += x[i]
        x[i] += 1


@ti.kernel
def _read(total: SCALAR, result: SCALAR):
    result[None] = total[None]


@ti.kernel
def _increment(x: VECTOR):
    for i in x:
        x[i] += 1


def _build(kernel, *, public=False, reader=False, previous=False, capacity=1, saturation="wait"):
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    args = {"x": ti.ndarray(ti.i32, shape=capacity)}
    if public:
        total = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "total", ti.i32, ndim=0)
        args["total"] = ti.ndarray(ti.i32, shape=())
    else:
        total = builder.private_ndarray("total", ti.i32, ())
    # The first observation may expose the previous invocation's last store.
    if previous:
        builder.dispatch(_increment, x)
        builder.observe(total, name="previous")
    builder.dispatch(kernel, x, total)
    builder.dispatch(_increment, x)
    builder.observe(total, name="current")
    if reader:
        result = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "result", ti.i32, ndim=0)
        args["result"] = ti.ndarray(ti.i32, shape=())
        builder.dispatch(_read, total, result)
    return builder.compile(workspace_saturation=saturation), args


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_private_reduction_is_only_executed_on_capture(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")
    graph, args = _build(_reset_sum, capacity=65)
    args["x"].fill(2)
    binding = graph.bind(args)
    exact = graph.submit(binding)
    exact.wait()
    original_fence = graph._instance._exclusive_internal_completion
    assert graph._graph_stats[0]["snapshot_producer_skips"] == 0
    tasks = graph.execution_stats().compiled_task_count
    graph.request_observation()
    graph.submit(binding, observations="requested").wait()
    assert graph._graph_stats[0]["snapshot_producer_skips"] == 1
    report = graph.execution_stats()
    assert report.compiled_task_count == tasks - 3
    assert report.memory.workspace_lane_acquisitions == 1
    assert graph._instance._exclusive_internal_completion is original_fence
    assert exact.observations() == {"current": {"total": 130}}
    graph.submit(args, observations="requested").wait()
    assert graph.poll_observations().values == {"current": {"total": 260}}
    for _ in range(12):
        tail = graph.submit(binding, observations="requested")
    tail.wait()
    assert args["x"][0] == 17
    assert graph.execution_stats().memory.workspace_lane_acquisitions == 2
    assert graph._graph_stats[0]["snapshot_producer_skips"] == 1
    graph.submit(binding, observations="latest").wait()
    assert graph.poll_observations().values == {"current": {"total": 1105}}
    assert graph.execution_stats().memory.observation_arena_waits == 0
    graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_live_private_and_external_effects_survive_idle_steps():
    for kernel, options in (
        (_reset_sum, {"public": True}),
        (_reset_sum, {"reader": True}),
        (_reset_sum, {"previous": True}),
        (_accumulate, {}),
        (_conditional, {}),
        (_mixed, {}),
    ):
        graph, args = _build(kernel, **options)
        args["x"].fill(-1)
        first = graph.submit(args).observations()["current"]["total"]
        args["x"].fill(3)
        graph.submit(args, observations=False).wait()
        assert graph._graph_stats[0].get("snapshot_producer_skips", 0) == 0
        if "total" in args:
            assert args["total"][None] == 3
        if "result" in args:
            assert args["result"][None] == 3
        if kernel is _mixed:
            assert args["x"][0] == 5
        args["x"].fill(7)
        latest = graph.submit(args).observations()
        if options.get("previous"):
            assert latest["previous"]["total"] == 4
        if kernel in (_accumulate, _conditional):
            assert latest["current"]["total"] == first + 3 + 7
        graph.close()


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_idle_probe_does_not_discard_a_real_workspace_dependency():
    @ti.kernel
    def copy(x: VECTOR, workspace: VECTOR):
        for i in x:
            workspace[i] = x[i]

    @ti.kernel
    def restore(workspace: VECTOR, x: VECTOR):
        for i in x:
            x[i] = workspace[i] + 1

    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    total = builder.private_ndarray("total", ti.i32, ())
    scratch = builder.private_ndarray("scratch", ti.i32, 16)
    builder.dispatch(copy, x, scratch)
    builder.dispatch(_reset_sum, x, total)
    builder.observe(total)
    builder.dispatch(restore, scratch, x)
    graph = builder.compile()
    args = {"x": ti.ndarray(ti.i32, shape=16)}
    args["x"].fill(10)
    for _ in range(5):
        ticket = graph.submit(args, observations="requested")
    ticket.wait()
    assert graph._graph_stats[0]["snapshot_producer_skips"] == 1
    assert graph.execution_stats().memory.workspace_lane_acquisitions == 5
    assert args["x"][0] == 15
    assert graph.submit(args).observations()["observation"]["total"] == 240
    graph.close()


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_idle_probe_preserves_explicit_admission_and_prior_completion():
    class Pending:
        def __init__(self):
            self.waits = 0

        def done(self):
            return bool(self.waits)

        def wait(self):
            self.waits += 1

    graph, args = _build(_reset_sum)
    args["x"].fill(9)
    pending = Pending()
    graph._instance._exclusive_internal_completion = pending
    graph.submit(args, observations=False).wait()
    graph.submit(args, observations="requested").wait()
    assert pending.waits == 0
    assert graph._instance._exclusive_internal_completion is pending
    assert graph.submit(args).observations()["current"]["total"] == 11
    assert pending.waits == 1
    graph.submit(args, observations=False, workspace_lane=0).wait()
    assert graph.execution_stats().memory.workspace_lane_acquisitions == 2
    graph.close()

    graph, args = _build(_reset_sum, saturation="raise")
    args["x"].fill(9)
    pending = Pending()
    graph._instance._exclusive_internal_completion = pending
    with pytest.raises(ti.TaichiRuntimeError, match="workspace lanes are occupied"):
        graph.submit(args, observations=False)
    assert args["x"][0] == 9 and pending.waits == 0
    graph._instance._exclusive_internal_completion = None
    graph.close()
