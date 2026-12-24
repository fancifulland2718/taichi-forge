"""Only fresh, unobservable Graph-private reductions may disappear."""

import pytest

import taichi_forge as ti
from taichi_forge.graph._execution import _instances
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


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_dynamic_prefix_only_skips_the_unconsumed_reduction():
    @ti.kernel
    def publish(raw: ti.i32, count: SCALAR, overflow: SCALAR, x: VECTOR, y: VECTOR):
        count[None] = ti.min(raw, x.shape[0])
        overflow[None] = raw - count[None]
        for i in x:
            x[i] = raw + i
            y[i] = raw - i

    @ti.kernel
    def reduce_prefix(count: SCALAR, values: VECTOR, total: SCALAR):
        total[None] = 0
        for i in values:
            if i < count[None]:
                total[None] += values[i]

    @ti.kernel
    def clear(x: VECTOR, y: VECTOR):
        for i in x:
            x[i] = 0
            y[i] = 0

    builder = ti.graph.GraphBuilder()
    raw = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "raw", ti.i32)
    count, overflow, current = (
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, key, ti.i32, ndim=0) for key in ("count", "overflow", "current")
    )
    x, y = (ti.graph.Arg(ti.graph.ArgKind.NDARRAY, key, ti.i32, ndim=1) for key in ("x", "y"))
    live, probe = (builder.private_ndarray(key, ti.i32, ()) for key in ("live", "probe"))
    builder.dispatch(publish, raw, count, overflow, x, y)
    builder.dispatch(reduce_prefix, count, x, live)
    builder.dispatch(reduce_prefix, count, y, probe)
    builder.observe(live, probe, count, overflow, name="prefix")
    builder.dispatch(_read, live, current)
    builder.dispatch(clear, x, y)
    graph = builder.compile()
    args = {key: ti.ndarray(ti.i32, shape=()) for key in ("count", "overflow", "current")}
    args.update({key: ti.ndarray(ti.i32, shape=65) for key in ("x", "y")})
    for requested, size in ((True, 0), (False, 3), (True, 65), (False, 71), (True, 70), (False, 0), (True, 7)):
        if requested:
            graph.request_observation()
        ticket = graph.submit(dict(args, raw=size), observations="requested")
        ticket.wait()
        n = min(size, 65)
        expected = n * size + n * (n - 1) // 2
        assert graph._graph_stats[0]["snapshot_producer_skips"] == int(not requested)
        assert args["current"][None] == expected
        assert args["count"][None] == n and args["overflow"][None] == size - n
        assert all(not args[k].to_numpy().any() for k in ("x", "y"))
        sample = graph.poll_observations()
        if requested:
            assert sample.sequence == ticket.sequence
            assert sample.values["prefix"] == {
                "live": expected, "probe": n * size - n * (n - 1) // 2, "count": n, "overflow": size - n,
            }
        else:
            assert sample is None
    assert graph.execution_stats().memory.workspace_lane_acquisitions == 7
    graph.close()


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_large_ring_rebinds_one_cache_without_reusing_held_results(monkeypatch):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "7")
    graph, args = _build(_reset_sum, capacity=65)
    args["x"].fill(1)
    bound = graph.bind(args)
    held = [graph.submit(bound) for _ in range(7)]
    held[-1].wait()
    graph.request_observation()
    graph.submit(bound, observations="requested").wait()
    assert graph.execution_stats().memory.workspace_lane_acquisitions == 7
    assert graph.latest_observation_stats()["request_pending"]
    assert held[3].observations()["current"]["total"] == 4 * 65
    graph.submit(bound, observations="requested").wait()
    assert graph.poll_observations().values["current"]["total"] == 9 * 65
    for i in (6, 0, 4, 1, 5, 2):
        assert held[i].observations()["current"]["total"] == (i + 1) * 65
    assert len(graph._instance._backend_executable.capture_caches) == 1
    assert graph.execution_stats().memory.observation_arena_waits == 0
    graph.close()

    graph, args = _build(_reset_sum, reader=True)
    assert graph._instance_debug_info["kind"] == "dispatch_loop"
    args["x"].fill(8)
    graph.submit(args, observations=False).wait()
    assert args["result"][None] == 8
    graph.close()


@pytest.mark.parametrize("state", ["ordered", "reader", "public", "exclusive"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_large_ring_preserves_last_reader_without_packing_idle_steps(monkeypatch, state):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "7")
    b = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    current = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "current", ti.i32, ndim=0)
    data = dict(x=ti.ndarray(ti.i32, shape=5), current=ti.ndarray(ti.i32, shape=()))
    data["x"].fill(0)
    data["current"].fill(-1)
    if state == "public":
        total = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "total", ti.i32, ndim=0)
        data["total"] = ti.ndarray(ti.i32, shape=())
    else:
        total = b.private_ndarray("total", ti.i32, (), exclusive_submission=state == "exclusive")
    b.observe(current, name="entry")
    b.dispatch(_increment, x)
    b.dispatch(_reset_sum, x, total)
    b.observe(total, name="first")
    b.dispatch(_read, total, current)
    b.dispatch(_increment, x)
    b.dispatch(_reset_sum, x, total)
    b.observe(total, current, name="second")
    if state in ("reader", "exclusive"):
        # Another declaration of the same public output must still write.
        out = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "current", ti.i32, ndim=0)
        b.dispatch(_read, total, out)

    g = b.compile()
    bound = g.bind(data)
    assert not g._slot_local_probes and not g._reuse_idle_probes
    assert len(g._spec._idle_tail[0]) == (3 if state in ("reader", "exclusive") else 2)

    def expected(i):
        first = 5 * (2 * i - 1)
        prior = 10 * (i - 1) - (5 if state in ("ordered", "public") else 0)
        return dict(entry=dict(current=prior if i > 1 else -1),
                    first=dict(total=first), second=dict(total=10 * i, current=first))

    executable = g._instance._executable
    packed = ti.lang.impl.current_cfg().arch == ti.vulkan
    assert bool(executable.captures) == packed
    held = []
    for i in range(7):
        held.append(g.submit(bound))
        assert executable.last_capture == (packed and (state == "exclusive" or i < 4))
    held[-1].wait()
    if packed:
        caches = executable.captures[0].slot_caches
        if state == "exclusive":
            assert caches is None
        else:
            assert len(caches) == len(set(map(id, caches.values()))) == 4
    assert g.request_observation()
    with pytest.raises((ValueError, RuntimeError, KeyError), match="current"):
        g.submit({k: v for k, v in data.items() if k != "current"}, observations="requested")
    for i in range(8, 15):
        g.submit(data if i % 2 else bound, observations="requested").wait()
        assert g.latest_observation_stats()["request_pending"]
        assert g._instance._executable.last_idle_tail
        assert sum(s.get("snapshot_producer_skips", 0) for s in g._graph_stats) == int(state == "ordered")
        assert data["current"][None] == expected(i + 1)["entry"]["current"]
        if state == "public":
            assert data["total"][None] == i * 10
    assert held[3].observations() == expected(4)
    g.submit(bound, observations="requested").wait()
    assert g.poll_observations().values == expected(15)
    assert executable.last_capture == packed
    assert not executable.last_idle_tail
    assert not g.latest_observation_stats()["request_pending"]
    assert all(v == 30 for v in data["x"].to_numpy())
    assert g.execution_stats().memory.observation_arena_slots == 7
    g.close()
    for i in (7, 6, 5, 3, 2, 1):
        assert held[i - 1].observations() == expected(i)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_large_ring_redeclared_output_requires_identical_array_contract(monkeypatch):
    from taichi_forge.graph._graph import _same_snapshot_binding

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "7")
    graph, _ = _build(_reset_sum, reader=True)
    scalar = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "result", ti.i32, ndim=0)
    another = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "result", ti.i32, ndim=0)
    assert _same_snapshot_binding(graph._spec, scalar, another)
    for other in (
        another._with_needs_grad(True),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "result", ti.f32, ndim=0),
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "result", ti.i32, ndim=1),
        ti.graph.Arg(ti.graph.ArgKind.SCALAR, "result", ti.i32),
    ):
        assert not _same_snapshot_binding(graph._spec, scalar, other)
    graph.close()


@ti.kernel
def _scale(value: SCALAR, out: SCALAR):
    out[None] = 2 * value[None]


@ti.kernel
def _remember(value: SCALAR, out: SCALAR):
    out[None] = out[None] + value[None]


@pytest.mark.parametrize("reader", ["none", "middle", "last", "previous", "accumulate", "rewrite"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_snapshot_chain_releases_only_proven_input_uses(reader):
    builder = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    current = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "current", ti.i32, ndim=0)
    raw, twice, four = (builder.private_ndarray(name, ti.i32, ()) for name in ("raw", "twice", "four"))
    builder.dispatch(_increment, x)
    if reader == "previous":
        builder.observe(raw, name="previous")
    builder.dispatch(_reset_sum, x, raw)
    if reader == "rewrite":
        builder.dispatch(_reset_sum, x, raw)
    builder.dispatch(_scale, raw, twice)
    builder.dispatch(_remember if reader == "accumulate" else _scale, twice, four)
    builder.observe(four, name="display")
    args = {"x": ti.ndarray(ti.i32, shape=2)}
    if reader in ("middle", "last"):
        builder.dispatch(_read, twice if reader == "middle" else four, current)
        args["current"] = ti.ndarray(ti.i32, shape=())
    graph = builder.compile()
    args["x"].fill(0)
    binding = graph.bind(args)
    first = graph.submit(binding).observations()["display"]["four"]
    for step in range(2, 6):
        graph.submit(binding, observations=False).wait()
        # The rewrite feeds the display. The unused first write stays.
        expected = {"none": 3, "middle": 1, "previous": 2, "rewrite": 3}.get(reader, 0)
        assert graph._graph_stats[0]["snapshot_producer_skips"] == expected
        if "current" in args:
            assert args["current"][None] == step * (4 if reader == "middle" else 8)
    assert graph.execution_stats().memory.workspace_lane_acquisitions == (1 if reader == "none" else 5)
    sample = graph.submit(binding).observations()
    if reader == "previous":
        assert sample["previous"]["raw"] == 10
    if reader == "accumulate":
        assert sample["display"]["four"] == first + 4 * sum(range(2, 7))
    else:
        assert sample["display"]["four"] == 48
    graph.close()


@pytest.mark.parametrize("mandatory_first", [True, False])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_current_reader_preserves_shared_input_validation(mandatory_first):
    builder = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    y = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "y", ti.i32, ndim=0)
    live, sample = (builder.private_ndarray(key, ti.i32, ()) for key in ("live", "sample"))
    for target in ((live, sample) if mandatory_first else (sample, live)):
        builder.dispatch(_reset_sum, x, target)
    builder.observe(live, sample)
    builder.dispatch(_read, live, y)
    graph = builder.compile()
    args = {"x": ti.ndarray(ti.i32, shape=5), "y": ti.ndarray(ti.i32, shape=())}
    args["x"].fill(4)
    graph.submit(args, observations=False).wait()
    assert args["y"][None] == 20
    assert graph._graph_stats[0]["snapshot_producer_skips"] == 1
    args["x"].fill(2)
    assert graph.submit(args).observations()["observation"] == dict(live=10, sample=10)
    graph.close()


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_unshared_public_input_restores_its_private_producer():
    @ti.kernel
    def add(value: SCALAR, extra: SCALAR, out: SCALAR):
        out[None] = value[None] + extra[None]

    builder = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    extra = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "extra", ti.i32, ndim=0)
    raw, total = (builder.private_ndarray(key, ti.i32, ()) for key in ("raw", "total"))
    builder.dispatch(_increment, x)
    builder.dispatch(_reset_sum, x, raw)
    # The only use of extra must still pass through native validation.
    builder.dispatch(add, raw, extra, total)
    builder.observe(total)
    graph = builder.compile()
    args = {"x": ti.ndarray(ti.i32, shape=5), "extra": ti.ndarray(ti.i32, shape=())}
    args["x"].fill(0)
    args["extra"].fill(7)
    graph.submit(args, observations=False).wait()
    assert graph._graph_stats[0]["snapshot_producer_skips"] == 0
    assert graph.execution_stats().memory.workspace_lane_acquisitions == 1
    assert graph.submit(args).observations()["observation"]["total"] == 17
    graph.close()


class _PendingCapture:
    def __init__(self):
        self.waits = 0

    def done(self):
        return bool(self.waits)

    def wait(self):
        self.waits += 1


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_busy_display_uses_its_own_slot_and_recovers_demand(monkeypatch):
    from taichi_forge.graph import _graph

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    graph, args = _build(_reset_sum, capacity=65)
    bound = graph.bind(args)
    args["x"].fill(1)
    if ti.lang.impl.current_cfg().arch == ti.cuda:
        assert not graph._slot_local_probes
        graph.close()
        # Exercise failure recovery for the candidate retained by the MPM benchmark.
        with monkeypatch.context() as patch:
            patch.setattr(_graph, "_prefer_slot_local_probes", lambda executable: True)
            graph, args = _build(_reset_sum, capacity=65)
        bound = graph.bind(args)
        args["x"].fill(1)
    held = graph.submit(bound)
    held.wait()
    instance = graph._instance
    canonical = next(iter(instance._fixed_runtime_args.values()))
    assert canonical[None] == 65
    fence = instance._exclusive_internal_completion = _PendingCapture()
    graph.request_observation()

    def fail_allocation(*args):
        raise MemoryError("probe allocation")

    with monkeypatch.context() as patch:
        patch.setattr(_instances, "_materialize_graph_internal_bindings", fail_allocation)
        with pytest.raises(MemoryError, match="probe allocation"):
            graph.submit(bound, observations="requested")
    assert graph.latest_observation_stats()["request_pending"]
    assert instance._exclusive_internal_completion is fence and not fence.waits
    assert args["x"][0] == 2
    before = graph.execution_stats().memory
    for index in range(2, 14):
        ticket = graph.submit(bound if index % 2 == 0 else args, observations="requested" if index == 2 else "latest")
        ticket.wait()
        sample = graph.poll_observations()
        assert sample.sequence == ticket.sequence
        assert sample.values["current"]["total"] == index * 65
        assert canonical[None] == 65
        assert instance._exclusive_internal_completion is fence and not fence.waits
    memory = graph.execution_stats().memory
    assert memory.workspace_lane_acquisitions == 1
    assert memory.observation_arena_slots == 2
    assert memory.persistent_observation_bytes == before.persistent_observation_bytes + 4
    assert memory.observation_host_readback_bytes == before.observation_host_readback_bytes + 12 * 4
    assert held.observations()["current"]["total"] == 65
    assert graph.submit(bound).observations()["current"]["total"] == 14 * 65
    assert fence.waits == 1 and canonical[None] == 14 * 65
    graph.close()


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_busy_display_retains_nonoptional_storage_and_explicit_lanes():
    for options in ({"previous": True}, {"reader": True}, {}):
        graph, args = _build(_reset_sum, **options)
        args["x"].fill(7)
        fence = graph._instance._exclusive_internal_completion = _PendingCapture()
        ticket = graph.submit(args, observations="latest", workspace_lane=None if options else 0)
        ticket.wait()
        assert graph.poll_observations().values["current"]["total"] == (8 if "previous" in options else 7)
        assert fence.waits == 1
        assert graph.execution_stats().memory.workspace_lane_acquisitions == 1
        graph.close()


@pytest.mark.parametrize("reader", ["display", "first", "last", "accumulate", "previous"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_reused_snapshot_scalar_across_plain_writes(monkeypatch, reader):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    b = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    other = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "other", ti.i32, ndim=1)
    result = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "result", ti.i32, ndim=0)
    total = b.private_ndarray("total", ti.i32, ())
    b.dispatch(_increment, x)
    if reader == "previous":
        b.observe(total, name="previous")
    b.dispatch(_reset_sum, x, total)
    b.observe(total, name="first")
    if reader == "first":
        b.dispatch(_read, total, result)
    b.dispatch(_increment, other)
    b.dispatch(_accumulate if reader == "accumulate" else _reset_sum, x, total)
    b.observe(total, name="last")
    if reader == "last":
        b.dispatch(_read, total, result)
    b.dispatch(_increment, x)
    g = b.compile()
    assert g._optional_snapshot_workspace == (reader == "display")
    g._instance._fixed_runtime_args["total"].fill(11)
    data = dict(x=ti.ndarray(ti.i32, shape=4), other=ti.ndarray(ti.i32, shape=4))
    if reader in ("first", "last"):
        data["result"] = ti.ndarray(ti.i32, shape=())
    data["x"].fill(0)
    data["other"].fill(0)
    previous = 11
    value = 0
    held = []
    for i in range(8):
        # A distinct argument can update the sampled array between counts.
        alias = i % 3 != 0
        args = dict(data, other=data["x"]) if alias else data
        capture = i in (0, 1, 3, 6)
        if i == 2:
            fence = g._instance._exclusive_internal_completion = _PendingCapture()
        ticket = g.submit(g.bind(args) if i % 2 else args, observations=capture)
        ticket.wait()
        first = 4 * (value + 1)
        last = first + 4 * alias + (first if reader == "accumulate" else 0)
        value += 2 + alias
        assert data["x"][0] == value
        if "result" in data:
            assert data["result"][None] == (first if reader == "first" else last)
        if capture:
            expected = dict(first=dict(total=first), last=dict(total=last))
            if reader == "previous":
                expected["previous"] = dict(total=previous)
            held.append((ticket, expected))
        else:
            skips = {"display": 2, "first": 1, "last": 1, "previous": 1}.get(reader, 0)
            assert g._graph_stats[0]["snapshot_producer_skips"] == skips
        if i == 2:
            rotates = reader in ("first", "last")
            assert fence.waits == int(reader != "display" and not rotates)
            slots = g._instance._observation_arena._slots
            assert sum(slot.get("probe_reuses", 0) for slot in slots) == int(rotates)
        previous = last
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("reader", ["display", "first_raw", "last_sum", "both", "validate", "previous", "accumulate"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_repeated_snapshot_inputs_follow_their_own_readers(monkeypatch, reader):
    @ti.kernel
    def combine(left: SCALAR, right: SCALAR, out: SCALAR):
        out[None] = left[None] + right[None]

    @ti.kernel
    def offset(left: SCALAR, right: SCALAR, extra: SCALAR, out: SCALAR):
        out[None] = left[None] + right[None] + extra[None]

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    b = ti.graph.GraphBuilder()
    args = {}

    def port(name, shape=()):
        args[name] = ti.ndarray(ti.i32, shape=shape)
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=len(shape))

    x, y = port("x", (4,)), port("y", (4,))
    left, right, total, scaled = (b.private_ndarray(k, ti.i32, ()) for k in ("left", "right", "total", "scaled"))
    b.dispatch(_increment, x)
    if reader == "previous":
        b.observe(left, name="previous")
    b.dispatch(_reset_sum, x, left)
    b.dispatch(_reset_sum, y, right)
    b.dispatch(combine, left, right, total)
    # Both consumers of left must release it. Only the first definition
    # has this additional, single-definition display dependency.
    b.dispatch(_scale, left, scaled)
    b.observe(total, scaled, name="first")
    if reader in ("first_raw", "both"):
        b.dispatch(_read, left, port("saved"))
    b.dispatch(_increment, y)
    b.dispatch(_accumulate if reader == "accumulate" else _reset_sum, x, left)
    b.dispatch(_reset_sum, y, right)
    if reader == "validate":
        # No mandatory dispatch validates extra. Restore both inputs to
        # this sum without reviving the first pair of counts.
        b.dispatch(offset, left, right, port("extra"), total)
        args["extra"].fill(3)
    else:
        b.dispatch(combine, left, right, total)
    b.observe(total, name="last")
    if reader in ("last_sum", "both"):
        b.dispatch(_read, total, port("sum"))
    g = b.compile()
    g._instance._fixed_runtime_args["left"].fill(19)
    args["x"].fill(0)
    args["y"].fill(10)
    held = []
    x_value, y_value, old = 0, 10, 19
    for i in range(9):
        alias = i in (1, 2, 4, 7)
        data = dict(args, y=args["x"]) if alias else args
        capture = i in (0, 1, 3, 7)
        ticket = g.submit(g.bind(data) if i % 2 else data, observations=capture)
        ticket.wait()
        x_value += 1
        first = 4 * x_value
        initial = first + (first if alias else 4 * y_value)
        if alias:
            x_value += 1
        else:
            y_value += 1
        last = 4 * x_value + (first if reader == "accumulate" else 0)
        final = last + 4 * (x_value if alias else y_value) + 3 * (reader == "validate")
        assert args["x"][0] == x_value and args["y"][0] == y_value
        if "saved" in args:
            assert args["saved"][None] == first
        if "sum" in args:
            assert args["sum"][None] == final
        if capture:
            expected = dict(first=dict(total=initial, scaled=2 * first), last=dict(total=final))
            if reader == "previous":
                expected["previous"] = dict(left=old)
            held.append((ticket, expected))
        else:
            omitted = {"display": 7, "first_raw": 6, "last_sum": 4, "both": 3,
                       "validate": 4, "previous": 6, "accumulate": 5}[reader]
            assert g._graph_stats[0]["snapshot_producer_skips"] == omitted
            if reader == "validate":
                assert g._instance._fixed_runtime_args["total"][None] == final
            if reader == "previous":
                assert g._instance._fixed_runtime_args["left"][None] == last
                assert not g._slot_local_probes and not g._reuse_idle_probes
        old = last
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("reader", ["display", "left", "right", "restore", "old", "partial", "alias", "effect"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_joint_snapshot_reduction_requires_all_outputs(reader):
    @ti.kernel
    def measure(x: VECTOR, left: SCALAR, right: SCALAR):
        left[None] = 0
        right[None] = 0
        for i in x:
            left[None] += x[i]
            right[None] += x[i] ** 2

    @ti.kernel
    def partial(x: VECTOR, left: SCALAR, right: SCALAR):
        left[None] = x[0]
        if x[0] > 2:
            right[None] = x[0]

    @ti.kernel
    def publish(x: VECTOR, left: SCALAR, right: SCALAR, saved: SCALAR):
        left[None] = x[0]
        right[None] = x[0]
        saved[None] += 1

    @ti.kernel
    def add(left: SCALAR, right: SCALAR, out: SCALAR):
        out[None] = left[None] + right[None]

    b = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    ext = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ext", ti.i32, ndim=0)
    left, right, total = (b.private_ndarray(k, ti.i32, ()) for k in ("left", "right", "total"))
    b.dispatch(_increment, x)
    if reader == "old":
        b.observe(right, name="old")
    b.dispatch(measure, x, left, right)
    b.dispatch(add, left, right, total)
    b.observe(total, name="before")
    if reader in ("left", "right"):
        b.dispatch(_read, left if reader == "left" else right, ext)
    b.dispatch(_increment, x)
    if reader == "effect":
        b.dispatch(publish, x, left, right, ext)
    elif reader == "alias":
        b.dispatch(measure, x, left, left)
    else:
        b.dispatch(partial if reader == "partial" else measure, x, left, right)
    b.dispatch(add, left, right, total)
    b.observe(total, name="after")
    if reader == "restore":
        extra = b.private_ndarray("extra", ti.i32, ())
        b.dispatch(add, right, ext, extra)
        b.observe(extra, name="additional")

    g = b.compile()
    args = {"x": ti.ndarray(ti.i32, shape=4)}
    args["x"].fill(0)
    if reader in ("left", "right", "effect", "restore"):
        args["ext"] = ti.ndarray(ti.i32, shape=())
        args["ext"].fill(0)
    g._instance._fixed_runtime_args["right"].fill(7)
    previous = 7
    bound = g.bind(args)
    for i in range(6):
        capture = i in (0, 3, 5)
        ticket = g.submit(bound, observations=capture)
        ticket.wait()
        n = 2 * i + 1
        first_sum, first_square = 4 * n, 4 * n ** 2
        value = n + 1
        c, d = 4 * value, 4 * value ** 2
        if reader == "effect":
            assert args["ext"][None] == i + 1
            c = d = value
        elif reader == "partial":
            c, d = value, value if value > 2 else first_square
        elif reader == "alias":
            c, d = c + d, first_square
        elif reader in ("left", "right"):
            assert args["ext"][None] == (first_sum if reader == "left" else first_square)
        assert args["x"][0] == value
        if capture:
            expected = dict(before=dict(total=first_sum + first_square), after=dict(total=c + d))
            if reader == "old":
                expected["old"] = dict(right=previous)
            if reader == "restore":
                expected["additional"] = dict(extra=d)
            assert ticket.observations() == expected
        else:
            skips = {"display": 4, "left": 3, "right": 3, "restore": 3, "old": 3}.get(reader, 2)
            assert g._graph_stats[0]["snapshot_producer_skips"] == skips
            if reader == "restore":
                assert g._instance._fixed_runtime_args["extra"][None] == d
        previous = d
    g.close()


@pytest.mark.parametrize("case", ["fixed", "public", "reader", "history", "effect", "constant_only"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_fixed_snapshot_parameters_do_not_own_scratch(monkeypatch, case):
    @ti.kernel
    def count(x: VECTOR, total: SCALAR, cutoff: ti.f32):
        total[None] = 0
        for i in x:
            if x[i] > cutoff:
                total[None] += 1

    @ti.kernel
    def update(x: VECTOR, delta: ti.i32):
        for i in x:
            x[i] += delta

    @ti.kernel
    def publish(x: VECTOR, total: SCALAR, factor: ti.i32, side: SCALAR):
        total[None] = x[0] * factor
        side[None] += factor

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    b = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    args = {"x": ti.ndarray(ti.i32, shape=5)}
    args["x"].fill(0)
    delta = b.private_scalar("delta", ti.i32, 2)
    if case == "constant_only":
        total = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "total", ti.i32, ndim=0)
        args["total"] = ti.ndarray(ti.i32, shape=())
    else:
        total = b.private_ndarray("total", ti.i32, ())
    if case == "public":
        high = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "high", ti.f32)
        args["high"] = 6.5
    else:
        high = b.private_scalar("high", ti.f32, 6.5)
    low = b.private_scalar("low", ti.f32, 4.5)
    b.dispatch(update, x, delta)
    if case == "history":
        b.observe(total, name="old")
    b.dispatch(count, x, total, high)
    b.observe(total, name="first")
    if case in ("reader", "effect"):
        side = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "side", ti.i32, ndim=0)
        args["side"] = ti.ndarray(ti.i32, shape=())
        args["side"].fill(0)
        if case == "reader":
            b.dispatch(_read, total, side)
    if case == "effect":
        b.dispatch(publish, x, total, delta, side)
    else:
        b.dispatch(count, x, total, low)
    b.observe(total, name="last")
    g = b.compile()
    if case == "history":
        g._instance._fixed_runtime_args["total"].fill(-1)
    assert set(g._spec._probe_bindings) == (set() if case == "constant_only" else {"total"})
    bound = g.bind(args)
    held = []
    previous = -1
    for i in range(10):
        capture = i % 3 != 1
        data = dict(args, high=20.0) if case == "public" and i % 2 else args
        t = g.submit(data if i % 2 else bound, observations=capture)
        value = 2 * (i + 1)
        first = 5 * int(value > data.get("high", 6.5))
        last = 2 * value if case == "effect" else 5 * int(value > 4.5)
        if capture:
            expected = dict(first=dict(total=first), last=dict(total=last))
            if case == "history":
                expected["old"] = dict(total=previous)
            held.append((t, expected))
        else:
            skipped = {"fixed": 2, "reader": 1, "public": 1, "history": 1}.get(case, 0)
            assert g._graph_stats[0]["snapshot_producer_skips"] == skipped
        if case in ("reader", "effect", "constant_only"):
            t.wait()
            if case == "constant_only":
                assert args["total"][None] == last
            else:
                assert args["side"][None] == (value if case == "effect" else first)
        previous = last
    t.wait()
    assert args["x"][0] == 20
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("slots", [1, 2, 5])
@test_utils.test(arch=ti.cuda, offline_cache=False, debug=False)
def test_cuda_idle_scratch_respects_last_use_and_canonical_captures(monkeypatch, slots):
    from taichi_forge.graph import _graph

    @ti.kernel
    def scale(x: VECTOR, total: SCALAR, factor: ti.i32):
        total[None] = 0
        for i in x:
            total[None] += x[i] * factor

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", str(slots))
    b = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    saved = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "saved", ti.i32, ndim=0)
    total = b.private_ndarray("total", ti.i32, ())
    factor = b.private_scalar("factor", ti.i32, 3)
    b.dispatch(_increment, x)
    b.dispatch(scale, x, total, factor)
    b.observe(total, name="before")
    b.dispatch(_read, total, saved)
    b.dispatch(_increment, x)
    b.dispatch(scale, x, total, factor)
    b.observe(total, name="after")
    g = b.compile()
    assert not g._slot_local_probes
    assert g._reuse_idle_probes == (slots == 2)
    data = dict(x=ti.ndarray(ti.i32, shape=1), saved=ti.ndarray(ti.i32, shape=()))
    data["x"].fill(0)
    bound = g.bind(data)
    held = g.submit(bound)
    held.wait()
    instance = g._instance
    slot = held._observation._slot
    pending = instance._exclusive_internal_completion = _PendingCapture()
    if slots == 2:
        def fail(*args):
            raise MemoryError("idle allocation")

        with monkeypatch.context() as patch:
            patch.setattr(_instances, "_materialize_graph_internal_bindings", fail)
            with pytest.raises(MemoryError, match="idle allocation"):
                g.submit(bound, observations=False)
        assert "probe" not in slot and not pending.waits
        assert data["x"][0] == 2 and instance._exclusive_internal_completion is pending
    g.submit(bound, observations="requested").wait()
    assert data["saved"][None] == 9
    if slots != 2:
        assert pending.waits == 1 and "probe" not in slot
        g.close()
        assert held.observations() == dict(before=dict(total=3), after=dict(total=6))
        return
    assert not pending.waits and slot["probe_reuses"] == 1
    assert slot["probe_bytes"] == 4 and slot["probe"]["total"][None] == 9
    assert instance._fixed_runtime_args["total"][None] == 6
    outstanding = slot["probe_use"] = _PendingCapture()
    # No other scratch is available. Wait on the canonical address.
    g.submit(data, observations=False).wait()
    assert pending.waits == 1 and not outstanding.waits
    assert data["saved"][None] == 15
    # A display must still use the canonical capture, even under contention.
    busy = instance._exclusive_internal_completion = _PendingCapture()
    assert g.request_observation()
    g.submit(bound, observations="requested").wait()
    assert busy.waits == 1 and not outstanding.waits
    assert g.poll_observations().values == dict(before=dict(total=21), after=dict(total=24))
    assert slot["probe_reuses"] == 1
    g.close()
    assert outstanding.waits == 1
    assert held.observations() == dict(before=dict(total=3), after=dict(total=6))


@pytest.mark.parametrize("case", ["display", "early", "late", "delta", "validate", "previous", "leading",
                                  "unobserved", "duplicate", "partial", "side"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_mixed_lifetime_joint_snapshot_tracks_delayed_readers(case, monkeypatch):
    @ti.kernel
    def moments(x: VECTOR, total: SCALAR, square: SCALAR):
        total[None] = 0
        square[None] = 0
        for i in x:
            total[None] += x[i]
            square[None] += x[i] ** 2

    @ti.kernel
    def incomplete(x: VECTOR, total: SCALAR, square: SCALAR):
        total[None] = 5
        if x[0] > 4:
            square[None] = x[0]

    @ti.kernel
    def visible(x: VECTOR, total: SCALAR, square: SCALAR, side: SCALAR):
        total[None] = 5
        square[None] = 6
        side[None] += x[0]

    @ti.kernel
    def difference(a: SCALAR, b: SCALAR, change: SCALAR):
        change[None] = b[None] - a[None]

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    b = ti.graph.GraphBuilder()
    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    y = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "y", ti.i32, ndim=1)
    ext = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "ext", ti.i32, ndim=0)
    total, first, last, change = (b.private_ndarray(k, ti.i32, ()) for k in ("total", "first", "last", "change"))
    if case == "leading":
        b.observe(first, name="old")
    b.dispatch(_increment, x)
    if case == "previous":
        b.observe(first, name="old")
    b.dispatch(moments, x, total, first)
    b.observe(total, name="entry")
    b.dispatch(_increment, y)
    if case == "duplicate":
        b.dispatch(moments, x, total, total)
    elif case == "side":
        b.dispatch(visible, x, total, last, ext)
    elif case == "partial":
        b.dispatch(incomplete, x, total, last)
    else:
        b.dispatch(moments, x, total, last)
    if case == "unobserved":
        b.observe(total, last, name="exit")
    else:
        b.dispatch(difference, first, total if case == "duplicate" else last, change)
        b.observe(total, change, name="exit")
    # First survives a second definition of total, even when there is
    # no snapshot. A sole public input must still be validated.
    if case in ("early", "late", "delta"):
        b.dispatch(_read, {"early": first, "late": last, "delta": change}[case], ext)
    if case == "validate":
        extra = b.private_ndarray("extra", ti.i32, ())
        b.dispatch(difference, first, ext, extra)
        b.observe(extra, name="checked")
    g = b.compile()
    data = dict(x=ti.ndarray(ti.i32, shape=4), y=ti.ndarray(ti.i32, shape=4))
    if case in ("early", "late", "delta", "validate", "side"):
        data["ext"] = ti.ndarray(ti.i32, shape=())
        data["ext"].fill(0)
    if case in ("previous", "leading"):
        g._instance._fixed_runtime_args["first"].fill(-1)
    if case == "partial":
        g._instance._fixed_runtime_args["last"].fill(-2)
    data["x"].fill(0)
    data["y"].fill(0)
    bound = g.bind(data)
    held = []
    value, previous, latest, side = 0, -1, -2, 0
    for i in range(11):
        alias = i in (1, 3, 4, 6, 10)
        capture = i in (0, 3, 5, 7, 10)
        ticket = g.submit(dict(data, y=data["x"]) if alias else bound, observations=capture)
        ticket.wait()
        value += 1
        start, square = 4 * value, 4 * value ** 2
        value += alias
        end = 4 * value
        if case == "partial":
            end = 5
            if value > 4:
                latest = value
        elif case == "side":
            end, latest = 5, 6
            side += value
        elif case == "duplicate":
            end += 4 * value ** 2
            latest = end
        else:
            latest = 4 * value ** 2
        delta = latest - square
        if "ext" in data:
            assert data["ext"][None] == {"early": square, "late": latest, "delta": delta,
                                           "side": side, "validate": 0}[case]
        if capture:
            final = dict(total=end, last=latest) if case == "unobserved" else dict(total=end, change=delta)
            expected = dict(entry=dict(total=start), exit=final)
            if case in ("previous", "leading"):
                expected["old"] = dict(first=previous)
            if case == "validate":
                expected["checked"] = dict(extra=-square)
            held.append((ticket, expected))
        else:
            skips = {"display": 3, "early": 2, "late": 2, "delta": 0, "validate": 2,
                     "previous": 2, "leading": 2, "unobserved": 1}.get(case, 1)
            assert g._graph_stats[0]["snapshot_producer_skips"] == skips
            if case == "validate":
                assert g._instance._fixed_runtime_args["extra"][None] == -square
        previous = square
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected
