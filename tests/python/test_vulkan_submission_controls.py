"""Structured submission does not compile a new telemetry ABI inside a transaction."""
import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.graph._control_flow import _control
from tests import test_utils


@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
@pytest.mark.parametrize("mode", ["summary", "timestamps"])
@pytest.mark.parametrize("prewarm", [False, True])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_telemetry_ranks(shape, mode, prewarm, monkeypatch):
    from taichi_forge.graph import _graph

    @ti.kernel
    def check(count: ti.types.ndarray(ti.i32), flag: ti.types.ndarray(ti.i32)):
        flag[ti.static([0] * len(flag.shape))] = ti.i32(count[ti.static([0] * len(count.shape))] < 3)

    @ti.kernel
    def step(count: ti.types.ndarray(ti.i32)):
        count[ti.static([0] * len(count.shape))] += 1

    b = ti.graph.GraphBuilder()
    c, body = b.create_sequential(), b.create_sequential()
    ranks = dict(count=len(shape), flag=0 if len(shape) == 2 else len(shape))
    n, f = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=rank) for name, rank in ranks.items()]
    c.dispatch(check, n, f)
    body.dispatch(step, n)
    b.while_loop(c, body, predicate="flag", counter="count", control_inputs=("count",), max_iterations=8)
    g = b.compile()
    args = {name: ti.ndarray(ti.i32, shape=(1,) * rank) for name, rank in ranks.items()}
    pack = _graph._pack_structured_submission_telemetry._primal
    ensure = pack.ensure_compiled
    prepared = []

    def track(*arrays, **kw):
        # An ordinary launch also looks up the key, even on a cache hit.
        before = len(pack.compiled_kernels)
        key = ensure(*arrays, **kw)
        if len(pack.compiled_kernels) > before:
            prepared.append(tuple(a.shape for a in arrays[:3]))
        return key

    monkeypatch.setattr(pack, "ensure_compiled", track)
    expected = (args["flag"].shape, shape, shape)
    capture = _graph._GraphStructuredTelemetryRecorder._capture

    def checked_capture(*args, **kwargs):
        assert expected in prepared
        return capture(*args, **kwargs)

    monkeypatch.setattr(_graph._GraphStructuredTelemetryRecorder, "_capture", checked_capture)
    if prewarm:
        g.prepare_telemetry(mode)
        assert expected in prepared
    for _ in range(2):
        for a in args.values():
            a.fill(0)
        ticket = g.submit(args, telemetry=mode)
        ticket.wait()
        row = ticket.telemetry().regions[0]
        assert (row.logical_iterations, row.encoded_iterations, row.masked_iterations) == (3, 8, 5)
        assert args["count"].to_numpy().item() == 3
    assert prepared.count(expected) == 1


@pytest.mark.parametrize("chain", [False, True, "mixed"])
@pytest.mark.parametrize("kind", ["if", "switch"])
@pytest.mark.parametrize("mode", ["auto", "native_required"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_flat_vulkan_array_branch(kind, mode, chain, tmp_path, monkeypatch):
    from taichi_forge.graph import _graph
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def choose(goal: ti.types.ndarray(ti.i32, 1), flag: ti.types.ndarray(ti.i32, 1)):
        flag[0] = goal[0]

    @ti.kernel
    def apply(state: ti.types.ndarray(ti.i32, 1), delta: ti.template()):
        for i in state:
            state[i] += delta

    @ti.kernel
    def scale(state: ti.types.ndarray(ti.i32, 1)):
        ti.loop_config(block_dim=32)
        for i in state:
            state[i] *= 2

    @ti.kernel
    def set_flag(flag: ti.types.ndarray(ti.i32, 1), delta: ti.template()):
        flag[0] += delta

    def no_read(*args, **kwargs):
        pytest.fail("Branch selection must not read a control scalar on the host")

    b = ti.graph.GraphBuilder()
    cond = b.create_sequential()
    goal, flag, data = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, n, ti.i32, ndim=1) for n in ("goal", "flag", "state")]
    cond.dispatch(choose, goal, flag)

    def arm(delta):
        branch = b.create_sequential()
        if chain and delta != 3:
            # Different arm lengths, domains and block sizes. Changing the
            # selector must neither redirect this arm nor enable another.
            branch.dispatch(set_flag if chain == "mixed" else apply, flag, template_args={"delta": 1})
        branch.dispatch(apply, data, template_args={"delta": delta})
        if chain:
            branch.dispatch(scale, data)
        if chain == "mixed":
            branch.dispatch(set_flag, flag, template_args={"delta": 7})
        return branch

    if kind == "if":
        b.if_then_else(cond, arm(3), predicate="flag", else_region=arm(-2), lowering_mode=mode)
        cases = [(0, -2), (1, 3), (-1, 3)]
    else:
        b.switch(cond, [arm(-2), arm(3), arm(5)], selector="flag", default_region=arm(11), lowering_mode=mode)
        cases = [(0, -2), (1, 3), (2, 5), (-1, 11), (3, 11)]
    graph = b.compile()
    a = np.arange(513, dtype=np.int32)
    args = {n: ti.ndarray(ti.i32, shape=len(a) if n == "state" else 1) for n in ("goal", "flag", "state")}
    with monkeypatch.context() as patch:
        patch.setattr(_control, "_control_scalar_values", no_read)
        args["state"].from_numpy(a)
        bound = graph.bind(args)
        expected = a.copy()
        factor = 2 if chain else 1
        for number, (index, delta) in enumerate(cases):
            args["goal"].fill(index)
            graph.submit(bound if number % 2 else args).wait()
            expected = (expected + delta) * factor
            np.testing.assert_array_equal(args["state"].to_numpy(), expected)
        args["goal"].fill(0)
        graph.run(args)
    report, = graph.control_flow_stats()
    assert report.lowering == "vulkan_indirect"
    assert report.selector_value == 0
    assert report.selected_branch == ("else" if kind == "if" else "case_0")
    count = 4 if chain == "mixed" else 3 if chain else 1
    assert report.branch_dispatch_count == count
    arms = 2 if kind == "if" else 4
    assert report.encoded_dispatch_count == (count * arms - 1 if chain else arms)
    assert report.masked_dispatch_count == report.encoded_dispatch_count - report.branch_dispatch_count
    extra = 7 if chain == "mixed" else 0
    assert args["flag"][0] == int(bool(chain)) + extra
    module = ti.aot.Module(ti.vulkan)
    module.add_execution_plan("branch", graph)
    module.save(str(tmp_path))
    recipe = (tmp_path / "executions" / "branch.json").read_text(encoding="utf8")
    assert "vulkan_indirect" in recipe and "vulkan_host" not in recipe
    ti.reset()
    with Runtime("vulkan") as runtime, runtime.load_module(tmp_path) as archive:
        bindings = {n: runtime.ndarray("i32", (len(a) if n == "state" else 1,)) for n in args}
        with archive.prepare_execution("branch", bindings) as call:
            for index, delta in cases:
                bindings["goal"].write(np.array([index], np.int32))
                bindings["state"].write(a)
                call.run()
                runtime.wait()
                np.testing.assert_array_equal(np.frombuffer(bindings["state"].read(), np.int32), (a + delta) * factor)
                expected_flag = index + int(chain and delta != 3) + extra
                assert np.frombuffer(bindings["flag"].read(), np.int32)[0] == expected_flag


@pytest.mark.parametrize("kind", ["if", "switch"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_branch_keeps_decision_across_alias_cleanup_and_missing_arm(kind):
    @ti.kernel
    def choose(source: ti.types.ndarray(ti.i32, 1), flag: ti.types.ndarray(ti.i32, 1)):
        flag[0] = source[0]

    @ti.kernel
    def replace_value(x: ti.types.ndarray(ti.i32, 1)):
        for i in x:
            x[i] = 0

    @ti.kernel
    def bump(x: ti.types.ndarray(ti.i32, 1)):
        for i in x:
            x[i] += 1

    b = ti.graph.GraphBuilder()
    cond, branch = b.create_sequential(), b.create_sequential()
    source, flag, alias, data = [
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, n, ti.i32, ndim=1) for n in ("source", "flag", "alias", "data")
    ]
    cond.dispatch(choose, source, flag)
    branch.dispatch(replace_value if kind == "if" else bump, alias)
    branch.dispatch(bump, data)
    if kind == "if":
        b.if_then_else(cond, branch, predicate=flag)
        selected, missing = -3, 0
    else:
        b.switch(cond, [branch], selector=flag)
        selected, missing = 0, -4
    @ti.kernel
    def save(flag: ti.types.ndarray(ti.i32, 1), saved: ti.types.ndarray(ti.i32, 0)):
        saved[None] = flag[0]

    saved = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "saved", ti.i32, ndim=0)
    b.dispatch(save, flag, saved)
    b.observe(saved, name="after")
    b.dispatch(replace_value, flag)
    graph = b.compile()
    value = ti.ndarray(ti.i32, shape=1)
    args = dict(flag=value, alias=value, source=ti.ndarray(ti.i32, shape=1), data=ti.ndarray(ti.i32, shape=513))
    args["saved"] = ti.ndarray(ti.i32, shape=())
    args["source"].fill(selected)
    args["data"].fill(0)
    graph.run(args)
    report, = graph.control_flow_stats()
    assert report.selector_value == selected and report.branch_dispatch_count == 2
    np.testing.assert_array_equal(args["data"].to_numpy(), 1)
    assert graph.request_observation()
    with pytest.raises(RuntimeError, match="one scalar"):
        graph.submit(dict(args, flag=ti.ndarray(ti.i32, shape=2)), observations="exact_and_requested")
    assert graph.latest_observation_stats()["request_pending"]
    args["source"].fill(missing)
    skipped = graph.submit(args, observations="exact_and_requested")
    args["source"].fill(selected)
    taken = graph.submit(graph.bind(args))
    assert taken.observations()["after"]["saved"] == int(kind == "switch")
    assert skipped.observations()["after"]["saved"] == missing
    assert graph.poll_observations().values == skipped.observations()
    assert value[0] == 0
    np.testing.assert_array_equal(args["data"].to_numpy(), 2)
    graph.close()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_branch_rejects_whole_chain_with_multi_task_effect():
    @ti.kernel
    def choose(flag: ti.types.ndarray(ti.i32, 1)):
        flag[0] += 1

    @ti.kernel
    def bump(x: ti.types.ndarray(ti.i32, 1)):
        for i in x:
            x[i] += 1

    b = ti.graph.GraphBuilder()
    cond, branch = b.create_sequential(), b.create_sequential()
    flag = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "flag", ti.i32, ndim=1)
    cond.dispatch(choose, flag)
    @ti.kernel
    def mixed(x: ti.types.ndarray(ti.i32, 1)):
        x[0] += 1
        for i in x:
            x[i] *= 2

    branch.dispatch(bump, flag)
    branch.dispatch(mixed, flag)
    with pytest.raises(RuntimeError, match="flat Vulkan array"):
        b.if_then_else(cond, branch, predicate=flag, lowering_mode="native_required")
    b.if_then_else(cond, branch, predicate=flag)
    graph = b.compile()
    value = ti.ndarray(ti.i32, shape=1)
    value.fill(0)
    with pytest.raises(RuntimeError, match="submission-capable"):
        graph.submit({"flag": value})
    assert value[0] == 0
    graph.run({"flag": value})
    assert value[0] == 6
    assert graph.control_flow_stats()[0].lowering == "portable_host_control"
    graph.close()


@pytest.mark.parametrize("embedded", [False, True])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_frozen_vulkan_branches_keep_distinct_packets_for_a_reused_selector(tmp_path, embedded):
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def update(x: ti.types.ndarray(ti.i32, 1), scale: ti.template(), offset: ti.template()):
        for i in x:
            x[i] = scale * x[i] + offset

    b = ti.graph.GraphBuilder()
    flag, x = (ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, ti.i32, ndim=1) for k in ("flag", "x"))

    def sequence(*operations):
        result = b.create_sequential()
        for array, scale, offset in operations:
            result.dispatch(update, array, template_args=dict(scale=scale, offset=offset))
        return result

    # The second decision depends on the first payload. Both decisions
    # must remain available even after the default arm clears the flag.
    parent = b.create_sequential() if embedded else b
    parent.if_then_else(sequence((flag, 1, 0)), sequence((x, 0, 2), (x, 7, 1), (flag, 1, -1)),
                   predicate=flag, else_region=sequence((x, 0, 5)))
    parent.switch(sequence((flag, 1, 1)), [sequence((x, 0, 99)), sequence((x, 1, -1), (x, 3, 1))],
             selector=flag, default_region=sequence((x, 2, 1), (flag, 0, -10)))
    if embedded:
        b.append(parent)
    frozen = b.freeze()
    args = dict(flag=ti.ndarray(ti.i32, shape=1), x=ti.ndarray(ti.i32, shape=769))
    args["x"].fill(0)
    cases = [(0, 1, 13), (1, 1, 43), (2, 2, 31)]
    for graph in (frozen.compile(), frozen.compile()):
        bound = graph.bind(args)
        for initial, next_value, expected in cases:
            args["flag"].fill(initial)
            graph.run(bound)
            first, second = graph.control_flow_stats()
            assert (first.selector_value, second.selector_value) == (initial, next_value)
            np.testing.assert_array_equal(args["x"].to_numpy(), expected)
            args["flag"].fill(initial)
            graph.submit(bound).wait()
            np.testing.assert_array_equal(args["x"].to_numpy(), expected)

    module = ti.aot.Module(ti.vulkan)
    module.add_execution_plan("chain", graph)
    module.save(str(tmp_path))
    ti.reset()
    with Runtime("vulkan") as runtime, runtime.load_module(tmp_path) as archive:
        arrays = dict(flag=runtime.ndarray("i32", (1,)), x=runtime.ndarray("i32", (769,)))
        arrays["x"].write(np.zeros(769, np.int32))
        with archive.prepare_execution("chain", arrays) as call:
            for initial, _, expected in cases:
                arrays["flag"].write(np.array([initial], np.int32))
                call.run()
                runtime.wait()
                np.testing.assert_array_equal(np.frombuffer(arrays["x"].read(), np.int32), expected)
