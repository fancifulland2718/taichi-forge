"""Structured submission does not compile a new telemetry ABI inside a transaction."""
import numpy as np
import pytest

import taichi_forge as ti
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


@pytest.mark.parametrize("kind", ["if", "switch"])
@pytest.mark.parametrize("mode", ["auto", "native_required"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_flat_vulkan_array_branch(kind, mode, tmp_path, monkeypatch):
    from taichi_forge.graph import _graph
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def choose(goal: ti.types.ndarray(ti.i32, 1), flag: ti.types.ndarray(ti.i32, 1)):
        flag[0] = goal[0]

    @ti.kernel
    def apply(state: ti.types.ndarray(ti.i32, 1), delta: ti.template()):
        for i in state:
            state[i] += delta

    def no_read(*args, **kwargs):
        pytest.fail("Branch selection must not read a control scalar on the host")

    b = ti.graph.GraphBuilder()
    cond = b.create_sequential()
    goal, flag, data = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, n, ti.i32, ndim=1) for n in ("goal", "flag", "state")]
    cond.dispatch(choose, goal, flag)

    def arm(delta):
        branch = b.create_sequential()
        branch.dispatch(apply, data, template_args={"delta": delta})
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
        patch.setattr(_graph, "_control_scalar_values", no_read)
        args["state"].from_numpy(a)
        for index, delta in cases:
            args["goal"].fill(index)
            graph.submit(args).wait()
        np.testing.assert_array_equal(args["state"].to_numpy(), a + sum(d for _, d in cases))
        graph.run(args)
    report, = graph.control_flow_stats()
    assert report.lowering == "vulkan_indirect"
    assert report.branch_dispatch_count == 1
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
                np.testing.assert_array_equal(np.frombuffer(bindings["state"].read(), np.int32), a + delta)
