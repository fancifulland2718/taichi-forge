"""Device loops whose users need a terminal state, not an iteration counter."""

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._control_flow import _control
from taichi_forge.graph import _graph
from tests import test_utils


S = ti.types.ndarray(ti.i32, 0)


@ti.kernel
def evaluate_active(x: S, predicate: ti.types.ndarray(ti.i32, 1), checks: S, status: S):
    checks[None] += 1
    predicate[0] = -7 * int(x[None] > 0)
    status[None] = x[None] + 10


@ti.kernel
def advance(x: S):
    x[None] -= 1


def make_graph(budget, *, observe=True, second=False, mode="auto"):
    b = ti.graph.GraphBuilder()
    parent = b.create_sequential()
    x, checks, status = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, n, ti.i32, ndim=0)
                         for n in ("x", "checks", "status")]
    predicate = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "predicate", ti.i32, ndim=1)
    for limit in ([budget, 5] if second else [budget]):
        cond, body = b.create_sequential(), b.create_sequential()
        cond.dispatch(evaluate_active, x, predicate, checks, status)
        body.dispatch(advance, x)
        parent.while_loop(cond, body, predicate=predicate, status=status, control_inputs=(x, checks),
                          carried_state=(x,), max_iterations=limit, lowering_mode=mode)
    b.append(parent)
    if observe:
        b.observe(x, status, checks)
    return b.freeze()


def frame(value):
    args = {n: ti.ndarray(ti.i32, shape=()) for n in ("x", "checks", "status")}
    args["predicate"] = ti.ndarray(ti.i32, shape=1)
    args["x"].fill(value)
    args["checks"].fill(0)
    args["status"].fill(-2)
    return args


@pytest.mark.parametrize("budget", [0, 4, 70])
@pytest.mark.parametrize("prewarm", [False, True])
@test_utils.test(arch=[ti.vulkan, ti.cuda], offline_cache=False)
def test_predicate_only_replay_and_ticket_counts(monkeypatch, budget, prewarm):
    monkeypatch.setenv("TI_GRAPH_TELEMETRY_SLOTS", "2")
    graph = make_graph(budget, second=True).compile()
    if prewarm:
        graph.prepare_telemetry("timestamps")
    else:
        assert all(node._counted_submission is None for node in graph._spec.structured_while_roots)

    def forbidden(*args, **kwargs):
        pytest.fail("read control on host")

    monkeypatch.setattr(_control, "_control_scalar_values", forbidden)
    assert graph.request_observation()
    bad = frame(2)
    with pytest.raises(RuntimeError, match="distinct|alias|different"):
        graph.submit(dict(bad, predicate=bad["status"]), observations="exact_and_requested")
    assert bad["checks"][None] == 0 and graph.latest_observation_stats()["request_pending"]
    held = []
    modes = [False, "summary", "timestamps", "summary", "timestamps", "summary", False]
    for i, value in enumerate([0, 1, budget + 3, budget + 6, budget, 0, 2]):
        args = frame(value)
        ticket = graph.submit(graph.bind(args) if i % 2 else args, observations="exact_and_requested",
                              telemetry=modes[i])
        if not i and not prewarm:
            assert all(node._counted_submission is None for node in graph._spec.structured_while_roots)
        held.append((ticket, value, modes[i]))
    ticket.wait()
    assert graph.poll_observations().values == held[0][0].observations()
    graph.close()
    for ticket, value, mode in reversed(held):
        first = min(budget, value)
        second = min(5, value - first)
        left = value - first - second
        assert ticket.observations()["observation"] == dict(x=left, checks=2 + first + second, status=10 + left)
        if not mode:
            assert ticket.telemetry() is None
            continue
        a, b = ticket.telemetry().regions
        assert (a.initial_counter, b.initial_counter) == (0, 0)
        assert (a.final_counter, b.final_counter) == (first, second)
        assert (a.logical_iterations, b.logical_iterations) == (first, second)
        assert (a.initial_status, a.final_status) == (-2, 10 + value - first)
        assert (b.initial_status, b.final_status) == (a.final_status, 10 + left)
        assert a.terminal_predicate == (-7 if value > first else 0)
        assert b.terminal_predicate == (-7 if left else 0)


@test_utils.test(arch=[ti.vulkan, ti.cuda], offline_cache=False)
def test_predicate_only_retains_portable_and_explicit_contracts():
    for mode in ("auto", "portable"):
        graph = make_graph(6, mode=mode).compile()
        args = frame(4)
        graph.run(args)
        report, = graph.control_flow_stats()
        assert report.logical_iterations == 4 and report.final_counter is None
        assert args["checks"][None] == 5
        if mode == "portable":
            with pytest.raises(RuntimeError, match="submission-capable"):
                graph.submit(args)
            assert args["checks"][None] == 5
        graph.close()
    with pytest.raises(RuntimeError, match="exact iteration counter"):
        make_graph(6, mode="native_required")


@test_utils.test(arch=[ti.vulkan, ti.cuda], offline_cache=False)
def test_predicate_only_aot_preserves_tail_once(tmp_path):
    from taichi_forge_runtime.aot import Runtime

    arch = ti.lang.impl.current_cfg().arch
    backend = "vulkan" if arch == ti.vulkan else "cuda"
    frozen = make_graph(6, observe=False)
    graph = frozen.compile()
    for instance in (graph, frozen.compile()):
        args = frame(9)
        instance.submit(args).wait()
        assert args["x"][None] == 3 and args["checks"][None] == 7
    module = ti.aot.Module(arch)
    module.add_execution_plan("solve", graph)
    module.add_observed_graph("sample", make_graph(6).compile())
    module.save(str(tmp_path))
    ti.reset()
    with Runtime(backend) as runtime, runtime.load_module(tmp_path) as archive:
        bindings = {n: runtime.ndarray("i32", (1,) if n == "predicate" else ())
                    for n in ("x", "checks", "status", "predicate")}
        with archive.prepare_execution("solve", bindings) as call:
            for value in (0, 7, 3, 1, 6):
                bindings["x"].write(np.array(value, np.int32))
                bindings["checks"].write(np.array(0, np.int32))
                call.run()
                runtime.wait()
                left = max(0, value - 6)
                actual = [np.frombuffer(bindings[k].read(), np.int32)[0] for k in bindings]
                assert actual == [left, min(6, value) + 1, 10 + left, -7 if left else 0]

        with archive.prepare_observed_graph("sample", bindings, capacity=1) as run:
            for value in (9, 0, 1, 6):
                bindings["x"].fill(value)
                bindings["checks"].fill(0)
                ticket = run.submit(observations=True)
                ticket.wait()
                left = max(0, value - 6)
                assert run.read(ticket) == {
                    "observation.x": left,
                    "observation.checks": min(6, value) + 1,
                    "observation.status": 10 + left,
                }
                ticket.release()


@ti.kernel
def classify(x: S, flag: S):
    flag[None] = int(x[None] > 0)


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_branch_before_each_loop_keeps_dense_telemetry_slots():
    b = ti.graph.GraphBuilder()
    x, checks, status, flag = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, n, ti.i32, ndim=0)
                              for n in ("x", "checks", "status", "flag")]
    pred = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "predicate", ti.i32, ndim=1)
    for budget in (3, 2):
        decide, adjust, cond, body = [b.create_sequential() for _ in range(4)]
        decide.dispatch(classify, x, flag)
        adjust.dispatch(advance, x)
        b.if_then_else(decide, adjust, predicate=flag)
        cond.dispatch(evaluate_active, x, pred, checks, status)
        body.dispatch(advance, x)
        b.while_loop(cond, body, predicate=pred, status=status, control_inputs=(x, checks),
                     carried_state=(x,), max_iterations=budget)
    graph = b.compile()
    held = []
    for mode, value in (("summary", 6), ("timestamps", 8)):
        args = dict(frame(value), flag=ti.ndarray(ti.i32, shape=()))
        held.append((graph.submit(args, telemetry=mode), args, value))
    for ticket, args, value in reversed(held):
        ticket.wait()
        first, second = ticket.telemetry().regions
        assert (first.path_id, second.path_id) == ("while", "while[1]")
        assert (first.logical_iterations, second.logical_iterations) == (3, min(value - 5, 2))
        assert (first.final_status, second.initial_status) == (value + 6, value + 6)
        assert args["x"][None] == max(0, value - 7)
        assert args["checks"][None] == 5 + min(value - 5, 2)
    graph.close()
