"""An unconditional loop in a branch condition is not a guarded branch body."""

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph import _graph
from tests import test_utils
from tests.python.test_graph_predicate_submission import S, advance, evaluate_active, frame


@ti.kernel
def decide(status: S, flag: S):
    flag[None] = status[None] - 10


@ti.kernel
def consume(status: S, flag: S, result: S, tag: ti.template()):
    result[None] += status[None] + tag
    flag[None] = -5
    status[None] = -8


def program(kind, *, embedded=False, second=False, mode="auto", guarded=False, observe=True,
            direct=False, tail=None, budget=3):
    b = ti.graph.GraphBuilder()
    target = b.create_sequential() if embedded else b
    x, checks, status, flag, result = [
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        for name in ("x", "checks", "status", "flag", "result")
    ]
    cond = b.create_sequential()
    arms = [b.create_sequential() for _ in range(3)]
    for i, limit in enumerate((budget, 2) if second else (budget,)):
        pred = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "pred" if i else "predicate", ti.i32, ndim=1)
        code = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "code", ti.i32, ndim=0) if second and not i else status
        check, body = b.create_sequential(), b.create_sequential()
        check.dispatch(evaluate_active, x, pred, checks, code)
        body.dispatch(advance, x)
        if tail == "body":
            body.dispatch(advance, flag)
        owner = arms[0] if guarded else cond
        owner.while_loop(check, body, predicate=pred, status=code, control_inputs=(x, checks),
                         carried_state=(x,), max_iterations=limit, lowering_mode=mode)
        if second and not i:
            owner.dispatch(advance, x)
    selector = x if direct else flag
    if not direct and tail != "body":
        cond.dispatch(decide, status, flag)
    if tail in ("mutate", "unrelated"):
        cond.dispatch(advance, x if tail == "mutate" else flag)
    for arm, bias in zip(arms, (100, 200, 300)):
        arm.dispatch(consume, status, flag, result, template_args=dict(tag=bias))
    if kind == "if":
        target.if_then_else(cond, arms[1], predicate=selector, else_region=arms[0])
    else:
        target.switch(cond, arms[:2], selector=selector, default_region=arms[2])
    if embedded:
        b.append(target)
    if observe:
        b.observe(result, x, checks, flag, status)
    return b.freeze()


def inputs(value, second=False):
    args = frame(value)
    for key in ("result", "flag", "code") if second else ("result", "flag"):
        args[key] = ti.ndarray(ti.i32, shape=())
        args[key].fill(0)
    if second:
        args["pred"] = ti.ndarray(ti.i32, shape=1)
    return args


def expected(kind, value, second=False):
    first = min(value, 3)
    left = value - first - int(second)
    last = min(2, max(0, left)) if second else 0
    left -= last
    tag = 100 if not left else 200 if kind == "if" or left == 1 else 300
    return dict(result=tag + 10 + left, x=left, checks=first + last + 1 + int(second), flag=-5, status=-8)


@pytest.mark.parametrize("kind", ["if", "switch"])
@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("direct", [False, True])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_ordered_condition_consumes_current_terminal(monkeypatch, kind, second, direct):
    frozen = program(kind, embedded=True, second=second, direct=direct)
    sync = frozen.compile()
    sync.run(inputs(7, second))
    assert sync.latest_observations()["observation"] == expected(kind, 7, second)
    assert len(sync.control_flow_stats()) == 2 + int(second)
    sync.close()
    g = frozen.compile()
    g.prepare_telemetry("timestamps")
    assert g.request_observation()
    bad = inputs(7, second)
    with pytest.raises(RuntimeError, match="different|distinct|alias"):
        alias = dict(bad)
        alias["x" if direct else "flag"] = bad["status"]
        g.submit(alias, observations="exact_and_requested")
    assert bad["checks"][None] == 0 and g.latest_observation_stats()["request_pending"]

    def forbidden(*args, **kwargs):
        pytest.fail("host read of device control")

    monkeypatch.setattr(_graph, "_control_scalar_values", forbidden)
    held = []
    for i, value in enumerate((7, 0, 1, 3, 4, 6, 11)):
        args = inputs(value, second)
        mode = (False, "summary", "timestamps")[i % 3]
        ticket = g.submit(g.bind(args) if i % 2 else args, observations="exact_and_requested", telemetry=mode)
        held.append((ticket, value, mode))
    ticket.wait()
    assert g.poll_observations().values == held[0][0].observations()
    g.close()
    for t, value, mode in reversed(held):
        assert t.observations()["observation"] == expected(kind, value, second)
        if mode:
            regions = t.telemetry().regions
            assert len(regions) == 1 + int(second)
            assert all(r.control_depth == 2 and r.logical_invocations == 1 for r in regions)
            assert regions[0].path_id == kind + "/condition/while"
            assert regions[0].logical_iterations == min(value, 3)
            if second:
                assert regions[1].logical_iterations == min(2, max(0, value - 4))
            assert regions[-1].final_status == 10 + expected(kind, value, second)["x"]


@pytest.mark.parametrize("budget", [0, 3])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_terminal_choice_respects_intervening_dispatches(budget):
    # The independent write must not force a classifier. A write through
    # another binding of x must affect selection, even after a zero-trip loop.
    for tail, alias in (("unrelated", False), ("mutate", False), ("unrelated", True)):
        g = program("switch", direct=True, tail=tail, budget=budget).compile()
        for value in (0, 1, 4, 6):
            args = inputs(value)
            if alias:
                args["flag"] = args["x"]
            ticket = g.submit(args, telemetry="summary")
            terminal = max(0, value - budget)
            decision = terminal - int(alias or tail == "mutate")
            tag = {0: 100, 1: 200}.get(decision, 300)
            assert ticket.observations()["observation"] == dict(
                result=tag + terminal + 10, x=-5 if alias else decision,
                checks=min(value, budget) + 1, flag=-5, status=-8,
            )
            region, = ticket.telemetry().regions
            assert region.logical_iterations == min(value, budget)
            assert region.final_status == terminal + 10
        g.close()


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_preserve_guarded_and_portable_conditions():
    # A body-only selector has no unconditional source, even if the
    # chosen input happens to need at least one iteration.
    for options in (dict(mode="portable"), dict(guarded=True), dict(tail="body")):
        g = program("if", **options).compile()
        a = inputs(6)
        with pytest.raises(RuntimeError, match="submission-capable"):
            g.submit(a)
        assert a["checks"][None] == a["result"][None] == 0
        g.run(a)
        assert a["checks"][None] == (0 if options.get("guarded") else 4)
        g.close()


@pytest.mark.parametrize("direct", [False, True])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_ordered_switch_standalone(tmp_path, direct):
    from taichi_forge_runtime.aot import Runtime

    backend = "cuda" if ti.lang.impl.current_cfg().arch == ti.cuda else "vulkan"
    module = ti.aot.Module()
    module.add_execution_plan("step", program("switch", observe=False, direct=direct).compile())
    module.save(str(tmp_path))
    ti.reset()
    with Runtime(backend) as runtime, runtime.load_module(tmp_path) as loaded:
        arrays = {name: runtime.ndarray("i32", (1,) if name == "predicate" else ())
                  for name in ("x", "predicate", "status", "checks", "flag", "result")}
        with loaded.prepare_execution("step", arrays) as call:
            for value in (4, 0, 9, 3):
                arrays["x"].write(np.array(value, np.int32))
                arrays["result"].fill(0)
                arrays["checks"].fill(0)
                call.run()
                runtime.wait()
                for name, result in expected("switch", value).items():
                    assert arrays[name].to_numpy().item() == result


@ti.kernel
def use_old_flag(flag: S, x: S):
    x[None] += flag[None]


@ti.kernel
def set_case(result: S, delta: ti.template()):
    result[None] += delta


@ti.kernel
def compute_score(status: S, score: S):
    # Remain observable after convergence and on unsampled steps.
    score[None] = status[None] - 9


@pytest.mark.parametrize("prior", [None, "flag", "score"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_rotate_only_after_first_use_proof(monkeypatch, prior):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    b = ti.graph.GraphBuilder()
    x, checks, status, result = [
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        for name in ("x", "checks", "status", "result")
    ]
    pred = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "predicate", ti.i32, ndim=1)
    flag = b.private_ndarray("flag", ti.i32, ())
    score = b.private_ndarray("score", ti.i32, ())
    cond, check, body, yes, no = [b.create_sequential() for _ in range(5)]
    if prior:
        cond.dispatch(use_old_flag, score if prior == "score" else flag, x)
    check.dispatch(evaluate_active, x, pred, checks, status)
    body.dispatch(advance, x)
    cond.while_loop(check, body, predicate=pred, status=status, control_inputs=(x, checks),
                    carried_state=(x,), max_iterations=2)
    cond.dispatch(decide, status, flag)
    yes.dispatch(set_case, result, template_args=dict(delta=10))
    no.dispatch(set_case, result, template_args=dict(delta=1))
    b.if_then_else(cond, yes, predicate=flag, else_region=no)
    # This independent producer and reader must execute even with
    # snapshots disabled. A prior use inside the loop prefix blocks reuse.
    b.dispatch(compute_score, status, score)
    b.observe(result, x, score)
    b.dispatch(use_old_flag, score, result)
    graph = b.compile()
    assert graph._slot_local_probes == (not prior)
    args = inputs(4)
    del args["flag"]
    if prior:
        graph._instance._fixed_runtime_args[prior].fill(0)
    bound = graph.bind(args)
    value, previous, total = 4, 0, 0
    held = []
    for i in range(24):
        value = max(0, value + (previous if prior else 0) - 2)
        previous = value + int(prior == "score")
        total += 10 if value else 1
        mode = False if i % 4 == 2 else "exact_and_latest"
        ticket = graph.submit(bound, observations=mode)
        if mode:
            held.append((ticket, dict(x=value, result=total, score=value + 1)))
        total += value + 1
    ticket.wait()
    assert graph.poll_observations().values["observation"] == held[-1][1]
    assert args["result"][None] == total
    graph.close()
    for t, record in reversed(held):
        assert t.observations()["observation"] == record
