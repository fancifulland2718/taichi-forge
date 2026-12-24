"""An unconditional loop in a branch condition is not a guarded branch body."""

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.graph._control_flow import _control
from taichi_forge.graph import _graph
from tests import test_utils
from tests.python.graph.test_graph_predicate_submission import S, advance, evaluate_active, frame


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

    monkeypatch.setattr(_control, "_control_scalar_values", forbidden)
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


def ordered_score(prior=None):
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
    return graph, bound, args


@pytest.mark.parametrize("prior", [None, "flag", "score"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_rotate_only_after_first_use_proof(monkeypatch, prior):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    graph, bound, args = ordered_score(prior)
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


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_first_idle_use_of_ordered_scratch(monkeypatch):
    class Busy:
        waits = 0

        def done(self):
            return False

        def wait(self):
            self.waits += 1

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    graph, bound, args = ordered_score()
    instance = graph._instance
    assert graph._reuse_idle_probes
    first = graph.submit(bound)
    first.wait()
    state = first._observation
    slot = state._slot
    assert "probe" not in slot
    canonical = instance._exclusive_internal_completion = Busy()
    before = graph.execution_stats().memory
    # Do not allocate a second frame until validation has succeeded.
    with pytest.raises(RuntimeError, match="alias|distinct|different"):
        graph.submit(dict(args, predicate=args["status"]), observations=False)
    assert "probe" not in slot and args["x"][None] == 2
    original = state._completion
    state._completion = pending = Busy()
    try:
        graph.submit(bound, observations="requested").wait()
        assert not canonical.waits and not pending.waits
        assert instance._exclusive_internal_completion is canonical
        assert slot["state"] is state and slot["probe_reuses"] == 1
        assert slot["probe_captures"] == 0 and args["result"][None] == 15
        after = graph.execution_stats().memory
        assert after.observation_arena_slots == 1
        assert after.persistent_observation_bytes == before.persistent_observation_bytes + 8
        assert after.observation_host_readback_bytes == before.observation_host_readback_bytes
    finally:
        state._completion = original

    outstanding = slot["probe_use"] = Busy()
    assert first.observations()["observation"] == dict(result=10, x=2, score=3)
    # Reading the packet releases the display slot, not its idle-use fence.
    last = graph.submit(bound)
    last.wait()
    assert canonical.waits == 1 and not outstanding.waits
    assert slot["probe_use"] is outstanding
    graph.close()
    assert outstanding.waits == 1
    assert last.observations()["observation"] == dict(result=16, x=0, score=1)


@ti.kernel
def square_score(score: S, display: S):
    display[None] = score[None] * score[None]


@pytest.mark.parametrize("reader", ["display", "current", "next_arm"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_ordered_display_keeps_required_readers(monkeypatch, reader):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    b = ti.graph.GraphBuilder()
    x, checks, status, result = [
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        for name in ("x", "checks", "status", "result")
    ]
    pred = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "predicate", ti.i32, ndim=1)
    score = b.private_ndarray("score", ti.i32, ())
    display = b.private_ndarray("display", ti.i32, ())
    cond, check, body, yes, no = [b.create_sequential() for _ in range(5)]
    check.dispatch(evaluate_active, x, pred, checks, status)
    body.dispatch(advance, x)
    cond.while_loop(check, body, predicate=pred, status=status, control_inputs=(x, checks),
                    carried_state=(x,), max_iterations=2)
    yes.dispatch(set_case, result, template_args=dict(delta=10))
    if reader == "next_arm":
        yes.dispatch(use_old_flag, display, result)
    no.dispatch(set_case, result, template_args=dict(delta=1))
    b.if_then_else(cond, yes, predicate=x, else_region=no)
    # Mandatory writes and public argument validation share the segment.
    b.dispatch(set_case, result, template_args=dict(delta=100))
    b.dispatch(compute_score, status, score)
    b.dispatch(square_score, score, display)
    b.observe(display, x, name="before")
    if reader == "current":
        b.dispatch(use_old_flag, score, result)
    b.dispatch(advance, x)
    b.observe(x, result, name="after")
    g = b.compile()
    assert g._optional_snapshot_workspace == (reader == "display")
    if reader == "next_arm":
        g._instance._fixed_runtime_args["display"].fill(0)
    args = frame(0)
    args["result"] = ti.ndarray(ti.i32, shape=())
    args["result"].fill(0)
    bound = g.bind(args)
    held, total, previous = [], 0, 0
    for i, value in enumerate((1, 6, 3, 0, 7, 5, 2, 3)):
        args["x"].fill(value)
        if i == 2:
            assert g.request_observation()
            with pytest.raises(RuntimeError, match="alias|distinct|different"):
                g.submit(dict(args, x=args["status"]), observations="requested")
            assert args["result"][None] == total and g.latest_observation_stats()["request_pending"]
        mode = (True, True, "requested", False, "requested", False, True, False)[i]
        ticket = g.submit(bound if i % 2 else args, observations=mode)
        ticket.wait()
        terminal = max(value - 2, 0)
        total += 110 if terminal else 101
        if reader == "current":
            total += terminal + 1
        if reader == "next_arm" and terminal:
            total += previous
        previous = (terminal + 1) ** 2
        assert args["result"][None] == total and args["x"][None] == terminal - 1
        expected = dict(before=dict(display=previous, x=terminal), after=dict(x=terminal - 1, result=total))
        if mode is True:
            held.append((ticket, expected))
        elif i == 4:
            assert g.poll_observations().values == expected
        else:
            omitted = sum(s.get("snapshot_producer_skips", 0) for s in g._graph_stats if isinstance(s, dict))
            assert omitted == {"display": 2, "current": 1, "next_arm": 0}[reader]
        if i == 2:
            stats = g.latest_observation_stats()
            assert stats["skipped"] == 1 and stats["request_pending"]
            assert held[0][0].observations() == held[0][1]
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("source", ["body", "arm", "same_name"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_ordered_probe_needs_unconditional_matching_argument(source):
    b = ti.graph.GraphBuilder()
    x, checks, status, result, spare = [
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        for name in ("x", "checks", "status", "result", "spare")
    ]
    pred = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "predicate", ti.i32, ndim=1)
    score = b.private_ndarray("score", ti.i32, ())
    cond, check, body, yes = [b.create_sequential() for _ in range(4)]
    check.dispatch(evaluate_active, x, pred, checks, status)
    body.dispatch(advance, x)
    if source == "body":
        body.dispatch(advance, spare)
    cond.while_loop(check, body, predicate=pred, status=status, control_inputs=(x, checks),
                    carried_state=(x,), max_iterations=2)
    yes.dispatch(set_case, result, template_args=dict(delta=10))
    if source == "arm":
        yes.dispatch(advance, spare)
    b.if_then_else(cond, yes, predicate=x)
    # Neither the body nor the arm runs for this input. A different Arg
    # with the name of a checked resource is also insufficient proof.
    if source == "same_name":
        spare = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "status", ti.i32, ndim=0)
    b.dispatch(compute_score, spare, score)
    b.observe(score)
    g = b.compile()
    args = frame(0)
    args["result"] = ti.ndarray(ti.i32, shape=())
    args["result"].fill(0)
    if source != "same_name":
        args["spare"] = ti.ndarray(ti.i32, shape=())
        args["spare"].fill(15)
    g.submit(args, observations=False).wait()
    assert not g._instance._executable.last_skipped
    assert args["checks"][None] == 1 and args["result"][None] == 0
    assert g.submit(args).observations()["observation"]["score"] == (1 if source == "same_name" else 6)
    g.close()


@pytest.mark.parametrize("redeclare", [False, True])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_ordered_idle_tail_preserves_late_alias_and_diagnostics(redeclare):
    b = ti.graph.GraphBuilder()
    x, checks, status, result = [
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        for name in ("x", "checks", "status", "result")
    ]
    pred = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "predicate", ti.i32, ndim=1)
    score = b.private_ndarray("score", ti.i32, ())
    cond, check, body, yes = [b.create_sequential() for _ in range(4)]
    check.dispatch(evaluate_active, x, pred, checks, status)
    body.dispatch(advance, x)
    cond.while_loop(check, body, predicate=pred, status=status, control_inputs=(x, checks),
                    carried_state=(x,), max_iterations=2)
    yes.dispatch(set_case, result, template_args=dict(delta=10))
    b.if_then_else(cond, yes, predicate=x)
    b.dispatch(advance, x)
    b.dispatch(compute_score, status, score)
    b.observe(x, score, name="before")
    b.dispatch(use_old_flag, result, checks)
    target = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=0) if redeclare else x
    b.dispatch(advance, target)
    b.observe(x, checks, result, name="after")
    g = b.compile()
    members, tail = g._spec._idle_tail
    vk = ti.lang.impl.current_cfg().arch == ti.vulkan
    assert len(members) == (0 if redeclare and not vk else 2)
    held = []
    for sample, alias, telemetry in ((True, False, False), (False, True, False), (False, False, False),
                                     (False, True, "summary"), (True, True, False)):
        a = frame(4)
        a["result"] = ti.ndarray(ti.i32, shape=())
        a["result"].fill(0)
        args = dict(a, result=a["x"]) if alias else a
        ticket = g.submit(g.bind(args), observations=sample, telemetry=telemetry)
        ticket.wait()
        # With aliasing, the second segment must see the first decrement.
        after = dict(x=10, checks=14, result=10) if alias else dict(x=0, checks=13, result=10)
        assert all(args[key][None] == value for key, value in after.items())
        if sample:
            held.append((ticket, dict(before=dict(x=11 if alias else 1, score=3), after=after)))
        elif telemetry:
            assert ticket.telemetry().regions[0].logical_iterations == 2
            assert not g._instance._executable.last_skipped
        elif vk or not redeclare:
            assert tail.dispatch_count == (5 if vk else 3)
            report = g.execution_stats()
            assert sum(segment.persistent_argument_bytes for segment in report.segments) <= report.memory.persistent_bytes
            for member in members:
                stats = g._instance._segment_stats(member, False)
                assert not stats["diagnostics_counters_complete"]
                assert stats["known_compiled_dispatches"] != stats["variant_physical_dispatches"]
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("reader", ["display", "before", "after", "both", "arm", "previous", "partial", "effect"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_reused_display_scalar_around_ordered_condition(monkeypatch, reader):
    from unittest.mock import Mock

    @ti.kernel
    def partial(x: S, score: S):
        if x[None] > 0:
            score[None] = x[None] ** 2

    @ti.kernel
    def publish(x: S, score: S, result: S):
        score[None] = x[None] ** 2
        result[None] += 7

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    b = ti.graph.GraphBuilder()
    x, checks, status, result = [
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        for name in ("x", "checks", "status", "result")
    ]
    pred = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "predicate", ti.i32, ndim=1)
    score = b.private_ndarray("score", ti.i32, ())
    if reader == "previous":
        b.observe(score, name="old")
    b.dispatch(square_score, x, score)
    b.observe(score, name="before")
    if reader in ("before", "both"):
        b.dispatch(use_old_flag, score, result)
    cond, check, body, yes = [b.create_sequential() for _ in range(4)]
    check.dispatch(evaluate_active, x, pred, checks, status)
    body.dispatch(advance, x)
    cond.while_loop(check, body, predicate=pred, status=status, control_inputs=(x, checks),
                    carried_state=(x,), max_iterations=2)
    yes.dispatch(set_case, result, template_args=dict(delta=10))
    if reader == "arm":
        yes.dispatch(use_old_flag, score, result)
    b.if_then_else(cond, yes, predicate=x)
    if reader == "effect":
        b.dispatch(publish, x, score, result)
    else:
        b.dispatch(partial if reader == "partial" else square_score, x, score)
    b.observe(score, name="after")
    if reader in ("after", "both"):
        b.dispatch(use_old_flag, score, result)
    b.dispatch(advance, x)
    g = b.compile()
    assert g._optional_snapshot_workspace == (reader == "display")
    g._instance._fixed_runtime_args["score"].fill(12)
    args = frame(0)
    args["result"] = ti.ndarray(ti.i32, shape=())
    args["result"].fill(0)
    bound = g.bind(args)
    held, total, old = [], 0, 12
    for i, value in enumerate((5, 1, 6, 0, 3, 7, 1, 2)):
        args["x"].fill(value)
        if i == 2:
            assert g.request_observation()
            with pytest.raises(RuntimeError, match="alias|distinct|different"):
                g.submit(dict(args, x=args["status"]), observations="requested")
            assert g.latest_observation_stats()["request_pending"] and args["result"][None] == total
        mode = (True, True, "requested", False, "requested", False, False, True)[i]
        telemetry = "summary" if i == 5 else False
        # At step six the loop exits with a false predicate. A possible
        # arm reader must still keep the pre-loop square on this frame.
        rotate = reader == "arm" and ti.lang.impl.current_cfg().arch == ti.vulkan
        borrow = rotate and i == 6
        with monkeypatch.context() as patch:
            if borrow:
                prior = g._instance._fixed_runtime_args["score"][None]
                busy = Mock()
                busy.done.return_value = False
                patch.setattr(g._instance, "_exclusive_internal_completion", busy)
            t = g.submit(bound if i % 2 else args, observations=mode, telemetry=telemetry)
            t.wait()
        terminal = max(0, value - 2)
        first = value ** 2
        last = first if reader == "partial" and not terminal else terminal ** 2
        if reader in ("before", "both") or (reader == "arm" and terminal):
            total += first
        if reader in ("after", "both"):
            total += last
        total += 10 * bool(terminal) + 7 * (reader == "effect")
        assert args["x"][None] == terminal - 1 and args["result"][None] == total
        expected = dict(before=dict(score=first), after=dict(score=last))
        if reader == "previous":
            expected["old"] = dict(score=old)
        old = last
        omitted = sum(s.get("snapshot_producer_skips", 0) for s in g._graph_stats if isinstance(s, dict))
        skipped = dict(g._instance._executable.last_skipped)
        assert omitted == sum(node.dispatch_count - (payload.dispatch_count if payload else 0)
                              for node, payload in skipped.items())
        if mode is True:
            held.append((t, expected))
        elif i == 4:
            assert g.poll_observations().values == expected
        elif telemetry:
            assert t.telemetry().regions[0].logical_iterations == 2
        else:
            assert omitted == {"display": 2, "before": 1, "after": 1, "arm": 1, "previous": 1}.get(reader, 0)
            if reader == "previous":
                # The next entry sees the terminal square, even if the
                # current capture was disabled or could not get a slot.
                assert not g._slot_local_probes and not g._reuse_idle_probes
                assert g._instance._fixed_runtime_args["score"][None] == last
            if reader == "arm":
                assert g._slot_local_probes == g._reuse_idle_probes == rotate
                if borrow:
                    busy.wait.assert_not_called()
                    assert g._instance._fixed_runtime_args["score"][None] == prior
                    slot, = [s for s in g._instance._observation_arena._slots if s.get("probe_reuses")]
                    assert slot["probe"]["score"][None] == first
                else:
                    assert g._instance._fixed_runtime_args["score"][None] == first
        if i == 2:
            assert g.latest_observation_stats()["request_pending"]
            assert held[0][0].observations() == held[0][1]
    g.close()
    for t, expected in reversed(held):
        assert t.observations() == expected


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_only_external_dispatches_are_snapshots():
    b = ti.graph.GraphBuilder()
    x, checks, status = [
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0) for name in ("x", "checks", "status")
    ]
    pred = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "predicate", ti.i32, ndim=1)
    score = b.private_ndarray("score", ti.i32, ())
    cond, check, body, yes = [b.create_sequential() for _ in range(4)]
    check.dispatch(evaluate_active, x, pred, checks, status)
    body.dispatch(advance, x)
    cond.while_loop(check, body, predicate=pred, status=status, control_inputs=(x, checks),
                    carried_state=(x,), max_iterations=2)
    yes.dispatch(advance, x)
    b.if_then_else(cond, yes, predicate=x)
    b.dispatch(square_score, x, score)
    b.observe(score)
    g = b.compile()
    assert g._optional_snapshot_workspace
    a = frame(7)
    g.submit(a, observations=False).wait()
    assert a["x"][None] == 4 and a["checks"][None] == 3
    assert g._instance._executable.last_skipped
    assert g.submit(a).observations()["observation"]["score"] == 1
    g.close()


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("capacity", [1, 3, 5])
@pytest.mark.parametrize("required", [False, True])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_ordered_tail_uses_the_live_frame(monkeypatch, ordered, capacity, required):
    @ti.kernel
    def select_remaining(x: S, flag: S):
        flag[None] = int(x[None] > 0)

    @ti.kernel
    def remember(value: S, offset: ti.i32, prior: S):
        prior[None] = value[None] + offset

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", str(capacity))
    b = ti.graph.GraphBuilder()
    x, checks, status, result, other = [
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        for name in ("x", "checks", "status", "result", "other")
    ]
    pred = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "predicate", ti.i32, ndim=1)
    prior = b.private_ndarray("prior", ti.i32, (), exclusive_submission=not ordered)
    display = b.private_ndarray("display", ti.i32, ())
    offset = b.private_scalar("offset", ti.i32, 9)
    cond, check, body, yes = [b.create_sequential() for _ in range(4)]
    check.dispatch(evaluate_active, x, pred, checks, status)
    body.dispatch(advance, x)
    parent = b if required else cond
    parent.while_loop(check, body, predicate=pred, status=status, control_inputs=(x, checks),
                      carried_state=(x,), max_iterations=2)
    flag = x
    if required:
        flag = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "flag", ti.i32, ndim=0)
        cond.dispatch(select_remaining, x, flag)
    yes.dispatch(use_old_flag, prior, result)
    b.if_then_else(cond, yes, predicate=flag)
    b.dispatch(square_score, result, display)
    b.dispatch(remember, result, offset, prior)
    b.observe(display, prior, name="saved")
    if required:
        b.dispatch(use_old_flag, display, result)
    b.dispatch(use_old_flag, prior, result)
    b.observe(result, name="sum")
    b.dispatch(advance, other)
    b.observe(result, other, name="end")
    g = b.compile()
    members, tail = g._spec._idle_tail
    # Vulkan also records packet generation, the gated arm and, for
    # a standalone choice, the selector kernel following the loop.
    extra = (2 + required) if ti.lang.impl.current_cfg().arch == ti.vulkan else 0
    assert len(members) == 3 and tail.dispatch_count == (5 if required else 3) + extra
    assert tail.fixed_runtime_args["prior"] is g._spec.fixed_runtime_args["prior"]
    assert tail.fixed_runtime_args["offset"] == 9
    assert g._optional_snapshot_workspace == (ordered and not required)
    executable = g._instance._executable
    capture_tail, = executable.captures
    assert len(capture_tail.members) == 3 and len(capture_tail.snapshots) == 3
    previous = 4
    live = g._instance._fixed_runtime_args["prior"]
    live.fill(previous)
    held = []
    for i, value in enumerate((5, 0, 1, 4, 3, 0, 5, 2, 6, 1, 7)):
        data = frame(value)
        if required:
            data["flag"] = ti.ndarray(ti.i32, shape=())
        data["result"] = ti.ndarray(ti.i32, shape=())
        data["result"].fill(i)
        if i % 2:
            data["other"] = data["result"]
        else:
            data["other"] = ti.ndarray(ti.i32, shape=())
            data["other"].fill(0)
        if i == 3:
            assert g.request_observation()
            with pytest.raises(RuntimeError, match="Missing graph runtime arguments"):
                g.submit({}, observations="requested")
            assert g.latest_observation_stats()["request_pending"] and live[None] == previous
        if i == 5:
            assert held[0][0].observations() == held[0][1]
        mode = True if i in (0, 6, 7, 10) else "requested" if i in (3, 5) else False
        t = g.submit(g.bind(data) if i % 3 else data, observations=mode, telemetry="summary" if i == 8 else False)
        t.wait()
        first = i + (previous if value > 2 else 0)
        previous = first + 9
        combined = first + previous + (first ** 2 if required else 0)
        final = combined - i % 2
        other_value = final if i % 2 else -1
        assert live[None] == previous and data["result"][None] == final and data["other"][None] == other_value
        expected = dict(saved=dict(display=first ** 2, prior=previous), sum=dict(result=combined),
                        end=dict(result=final, other=other_value))
        sampled = mode is True or i == (5 if capacity == 1 else 3)
        assert executable.last_capture == sampled
        if sampled:
            stats = [g._instance._segment_stats(n, False) for n in capture_tail.members]
            assert all(not s["diagnostics_counters_complete"] for s in stats)
            assert stats[0]["known_compiled_dispatches"] == 7 + required + extra
            assert not any(s["known_compiled_dispatches"] for s in stats[1:])
        if mode is True:
            held.append((t, expected))
        elif i == (5 if capacity == 1 else 3):
            assert g.poll_observations().values == expected
        elif i == 8:
            assert t.telemetry().regions[0].logical_iterations == 2
            assert not g._instance._executable.last_skipped
        else:
            assert executable.last_idle_tail
            omitted = sum(s.get("snapshot_producer_skips", 0) for s in g._graph_stats if isinstance(s, dict))
            assert omitted == int(not required)
            assert bool(executable.last_skipped) == (not required)
    g.close()
    for t, expected in reversed(held):
        assert t.observations() == expected


@pytest.mark.parametrize("route", ["lanes", "redeclare", "nonexclusive"])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_branch_capture_uses_only_its_own_workspace(monkeypatch, route):
    # A large ring still needs an exclusive frame to share one cache.
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "5")
    @ti.kernel
    def choose(x: S, flag: S):
        flag[None] = int(x[None] > 0)

    b = ti.graph.GraphBuilder()
    names = ("x", "flag", "__ti_snapshot_0_destination_0")
    x, flag, result = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, n, ti.i32, ndim=0) for n in names]
    saved = b.private_ndarray("saved", ti.i32, (), exclusive_submission=route != "nonexclusive")
    cond, yes = b.create_sequential(), b.create_sequential()
    cond.dispatch(choose, x, flag)
    yes.dispatch(use_old_flag, saved, result)
    b.if_then_else(cond, yes, predicate=flag)
    b.dispatch(square_score, result, saved)
    observed = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, names[2], ti.i32, ndim=0) if route == "redeclare" else result
    b.observe(observed, saved, name="before")
    b.dispatch(advance, result)
    b.observe(result, name="after")
    lanes = 2 if route == "lanes" else 1
    g = b.compile(workspace_lanes=lanes)
    assert bool(g._instance._executable.captures) == (lanes == 2)
    values = [0] * lanes
    held = []
    for i in range(lanes * 4):
        lane = i % lanes
        data = {n: ti.ndarray(ti.i32, shape=()) for n in names}
        data["x"].fill(int(i >= lanes))
        data[names[2]].fill(lane + 1)
        first = values[lane] + lane + 1
        values[lane] = first ** 2
        sample = i // lanes != 1
        t = g.submit(data, observations=sample, workspace_lane=lane)
        t.wait()
        assert data[names[2]][None] == first - 1
        if sample:
            held.append((t, {"before": {names[2]: first, "saved": first ** 2}, "after": {names[2]: first - 1}}))
    if lanes == 2:
        caches = [instance._executable.captures[0]._jit_cache for instance in g._workspace_pool.instances]
        assert caches[0] is not caches[1]
    g.close()
    for t, expected in reversed(held):
        assert t.observations() == expected


@pytest.mark.parametrize("capacity", [1, 2, 4, 5])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_ordered_condition_slots_keep_the_same_carried_value(monkeypatch, capacity):
    @ti.kernel
    def choose(x: S, flag: S):
        flag[None] = int(x[None] > 0)

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", str(capacity))
    b = ti.graph.GraphBuilder()
    x, flag, result = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, ti.i32, ndim=0)
                       for k in ("x", "flag", "result")]
    saved = b.private_ndarray("saved", ti.i32, (), exclusive_submission=False)
    cond, yes = b.create_sequential(), b.create_sequential()
    cond.dispatch(choose, x, flag)
    yes.dispatch(use_old_flag, saved, result)
    b.if_then_else(cond, yes, predicate=flag)
    b.dispatch(square_score, x, saved)
    b.observe(result, saved, name="before")
    b.dispatch(advance, result)
    b.observe(result, saved, name="after")
    g = b.compile()
    captures = g._instance._executable.captures
    assert len(captures) == int(capacity <= 4)
    storage = g._instance._fixed_runtime_args["saved"]
    frames = []
    tickets = []
    previous = 0
    # One ordered stream, no private storage handoff. Keep every ticket
    # alive while crossing the ring twice and changing public bindings.
    for i in range(2 * capacity + 5):
        data = {k: ti.ndarray(ti.i32, shape=()) for k in ("x", "flag", "result")}
        data["x"].fill(i)
        data["result"].fill(10 + i)
        frames.append(data)
    for i, data in enumerate(frames):
        sample = i != capacity
        if i == capacity:
            assert g.request_observation()
            with pytest.raises(RuntimeError, match="Missing graph runtime arguments"):
                g.submit({}, observations="requested")
            assert g.latest_observation_stats()["request_pending"]
        t = g.submit(data, observations=True if sample else "requested")
        first = 10 + i + previous
        previous = i * i
        if sample:
            tickets.append((t, dict(before=dict(result=first, saved=previous),
                                    after=dict(result=first - 1, saved=previous))))
        else:
            assert g.latest_observation_stats()["request_pending"]
            assert g._instance._executable.last_idle_tail
    t.wait()
    assert g._instance._fixed_runtime_args["saved"] is storage and storage[None] == previous
    assert not g.execution_stats().memory.internal_storage_waits
    if captures:
        tail, = captures
        caches = tuple(tail.slot_caches.values())
        assert len(caches) == len(set(map(id, caches))) == capacity
        stats = tail.snapshot_graph_stats
        # Two payload kernels and one pack per observation.
        assert stats["known_compiled_dispatches"] == 4
        for key in ("known_persistent_argument_bytes", "known_deferred_host_argument_bytes"):
            assert stats[key] == sum(c._debug_graph_stats(False)[key] for c in caches)
    g.close()
    for t, expected in reversed(tickets):
        assert t.observations() == expected


@pytest.mark.parametrize("storage", ["exclusive", "ordered", "public"])
@pytest.mark.parametrize("trailing", [False, True])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_ordered_condition_reads_between_decisions(monkeypatch, storage, trailing):
    @ti.kernel
    def choose(x: S, flag: S):
        flag[None] = int(x[None] > 0)

    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "2")
    b = ti.graph.GraphBuilder()
    x, result, flag = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, ti.i32, ndim=0)
                       for k in ("x", "result", "flag")]
    if storage == "public":
        saved = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "saved", ti.i32, ndim=0)
    else:
        saved = b.private_ndarray("saved", ti.i32, (), exclusive_submission=storage == "exclusive")
    b.observe(saved, x, name="entry")
    for label in ("first", "second"):
        if label == "second":
            b.dispatch(advance, x)
            b.observe(x, result, name="between")
        b.dispatch(square_score, x, saved)
        b.observe(saved, name=label)
        cond, yes = b.create_sequential(), b.create_sequential()
        cond.dispatch(choose, x, flag)
        yes.dispatch(use_old_flag, saved, result)
        b.if_then_else(cond, yes, predicate=flag)
    if trailing:
        b.dispatch(advance, result)
        b.observe(result, name="done")
    g = b.compile()
    saved_array = ti.ndarray(ti.i32, shape=()) if storage == "public" else g._instance._fixed_runtime_args["saved"]
    saved_array.fill(11)
    executable = g._instance._executable
    expected_runs = (2 if ti.lang.impl.current_cfg().arch == ti.vulkan else 0) + int(trailing)
    assert len(executable.captures) == expected_runs
    previous = 11
    held = []
    for i, value in enumerate((3, 0, -1, 2, 1, 0, 4, -2, 3)):
        data = {k: ti.ndarray(ti.i32, shape=()) for k in ("x", "result", "flag")}
        alias = i % 2 == 0
        data["x"].fill(value)
        if alias:
            data["result"] = data["x"]
        else:
            data["result"].fill(i)
        sample = i not in (1, 3, 6)
        if storage == "public":
            if i == 1:
                with pytest.raises(RuntimeError, match="Missing graph runtime arguments"):
                    g.submit(data, observations=False)
                assert saved_array[None] == previous
            data["saved"] = saved_array
        t = g.submit(data, observations=sample)
        if storage == "public":
            assert not executable.last_skipped
        assert executable.last_capture == (sample and bool(expected_runs))
        t.wait()
        first = (value if alias else i) + (value * value if value > 0 else 0)
        second = (first if alias else value) - 1
        middle = second if alias else first
        expected = dict(entry=dict(saved=previous, x=value), first=dict(saved=value * value),
                        between=dict(x=second, result=middle), second=dict(saved=second * second))
        previous = second * second
        final = middle + (previous if second > 0 else 0) - int(trailing)
        if trailing:
            expected["done"] = dict(result=final)
        assert saved_array[None] == previous and data["result"][None] == final
        if sample:
            held.append((t, expected))
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("kind,capacity", [("if", 2), ("switch", 7)])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_observed_choice_keeps_original_selector_and_slot(monkeypatch, kind, capacity):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", str(capacity))
    b = ti.graph.GraphBuilder()
    x, flag, result = [
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        for name in ("x", "flag", "result")
    ]
    b.dispatch(advance, x)
    b.observe(x, result, name="entry")
    cond = b.create_sequential()
    cond.dispatch(decide, x, flag)
    arms = [b.create_sequential() for _ in range(3)]
    for i, arm in enumerate(arms):
        # The selector changes before the second dispatch of the same arm.
        arm.dispatch(consume, x, flag, result, template_args=dict(tag=100 * i))
        arm.dispatch(set_case, result, template_args=dict(delta=i + 1))
    if kind == "if":
        b.if_then_else(cond, arms[1], predicate=flag, else_region=arms[0])
    else:
        b.switch(cond, arms[:2], selector=flag, default_region=arms[2])
    b.observe(result, x, flag, name="chosen")
    again = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "result", ti.i32, ndim=0)
    b.dispatch(advance, again)
    b.observe(result, name="done")
    g = b.compile()
    exe = g._instance._executable
    vk = ti.lang.impl.current_cfg().arch == ti.vulkan
    assert bool(g._spec._choice_recording) == vk
    if vk:
        assert sum(d.dispatch_packet is not None for d in g._spec._idle_tail[1].recording_dispatches) == (
            4 if kind == "if" else 6
        )
    held = []
    for i in range(capacity + 2):
        data = {k: ti.ndarray(ti.i32, shape=()) for k in ("x", "result", "flag")}
        code = (0, -1, 1)[i % 3]
        data["x"].fill(11 + code)
        data["flag"].fill(0)
        data["result"].fill(i)
        if i % 2:
            data["result"] = data["flag"]
        if i == 0:
            with pytest.raises(RuntimeError, match="Missing graph runtime arguments"):
                g.submit({"x": data["x"]}, observations=False)
            assert data["x"][None] == 11
        entry = int(data["result"][None])
        sample = i >= 2
        ticket = g.submit(g.bind(data) if i % 2 else data, observations=sample)
        if vk:
            assert exe.last_capture == (sample and len(held) < 4)
            assert exe.last_idle_tail == (not sample)
        ticket.wait()
        arm = int(code != 0) if kind == "if" else (code if code >= 0 else 2)
        chosen = (-5 if i % 2 else entry + 10 + code + arm * 100) + arm + 1
        assert data["result"][None] == chosen - 1
        assert data["x"][None] == -8
        if sample:
            held.append((ticket, dict(entry=dict(x=10 + code, result=entry),
                                      chosen=dict(x=-8, result=chosen, flag=chosen if i % 2 else -5),
                                      done=dict(result=chosen - 1))))
    if vk:
        assert len(exe.captures[0].slot_caches) == min(capacity, 4)
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("exclusive", [False, True])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, debug=False)
def test_observed_private_choice_certifies_only_complete_bindings(exclusive):
    b = ti.graph.GraphBuilder()
    x, result = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, ti.i32, ndim=0) for k in ("x", "result")]
    flag = b.private_ndarray("flag", ti.i32, (), exclusive_submission=exclusive)
    b.dispatch(advance, x)
    cond, yes = b.create_sequential(), b.create_sequential()
    cond.dispatch(use_old_flag, x, flag)
    yes.dispatch(set_case, result, template_args=dict(delta=10))
    b.if_then_else(cond, yes, predicate=flag)
    b.dispatch(advance, result)
    b.observe(result, flag, name="after")
    g = b.compile()
    g._instance._fixed_runtime_args["flag"].fill(-10)
    vk = ti.lang.impl.current_cfg().arch == ti.vulkan
    assert bool(g._spec._choice_recording) == vk
    data = {k: ti.ndarray(ti.i32, shape=()) for k in ("x", "result")}
    data["x"].fill(11)
    data["result"].fill(1)
    bound = g.bind(dict(data, result=ti.ndarray(ti.i32, shape=1)))
    assert not bound.fast_path_qualified
    with pytest.raises(RuntimeError, match="Graph observation"):
        g.submit(bound, observations=False)
    assert data["x"][None] == 11
    bound.update(result=data["result"])
    assert bound.fast_path_qualified and bound.statistics()["control_publish_validated"]
    first = g.submit(bound)
    assert g._instance._executable.last_capture
    g.submit(bound, observations=False).wait()
    assert g._instance._executable.last_idle_tail == vk
    assert data["result"][None] == 9
    x2 = ti.ndarray(ti.i32, shape=())
    x2.fill(12)
    bound.update(x=x2)
    assert g.submit(bound).observations() == {"after": {"result": 18, "flag": 20}}
    assert first.observations() == {"after": {"result": 0, "flag": 0}}
    assert g.binding_statistics()["version_fast_replays"] == 3
    assert g.binding_statistics()["control_publish_validations"] == 2
    g.close()


@pytest.mark.parametrize("budget", [0, 3])
@pytest.mark.parametrize("embedded", [False, True])
@test_utils.test(arch=ti.vulkan, offline_cache=False, debug=False)
def test_terminal_choice_after_last_check(monkeypatch, budget, embedded):
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "6")
    b = ti.graph.GraphBuilder()
    x, checks, status, flag, result = [
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0)
        for name in ("x", "checks", "status", "flag", "result")
    ]
    pred = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "predicate", ti.i32, ndim=1)
    cond, check, body, done, more = [b.create_sequential() for _ in range(5)]
    b.dispatch(advance, x)
    b.observe(x, name="entry")
    check.dispatch(evaluate_active, x, pred, checks, status)
    body.dispatch(advance, x)
    owner = cond if embedded else b
    owner.while_loop(check, body, predicate=pred, status=status, control_inputs=(x, checks),
                     carried_state=(x,), max_iterations=budget)
    if not embedded:
        b.observe(x, status, name="exit")
    cond.dispatch(decide, status, flag)
    for arm, tag in ((done, 100), (more, 200)):
        arm.dispatch(consume, status, flag, result, template_args=dict(tag=tag))
    b.if_then_else(cond, more, predicate=flag, else_region=done)
    b.observe(status, flag, result, name="chosen")
    b.dispatch(advance, result)
    b.observe(result, checks, name="done")
    g = b.compile()
    exe = g._instance._executable
    assert len(exe.captures) == 2
    assert len(exe._idle_steps) == len(exe._capture_steps) == 3
    held = []
    for i, value in enumerate((0, 1, 2, 3, 8, 0, 4, 3, 7, 1)):
        args = frame(value + 1)
        for key in ("result", "flag"):
            args[key] = ti.ndarray(ti.i32, shape=())
            args[key].fill(0)
        sample = i not in (2, 6, 9)
        telemetry = "summary" if i == 6 else False
        t = g.submit(g.bind(args) if i % 2 else args, observations=sample, telemetry=telemetry)
        t.wait()
        turns = min(value, budget)
        remaining = value - turns
        chosen = remaining + (210 if remaining else 110)
        assert args["checks"][None] == turns + 1
        assert args["predicate"][0] == (-7 if remaining else 0)
        assert args["result"][None] == chosen - 1
        assert exe.last_idle_tail == (not sample and not telemetry)
        # The seventh exact submission preserves the oldest result
        # before reusing its original destination and both recordings.
        assert exe.last_capture == (sample and len(held) % 6 < 4)
        if telemetry:
            assert t.telemetry().regions[0].logical_iterations == turns
        if sample:
            expected = dict(entry=dict(x=value), chosen=dict(status=-8, flag=-5, result=chosen),
                            done=dict(result=chosen - 1, checks=turns + 1))
            if not embedded:
                expected["exit"] = dict(x=remaining, status=remaining + 10)
            held.append((t, expected))
    assert all(len(c.slot_caches) == 4 for c in exe.captures)
    g.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected
