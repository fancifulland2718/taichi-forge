"""Control schedule decisions use only matching, explicitly waited batches."""

import gc
import weakref

import pytest

import taichi_forge as ti
from taichi_forge.graph._control_flow import _control
from taichi_forge.graph._execution import _observations
from taichi_forge.graph._control_flow._control_policy import ControlPolicy
from taichi_forge.graph._graph import _cuda_structured_control_routes
from tests import test_utils


class Binding:
    pass


def window(policy, binding, masked_ns=50, conditional_ns=100, *, count=8, capture=1, delay=0):
    for i in range(count):
        serial = policy.begin(binding, "requested", i * 10)
        sample = policy.published(serial, i == capture, i * 10 + 1)
    masked = policy.masked
    cost = masked_ns if masked else conditional_ns
    policy.waited(sample[1], count * 10 + delay, count * cost + delay)
    return masked


def test_repeatable_gain_and_binding_lifetime():
    p = ControlPolicy()
    v = Binding()
    routes = [window(p, v) for _ in range(12)]
    assert routes == list(p._order)
    assert p.selected and p.costs == (100, 50)
    assert window(p, v)
    ref = weakref.ref(v)
    del v
    gc.collect()
    assert ref() is None
    assert not window(p, Binding())
    assert not p.selected and not p.costs


def test_weak_gain_cold_outliers_and_phase_change():
    p, v = ControlPolicy(), Binding()
    for i in range(12):
        window(p, v, 10_000 if i == 4 else 94)
    assert p.costs == (100, 94) and not p.selected
    for _ in range(3):
        window(p, v, conditional_ns=200)
    assert not p.costs
    for i in range(12):
        window(p, v, 10_000 if i == 4 else 60)
    assert p.selected and p.costs == (100, 60)
    for _ in range(3):
        window(p, v, masked_ns=120)
    assert not p.costs and not p.selected


def test_no_wait_or_changed_window_does_not_train():
    p, v = ControlPolicy(), Binding()
    for i in range(200):
        serial = p.begin(v, True, i * 10)
        sample = p.published(serial, True, i * 10 + 1)
        if i == 8:
            early = sample
        assert not p.masked
    p.waited(early[1], 2001, 2002)
    p.waited(sample[1], 2003, 2004)
    for _ in range(20):
        window(p, v, count=1)
        window(p, v, delay=2_000_000)
    assert not p.decisions and not p.masked_batches
    for _ in range(4):
        window(p, v)
    assert window(p, v, capture=4)
    assert not window(p, v)
    p.interrupt()
    assert not p.costs


S = ti.types.ndarray(ti.i32, ndim=0)


@ti.kernel
def start(counter: S, starts: S):
    counter[None] = 0
    starts[None] += 1


@ti.kernel
def check(counter: S, limit: S, predicate: S, checks: S):
    predicate[None] = int(counter[None] < limit[None])
    checks[None] += 1


@ti.kernel
def advance(predicate: S, counter: S):
    if predicate[None]:
        counter[None] += 1


@ti.kernel
def finish(counter: S, total: S):
    total[None] += counter[None]


@ti.kernel
def audit(checks: S):
    checks[None] += 2


@ti.kernel
def choose(counter: S, flag: S):
    flag[None] = int(counter[None] == 8)


@ti.kernel
def consume(counter: S, flag: S, total: S, tag: ti.template()):
    total[None] += counter[None] + tag
    counter[None] = -1
    flag[None] = -2


@ti.kernel
def carry_total(starts: S, total: S, prior: S, seen: S):
    seen[None] = 0
    if starts[None] > 1:
        seen[None] = prior[None]
    prior[None] = total[None]


@ti.kernel
def display_total(total: S, score: S):
    score[None] = 2 * total[None]


def build(*, audit_condition=False, choice=None, extra_arm_checks=0, mixed=None, markers=False, current=False, **options):
    builder = ti.graph.GraphBuilder()
    names = ("counter", "starts", "limit", "predicate", "checks", "total")
    args = {name: ti.ndarray(ti.i32, shape=()) for name in names}
    for value in args.values():
        value.fill(0)
    count, starts, limit, predicate, checks, total = (
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0) for name in names
    )
    if markers:
        args["scale"] = ti.ndarray(ti.f32, shape=())
        args["stamp"] = ti.ndarray(ti.i64, shape=())
        args["scale"].fill(0.0)
        args["stamp"].fill(0)
        scale = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "scale", ti.f32, ndim=0)
        stamp = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "stamp", ti.i64, ndim=0)
        builder.observe(scale, total, stamp, starts, checks, name="entry")
    builder.dispatch(start, count, starts)
    condition = builder.create_sequential()
    condition.dispatch(check, count, limit, predicate, checks)
    if audit_condition:
        condition.dispatch(audit, checks)
    body = builder.create_sequential()
    body.dispatch(advance, predicate, count)
    decision = builder.create_sequential() if choice else None
    owner = decision if choice == "switch" else builder
    owner.while_loop(
        condition, body, predicate=predicate, counter=count, control_inputs=(count, limit, checks),
        carried_state=(count,), **dict({"max_iterations": 8, "masked_execution": True}, **options),
    )
    if choice:
        args["flag"] = ti.ndarray(ti.i32, shape=())
        flag = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "flag", ti.i32, ndim=0)
        if choice == "if":
            builder.observe(count, checks, name="before")
        decision.dispatch(choose, count, flag)
        decision.dispatch(audit, checks)
        arms = [builder.create_sequential() for _ in range(2)]
        for arm, tag in zip(arms, (10, 20)):
            for _ in range(extra_arm_checks):
                arm.dispatch(audit, checks)
            arm.dispatch(consume, count, flag, total, template_args=dict(tag=tag))
        if choice == "if":
            builder.if_then_else(decision, arms[1], predicate=flag, else_region=arms[0])
        else:
            builder.switch(decision, arms, selector=flag)
    else:
        builder.dispatch(finish, count, total)
    if mixed:
        prior = builder.private_ndarray("prior", ti.i32, (), exclusive_submission=mixed == "exclusive")
        args["seen"] = ti.ndarray(ti.i32, shape=())
        seen = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "seen", ti.i32, ndim=0)
        builder.dispatch(carry_total, starts, total, prior, seen)
        score = builder.private_ndarray("score", ti.i32, ())
        builder.dispatch(display_total, total, score)
        builder.observe(score, seen, name="display")
        if current:
            args["metric"] = ti.ndarray(ti.i32, shape=())
            metric = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "metric", ti.i32, ndim=0)
            builder.dispatch(display_total, score, metric)
    if markers:
        builder.observe(starts, stamp, scale, name="exit")
    builder.observe(count, total)
    return builder.compile(), args


def require_routes():
    if len(_cuda_structured_control_routes()) != 2:
        pytest.skip("Need both native CUDA control routes")


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_policy_exclusions_and_explicit_wait(monkeypatch):
    require_routes()
    for options in (dict(max_iterations=0), dict(max_iterations=64), dict(masked_execution=False),
                    dict(chunk_size=4), dict(lowering_mode="native_required")):
        graph, _ = build(**options)
        assert graph._control_policy is None
        graph.close()
    graph, args = build()
    assert graph._control_policy is not None
    bound = graph.bind(args)
    for _ in range(20):
        t = graph.submit(bound, observations=False)
    assert graph._control_policy.decisions == 0 and not graph._control_policy.masked
    t.wait()
    assert graph.submit(args, observations=False)._control_sample is None
    instrumented = graph.submit(bound, telemetry="summary", observations=False)
    assert instrumented._control_sample is None
    assert instrumented.telemetry().regions[0].logical_iterations == 0
    assert args["starts"][None] == args["checks"][None] == 22
    graph.close()


@pytest.mark.parametrize("choice", ["if", "switch"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_loop_trial_preserves_terminal_choice_and_last_read(monkeypatch, choice):
    require_routes()
    # Large rings keep the segmented capture, including independent arm caches.
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "5")
    for options in (dict(masked_execution=False), dict(chunk_size=4), dict(max_iterations=17)):
        graph, _ = build(choice=choice, **options)
        assert graph._control_policy is None
        graph.close()

    graph, args = build(choice=choice)
    assert graph._instance._executable._sampled_choice_region is None
    bound = graph.bind(args)
    policy = graph._control_policy
    begin = policy.begin

    def trial(*a):
        serial = begin(*a)
        policy.masked = i not in (1, 6, 8)
        return serial

    monkeypatch.setattr(policy, "begin", trial)
    total = checks = 0
    for i, limit in enumerate((0, 8, 12, 3, 9, 1, 8, 4), 1):
        args["limit"].fill(limit)
        capture = i % 3 != 0
        ticket = graph.submit(args if i == 5 else bound, observations=capture)
        assert (ticket._control_sample is None) == (i == 5)
        ticket.wait()
        count = min(8, limit)
        checks += count + 3
        total += count + (20 if count == 8 else 10)
        if capture:
            snap = ticket.observations()
            if choice == "if":
                assert snap["before"] == dict(counter=count, checks=checks - 2)
            assert snap["observation"] == dict(counter=-1, total=total)
        assert args["starts"][None] == i and args["checks"][None] == checks
        assert args["counter"][None] == -1 and args["flag"][None] == -2
        assert args["predicate"][None] == int(limit > 8)
        assert args["total"][None] == total
        steps = graph._instance._executable.last_regions
        assert [r.last_masked for r in steps if getattr(r, "policy", None) is policy] == [i not in (1, 5, 6, 8)]
    assert not policy.disabled
    branch = next(n for n in graph._spec.structured_control_nodes if hasattr(n, "_trial_arm_cache"))
    assert branch._trial_arm_cache is not branch._native_jit_cache
    assert branch._trial_arm_cache._debug_graph_stats(False)["last_path"].startswith("cuda_masked_")
    baseline = branch._trial_baseline_cache
    assert baseline is not branch._native_jit_cache and baseline is not branch._trial_arm_cache
    assert baseline._debug_graph_stats(False)["last_path"] == "cuda_exact_replay"
    assert branch._native_jit_cache._debug_graph_stats(False)["last_path"] == "cuda_capture"
    assert len(branch.snapshot_graph_stats) == 6  # Three caches, condition, two arms.
    graph.close()


@pytest.mark.parametrize("choice", ["if", "switch"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_short_choice_wait_feeds_exact_reader_and_latest_display(monkeypatch, choice):
    require_routes()
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    graph, args = build(choice=choice)
    bound = graph.bind(args)
    p = graph._control_policy
    waited = p.waited

    def measure(serial, entered, finished):
        # Keep the real wait and both launches. Control only the relative
        # timings passed to the policy after completion, independent of load.
        assert p._published <= entered <= finished
        waited(serial, p._published, p._start + (10_000_000 if p.masked else 20_000_000))

    monkeypatch.setattr(p, "waited", measure)
    held = []
    total = checks = 0
    for step in range(32):
        limit = (0, 2, 8, 10)[step % 4]
        args["limit"].fill(limit)
        assert graph.request_observation()
        ticket = graph.submit(bound, observations="exact_and_requested")
        ticket.wait()
        count = min(limit, 8)
        total += count + (20 if count == 8 else 10)
        checks += count + 3
        expected = {"observation": dict(counter=-1, total=total)}
        if choice == "if":
            expected["before"] = dict(counter=count, checks=checks - 2)
        assert graph.poll_observations().values == expected
        assert args["flag"][None] == -2 and args["predicate"][None] == int(limit > 8)
        held.append((ticket, expected))
    assert p.decisions == 1 and p.selected and p.masked_batches == 20
    assert args["starts"][None] == 32 and args["checks"][None] == checks
    graph.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("choice", ["if", "switch"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_terminal_choice_rebinds_selector_and_reads_held_versions(monkeypatch, choice):
    require_routes()
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    graph, args = build(choice=choice)
    policy = graph._control_policy
    begin = policy.begin

    def trial(*a):
        serial = begin(*a)
        policy.masked = masked
        return serial

    monkeypatch.setattr(policy, "begin", trial)
    # More destinations than the native two-slot replay cache. Revisit
    # each binding after both schedules have patched its argument packets.
    bindings = []
    totals = [0] * 4
    for limit in (0, 8, 2, 11):
        arrays = {key: ti.ndarray(ti.i32, shape=()) for key in ("flag", "total", "limit")}
        arrays["total"].fill(0)
        arrays["limit"].fill(limit)
        bindings.append((graph.bind(dict(args, **arrays)), arrays, min(8, limit)))
    held = []
    checks = 0
    for step in range(48):
        index = (step // 2) % len(bindings)
        bound, _, count = bindings[index]
        masked = bool(step % 2)
        executable = graph._instance._executable
        sampled = executable._sampled_choice_region
        before = ti.runtime.stats().submission.graph_backend_submissions
        ticket = graph.submit(bound)
        assert ti.runtime.stats().submission.graph_backend_submissions - before == 1
        assert executable.last_regions == (sampled,) and sampled.last_masked == masked
        assert list(sampled._capture_frames) == [bound._version]
        assert not executable.last_snapshot_skipped
        checks += count + 3
        totals[index] += count + (20 if count == 8 else 10)
        expected = {"observation": dict(counter=-1, total=totals[index])}
        if choice == "if":
            expected["before"] = dict(counter=count, checks=checks - 2)
        held.append((ticket, expected))
    ticket.wait()
    assert args["starts"][None] == len(held) and args["checks"][None] == checks
    for (_, arrays, _), total in zip(bindings, totals):
        assert arrays["total"][None] == total and arrays["flag"][None] == -2
    assert graph.execution_stats().memory.observation_arena_slots == 3
    for caches in (sampled.control._native_region_caches, sampled.control._trial_masked_caches):
        assert 1 <= sum(isinstance(k, tuple) and k[0] == "choice" for k in caches) <= 3
    graph.close()
    for ticket, expected in reversed(held):
        assert ticket.observations() == expected


@pytest.mark.parametrize("choice", ["if", "switch"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_terminal_choice_trial_counts_all_arms(choice):
    require_routes()
    # Sixteen iterations of three dispatches leave sixteen for both arms.
    for extra in (7, 8):
        graph, args = build(choice=choice, max_iterations=16, audit_condition=True, extra_arm_checks=extra)
        assert graph._control_policy is not None
        assert (graph._instance._executable._trial_decision is not None) == (extra == 7)
        graph.submit(graph.bind(args)).wait()
        assert args["checks"][None] == 5 + 2 * extra
        assert args["total"][None] == 10
        graph.close()


@pytest.mark.parametrize("choice", ["if", "switch"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_conditional_idle_choice_requires_native_support_and_active_binding(monkeypatch, choice):
    from taichi_forge.graph import _graph

    require_routes()
    with monkeypatch.context() as patch:
        patch.delattr(_graph._ti_core.CompiledGraphJITCache, "_supports_conditional_loop_choice")
        graph, args = build(choice=choice)
    executable = graph._instance._executable
    joined = executable._masked_idle_region
    assert not joined.join_conditional
    args["limit"].fill(2)
    bound = graph.bind(args)
    graph.submit(bound, observations=False).wait()
    assert joined not in executable.last_regions
    joined.join_conditional = True
    graph.submit(args, observations=False).wait()
    assert joined not in executable.last_regions
    assert "terminal" not in joined.control._native_region_caches
    for _ in range(2):
        graph.submit(bound, observations=False).wait()
        assert executable.last_regions == (joined,) and not joined.last_masked
    assert joined.control_path() == "cuda_exact_replay"
    assert args["starts"][None] == 4 and args["total"][None] == 48
    graph.close()


@pytest.mark.parametrize("choice", ["if", "switch"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_idle_choice_publishes_arguments_with_binding_revision(monkeypatch, choice):
    from taichi_forge.graph import _graph

    require_routes()
    graph, args = build(choice=choice)
    bound = graph.bind(args)
    original = bound._version.execution_frame
    assert isinstance(original, _graph._ti_core._CudaLoopArguments)
    joined = graph._instance._executable._masked_idle_region
    compiled = joined.compiled_graph
    policy = graph._control_policy
    begin = policy.begin
    seen = []

    class Entry:
        def __getattr__(self, name):
            return getattr(compiled, name)

        def jit_submit_adaptive_cuda_region_cached(self, config, values, cache, *rest):
            seen.append(values)
            return compiled.jit_submit_adaptive_cuda_region_cached(config, values, cache, *rest)

    def trial(*a):
        serial = begin(*a)
        policy.masked = len(seen) % 2 == 1
        return serial

    monkeypatch.setattr(joined, "compiled_graph", Entry())
    monkeypatch.setattr(policy, "begin", trial)
    args["limit"].fill(2)
    first = graph.submit(bound, observations=False)
    snapshot = graph.submit(bound)
    second = graph.submit(bound, observations=False)
    assert seen == [original, original]
    new_total = ti.ndarray(ti.i32, shape=())
    new_total.fill(5)
    with monkeypatch.context() as patch:
        def fail(_):
            raise RuntimeError("prepare arguments failed")

        patch.setattr(joined.compiled_graph, "_prepare_cuda_loop_arguments", fail)
        with pytest.raises(RuntimeError, match="prepare arguments failed"):
            bound.update(total=new_total)
    assert bound.revision == 1 and bound._version.execution_frame is original
    bound.update(total=new_total)
    current = bound._version.execution_frame
    assert current is not original and bound.revision == 2
    args["limit"].fill(12)
    for _ in range(2):
        graph.submit(bound, observations=False).wait()
    assert seen == [original, original, current, current]
    assert args["total"][None] == 36 and new_total[None] == 61
    assert args["starts"][None] == 5 and args["checks"][None] == 37
    assert snapshot.observations()["observation"] == dict(counter=-1, total=24)
    second.wait()
    first.wait()
    graph.close()


@pytest.mark.parametrize("choice", ["if", "switch"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_idle_choice_rejects_foreign_frame_before_launch(monkeypatch, choice):
    require_routes()
    graph, args = build(choice=choice)
    other, foreign_args = build(choice=choice)
    foreign = other.bind(foreign_args)._version.execution_frame
    bound = graph.bind(args)
    joined = graph._instance._executable._masked_idle_region
    compiled = joined.compiled_graph

    class Entry:
        def jit_submit_adaptive_cuda_region_cached(self, config, values, cache, *rest):
            return compiled.jit_submit_adaptive_cuda_region_cached(config, foreign, cache, *rest)

    with monkeypatch.context() as patch:
        patch.setattr(joined, "compiled_graph", Entry())
        with pytest.raises(RuntimeError, match="another Graph"):
            graph.submit(bound, observations=False)
    assert args["starts"][None] == foreign_args["starts"][None] == 0
    graph.submit(bound, observations=False).wait()
    assert args["starts"][None] == 1 and args["total"][None] == 10
    other.close()
    graph.close()


@pytest.mark.parametrize("choice", ["if", "switch"])
@pytest.mark.parametrize("masked", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_idle_choice_rebinds_latched_selector(monkeypatch, choice, masked):
    from taichi_forge.graph._control_flow._control_policy import _RotatingChoicePolicy

    require_routes()
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    graph, args = build(choice=choice)
    policy = graph._control_policy
    begin = policy.begin
    executable = graph._instance._executable
    joined = executable._masked_idle_region
    assert joined is not None and joined.terminal is not None and joined.join_conditional
    assert isinstance(policy, _RotatingChoicePolicy)
    assert policy is joined.policy is executable._decision_policy

    def trial(*a):
        serial = begin(*a)
        policy.masked = masked
        return serial

    monkeypatch.setattr(policy, "begin", trial)
    # Independent roots may reuse the consumed predicate. The nested
    # switch keeps its stricter no-alias binding certificate.
    flags = [args["flag"], ti.ndarray(ti.i32, shape=()), args["predicate"]]
    if choice == "switch":
        from taichi_forge.lang.exception import TaichiRuntimeError

        with pytest.raises(TaichiRuntimeError, match="must not alias"):
            graph.bind(dict(args, flag=args["predicate"]))
        flags[2] = ti.ndarray(ti.i32, shape=())
    bindings = [graph.bind(dict(args, flag=flag)) for flag in flags]
    total = checks = 0
    for i, limit in enumerate((0, 8, 2, 11, 1, 9, 3, 0, 12, 7, 8, 0)):
        args["limit"].fill(limit)
        for flag in flags:
            flag.fill(51)
        slot = i % len(flags)
        before = ti.runtime.stats().submission.graph_backend_submissions
        ticket = graph.submit(bindings[slot], observations=False)
        assert ti.runtime.stats().submission.graph_backend_submissions - before == 1
        ticket.wait()
        assert executable.last_regions == (joined,) and joined.last_masked == masked
        if masked:
            assert joined.control_path().startswith("cuda_masked_")
        else:
            assert joined.control_path() in ("cuda_capture", "cuda_exact_replay")
        count = min(limit, 8)
        checks += count + 3
        total += count + (20 if count == 8 else 10)
        assert args["total"][None] == total and args["checks"][None] == checks
        assert args["starts"][None] == i + 1 and args["counter"][None] == -1
        for j, flag in enumerate(flags):
            other = int(limit > 8) if flag is args["predicate"] else 51
            assert flag[None] == (-2 if j == slot else other)
    assert not policy.disabled and joined.terminal._trial_arm_cache is None
    # A sampled step keeps the intermediate count and uses its own cache.
    ticket = graph.submit(bindings[0])
    snap = ticket.observations()
    assert snap["observation"] == dict(counter=-1, total=total + 10)
    if choice == "if":
        assert snap["before"] == dict(counter=0, checks=checks + 1)
    assert executable.last_regions == (executable._sampled_choice_region,)
    assert joined.terminal._trial_arm_cache is None and joined.terminal._trial_baseline_cache is None
    graph.close()


class BusyWorkspace:
    waits = 0

    def done(self):
        return self.waits > 0

    def wait(self):
        self.waits += 1


@pytest.mark.parametrize("choice", ["if", "switch"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_joined_capture_groups_types_without_moving_reads(monkeypatch, choice):
    from taichi_forge.graph import _graph

    require_routes()
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    graph, args = build(choice=choice, markers=True)
    arena = graph._instance._observation_arena
    assert arena._grouped is not None
    args["scale"][None] = -2.5
    args["stamp"][None] = 2**45 + 13
    bound = graph.bind(args)
    calls = []
    copy = arena._enqueue_slot

    def enqueue(slot):
        calls.append(len(slot["sources"]))
        copy(slot)

    def decline(*args, **kwargs):
        raise ValueError("unsupported view")

    monkeypatch.setattr(arena, "_enqueue_slot", enqueue)
    original = sum(len(n._groups) for n in arena.nodes)
    held = []
    total = checks = 0
    for i in range(12):
        if i == 6:
            scale = ti.ndarray(ti.f32, shape=())
            scale[None] = 1.25
            bound.update(scale=scale)
        if i == 11:
            graph.request_observation()
        with monkeypatch.context() as patch:
            if i == 1:
                patch.setattr(_observations, "ndarray_view", decline)
            ticket = graph.submit(bound, observations="exact_and_requested" if i == 11 else True)
        value = -2.5 if i < 6 else 1.25
        marker = dict(scale=value, stamp=2**45 + 13)
        expected = {"entry": dict(marker, starts=i, total=total, checks=checks)}
        checks += 3
        total += 10
        if choice == "if":
            expected["before"] = dict(counter=0, checks=checks - 2)
        expected["exit"] = dict(marker, starts=i + 1)
        expected["observation"] = dict(counter=-1, total=total)
        held.append((ticket, expected))
    ticket.wait()
    assert calls == [3, original, 3] * 4
    assert arena.stats["slots"] == 3
    assert graph.poll_observations().values == expected
    for ticket, expected in reversed(held):
        packet = ticket.observations()
        assert packet == expected
        assert list(packet) == list(expected)
        assert list(packet["entry"]) == ["scale", "total", "starts", "checks", "stamp"]
        packet["entry"].clear()
        assert ticket.observations() == expected
    assert arena.stats["host_readback_bytes"] == 12 * (56 if choice == "if" else 48)
    # The synchronous path uses the same slot but no attached tail copy.
    graph.run(bound)
    assert graph.latest_observations()["entry"] == dict(marker, starts=12, total=120, checks=36)
    graph.close()
    assert held[0][0].observations() == held[0][1]


@pytest.mark.parametrize("choice", ["if", "switch"])
@pytest.mark.parametrize("markers", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_sampled_choice_native_rejection_keeps_unread_packet(monkeypatch, choice, markers):
    require_routes()
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "1")
    graph, args = build(choice=choice, mixed="ordered", markers=markers)
    assert (graph._instance._observation_arena._grouped is not None) == markers
    bound = graph.bind(args)
    first = graph.submit(bound, observations="latest")
    first.wait()
    assert graph.request_observation()
    before = graph.latest_observation_stats()
    # A dispatch argument can be checked only by the native entry.
    wrong = ti.ndarray(ti.f32, shape=())
    wrong.fill(-9.0)
    bound.update(seen=wrong)
    with pytest.raises(RuntimeError, match="dtype"):
        graph.submit(bound, observations="requested")
    assert graph.latest_observation_stats() == before
    assert args["starts"][None] == 1 and wrong[None] == -9.0
    assert graph.execution_stats().memory.observation_host_readback_bytes == 0
    sample = graph.poll_observations()
    assert sample.sequence == first.sequence and sample.values["display"] == dict(score=20, seen=0)
    bound.update(seen=args["seen"])
    graph.submit(bound, observations="requested").wait()
    assert graph.poll_observations().values["display"] == dict(score=40, seen=10)
    graph.close()


@pytest.mark.parametrize("choice", ["if", "switch"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_sampled_arguments_follow_binding_slot_and_first_local_write(monkeypatch, choice):
    from taichi_forge.graph import _graph

    require_routes()
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    graph, args = build(choice=choice, mixed="ordered")
    bound = graph.bind(args)
    instance = graph._instance
    region = instance._executable._sampled_choice_region
    compiled = region.compiled_graph
    policy = graph._control_policy
    begin = policy.begin
    used = []

    class Entry:
        def __getattr__(self, name):
            return getattr(compiled, name)

        def jit_submit_adaptive_cuda_region_cached(self, config, values, cache, *rest):
            assert isinstance(values, _graph._ti_core._CudaLoopArguments)
            used.append(values)
            return compiled.jit_submit_adaptive_cuda_region_cached(config, values, cache, *rest)

    def trial(*a):
        serial = begin(*a)
        policy.masked = len(used) % 2 == 1
        return serial

    monkeypatch.setattr(region, "compiled_graph", Entry())
    monkeypatch.setattr(policy, "begin", trial)

    def step(total, previous):
        ticket = graph.submit(bound)
        assert ticket.observations()["display"] == dict(score=2 * total, seen=previous)
        return ticket

    first = step(10, 0)
    step(20, 10)
    assert used[1] is used[0]
    busy = instance._exclusive_internal_completion = BusyWorkspace()
    step(30, 20)
    step(40, 30)
    assert used[2] is not used[0] and used[3] is used[2]
    assert len(region._capture_frames[bound._version]) == 1
    new_total = ti.ndarray(ti.i32, shape=())
    new_total.fill(3)
    old = weakref.ref(bound._version)
    bound.update(total=new_total)
    gc.collect()
    assert old() is None and not region._capture_frames
    step(13, 40)
    assert used[-1] is not used[3] and not busy.waits
    assert args["total"][None] == 40
    held = [graph.submit(bound) for _ in range(9)]
    assert len(region._capture_frames[bound._version]) == 3
    assert all(used[i] is used[i - 3] for i in range(8, 14))
    graph.close()
    assert not region._capture_frames
    for i in reversed(range(9)):
        assert held[i].observations()["display"] == dict(score=46 + 20 * i, seen=13 + 10 * i)
    assert first.observations()["display"] == dict(score=20, seen=0)


@pytest.mark.parametrize("choice", ["if", "switch"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_choice_moves_only_fresh_exclusive_display_output(monkeypatch, choice):
    require_routes()
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    graph, args = build(choice=choice, mixed="ordered")
    assert set(graph._choice_probes) == {"score"}
    bound = graph.bind(args)
    first = graph.submit(bound)
    first.wait()
    instance = graph._instance
    busy = instance._exclusive_internal_completion = BusyWorkspace()
    held = [(first, 10, 0)]
    total = 10
    policy = graph._control_policy
    begin = policy.begin

    def trial(*args):
        serial = begin(*args)
        policy.masked = bool(i % 2)
        return serial

    monkeypatch.setattr(policy, "begin", trial)
    for i in range(16):
        limit = (0, 2, 8, 10)[i % 4]
        args["limit"].fill(limit)
        capture = i % 5 != 2
        if capture:
            graph.request_observation()
        ticket = graph.submit(bound, observations="exact_and_requested" if capture else False)
        ticket.wait()
        prior = total
        total += min(limit, 8) + (20 if limit >= 8 else 10)
        assert args["seen"][None] == prior and args["total"][None] == total
        if capture:
            slot = ticket._observation._slot
            assert set(slot["probe"]) == {"score"} and slot["probe_bytes"] == 4
            assert slot["probe"]["score"] is not instance._fixed_runtime_args["score"]
            assert graph.poll_observations().values["display"] == dict(score=2 * total, seen=prior)
            held.append((ticket, total, prior))
    assert instance._exclusive_internal_completion is busy and not busy.waits
    # Dictionary calls still use canonical scratch and consume its fence.
    graph.submit(args).wait()
    assert busy.waits == 1
    graph.close()
    for ticket, value, previous in reversed(held):
        assert ticket.observations()["display"] == dict(score=2 * value, seen=previous)


@pytest.mark.parametrize("choice", ["if", "switch"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_choice_current_reader_borrows_only_completed_scratch(monkeypatch, choice):
    require_routes()
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    graph, args = build(choice=choice, mixed="ordered", current=True)
    assert set(graph._choice_probes) == {"score"}
    assert not graph._optional_snapshot_workspace
    bound = graph.bind(args)
    instance = graph._instance
    # No display yet. A mandatory dispatch cannot waive the fence
    # or allocate an observation slot to avoid it.
    busy = instance._exclusive_internal_completion = BusyWorkspace()
    graph.submit(bound, observations=False).wait()
    assert busy.waits == 1 and args["metric"][None] == 40
    assert not instance._observation_arena._slots
    held = []
    total = 10
    for limit in (0, 8, 1, 10, 3):
        args["limit"].fill(limit)
        prior = total
        total += min(limit, 8) + (20 if limit >= 8 else 10)
        busy = instance._exclusive_internal_completion = BusyWorkspace()
        graph.request_observation()
        ticket = graph.submit(bound, observations="exact_and_requested")
        ticket.wait()
        assert instance._exclusive_internal_completion is busy and not busy.waits
        assert set(ticket._observation._slot["probe"]) == {"score"}
        assert args["metric"][None] == 4 * total
        values = dict(score=2 * total, seen=prior)
        assert graph.poll_observations().values["display"] == values
        held.append((ticket, values))

        args["limit"].fill(0)
        graph.submit(bound, observations="requested").wait()
        assert not busy.waits and args["seen"][None] == total
        assert sum(s.get("probe_reuses", 0) for s in instance._observation_arena._slots) == len(held)
        total += 10
        assert args["metric"][None] == 4 * total
    busy = instance._exclusive_internal_completion = BusyWorkspace()
    # A free pack destination may still have a live unsampled reader.
    for slot in instance._observation_arena._slots:
        slot["probe_use"] = BusyWorkspace()
    ticket = graph.submit(bound)
    assert ticket.observations()["display"] == dict(score=2 * (total + 10), seen=total)
    assert busy.waits == 1 and args["metric"][None] == 4 * (total + 10)
    total += 10
    for slot in instance._observation_arena._slots:
        slot["probe_use"].wait()
    busy = instance._exclusive_internal_completion = BusyWorkspace()
    graph.submit(args).wait()
    assert busy.waits == 1 and args["metric"][None] == 4 * (total + 10)
    graph.close()
    for ticket, values in reversed(held):
        assert ticket.observations()["display"] == values


@pytest.mark.parametrize("slots,mixed", [(1, "ordered"), (5, "ordered"), (3, "exclusive")])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_choice_keeps_canonical_fence_for_carried_exclusive_or_unsupported_ring(monkeypatch, slots, mixed):
    require_routes()
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", str(slots))
    graph, args = build(choice="switch", mixed=mixed)
    assert graph._choice_probes is None
    bound = graph.bind(args)
    graph.submit(bound).wait()
    busy = graph._instance._exclusive_internal_completion = BusyWorkspace()
    ticket = graph.submit(bound)
    assert ticket.observations()["display"] == dict(score=40, seen=10)
    assert busy.waits == 1
    graph.close()


@pytest.mark.parametrize("choice", ["if", "switch"])
@pytest.mark.parametrize("launched", [False, True])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize(
    "capture,local,markers", [(False, False, False), (True, False, False), (True, True, False), (True, True, True)]
)
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_joined_choice_failure_never_repeats_prefix(monkeypatch, choice, launched, masked, capture, local, markers):
    from taichi_forge.graph import _graph

    require_routes()
    monkeypatch.setenv("TI_GRAPH_OBSERVATION_SLOTS", "3")
    graph, args = build(choice=choice, mixed="ordered" if local else None, markers=markers, current=local and markers)
    assert (graph._instance._observation_arena._grouped is not None) == markers
    bound = graph.bind(args)
    if local:
        busy = graph._instance._exclusive_internal_completion = BusyWorkspace()
    args["limit"].fill(3)
    policy = graph._control_policy
    begin = policy.begin
    executable = graph._instance._executable
    joined = executable._sampled_choice_region if capture else executable._masked_idle_region
    original = joined.compiled_graph

    def trial(*a):
        serial = begin(*a)
        policy.masked = masked
        return serial

    class Entry:
        def __getattr__(self, name):
            return getattr(original, name)

        def jit_submit_adaptive_cuda_region_cached(self, config, values, cache, *rest):
            if capture:
                assert isinstance(values, _graph._ti_core._CudaLoopArguments)
            assert rest[-1] is masked
            if not launched:
                invalid = _graph._ti_core.CompiledGraphJITCache._for_masked_loop_choice(
                    "missing", *joined.choice_layout[1:]
                )
                return original.jit_submit_adaptive_cuda_region_cached(config, values, invalid, *rest)
            assert original.jit_submit_adaptive_cuda_region_cached(config, values, cache, *rest)
            raise RuntimeError("after terminal launch")

    with monkeypatch.context() as patch:
        patch.setattr(policy, "begin", trial)
        patch.setattr(joined, "compiled_graph", Entry())
        if launched:
            with pytest.raises(RuntimeError, match="after terminal launch"):
                graph.submit(bound, observations=capture)
            ti.sync()
        else:
            ticket = graph.submit(bound, observations=capture)
            ticket.wait()
            if capture:
                snap = ticket.observations()
                assert snap["observation"] == dict(counter=-1, total=13)
                if choice == "if":
                    assert snap["before"] == dict(counter=3, checks=4)
    assert not policy.masked and policy.disabled == (not launched)
    assert args["starts"][None] == 1 and args["checks"][None] == 6
    assert args["total"][None] == 13 and args["flag"][None] == -2
    if local:
        if markers:
            assert args["metric"][None] == 52
        assert not busy.waits and graph._instance._observation_arena._slots[0]["probe_bytes"] == 4
    args["limit"].fill(11)
    recovered = graph.submit(bound).observations()
    assert recovered["observation"] == dict(counter=-1, total=41)
    if local:
        assert recovered["display"] == dict(score=82, seen=13)
    assert args["starts"][None] == 2 and args["checks"][None] == 17
    graph.close()


@pytest.mark.parametrize("choice", ["if", "switch"])
@pytest.mark.parametrize("launched", [False, True])
@pytest.mark.parametrize("trial_mask", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_arm_trial_failure_runs_condition_and_selected_arm_once(monkeypatch, choice, launched, trial_mask):
    from taichi_forge.graph import _graph

    require_routes()
    graph, args = build(choice=choice)
    bound = graph.bind(args)
    args["limit"].fill(3)
    policy = graph._control_policy
    begin = policy.begin
    submit = _graph._try_trial_arms
    attempts = []

    def trial(*a):
        serial = begin(*a)
        policy.masked = trial_mask
        return serial

    def fail(branch, context, masked):
        assert masked == trial_mask
        attempts.append(branch)
        if not launched:
            return False
        assert submit(branch, context, masked)
        raise RuntimeError("after arm launch")

    with monkeypatch.context() as patch:
        patch.setattr(policy, "begin", trial)
        # Isolate the segmented route even on builds with joined idle replay.
        patch.setattr(graph._instance._executable, "_masked_idle_region", None)
        patch.setattr(_control, "_try_trial_arms", fail)
        if launched:
            with pytest.raises(RuntimeError, match="after arm launch"):
                graph.submit(bound, observations=False)
            ti.sync()
        else:
            graph.submit(bound, observations=False).wait()
    assert len(attempts) == 1 and not policy.masked
    assert policy.disabled == (not launched)
    assert args["total"][None] == 13 and args["flag"][None] == -2
    assert args["starts"][None] == 1 and args["checks"][None] == 6
    args["limit"].fill(10)
    ticket = graph.submit(bound)
    assert ticket.observations()["observation"] == dict(counter=-1, total=41)
    assert args["starts"][None] == 2 and args["checks"][None] == 17
    graph.close()


@pytest.mark.parametrize("route", ["adaptive", "fixed", "decline"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_switch_and_decline_never_repeat_prefix_or_condition(monkeypatch, route):
    decline = route == "decline"
    require_routes()
    graph, args = build()
    policy = graph._control_policy
    bound = graph.bind(args)
    begin = policy.begin

    def trial(*a):
        serial = begin(*a)
        policy.masked = True
        return serial

    monkeypatch.setattr(policy, "begin", trial)
    control = graph._spec.structured_while_roots[0]
    if route != "adaptive":
        region = graph._instance._executable._cuda_submission_regions[0]
        original = region.compiled_graph

        class RegionalEntry:
            def jit_submit_adaptive_cuda_region_cached(self, config, args, cache, pred, limit, prefix, suffix,
                                                       checks, masked):
                assert masked
                if route == "fixed":
                    # Exercise the original keyword contract independently
                    # of the adaptive entry and its shared condition handles.
                    return original.jit_submit_masked_cuda_region_cached(
                        compile_config=config, args=args, cache=cache, predicate=pred, max_iterations=limit,
                        prefix_dispatch_count=prefix, suffix_dispatch_count=suffix,
                    )
                # An empty repeated span must decline before running the prefix.
                return original.jit_submit_adaptive_cuda_region_cached(
                    config, args, cache, pred, limit, prefix + control._chunks[1].dispatch_count, suffix,
                    checks, masked,
                )

            def __getattr__(self, name):
                return getattr(original, name)

        monkeypatch.setattr(region, "compiled_graph", RegionalEntry())
    total = 0
    for i, limit in enumerate((0, 2, 8, 12, 1), 1):
        args["limit"].fill(limit)
        ticket = graph.submit(bound)
        total += min(8, limit)
        assert ticket.observations()["observation"] == {"counter": min(8, limit), "total": total}
        assert args["starts"][None] == i
        assert args["checks"][None] == total + i
        assert args["predicate"][None] == int(limit > 8)
        segments = graph.execution_stats().segments
        segment = next(s for s in segments if s.kind == "while")
        assert segments[0].last_path == segment.last_path == segments[2].last_path
        assert segment.last_path.startswith("cuda_masked_") == (not decline)
        assert segment.backend_graph_path
    assert policy.disabled == decline
    assert False in control._trial_masked_caches
    graph.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_region_launch_exception_does_not_repeat_work(monkeypatch):
    require_routes()
    graph, args = build()
    bound = graph.bind(args)
    region = graph._instance._executable._cuda_submission_regions[0]
    original = region.compiled_graph
    args["limit"].fill(3)
    # Force just the first attempted submission, independent of host timing.
    policy = graph._control_policy
    begin = policy.begin

    def trial(*args):
        serial = begin(*args)
        policy.masked = True
        return serial

    monkeypatch.setattr(policy, "begin", trial)

    class AfterLaunch:
        def jit_submit_adaptive_cuda_region_cached(self, *args):
            submitted = original.jit_submit_adaptive_cuda_region_cached(*args)
            if args[-1]:
                assert submitted
                raise RuntimeError("after masked launch")
            return submitted

        def __getattr__(self, name):
            return getattr(original, name)

    monkeypatch.setattr(region, "compiled_graph", AfterLaunch())
    with pytest.raises(RuntimeError, match="after masked launch"):
        graph.submit(bound, observations=False)
    ti.sync()
    assert args["starts"][None] == 1
    assert args["checks"][None] == 4
    assert args["total"][None] == 3
    assert not policy.masked
    monkeypatch.setattr(policy, "begin", begin)
    graph.submit(bound, observations=False).wait()
    assert args["starts"][None] == 2
    assert args["total"][None] == 6
    graph.close()


def registrations(graph):
    from taichi_forge.lang import impl

    region = graph._instance._executable._cuda_submission_regions[0]
    info = impl.get_runtime().prog._graph_gpu_semantics_snapshot(region.compiled_graph)
    return [(s["regular_handle_registered"], s["graph_masked_handle_registered"]) for s in info["segments"]]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_adaptive_routes_share_only_the_repeated_kernels(monkeypatch):
    require_routes()
    graph, args = build(audit_condition=True)
    bound = graph.bind(args)
    policy = graph._control_policy
    begin = policy.begin
    masked = False

    def route(*args):
        serial = begin(*args)
        policy.masked = masked
        return serial

    monkeypatch.setattr(policy, "begin", route)
    # A dictionary-first invocation can use the ordinary ABI. Bound
    # adaptive submissions share the gated ABI for both control routes.
    ordinary, shared = (True, False), (True, True)
    expected = [ordinary, shared, shared, shared, shared, shared, ordinary]
    assert registrations(graph) == expected
    total = 0
    for i, (masked, limit) in enumerate(((False, 0), (True, 5), (False, 9), (True, 0), (False, 3)), 1):
        args["limit"].fill(limit)
        graph.submit(bound, observations=False).wait()
        assert registrations(graph) == expected
        total += min(8, limit)
        assert args["total"][None] == total
        assert args["starts"][None] == i
        # The second condition action must run after the predicate turns false.
        assert args["checks"][None] == 3 * (total + i)
        assert args["predicate"][None] == int(limit > 8)
        assert graph.execution_stats().segments[1].last_path.startswith("cuda_masked_") == masked
    graph.close()


@pytest.mark.parametrize("fixed", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_compile_prunes_gated_registration_only_for_fixed_route(fixed):
    require_routes()
    graph, args = build(masked_execution=not fixed)
    expected = [(True, False)] + [(True, not fixed)] * 3 + [(True, False)]
    assert registrations(graph) == expected
    args["limit"].fill(2)
    graph.submit(graph.bind(args) if fixed else args, observations=False).wait()
    assert registrations(graph) == expected
    assert args["checks"][None] == 3
    graph.close()


@pytest.mark.parametrize("bound_first", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_dictionary_capture_before_or_after_shared_preparation(bound_first, monkeypatch):
    require_routes()
    graph, args = build()
    bound = graph.bind(args)
    args["limit"].fill(2)
    policy = graph._control_policy
    if bound_first:
        graph.submit(bound, observations=False).wait()
    graph.submit(args, observations=False).wait()
    assert policy.disabled == (not bound_first)
    expected = registrations(graph)
    begin = policy.begin

    def trial(*a):
        assert bound_first
        serial = begin(*a)
        policy.masked = True
        return serial

    monkeypatch.setattr(policy, "begin", trial)
    for _ in range(4):
        ticket = graph.submit(bound, observations=False)
    ticket.wait()
    assert registrations(graph) == expected
    assert graph.execution_stats().segments[1].last_path.startswith("cuda_masked_") == bound_first
    assert args["starts"][None] == 5 + bound_first
    assert args["checks"][None] == 3 * (5 + bound_first)
    assert args["total"][None] == 2 * (5 + bound_first)
    graph.close()


@ti.kernel
def signed_check(counter: S, limit: S, predicate: S, checks: S):
    predicate[None] = 0
    if counter[None] < limit[None]:
        predicate[None] = -7 if counter[None] % 2 == 0 else 23
    checks[None] += 1


@ti.kernel
def parallel_check(counter: S, limit: S, predicate: S, checks: S):
    for i in range(65):
        if i == 64:
            predicate[None] = int(counter[None] < limit[None])
        checks[None] += 1


@ti.kernel
def clear_slot(slot: S):
    slot[None] = 0


@ti.kernel
def tick(counter: S):
    counter[None] += 1


@pytest.mark.parametrize("condition_kind", ["serial", "parallel", "trailing_effect"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_masked_predicate_stability_depends_on_bound_writes(monkeypatch, condition_kind):
    require_routes()
    builder = ti.graph.GraphBuilder()
    names = ("count", "starts", "limit", "predicate", "checks", "total", "slot")
    values = {name: ti.ndarray(ti.i32, shape=()) for name in names}
    for value in values.values():
        value.fill(0)
    count, starts, limit, predicate, checks, total, slot = (
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0) for name in names
    )
    builder.dispatch(start, count, starts)
    condition = builder.create_sequential()
    condition.dispatch(parallel_check if condition_kind == "parallel" else signed_check,
                       count, limit, predicate, checks)
    if condition_kind == "trailing_effect":
        condition.dispatch(audit, checks)
    body = builder.create_sequential()
    # Aliasing slot to predicate must not turn off tick or the next check.
    body.dispatch(clear_slot, slot)
    body.dispatch(tick, count)
    builder.while_loop(condition, body, predicate=predicate, counter=count,
                       control_inputs=(count, limit, checks), carried_state=(count,),
                       max_iterations=8, masked_execution=True)
    builder.dispatch(finish, count, total)
    graph = builder.compile()
    policy = graph._control_policy
    begin = policy.begin

    def trial(*args):
        serial = begin(*args)
        policy.masked = True
        return serial

    monkeypatch.setattr(policy, "begin", trial)
    control = graph._spec.structured_while_roots[0]
    actions = {"serial": 1, "parallel": 65, "trailing_effect": 3}[condition_kind]
    expected = 0
    # Fill both replay slots before introducing a write alias. Reusing
    # the LRU executable must recheck the proof even with identical shapes
    # and an unchanged predicate allocation.
    x, y, alias = values["slot"], ti.ndarray(ti.i32, shape=()), values["predicate"]
    schedule = ((x, 0), (x, 11), (y, 2), (alias, 3), (alias, 10), (y, 1), (x, 4), (x, 0))
    for step, (target, n) in enumerate(schedule, 1):
        values["limit"].fill(n)
        bound = graph.bind(dict(values, slot=target))
        graph.submit(bound).wait()
        stats = control._trial_masked_caches[False]._debug_graph_stats(False)
        assert stats["last_path"].startswith("cuda_masked_")
        assert stats["masked_direct_predicate"] == (condition_kind == "serial" and target is not alias)
        expected += min(n, 8)
        assert values["starts"][None] == step
        assert values["count"][None] == min(n, 8)
        assert values["total"][None] == expected
        assert values["checks"][None] == actions * (expected + step)
        nonzero = 1 if condition_kind == "parallel" else -7
        assert values["predicate"][None] == (nonzero if n > 8 else 0)
    graph.close()


@pytest.mark.parametrize("masked,conditional", [(50, 100), (100, 50)])
def test_guarded_strong_winner_rechecks_both_and_handles_reversal(masked, conditional):
    from taichi_forge_runtime._control_policy import _GuardedControlPolicy

    p, binding = _GuardedControlPolicy(), Binding()
    preferred = masked < conditional
    for i in range(8):
        window(p, binding, masked, conditional)
        assert p.decisions == int(i == 7)
    assert p.selected == preferred
    assert p.costs == (conditional, masked)
    for _ in range(48):
        assert window(p, binding, masked, conditional) == preferred
    assert [window(p, binding, masked, conditional) for _ in range(4)] == [False, True, True, False]
    assert p.decisions == 2 and p.selected == preferred
    for _ in range(48):
        window(p, binding, masked, conditional)
    # The old winner did not slow down. Only the challenger improved.
    for i in range(8):
        window(p, binding, 50 if preferred else 20, 20 if preferred else 50)
        assert p.decisions == (2 if i < 7 else 3)
    assert p.selected != preferred
    for _ in range(3):
        window(p, binding, 100, 100)
    assert not p.costs and not p.selected


def test_guarded_noisy_costs_keep_full_window_and_cadence_change_resets():
    from taichi_forge_runtime._control_policy import _GuardedControlPolicy

    p, binding = _GuardedControlPolicy(), Binding()
    for i in range(12):
        window(p, binding, 95 if i == 4 else 60, 100)
        assert p.decisions == int(i == 11)
    assert p.selected and p.costs == (100, 60)
    for _ in range(48):
        window(p, binding)
    window(p, binding)
    window(p, binding, capture=4)
    assert not p.costs and not p._review
    for _ in range(4):
        window(p, binding, capture=4)
    assert p.decisions == 1
    p.interrupt()
    assert not p.active and not p.costs


@pytest.mark.parametrize("count,period", [(1, 0), (1, 8), (2, 2), (3, 6)])
def test_short_guarded_waits_match_the_whole_sampling_pattern(count, period):
    from taichi_forge_runtime._control_policy import _GuardedControlPolicy

    p, v = _GuardedControlPolicy(dense_snapshots=True), Binding()
    clock = 0

    def batch(start, shift=0):
        nonlocal clock
        # The oldest completion is stale even within one measurement.
        for j in range(count):
            serial = p.begin(v, "requested", clock)
            capture = bool(period and (start + j + shift) % period == 0)
            p.published(serial, capture, clock + 1)
        p.waited(serial - 1, clock + 1, clock + 9999)
        p.waited(serial, clock + 1, clock + count * (50 if p.masked else 100))
        clock += 10_000_000
        return p.masked

    steps = ((16 + count - 1) // count) * count
    for i in range(8):
        assert [batch(j) for j in range(0, steps, count)] == [p._order[i]] * (steps // count)
    assert p.selected and p.costs == (100, 50)
    if period:
        batch(0, shift=1)
    else:
        window(p, v, count=2, capture=0)
    assert not p.selected and not p.costs and not p._short_steps
    assert not p._short_captures


def test_control_windows_match_consumer_positions_and_actual_captures():
    from taichi_forge.graph._control_flow._control_policy import _ObservedControlPolicy

    p = _ObservedControlPolicy()
    binding = Binding()
    pattern = ("requested", True, False, "latest", True, True, True, True)

    def submit(modes=pattern, *, missed=-1):
        for i, mode in enumerate(modes):
            serial = p.begin(binding, mode, i * 10)
            sample = p.published(serial, mode is not False and i != missed, i * 10 + 1)
        route = p.masked
        p.waited(sample[1], len(modes) * 10, len(modes) * (50 if route else 100))
        return route

    for dual, single in (("exact_and_latest", "latest"), ("exact_and_requested", "requested")):
        assert [submit((dual,) * 8) for _ in range(12)] == list(p._order)
        assert p.selected
        assert not submit((single,) * 8)
        assert not p.selected and len(p._samples) == 1
        p.interrupt()
    assert [submit() for _ in range(12)] == list(p._order)
    assert p.selected and p.costs == (100, 50)
    # All captures and even their positions are identical. Only the two
    # owners move. The five-step suffix must not become a new trial.
    assert not submit((pattern[0], "latest", False, True, *pattern[4:]))
    assert not p.selected and not p._samples and not p._consumers
    for _ in range(4):
        assert not submit()
    assert submit(missed=3)
    assert not p.selected and not p._samples
    for _ in range(4):
        submit()
    assert not submit((True, *pattern[1:]))
    assert len(p._samples) == 1
    p.interrupt()
    for i in range(300):
        serial = p.begin(binding, pattern[i % len(pattern)], i * 10)
        p.published(serial, True, i * 10 + 1)
    assert len(p._consumers) <= 128
    p.waited(serial, 3000, 3200)
    assert not p._samples and not p._consumers


@pytest.mark.parametrize("period", range(2, 9))
def test_observed_control_matches_complete_cycles_without_timing_consumer_gaps(period):
    from taichi_forge.graph._control_flow._control_policy import _ObservedControlPolicy

    p, v = _ObservedControlPolicy(), Binding()
    clock = 0

    def submit(index, *, change=False, slow=False):
        nonlocal clock
        length = 5 + 2 * index
        for i in range(length):
            mode = "requested" if i == 0 else True
            serial = p.begin(v, mode, clock + i * 10)
            capture = i != 0 or index == 0
            p.published(serial, not capture if change and i == 0 else capture, clock + i * 10 + 1)
        masked = p.masked
        cost = (50 if masked else 100) + index * 10
        p.waited(serial - 1, clock + 100, clock + 9999999)
        p.waited(serial, clock + (2000000 if slow else length * 10), clock + length * cost)
        clock += 10000000
        return masked

    for _ in range(2):
        for i in range(period):
            assert not submit(i)
    assert len(p._pattern) == period and not p._samples
    for route in p._order:
        assert [submit(i) for i in range(period)] == [route] * period
    extra = sum(i * 10 * (5 + 2 * i) for i in range(period)) / sum(5 + 2 * i for i in range(period))
    assert p.costs == pytest.approx((100 + extra, 50 + extra))
    assert p.selected and p.decisions == 1
    assert p._remaining == 48 // period
    assert submit(0)
    assert submit(1, change=True)
    assert not p._samples and not p.costs and not p._cycle_steps
    submit(0, slow=True)
    assert not p._recent and not p._pattern


@pytest.mark.parametrize("period", [2, 3, 5, 8])
@pytest.mark.parametrize("winner", [False, True])
def test_joined_choice_compares_complete_rotations_and_reviews_both(period, winner):
    from taichi_forge.graph._control_flow._control_policy import _RotatingChoicePolicy

    policy, binding = _RotatingChoicePolicy(), Binding()

    def cycle(*, cold=False, reverse=False):
        costs = (50, 100) if winner != reverse else (100, 50)
        if cold:
            costs = (9000, 8000)
        routes = [window(policy, binding, *costs, capture=i) for i in range(period)]
        assert len(set(routes)) == 1
        return routes[0]

    assert not cycle() and not cycle()
    assert not policy._samples and len(policy._pattern) == period
    assert [cycle(cold=i < 2) for i in range(6)] == [False, True, True, False, False, True]
    assert policy.selected == winner and policy.decisions == 1
    assert policy.costs == ((100, 50) if winner else (50, 100))
    for _ in range(48 // period):
        assert cycle() == winner
    assert [cycle() for _ in range(4)] == [False, True, True, False]
    assert policy.selected == winner and policy.decisions == 2
    for _ in range(48 // period):
        assert cycle() == winner
    for _ in range(11):
        cycle(reverse=True)
        assert policy.decisions == 2
    cycle(reverse=True)
    assert policy.decisions == 3 and policy.selected != winner


@pytest.mark.parametrize("long_first", [False, True])
@pytest.mark.parametrize("short_mask,long_mask,expected", [
    (75, 160, True), (90, 160, False), (70, 180, False), (110, 160, False), (75, 220, False),
])
def test_joined_choice_compares_disjoint_cycle_costs_at_same_parity(long_first, short_mask, long_mask, expected):
    from taichi_forge.graph._control_flow._control_policy import _RotatingChoicePolicy

    policy, binding = _RotatingChoicePolicy(), Binding()
    for i in range(14):
        # The workload changes at the boundary of each complete rotation.
        costs = (long_mask, 200) if bool(i % 2) != long_first else (short_mask, 100)
        for position in range(4):
            window(policy, binding, *costs, capture=position)
        assert policy.decisions == int(i == 13)
    assert policy.selected is expected
    assert window(policy, binding, capture=0) is expected


@pytest.mark.parametrize("lengths", [(1,), (2,), (3,), (1, 2), (1, 3, 5), (1, 1, 1, 1, 1)])
@pytest.mark.parametrize("winner", [False, True])
def test_joined_choice_keeps_short_waits_and_whole_consumer_cycles(lengths, winner):
    from taichi_forge.graph._control_flow._control_policy import _RotatingChoicePolicy

    p, binding = _RotatingChoicePolicy(), Binding()
    tick = 0

    def batch(index, missed=False):
        nonlocal tick
        length = lengths[index]
        for step in range(length):
            owner = ("exact_and_requested" if index == 0 else "requested") if not step else True
            serial = p.begin(binding, owner, tick + step * 10)
            p.published(serial, (index == 0 and not missed) or step > 0, tick + step * 10 + 1)
        masked = p.masked
        cost = (50 if masked == winner else 100) + index
        p.waited(serial, tick + length * 10, tick + length * cost)
        tick += 10_000_000  # Processing a result must not count against either route.
        return masked

    period = len(lengths)
    if period > 1:
        for index in list(range(period)) * 2:
            assert not batch(index)
        assert not p._samples and not p._cycle_steps
    unit = list(range(period)) * ((4 + period - 1) // period)
    for route in (False, True, True, False, False, True):
        assert [batch(i) for i in unit] == [route] * len(unit)
    assert len(p._pattern) == period and p.decisions == 1 and p.selected == winner
    assert p._remaining == 48 // len(unit)
    extra = sum(i * n for i, n in enumerate(lengths)) / sum(lengths)
    assert p.costs == pytest.approx(tuple((50 if route == winner else 100) + extra for route in (False, True)))
    for _ in range(p._remaining):
        assert [batch(i) for i in unit] == [winner] * len(unit)
    for route in (False, True, True, False):
        assert [batch(i) for i in unit] == [route] * len(unit)
    assert p.decisions == 2 and p.selected == winner
    batch(0, missed=True)
    assert not p._samples and not p.costs and not p._cycle_steps


def test_short_choice_discards_partial_evidence_on_rebind_and_delayed_wait():
    from taichi_forge.graph._control_flow._control_policy import _ObservedControlPolicy, _RotatingChoicePolicy

    p, binding = _RotatingChoicePolicy(), Binding()
    for _ in range(3):
        assert not window(p, binding, count=1, capture=0)
    assert p._cycle_steps == 3 and not p._samples
    binding = Binding()
    assert not window(p, binding, count=1, capture=0)
    assert p._cycle_steps == 1 and not p._samples
    window(p, binding, count=1, capture=0, delay=2_000_000)
    assert not p._recent and not p._cycle_steps
    for _ in range(24):
        window(p, binding, count=2, capture=1)
    assert p.selected
    window(p, binding, count=2, capture=0)
    assert not p.selected and not p._cycle_steps
    p = _ObservedControlPolicy()
    for _ in range(48):
        assert not window(p, binding, count=2)
    assert not p._recent and not p.decisions


def test_joined_choice_rejects_parity_bias_missed_capture_and_binding_change():
    from taichi_forge.graph._control_flow._control_policy import _RotatingChoicePolicy

    policy, binding = _RotatingChoicePolicy(), Binding()
    for i in range(12):
        window(policy, binding)
    assert policy._order == ControlPolicy._order and policy.selected
    policy.interrupt()
    for i in range(14):
        cost = 50 if i % 2 else 200
        for position in range(4):
            window(policy, binding, cost, cost, capture=position)
        if i == 7:
            assert not policy.costs
    assert not policy.selected and policy.decisions == 2
    for i in range(48):
        window(policy, binding, conditional_ns=50, capture=i % 4)
    for i in range(5):
        window(policy, binding, capture=i % 4)
    assert policy.masked
    window(policy, binding, capture=-1)
    assert not policy._samples and not policy.costs and not policy._cycle_steps
    assert not window(policy, Binding())
    assert policy._order == ControlPolicy._order and not policy.selected


def test_rotating_display_needs_two_full_matches_and_forgets_old_positions():
    from taichi_forge.graph._control_flow._control_policy import _ObservedControlPolicy

    p, v = _ObservedControlPolicy(), Binding()
    for i in range(15):
        window(p, v, capture=i % 8)
    assert len(p._pattern) <= 1
    window(p, v, capture=-1)  # Last display missed its slot.
    assert len(p._pattern) <= 1
    for i in range(15):
        window(p, v, capture=i % 8)
    assert len(p._pattern) <= 1
    p.interrupt()
    window(p, v, capture=7)
    assert len(p._pattern) == 1 and not any(p._matches)
    for i in range(36):
        window(p, v, count=9, capture=i % 9)
    assert len(p._recent) == 8 and not p.decisions and not p.masked_batches


def test_observed_control_matches_capture_only_cycle_and_drops_interrupted_evidence():
    from taichi_forge.graph._control_flow._control_policy import _ObservedControlPolicy

    p, v = _ObservedControlPolicy(), Binding()
    for _ in range(2):
        for capture in (0, -1, -1):
            window(p, v, capture=capture)
    assert len(p._pattern) == 3
    for capture in (0, -1):
        window(p, v, capture=capture)
    assert p._cycle_steps == 16
    p.interrupt()
    assert not p.active and not p._recent and not p._cycle_steps
    # No eligible comparison across unrelated irregular windows.
    for i in range(80):
        window(p, v, count=4 + i, capture=i)
    assert len(p._recent) <= 8 and not p.decisions
    other = Binding()
    window(p, other)
    assert len(p._recent) == 1
    ref = weakref.ref(v)
    del v
    gc.collect()
    assert ref() is None


def test_observed_control_discards_a_long_gap_instead_of_learning_the_suffix():
    from taichi_forge.graph._control_flow._control_policy import _ObservedControlPolicy

    p, v = _ObservedControlPolicy(), Binding()
    for _ in range(4):
        window(p, v)
    for i in range(9):
        clock = i * 10 + (2000000 if i >= 2 else 0)
        serial = p.begin(v, "requested", clock)
        p.published(serial, True, clock + 1)
    p.waited(serial, clock + 2, clock + 100)
    assert not p.masked and not p._samples and not p._recent
    window(p, v)
    assert len(p._samples) == 1
