"""Control schedule decisions use only matching, explicitly waited batches."""

import gc
import weakref

import pytest

import taichi_forge as ti
from taichi_forge.graph._control_policy import ControlPolicy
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


def build(**options):
    builder = ti.graph.GraphBuilder()
    names = ("counter", "starts", "limit", "predicate", "checks", "total")
    args = {name: ti.ndarray(ti.i32, shape=()) for name in names}
    for value in args.values():
        value.fill(0)
    count, starts, limit, predicate, checks, total = (
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=0) for name in names
    )
    builder.dispatch(start, count, starts)
    condition = builder.create_sequential()
    condition.dispatch(check, count, limit, predicate, checks)
    body = builder.create_sequential()
    body.dispatch(advance, predicate, count)
    builder.while_loop(
        condition, body, predicate=predicate, counter=count, control_inputs=(count, limit, checks),
        carried_state=(count,), **dict({"max_iterations": 8, "masked_execution": True}, **options),
    )
    builder.dispatch(finish, count, total)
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


@pytest.mark.parametrize("decline", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_switch_and_decline_never_repeat_prefix_or_condition(monkeypatch, decline):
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
    if decline:
        region = graph._instance._executable._cuda_submission_regions[0]
        original = region.compiled_graph

        class Declined:
            def jit_submit_masked_cuda_region_cached(self, config, args, cache, pred, limit, prefix, suffix):
                # An empty repeated span must decline before running the prefix.
                return original.jit_submit_masked_cuda_region_cached(
                    config, args, cache, pred, limit, prefix + control._chunks[1].dispatch_count, suffix
                )

            def __getattr__(self, name):
                return getattr(original, name)

        monkeypatch.setattr(region, "compiled_graph", Declined())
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
    assert control._trial_masked_cache is not None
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
        def jit_submit_masked_cuda_region_cached(self, *args):
            assert original.jit_submit_masked_cuda_region_cached(*args)
            raise RuntimeError("after masked launch")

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
