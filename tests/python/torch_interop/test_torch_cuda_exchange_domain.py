"""Independent CUDA physics must preserve the ordinary exchange contract."""

from contextlib import ExitStack, closing
from functools import partial

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge._lib import core
from tests import test_utils

split = pytest.mark.skipif(not hasattr(core, "_borrow_aot_runtime"), reason="requires split runtime with C API")


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


def _fields():
    q, u = (ti.field(ti.f32, shape=(4, 1)) for _ in range(2))
    q.from_numpy(np.arange(4, dtype=np.float32).reshape(4, 1))
    u.fill(0)
    return q, u


def _spec(delay=0):
    return ti.interop.TorchCudaExchangeSpec(
        observations={"q": 1}, commands={"u": 1}, worlds=(3, 1), period=4, delay=delay, command_slots=2
    )


def _graph():
    @ti.kernel
    def update(q: ti.types.ndarray(ti.f32, 2), u: ti.types.ndarray(ti.f32, 2)):
        for i in range(4):
            q[i, 0] += u[i, 0]

    builder = ti.graph.GraphBuilder()
    builder.dispatch(update, *(ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.f32, ndim=2) for name in ("q", "u")))
    return builder.compile()


def _views(q, u):
    return dict(q=ti.experimental.ndarray_view(q), u=ti.experimental.ndarray_view(u))


def _jit(stack, q, u, capacity=32):
    domain = stack.enter_context(ti.graph.execution_domain(capacity=capacity))
    with closing(_graph()) as graph:
        execution = stack.enter_context(graph.prepare(_views(q, u), execution_domain=domain))
    return execution, domain


def _publish(obs, cmd):
    cmd.u.copy_(obs.q)


@split
@pytest.mark.parametrize("delay", [0, 2, 5])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_domain_cycle_stops_at_commands_and_keeps_last_read(delay, monkeypatch):
    torch = _torch()
    q, u = _fields()
    worker, slow = torch.cuda.Stream(), torch.cuda.Stream()
    history = []

    def read(obs, tick, generation):
        if not history:
            torch.cuda._sleep(2_000_000)
        history.append((tick, obs.q.clone()))

    with ExitStack() as stack:
        execution, domain = _jit(stack, q, u)
        link = stack.enter_context(_spec(delay).bind(observations=dict(q=q), commands=dict(u=u)))
        step = link.prepare_step(execution)
        cycle = link.prepare_cycle(_publish, worker, step, readers=((slow, read),))

        def forbidden(*args, **kwargs):
            pytest.fail("Blocking wait in steady-state physics")

        from taichi_forge_runtime.aot import Completion

        with monkeypatch.context() as patch:
            for target, name in (
                (ti, "sync"),
                (torch.cuda, "synchronize"),
                (torch.cuda.Stream, "synchronize"),
                (Completion, "wait"),
                (domain, "wait"),
            ):
                patch.setattr(target, name, forbidden)
            for _ in range(6):
                assert cycle()
        link.drain()
        assert link.tick == 24 and link.submitted == 6 and link.applied == 6 - delay // 4
        assert link.pending == delay // 4 and link.copy_bytes == 0
        assert execution.info["launches"] == 24
    commands = {}
    expected = np.arange(4, dtype=np.float32)
    force = np.zeros_like(expected)
    for t in range(24):
        if t % 4 == 0:
            tick, saved = history[t // 4]
            assert tick == t
            np.testing.assert_array_equal(saved.cpu().numpy().ravel(), expected[[3, 1]])
            commands[t + delay] = expected[[3, 1]]
        if t in commands:
            force[[3, 1]] = commands[t]
        expected += force
    np.testing.assert_array_equal(q.to_numpy().ravel(), expected)


@split
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_domain_full_at_applied_step_and_in_middle_of_cycle(monkeypatch):
    torch = _torch()
    q, u = _fields()
    calls = []
    with ExitStack() as stack:
        execution, domain = _jit(stack, q, u, capacity=8)
        link = stack.enter_context(_spec().bind(observations=dict(q=q), commands=dict(u=u)))
        original = execution.submit

        def limited():
            calls.append(link.tick)
            if len(calls) in (1, 4):
                return None
            return original()

        monkeypatch.setattr(execution, "submit", limited)
        step = link.prepare_step(execution)
        cycle = link.prepare_cycle(_publish, torch.cuda.Stream(), step)
        assert not cycle()
        assert (link.tick, link.submitted, link.applied) == (0, 1, 1)
        with pytest.raises(RuntimeError, match="retry"):
            link.invalidate((1,))
        assert not cycle()
        assert link.tick == 2 and calls == [0, 0, 1, 2]
        assert cycle()
        assert (link.tick, link.submitted, link.applied) == (4, 1, 1)
    np.testing.assert_array_equal(q.to_numpy().ravel(), [0, 5, 2, 15])


@split
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_domain_rejects_raw_and_retired_execution():
    torch = _torch()
    q, u = _fields()
    spec = _spec()
    with ExitStack() as stack:
        execution, domain = _jit(stack, q, u)

        def bind():
            return stack.enter_context(spec.bind(observations=dict(q=q), commands=dict(u=u)))

        link = bind()
        worker = torch.cuda.Stream()
        with pytest.raises(TypeError, match="prepare_step"):
            link.prepare_cycle(_publish, worker, execution.submit)
        with pytest.raises(TypeError, match="prepare_step"):
            link.advance(partial(execution.submit, wait_for=()))
        with torch.cuda.stream(worker), pytest.raises(RuntimeError, match="default stream"):
            link.prepare_step(execution)
        with pytest.raises(TypeError, match="prepared"):
            link.prepare_step(lambda: True)
        step = link.prepare_step(execution)
        with pytest.raises(ValueError, match="another exchange"):
            bind().prepare_cycle(_publish, worker, step)
        cycle = link.prepare_cycle(_publish, worker, step)
        domain.stop()
        with pytest.raises(RuntimeError, match="stopped"):
            cycle()
        assert link.tick == link.submitted == link.applied == 0


@split
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_domain_failure_cannot_replay_an_uncertain_prefix(monkeypatch):
    torch = _torch()
    q, u = _fields()
    with ExitStack() as stack:
        execution, _ = _jit(stack, q, u)
        link = stack.enter_context(_spec().bind(observations=dict(q=q), commands=dict(u=u)))
        original = execution.submit

        def fail():
            ticket = original()
            if link.tick == 1:
                ticket.close()
                raise RuntimeError("lost receipt")
            return ticket

        monkeypatch.setattr(execution, "submit", fail)
        cycle = link.prepare_cycle(_publish, torch.cuda.Stream(), link.prepare_step(execution))
        with pytest.raises(RuntimeError, match="lost receipt"):
            cycle()
        assert link.tick == 1 and link.applied == 1
        with pytest.raises(RuntimeError, match="Retire"):
            cycle()
    np.testing.assert_array_equal(q.to_numpy().ravel(), [0, 3, 2, 9])


@split
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_domain_loaded_plan_uses_new_fields_and_local_generation(tmp_path):
    torch = _torch()
    spec = _spec(2)
    path = tmp_path / "control.tcm"
    with closing(_graph()) as graph:
        module = ti.aot.Module()
        module.add_execution_plan("physics", graph)
        module.archive(str(path))
    previous = None
    for _ in range(2):
        ti.reset()
        ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
        q, u = _fields()
        with ExitStack() as stack:
            runtime = stack.enter_context(ti.aot.borrow_runtime())
            loaded = stack.enter_context(runtime.load_module(path))
            args = {k: stack.enter_context(closing(runtime.import_dense_view(v))) for k, v in _views(q, u).items()}
            domain = stack.enter_context(runtime.execution_domain(capacity=8))
            execution = stack.enter_context(loaded.prepare_execution("physics", args, execution_domain=domain))
            ordinary = stack.enter_context(loaded.prepare_execution("physics", args))
            boundaries = []

            def schedule(tick):
                boundaries.append(tick)
                return (3,) if tick == 1 else ()

            @ti.kernel
            def clear():
                q[3, 0] = 0

            def reset(worlds):
                assert worlds == (3,)
                clear()

            link = stack.enter_context(
                spec.bind(observations=dict(q=q), commands=dict(u=u), reset_at=schedule, reset=reset)
            )
            with pytest.raises(ValueError, match="borrowed"):
                link.prepare_step(ordinary)
            if previous is not None:
                with pytest.raises(ValueError, match="borrowed"):
                    link.prepare_step(previous)
            step = link.prepare_step(execution)
            worker = torch.cuda.Stream()
            with pytest.raises(TypeError, match="prepare_step"):
                link.prepare_cycle(_publish, worker, execution)
            link.controller(_publish, worker)()
            assert link.advance(step)
            assert not link.advance(lambda: False)
            assert link.advance(step)
            assert not link.advance(lambda: False)
            assert link.advance(step) and link.advance(step)
            assert link.generation == (1, 0) and link.tick == 4 and boundaries == [0, 1, 2, 3]
            assert link.submitted == link.applied == 1 and link.pending == 0
            previous = execution
        np.testing.assert_array_equal(q.to_numpy().ravel(), [0, 3, 2, 0])


@pytest.mark.skipif(hasattr(core, "_borrow_aot_runtime"), reason="requires monolithic build")
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_domain_exchange_requires_split_runtime():
    _torch()
    q, u = _fields()
    with _spec().bind(observations=dict(q=q), commands=dict(u=u)) as link:
        with pytest.raises(RuntimeError, match="split runtime"):
            link.prepare_step(object())
