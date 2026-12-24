"""Private quiescent Dense handoff experiment, never the default constructor."""

from contextlib import ExitStack, closing
from concurrent.futures import ThreadPoolExecutor
import struct

import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime
from taichi_forge_runtime.aot._replacement import _DenseHandoff
from tests import test_utils


@ti.data_oriented
class _State:
    def __init__(self, n, m):
        self.n, self.m = n, m
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder, initialization="zero")
        scope.fixed = scope.field(ti.i32, shape=scope.dim("n"))
        self.first = builder.finalize()
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder, initialization="zero")
        scope.scratch = scope.field(ti.i32, shape=scope.dim("n"))
        self.third = builder.finalize()
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder, initialization="zero")
        scope.growing = scope.field(ti.i32, shape=scope.dim("m"))
        self.second = builder.finalize()

    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.fixed[i] += 1
            self.scratch[i] = 9
        for i in range(self.m):
            self.growing[i] += 3

    def record(self, builder):
        builder.dispatch(self.step)


def _archive(tmp_path):
    state = _State(1, 1)
    artifact = ti.aot.Module()
    ti.aot.Component.from_owner(state).compile_graph(state.record).export(artifact, "step")
    path = tmp_path / "replacement.tcm"
    artifact.archive(str(path))
    return path


def _transaction(source):
    return _DenseHandoff(source, carry=("fixed", "growing"), reset=("scratch",))


def _run(call):
    with closing(call.submit()) as ticket:
        ticket.wait()


def _values(state, key):
    array = state.resource(key)
    return struct.unpack(f"<{array.shape[0]}i", array.read())


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_exclusive_handoff_abort_and_publication(tmp_path):
    path = _archive(tmp_path)
    with ExitStack() as stack:
        enter = stack.enter_context
        rt = enter(Runtime("cpu" if ti.cfg.arch == ti.cpu else "cuda"))
        module = enter(rt.load_module(path))
        component = module.component("step")
        old, peer = [enter(component.instantiate(dict(n=7, m=4))) for _ in range(2)]
        a, b = enter(old.prepare()), enter(peer.prepare())
        a.initialize()
        b.initialize()
        _run(a)
        stale = old.resource("fixed")
        root = stale._group_owner
        retained = set(rt._resources)
        with pytest.raises(ValueError, match="exactly once"):
            with _DenseHandoff(old, carry=("fixed", "fixed"), reset=("scratch",)):
                pass
        with pytest.raises(ValueError, match="leading extent"):
            with _transaction(old) as trial:
                trial.instantiate(dict(n=7, m=2))
                trial.prepare()
        assert set(rt._resources) == retained
        with _transaction(old) as trial:
            cold = trial.instantiate(dict(n=7, m=6))
            with pytest.raises(ValueError, match="reserved"):
                cold.initialize(zero=("fixed",))
            with pytest.raises(ValueError, match="reserved"):
                cold.resource("scratch")
            with pytest.raises(RuntimeError, match="retiring"):
                a.submit()
            trial.prepare()
            with ThreadPoolExecutor(max_workers=1) as workers:
                workers.submit(_run, b).result(timeout=5)
            # Discard the fully prepared candidate, before publication.
        assert not trial.consumed and set(rt._resources) == retained
        assert _values(old, "fixed") == (1,) * 7
        assert _values(old, "scratch") == (9,) * 7
        _run(a)
        with _transaction(old) as trial:
            trial.instantiate(dict(n=7, m=6))
            trial.prepare()
            result, call = trial.publish()
            enter(result)
            enter(call)
        assert trial.consumed
        assert result.resource("fixed")._group_owner is root
        assert _values(result, "fixed") == (2,) * 7
        assert _values(result, "scratch") == (0,) * 7
        assert _values(result, "growing") == (6,) * 4 + (0, 0)
        with pytest.raises(RuntimeError, match="closed"):
            stale.read()
        with pytest.raises(RuntimeError, match="closed"):
            a.submit()
        _run(call)
        _run(b)
        assert _values(result, "growing") == (9,) * 4 + (3, 3)
        assert _values(peer, "fixed") == (2,) * 7
        assert set(old._groups.values()).isdisjoint(result._groups.values())


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_handoff_rejects_shared_use_and_stops_after_commit_failure(tmp_path, monkeypatch):
    path = _archive(tmp_path)
    with ExitStack() as stack:
        enter = stack.enter_context
        cuda = ti.cfg.arch == ti.cuda
        rt = enter(Runtime("cuda" if cuda else "cpu"))
        module = enter(rt.load_module(path))
        component = module.component("step")
        baseline = set(rt._resources)
        old = enter(component.instantiate(dict(n=7, m=4)))
        with component.instantiate(dict(n=7, m=4)) as other:
            with other.prepare_copy_from(old, ["fixed"]):
                with pytest.raises(RuntimeError, match="Retire readers"):
                    with _transaction(old):
                        pass
        if cuda:
            with rt.execution_domain() as lane:
                call = old.prepare(execution_domain=lane)
                call.initialize()
                call.release()
                with pytest.raises(RuntimeError, match="domain"):
                    with _transaction(old):
                        pass

        # No inference from equal shape when the cold constructor needs
        # a member. The explicit fresh set must override reuse.
        with _DenseHandoff(old, carry=("fixed", "growing"), reset=("scratch",), fresh=["fixed"]) as trial:
            cold = trial.instantiate(dict(n=7, m=8))
            cold.initialize(zero=["fixed"])
            assert trial.hidden == {"scratch"}

        def fail_reset():
            raise RuntimeError("injected post-commit failure")

        with pytest.raises(RuntimeError, match="post-commit"):
            with _transaction(old) as trial:
                trial.instantiate(dict(n=7, m=8))
                trial.prepare()
                monkeypatch.setattr(trial._reset_call, "submit", fail_reset)
                trial.publish()
        assert trial.consumed
        with pytest.raises(RuntimeError, match="closed"):
            old.prepare()
        assert set(rt._resources) == baseline
