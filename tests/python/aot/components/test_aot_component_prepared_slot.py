"""The optional owner can reuse addresses, never the prior lessee's data."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import struct

import pytest

import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, _prepared_slot
from tests import test_utils
from tests.python.aot.components.test_aot_component_replacement import _archive


def _make(stack, code, m, initial):
    instance = stack.enter_context(code.instantiate(dict(n=7, m=m)))
    instance.initialize({"growing": struct.pack(f"<{m}i", *([initial] * m))})
    call = stack.enter_context(instance.prepare())
    slot = _prepared_slot._PreparedSlot(instance, call, root_state_only=True)
    stack.callback(slot.close)
    return slot


def _values(lease, key):
    raw = lease.read(key)
    return struct.unpack(f"<{len(raw) // 4}i", raw)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_prepared_slot_restores_mixed_values_and_replaces_only_its_incoming_copy(tmp_path):
    path = _archive(tmp_path)
    with ExitStack() as stack:
        rt = stack.enter_context(Runtime(ti.cfg.arch.name))
        code = stack.enter_context(rt.load_module(path)).component("step")
        a = _make(stack, code, 4, 5)
        b = _make(stack, code, 6, -1)
        peer = _make(stack, code, 4, 8)
        names = ("fixed", "growing")
        with closing(a.acquire()) as old:
            old.run()
            with closing(b.acquire(source=old, names=names)) as dst:
                copy = b._copy
                step = b._step
                assert _values(dst, "growing") == (8,) * 4 + (-1,) * 2
                dst.run()
                assert _values(dst, "scratch") == (9,) * 7
                assert _values(old, "growing") == (8,) * 4
                with pytest.raises(RuntimeError, match="occupied"):
                    b.close()
                with pytest.raises(RuntimeError, match="occupied"):
                    b.acquire()
            live = set(rt._resources)
            for i in range(8):
                old.write("growing", struct.pack("<4i", i, i, i, i))
                with closing(b.acquire(source=old, names=names)) as fresh:
                    dst.close()
                    with pytest.raises(RuntimeError, match="stale"):
                        dst.run()
                    with pytest.raises(RuntimeError, match="stale"):
                        dst.write("growing", bytes(24))
                    assert b._copy is copy and b._step is step
                    assert _values(fresh, "growing") == (i,) * 4 + (-1,) * 2
                    assert _values(fresh, "scratch") == (0,) * 7
                    fresh.run()
            assert set(rt._resources) == live
        with closing(peer.acquire()) as other:
            with pytest.raises(RuntimeError, match="stale"):
                b.acquire(source=old, names=names)
            with closing(b.acquire(source=other, names=("fixed",))) as new:
                assert b._copy is not copy and copy._handle is None
                assert _values(new, "growing") == (-1,) * 6
                assert _values(new, "fixed") == (0,) * 7
                new.run()
            with closing(b.acquire(source=other, names=names)) as new:
                assert _values(new, "growing") == (8,) * 4 + (-1,) * 2
                other.run()
                assert _values(new, "growing") == (8,) * 4 + (-1,) * 2
        peer.close()
        with closing(b.acquire()) as new:
            assert b._step is step
            new.run()
            assert _values(new, "growing") == (2,) * 6


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_prepared_slot_failure_keeps_source_and_permits_unrelated_progress(tmp_path, monkeypatch):
    path = _archive(tmp_path)
    with ExitStack() as stack:
        rt = stack.enter_context(Runtime(ti.cfg.arch.name))
        code = stack.enter_context(rt.load_module(path)).component("step")
        baseline = set(rt._resources)
        a = _make(stack, code, 4, 2)
        b = _make(stack, code, 6, -1)
        peer = _make(stack, code, 4, 5)
        with closing(a.acquire()) as old, closing(peer.acquire()) as other:
            old.run()
            with pytest.raises(ValueError, match="aliased"):
                b.acquire(source=old, names=("fixed", "fixed"))
            complete = _prepared_slot._complete

            def fail(call):
                complete(call)
                with ThreadPoolExecutor(1) as worker:
                    worker.submit(other.run).result(timeout=10)
                with pytest.raises(RuntimeError, match="busy"):
                    old.close()
                with pytest.raises(RuntimeError, match="busy"):
                    old.run()
                raise RuntimeError("copy completion fault")

            with monkeypatch.context() as patch:
                patch.setattr(_prepared_slot, "_complete", fail)
                with pytest.raises(RuntimeError, match="completion fault"):
                    b.acquire(source=old, names=("fixed",))
            with pytest.raises(RuntimeError, match="requires close"):
                b.acquire()
            b.close()
            assert _values(other, "growing") == (8,) * 4
            assert _values(old, "growing") == (5,) * 4
            old.run()
            assert _values(old, "growing") == (8,) * 4
        a.close()
        peer.close()
        assert set(rt._resources) == baseline


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_slot_admission_failure_does_not_take_over_an_ordinary_call(tmp_path):
    path = _archive(tmp_path)
    with ExitStack() as stack:
        rt = stack.enter_context(Runtime(ti.cfg.arch.name))
        code = stack.enter_context(rt.load_module(path)).component("step")
        state = stack.enter_context(code.instantiate(dict(n=7, m=4)))
        call = stack.enter_context(state.prepare())
        before = set(rt._resources)
        with pytest.raises(ValueError, match="independent"):
            _prepared_slot._PreparedSlot(state, call, root_state_only=False)
        with state.prepare():
            with pytest.raises(ValueError, match="one fresh"):
                _prepared_slot._PreparedSlot(state, call, root_state_only=True)
        call.run()
        with pytest.raises(ValueError, match="used replay"):
            _prepared_slot._PreparedSlot(state, call, root_state_only=True)
        assert set(rt._resources) == before
        call.run()
        assert struct.unpack("<4i", state.resource("growing").read()) == (6,) * 4
