"""Exercise the standalone SDK example with real ordinary prepared calls."""

import gc
import struct
import weakref
from contextlib import ExitStack, closing

import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import PreparedCall, Runtime

from examples.aot_sdk.snapshot_copies import SnapshotCopies
from tests import test_utils
from tests.python.aot.components.test_aot_component_lifetime import _export, _instance, _x


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_snapshot_bindings_replace_only_changed_pairs(tmp_path, monkeypatch):
    with ExitStack() as stack:
        enter = stack.enter_context
        rt = enter(Runtime("cuda" if ti.cfg.arch == ti.cuda else "cpu"))
        step = enter(rt.load_module(_export(tmp_path))).component("step")

        def instance(n, value):
            obj = enter(_instance(step, n, 3))
            obj.initialize(dict(x=struct.pack(f"<{n}f", *([value] * n))))
            return obj

        src, grown = instance(7, 3), instance(11, 5)
        left, right, fresh = instance(13, -1), instance(17, -2), instance(13, -3)
        small = instance(9, -4)
        alias = left.resource("alias_x")
        original = type(src).prepare_copy_from
        prepared = []

        def observe(*args, **kwargs):
            call = original(*args, **kwargs)
            prepared.append(call)
            return call

        monkeypatch.setattr(type(src), "prepare_copy_from", observe)
        before = set(rt._resources)
        with SnapshotCopies(iter(["alias_x"])) as copies:
            copies.bind(src, [left, right])
            saved = enter(closing(copies.submit(left)))
            for _ in range(4):
                copies.bind(src, (right, left))
                copies.submit(right).close()
            assert len(prepared) == 2
            live = set(rt._resources)
            with pytest.raises(ValueError, match="Duplicate"):
                copies.bind(src, [left, left])
            # The first new recording succeeds, then the second is rejected.
            with pytest.raises(ValueError, match="leading extent"):
                copies.bind(grown, [fresh, small])
            assert prepared[2]._handle is None and set(rt._resources) == live
            assert _x(fresh) == (-3,) * 13
            with closing(copies.submit(right)) as ticket:
                ticket.wait()
            assert _x(right) == (3,) * 7 + (-2,) * 10
            copies.bind(src, [right, fresh])
            assert len(prepared) == 4
            assert prepared[0]._handle is None and prepared[1]._handle
            with pytest.raises(KeyError):
                copies.submit(left)
            # Removing this reader closes its copy, never its storage.
            assert struct.unpack("<13f", alias.read()) == (3,) * 7 + (-1,) * 6
            late = enter(closing(copies.submit(fresh)))
            copies.bind(grown, [right, fresh])
            assert len(prepared) == 6
            assert all(call._handle is None for call in prepared[:4])
            with closing(copies.submit(right)) as ticket:
                ticket.wait()
            late.wait()
            saved.wait()
            assert _x(right) == (5,) * 11 + (-2,) * 6
            assert _x(fresh) == (3,) * 7 + (-3,) * 6
        assert set(rt._resources) == before
        with pytest.raises(RuntimeError):
            copies.submit(right)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_snapshot_retirement_failure_keeps_cleanup_bounded(tmp_path, monkeypatch):
    with ExitStack() as stack:
        enter = stack.enter_context
        rt = enter(Runtime("cuda" if ti.cfg.arch == ti.cuda else "cpu"))
        step = enter(rt.load_module(_export(tmp_path))).component("step")
        src, left, right = [enter(_instance(step, n, 3)) for n in (7, 13, 17)]
        before = set(rt._resources)
        copies = enter(SnapshotCopies(["x"]))
        copies.bind(src, [left])
        live = set(rt._resources)

        def fail(*args):
            raise RuntimeError("injected failure")

        with monkeypatch.context() as patch:
            patch.setattr(PreparedCall, "initialize", fail)
            with pytest.raises(RuntimeError, match="injected"):
                copies.bind(src, [left, right])
        assert set(rt._resources) == live
        with closing(copies.submit(left)) as ticket:
            ticket.wait()
        with monkeypatch.context() as patch:
            patch.setattr(rt, "_destroy_resource", fail)
            with pytest.raises(RuntimeError, match="injected"):
                copies.bind(src, [right])
            assert len(rt._resources - before) == 2
            with pytest.raises(RuntimeError, match="close retry"):
                copies.bind(src, [left, right])
            with pytest.raises(RuntimeError, match="close retry"):
                copies.submit(right)
        copies.close()
        copies.close()
        assert set(rt._resources) == before

        # If even the unpublished call cannot be cleaned up, keep it
        # reachable for an explicit close. Do not start another batch.
        rejected = enter(SnapshotCopies(["x"]))
        rejected.bind(src, [left])
        with monkeypatch.context() as patch:
            patch.setattr(PreparedCall, "initialize", fail)
            patch.setattr(rt, "_destroy_resource", fail)
            with pytest.raises(RuntimeError, match="injected"):
                rejected.bind(src, [left, right])
            with pytest.raises(RuntimeError, match="close retry"):
                rejected.bind(src, [])
            assert len(rt._resources - before) == 2
        rejected.close()
        assert set(rt._resources) == before


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_snapshot_rebind_after_explicit_reset(tmp_path):
    with ExitStack() as stack:
        enter = stack.enter_context
        rt = enter(Runtime("cuda" if ti.cfg.arch == ti.cuda else "cpu"))
        step = enter(rt.load_module(_export(tmp_path))).component("step")
        src, left = [enter(_instance(step, n, 3)) for n in (7, 13)]
        before = set(rt._resources)
        with SnapshotCopies(["x", "alias_x"]) as invalid:
            with pytest.raises(ValueError, match="aliased"):
                invalid.bind(src, [left])
        with SnapshotCopies(["x"]) as active:
            active.bind(src, [left])
            active.bind(src, ())
            assert set(rt._resources) == before
            src.retire_bindings(invalidate_borrows=True)
            src.initialize(dict(x=struct.pack("<7f", *([8] * 7))))
            active.bind(src, [left])
            with closing(active.submit(left)) as updated:
                updated.wait()
            assert _x(left) == (8,) * 7 + (0,) * 6


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_closed_snapshot_endpoints_are_not_pinned_by_the_example(tmp_path):
    with Runtime("cuda" if ti.cfg.arch == ti.cuda else "cpu") as rt, rt.load_module(_export(tmp_path)) as module:
        step = module.component("step")
        with SnapshotCopies(["x"]) as copies:
            src, dst = _instance(step, 7, 3), _instance(step, 13, 3)
            refs = weakref.ref(src), weakref.ref(dst)
            copies.bind(src, [dst])
            with closing(copies.submit(dst)) as ticket:
                src.close()
                with pytest.raises(RuntimeError, match="closed"):
                    copies.submit(dst)
                dst.close()
                del src, dst
                gc.collect()
                assert all(item() is None for item in refs)
                ticket.wait()
