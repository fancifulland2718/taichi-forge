"""An ordinary completion is not a reservation on the destination."""

import struct
from contextlib import ExitStack

import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime

from examples.aot_sdk.snapshot_copies import SnapshotFrames
from tests import test_utils
from tests.python.aot.components.test_aot_component_lifetime import _export, _instance, _x


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_snapshot_late_reader_across_replacement(tmp_path):
    with ExitStack() as stack:
        enter = stack.enter_context
        rt = enter(Runtime("cuda" if ti.cfg.arch == ti.cuda else "cpu"))
        step = enter(rt.load_module(_export(tmp_path))).component("step")

        def instance(n, value):
            obj = enter(_instance(step, n, 3))
            obj.initialize(dict(x=struct.pack(f"<{n}f", *([value] * n))))
            return obj

        old, new, large = instance(7, 2), instance(9, 4), instance(12, 6)
        left, right = instance(13, -1), instance(11, -2)
        witness = instance(13, -3)
        observe = enter(witness.prepare_copy_from(left, ["x"]))
        observe.initialize()
        alias = left.resource("alias_x")
        advance = enter(new.prepare(values=dict(gravity=[2, 3, 4])))
        with pytest.raises(ValueError, match="distinct"):
            SnapshotFrames(["x"], [left, left])
        with SnapshotFrames(["alias_x"], [left, right]) as frames:
            first = frames.capture(old)
            first.wait()
            late = first.share()
            first.close()
            with pytest.raises(RuntimeError, match="released"):
                first.share()
            bound = set(rt._resources)
            with pytest.raises(ValueError, match="leading extent"):
                frames.capture(large)
            assert set(rt._resources) == bound
            with frames.capture(old) as retry:
                retry.wait()
                assert retry.destination is right
            old.close()
            with frames.capture(new) as current:
                assert current.destination is right
                current.wait()
                advance.run()
                assert _x(right) == (4,) * 9 + (-2,) * 2
                assert frames.capture(new, wait=True) is None
                with pytest.raises(RuntimeError, match="readers"):
                    frames.close()
            with frames.capture(new) as newer:
                assert newer.destination is right
                newer.wait()
                assert _x(right) == (6,) * 3 + (4,) * 6 + (-2,) * 2
                assert struct.unpack("<13f", alias.read()) == (2,) * 7 + (-1,) * 6
                # The last read can still be in flight. The next write is
                # ordered behind it on the ordinary queue.
                observed = enter(observe.submit())
                late.close()
                with frames.capture(new) as recycled:
                    assert recycled.destination is left
                    late.close()
                    assert frames.capture(new) is None
                    with pytest.raises(RuntimeError, match="released"):
                        _ = late.destination
                    recycled.wait()
                    observed.wait()
                    assert _x(witness) == (2,) * 7 + (-1,) * 6
                    assert _x(left) == (6,) * 3 + (4,) * 6 + (-1,) * 4
        frames.close()
        with pytest.raises(RuntimeError, match="Close"):
            frames.capture(new)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_snapshot_discard_order_and_failure(tmp_path, monkeypatch):
    with ExitStack() as stack:
        enter = stack.enter_context
        rt = enter(Runtime("cuda" if ti.cfg.arch == ti.cuda else "cpu"))
        step = enter(rt.load_module(_export(tmp_path))).component("step")
        src, left, right = [enter(_instance(step, n, 3)) for n in (7, 13, 17)]
        before = set(rt._resources)
        frames = enter(SnapshotFrames(["x"], [left, right]))
        first, second = frames.capture(src), frames.capture(src)
        ticket = first._frame.ticket
        second.close()
        first.close()
        polls = []
        with monkeypatch.context() as patch:
            patch.setattr(type(ticket), "done", lambda obj: polls.append(obj) or False)
            assert frames.capture(src) is None
            assert polls == [ticket]
        with frames.capture(src, wait=True) as third:
            assert third.destination is left
            third.wait()

        def fail(*args):
            raise RuntimeError("injected")

        with monkeypatch.context() as patch:
            patch.setattr(type(ticket), "wait", fail)
            with pytest.raises(RuntimeError, match="injected"):
                frames.close()
        with pytest.raises(RuntimeError, match="Close"):
            frames.capture(src)
        frames.close()
        assert set(rt._resources) == before

        broken = enter(SnapshotFrames(["x"], [left]))
        with broken.capture(src) as reader:
            with monkeypatch.context() as patch:
                patch.setattr(type(ticket), "wait", fail)
                with pytest.raises(RuntimeError, match="injected"):
                    reader.wait()
        with pytest.raises(RuntimeError, match="Close"):
            broken.capture(src)
        broken.close()
        assert set(rt._resources) == before

        other = enter(SnapshotFrames(["x"], [left, right]))
        with other.capture(src) as live:
            live.wait()
            with monkeypatch.context() as patch:
                patch.setattr(other._copies, "submit", fail)
                with pytest.raises(RuntimeError, match="injected"):
                    other.capture(src)
            with pytest.raises(RuntimeError, match="Close"):
                other.capture(src)
            assert live.destination is left
        other.close()
        assert set(rt._resources) == before
