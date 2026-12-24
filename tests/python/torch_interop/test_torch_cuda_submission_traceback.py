"""Allocation diagnostics inside a synchronous Torch CUDA submission."""

from concurrent.futures import ThreadPoolExecutor
import gc
import linecache
import sys
import traceback
import weakref

import pytest

import taichi_forge as ti
from taichi_forge.lang import util
from tests import test_utils


def _standard():
    return "".join(traceback.format_list(traceback.extract_stack()[:-2]))


def _pair():
    return util.get_traceback(), _standard()


def _nested(n):
    if n:
        return _nested(n - 1)
    return _pair()


def _allocate():
    return ti.ndarray(ti.f32, shape=(2,))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_submission_reuses_formatting_only_inside_the_current_handoff(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    if not hasattr(traceback.StackSummary, "format_frame_summary"):
        pytest.skip("requires the Python 3.11 frame formatting hook")
    original = traceback.StackSummary.format_frame_summary
    calls = []

    def count(self, frame, **kwargs):
        if frame.name == "_allocate":
            calls.append(frame.line)
        return original(self, frame, **kwargs)

    def batch():
        values = [_allocate() for _ in range(5)]
        assert len({id(v.arr) for v in values}) == len(values)
        return torch.ones(2, device="cuda")

    monkeypatch.setattr(traceback.StackSummary, "format_frame_summary", count)
    caller = torch.cuda.Stream()
    with torch.cuda.stream(caller):
        assert ti.interop.torch_cuda_call(batch).eq(1).all()
        assert len(calls) == 1
        with pytest.raises(RuntimeError, match="abort"), ti.interop.torch_cuda_submission():
            batch()
            assert len(calls) == 2
            with ti.interop.torch_cuda_submission():
                batch()
                assert len(calls) == 3
            batch()
            assert len(calls) == 3
            raise RuntimeError("abort")
        assert torch.cuda.current_stream() == caller
        batch()
        assert len(calls) == 8


def test_submission_keeps_full_stack_and_current_source(monkeypatch):
    filename = "<submission traceback>"
    source = "def capture():\n    return pair()  # before\n"
    namespace = {"pair": _pair}
    exec(compile(source, filename, "exec"), namespace)
    with util._reuse_traceback_formatting():
        for marker in ("before", "after"):
            lines = source.replace("before", marker).splitlines(True)
            monkeypatch.setitem(linecache.cache, filename, (0, None, lines, filename))
            actual, expected = namespace["capture"]()
            assert actual == expected
            assert marker in actual
        for limit in (None, 9, 2, 0, -1):
            monkeypatch.setattr(sys, "tracebacklimit", limit, raising=False)
            actual, expected = _nested(12)
            assert actual == expected
        token = util._declaration_traceback.set("declared here")
        try:
            assert util.get_traceback() == "declared here"
        finally:
            util._declaration_traceback.reset(token)


def test_submission_formatting_does_not_hold_frames_or_cross_threads():
    class Local:
        pass

    def produce():
        value = Local()
        util.get_traceback(0)
        return weakref.ref(value)

    def active():
        return getattr(util._traceback_state, "cache", None)

    with util._reuse_traceback_formatting():
        ref = produce()
        gc.collect()
        assert ref() is None
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(active).result() is None
        for i in range(200):
            exec(compile("check()", f"<diagnostic {i}>", "exec"), {"check": _nested_pair})
        assert len(active()) <= 128
    assert active() is None


def _nested_pair():
    actual, expected = _pair()
    assert actual == expected
