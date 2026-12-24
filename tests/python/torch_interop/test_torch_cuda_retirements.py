"""Retire external owners only after the declared stream prefixes."""

import gc
import weakref
from threading import Thread

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_retirement_covers_three_streams_and_preserves_tail(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirements"]
    default = torch.cuda.default_stream()
    owner, worker = torch.cuda.Stream(), torch.cuda.Stream()
    recorded, waited, released = [], [], []
    record, sync = torch.cuda.Stream.record_event, torch.cuda.Event.synchronize

    def emit(stream):
        event = record(stream)
        recorded.append((stream, event))
        return event

    def wait(event):
        waited.append(event)
        sync(event)

    class Owner:
        def __init__(self):
            self.buf = ti.ndarray(ti.i32, 1024)

        def close(self):
            assert torch.cuda.current_stream() == default
            assert all(event.query() for _, event in recorded)
            ti.interop.torch_cuda_view(self.buf).zero_()
            released.append(True)

    resource = Owner()
    ref = weakref.ref(resource)
    view = ti.interop.torch_cuda_view(resource.buf)
    view.fill_(7)
    worker.wait_stream(default)
    with torch.cuda.stream(worker):
        torch.cuda._sleep(3000000)
        result = view.clone()
    with torch.cuda.stream(owner), ti.interop.torch_cuda_retirements() as q:
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", emit)
            q.defer(resource.close, streams=(owner, worker, worker))
        del resource
        gc.collect()
        assert ref() is not None and q.pending == 1
        assert [s for s, _ in recorded] == [default, owner, worker]
        with torch.cuda.stream(worker):
            tail = worker.record_event()
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "synchronize", wait)
            patch.setattr(torch.cuda.Stream, "synchronize", lambda self: pytest.fail("stream wait"))
            q.drain()
        assert torch.cuda.current_stream() == owner
        assert all(any(event is e for _, e in recorded) for event in waited)
        assert tail not in waited
    assert ref() is None and released == [True]
    torch.testing.assert_close(result, torch.full_like(result, 7))
    torch.testing.assert_close(view, torch.zeros_like(view))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_retirement_capacity_and_out_of_order_collection(monkeypatch):
    torch = _torch()
    calls, events, waits = [], [], []

    class Event:
        ready = False

        def query(self):
            return self.ready

        def synchronize(self):
            waits.append(self)
            self.ready = True

    def record(stream):
        events.append(Event())
        return events[-1]

    with torch.cuda.stream(torch.cuda.default_stream()), monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Stream, "record_event", record)
        with ti.interop.torch_cuda_retirements(limit=2) as q:
            q.defer(lambda: calls.append(0))
            q.defer(lambda: calls.append(1))
            assert q.collect() == 0 and not waits
            events[1].ready = True
            q.defer(lambda: calls.append(2))
            assert calls == [1] and not waits
            assert (q.capacity_waits, q.drain_waits) == (0, 0)
            q.defer(lambda: calls.append(3))
            assert calls == [1, 0] and waits == [events[0]] and q.pending == 2
            events[3].ready = True
            assert q.collect() == 1
        assert (q.capacity_waits, q.drain_waits) == (1, 1)
        assert calls == [1, 0, 3, 2] and waits == [events[0], events[2]]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_failed_retirement_does_not_accept_replacement(monkeypatch):
    torch = _torch()
    calls = []
    with ti.interop.torch_cuda_retirements(limit=1) as q:
        q.defer(lambda: calls.append("old"))

        def fail(self):
            raise RuntimeError("marker")

        for cls, method in [(torch.cuda.Stream, "record_event"), (torch.cuda.Event, "query")]:
            with monkeypatch.context() as patch:
                patch.setattr(cls, method, fail)
                with pytest.raises(RuntimeError, match="marker"):
                    q.defer(lambda: calls.append("new"))
            assert q.pending == 1 and not calls
    assert calls == ["old"]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_retirement_drain_failure_keeps_only_unproven_owners(monkeypatch):
    torch = _torch()
    calls = []

    def fail(event):
        raise RuntimeError("wait")

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Event, "query", lambda self: False)
        patch.setattr(torch.cuda.Event, "synchronize", fail)
        with pytest.raises(RuntimeError, match="wait"):
            with ti.interop.torch_cuda_retirements() as q:
                q.defer(lambda: calls.append("old"))
    assert q.pending == 1 and not calls
    assert q.drain_waits == 1 and not q.capacity_waits
    with pytest.raises(RuntimeError, match="closed"):
        q.defer(lambda: calls.append("new"))
    q.drain()
    assert q.pending == 0 and calls == ["old"]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_retirement_cleanup_error_does_not_repeat_or_skip_others():
    _torch()
    calls = []

    def bad():
        calls.append(1)
        with pytest.raises(RuntimeError, match="reenter"):
            q.collect()
        raise ValueError("partial cleanup")

    with pytest.raises(ValueError, match="partial cleanup"):
        with ti.interop.torch_cuda_retirements() as q:
            q.defer(bad)
            q.defer(lambda: calls.append(2))
            raise LookupError("body")
    q.drain()
    assert calls == [1, 2] and not q.pending


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_retirements_validate_arguments_and_thread():
    _torch()
    for invalid in (0, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            with ti.interop.torch_cuda_retirements(limit=invalid):
                pytest.fail("invalid capacity")
    with ti.interop.torch_cuda_retirements() as q:
        with pytest.raises(TypeError, match="callable"):
            q.defer(None)
        with pytest.raises(TypeError, match="streams"):
            q.defer(lambda: None, streams=(object(),))
        failures = []

        def other():
            with pytest.raises(RuntimeError, match="thread") as exc:
                q.collect()
            failures.append(exc.type)

        thread = Thread(target=other)
        thread.start()
        thread.join()
        assert failures == [RuntimeError] and q.pending == 0
