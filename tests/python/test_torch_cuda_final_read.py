"""A retiring reader is ordered once, independently of later work."""

import gc
import weakref

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@ti.kernel
def _overwrite(x: ti.types.ndarray(ti.i32, 1)):
    for i in x:
        x[i] = 0


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_final_read_orders_two_producers_and_blocks_early_reuse(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_final_read"]
    default = torch.cuda.default_stream()
    caller, worker = torch.cuda.Stream(), torch.cuda.Stream()
    src = ti.ndarray(ti.i32, 1024)
    view = ti.interop.torch_cuda_view(src)
    view.fill_(7)
    released = []
    events, waits = [], []
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_stream

    def mark(stream):
        event = record(stream)
        events.append((stream, event))
        return event

    def edge(dst, source):
        waits.append((dst, source))
        wait(dst, source)

    def cleanup():
        assert torch.cuda.current_stream() == default
        assert events[-1][1].query()
        ti.interop.launch_torch_batch([(_overwrite, (src,))])
        released.append(True)

    with torch.cuda.stream(caller), ti.interop.torch_cuda_retirements() as queue:
        torch.cuda._sleep(1000000)
        data = torch.full((2048,), 4, device="cuda", dtype=torch.int32)
        ref = weakref.ref(data.untyped_storage())
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", mark)
            patch.setattr(torch.cuda.Stream, "wait_stream", edge)
            with queue.final_read(worker, cleanup, reads=(src, data[::2], data[:1])) as (x, y, z):
                assert torch.cuda.current_stream() == worker
                assert x.data_ptr() == view.data_ptr() and y.data_ptr() == z.data_ptr() == data.data_ptr()
                torch.cuda._sleep(1000000)
                result = (x + y + z).sum()
        assert waits == [(worker, default), (worker, caller)]
        assert [s for s, _ in events if s == worker] == [worker]
        assert torch.cuda.current_stream() == caller and queue.pending == 1 and not released
        with pytest.raises(RuntimeError, match="reserved"):
            ti.interop.launch_torch_batch([(_overwrite, (src,))])
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(data[1:2],)):
            pytest.fail("stride gap was not held")
        del x, y, z, data
        gc.collect()
        assert ref() is not None
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "synchronize", lambda *_: pytest.fail("waited for worker tail"))
            queue.drain()
        assert released == [True] and ref() is None
    assert result.item() == 15 * 1024 and not view.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_final_read_rejects_saved_and_borrowed_inputs_before_dispatch():
    torch = _torch()
    a = torch.ones(32, device="cuda")
    b = torch.ones_like(a, requires_grad=True)
    worker = torch.cuda.Stream()
    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        loss = (a * b).sum()
    with ti.interop.torch_cuda_retirements() as q:
        def fail():
            pytest.fail("cleanup was not accepted")

        for inputs, exc in [
            ((), TypeError),
            (a, TypeError),
            ((b,), ValueError),
            ((torch.from_dlpack(a),), ValueError),
            ((a,), RuntimeError),
        ]:
            with pytest.raises(exc), q.final_read(worker, fail, reads=inputs):
                pytest.fail("invalid read")
        with group.consume():
            (grad,) = torch.autograd.grad(loss, b)
        torch.testing.assert_close(grad, a)
        pending = ti.interop.defer_torch_cuda_read(a)
        with pytest.raises(RuntimeError, match="reserved"), q.final_read(worker, fail, reads=(a,)):
            pytest.fail("pending reader")
        pending.close()
        assert not q.pending
    with pytest.raises(RuntimeError, match="closed"), q.final_read(worker, fail, reads=(a,)):
        pytest.fail("closed queue")


@pytest.mark.parametrize("when", ["body", "event", "both"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_partial_final_read_keeps_caller_ownership(monkeypatch, when):
    torch = _torch()
    worker = torch.cuda.Stream()
    x = torch.ones(128, device="cuda")
    released, waits = [], []
    sync = torch.cuda.Stream.synchronize

    def wait(stream):
        assert stream == worker
        waits.append(True)
        if when == "both":
            raise RuntimeError("cannot drain")
        sync(stream)

    original = torch.cuda.Stream.record_event

    def record(stream):
        if stream == worker:
            raise LookupError("marker")
        return original(stream)

    def close():
        released.append(True)

    with ti.interop.torch_cuda_retirements(limit=1) as q:
        with monkeypatch.context() as patch, pytest.raises(LookupError) as failure:
            patch.setattr(torch.cuda.Stream, "synchronize", wait)
            patch.setattr(torch.cuda.Stream, "record_event", record)
            with q.final_read(worker, close, reads=(x,)) as (src,):
                result = src.square()
                if when == "body":
                    raise LookupError("partial")
        assert waits == [True] and not released
        if when == "both":
            assert isinstance(failure.value.__cause__, RuntimeError) and q.pending == 1
            with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
                pytest.fail("completion is unknown")
            q.drain()
        assert not q.pending and not released and result.eq(1).all()
        with q.final_read(worker, close, reads=(x,)):
            pass
    assert released == [True]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_older_cleanup_failure_precedes_new_reader_and_can_retry():
    torch = _torch()
    a = torch.ones(32, device="cuda")
    b = torch.zeros_like(a)
    worker = torch.cuda.Stream()
    calls = []

    def fail():
        calls.append("old")
        raise LookupError("cleanup")

    def close():
        calls.append("new")

    with ti.interop.torch_cuda_retirements(limit=1) as q:
        with q.final_read(worker, fail, reads=(a,)):
            with pytest.raises(RuntimeError, match="reenter"):
                q.collect()
        with pytest.raises(LookupError, match="cleanup"), q.final_read(worker, close, reads=(b,)):
            pytest.fail("new work submitted before capacity was available")
        with ti.interop.torch_cuda_access(writes=(a, b)):
            b.fill_(5)
        with q.final_read(worker, close, reads=(b,)) as (value,):
            result = value.sum()
    assert calls == ["old", "new"] and result.item() == 160


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_collect_one_prefix_without_releasing_sibling_or_waiting_for_tail(monkeypatch):
    torch = _torch()
    bank = torch.ones(128, device="cuda")
    first, second = bank[:64], bank[64:]
    worker = torch.cuda.Stream()
    record = torch.cuda.Stream.record_event
    events, released = [], []

    def mark(stream):
        event = record(stream)
        if stream == worker:
            events.append(event)
        return event

    with ti.interop.torch_cuda_retirements() as q:
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", mark)
            with q.final_read(worker, lambda: released.append(1), reads=(first,)) as (src,):
                left = src.sum()
            with q.final_read(worker, lambda: released.append(2), reads=(second,)) as (src,):
                right = src.sum()
        assert len(events) == 2
        events[0].synchronize()
        tail = worker.record_event()
        query = torch.cuda.Event.query

        def ready(event):
            assert event is not tail
            return event is events[0] and query(event)

        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "query", ready)
            patch.setattr(torch.cuda.Event, "synchronize", lambda *_: pytest.fail("blocking collect"))
            assert q.collect() == 1 and q.pending == 1 and released == [1]
        with ti.interop.torch_cuda_access(writes=(first,)):
            first.zero_()
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(bank,)):
            pytest.fail("second reader lost")
    assert released == [1, 2] and left.item() == right.item() == 64


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_failed_completion_probe_keeps_final_read_and_cleanup_until_retry(monkeypatch):
    torch = _torch()
    worker = torch.cuda.Stream()
    src = ti.ndarray(ti.i32, 64)
    ti.interop.torch_cuda_view(src).fill_(2)
    released = []

    def fail(event):
        raise LookupError("completion")

    with monkeypatch.context() as patch, pytest.raises(LookupError, match="completion"):
        with ti.interop.torch_cuda_retirements() as q:
            with q.final_read(worker, lambda: released.append(True), reads=(src,)) as (value,):
                result = value.sum()
            patch.setattr(torch.cuda.Event, "query", fail)
    assert not released and q.pending == 1
    with pytest.raises(RuntimeError, match="reserved"):
        ti.interop.launch_torch_batch([(_overwrite, (src,))])
    q.drain()
    ti.interop.launch_torch_batch([(_overwrite, (src,))])
    assert released == [True] and result.item() == 128
