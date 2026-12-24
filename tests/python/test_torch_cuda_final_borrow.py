"""Borrowed results keep the retired input live through a late consumer."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_borrowed_results_batch_after_worker_completion(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_final_borrow"]
    origin, a, b, last = [torch.cuda.Stream() for _ in range(4)]
    native = ti.ndarray(ti.i32, 4096)
    base = ti.interop.torch_cuda_view(native)
    base.fill_(2)
    releases = []
    events = []
    record = torch.cuda.Stream.record_event

    def marker(stream):
        event = record(stream)
        if stream == last:
            events.append(event)
        return event

    def close(x):
        assert torch.cuda.current_stream() == torch.cuda.default_stream()
        assert events[0].query()
        x.fill_(7)
        releases.append(True)

    with torch.cuda.stream(origin), ti.interop.torch_cuda_retirements(limit=2) as queue:
        x = torch.full_like(base, 5)
        first = queue.final_borrow(a, lambda v: (v[1::2], None, v.sum()), native, cleanup=lambda: close(base))
        second = queue.final_borrow(b, lambda v: v[::2], x, cleanup=lambda: close(x))
        a.synchronize()
        b.synchronize()
        assert queue.collect() == 0 and queue.pending == 2
        with pytest.raises(RuntimeError, match="discard"):
            queue.drain()
        with pytest.raises(RuntimeError, match="full"):
            with queue.final_read(b, lambda: None, reads=(torch.ones_like(x),)):
                pytest.fail("admission before capacity")
        with pytest.raises(ValueError, match="Duplicate"), queue.consume(first, first):
            pytest.fail("duplicate ticket")
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(base,)):
            pytest.fail("worker completion is insufficient")
        with torch.cuda.stream(last), monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", marker)
            with queue.consume(second, first) as (left, (right, missing, total)):
                assert torch.cuda.current_stream() == last and missing is None
                assert left.data_ptr() == x.data_ptr() and right.data_ptr() == base[1:].data_ptr()
                assert right.stride() == left.stride() == (2,)
                torch.cuda._sleep(3000000)
                result = (left + right).sum() + total
        assert len(events) == 1 and not releases
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
            pytest.fail("returning views released input")
        with pytest.raises(ValueError, match="outstanding"):
            queue.discard(second)
    assert result.item() == 22528 and releases == [True, True]
    assert base.eq(7).all() and x.eq(7).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_borrowed_discard_exit_and_skip_unresolved_oldest():
    torch = _torch()
    w = torch.cuda.Stream()
    a, b, c = [torch.ones(64, device="cuda") for _ in range(3)]
    calls = []
    with ti.interop.torch_cuda_retirements(limit=2) as q:
        t = q.final_borrow(w, lambda x: x, a, cleanup=lambda: calls.append(1))
        u = q.final_borrow(w, lambda x: x, b, cleanup=lambda: calls.append(2))
        with pytest.raises(ValueError, match="outstanding"):
            q.discard(u, object())
        q.discard(u)
        q.final_borrow(w, lambda x: x, c, cleanup=lambda: calls.append(3))
        assert calls == [2]
        with torch.cuda.stream(w), q.consume(t) as (v,):
            result = v.square()
    assert sorted(calls) == [1, 2, 3] and result.eq(1).all()


@pytest.mark.parametrize("bad", ["fresh", "hole", "external", "missing", "version", "empty", "grad", "mixed"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_ineligible_borrow_rejected_without_transfer(bad):
    torch = _torch()
    w = torch.cuda.Stream()
    x = torch.ones(64, device="cuda")

    def bad_result(v):
        if bad == "fresh":
            return v.clone()
        if bad == "hole":
            return x[1::2]
        if bad == "external":
            return torch.from_dlpack(v)
        if bad == "missing":
            return None
        if bad == "version":
            v.add_(1)
            return v
        if bad == "empty":
            return v[:0]
        if bad == "grad":
            return v.requires_grad_()
        return v, x[1::2]

    with ti.interop.torch_cuda_retirements() as q:
        with pytest.raises((ValueError, RuntimeError)):
            q.final_borrow(w, bad_result, x[::2], cleanup=lambda: pytest.fail("ownership transferred"))
        assert q.pending == 0
        with ti.interop.torch_cuda_access(writes=(x,)):
            x.zero_()


@pytest.mark.parametrize("fault", ["wait", "register", "body", "event", "version", "capture"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_late_consumer_failure_preserves_ownership(monkeypatch, fault):
    torch = _torch()
    w, last = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.ones(128, device="cuda")
    calls = []

    def fail(*_):
        raise LookupError("consumer")

    with ti.interop.torch_cuda_retirements() as q:
        t = q.final_borrow(w, lambda v: (v, v + 1), x, cleanup=lambda: calls.append(True))
        w.synchronize()
        with torch.cuda.stream(last), monkeypatch.context() as patch:
            if fault == "wait":
                patch.setattr(torch.cuda.Stream, "wait_event", fail)
            if fault == "register":
                patch.setattr(torch.Tensor, "record_stream", fail)
            if fault == "event":
                patch.setattr(torch.cuda.Stream, "record_event", fail)
            if fault == "capture":
                patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            if fault == "version":
                x.add_(1)
                last.synchronize()
            with pytest.raises(RuntimeError if fault in ("version", "capture") else LookupError):
                with q.consume(t) as ((v, fresh),):
                    assert fault in ("body", "event")
                    torch.cuda._sleep(1000000)
                    result = v + fresh
                    if fault == "body":
                        fail()
        assert q.pending == 1 and not calls
        if fault == "version":
            q.discard(t)
        elif fault in ("body", "event"):
            with pytest.raises(ValueError, match="outstanding"):
                q.discard(t)
        else:
            with q.consume(t) as ((v, fresh),):
                result = v + fresh
    assert calls == [True]
    if fault != "version":
        assert result.eq(3).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_borrowed_consumer_selected_at_entry_and_device_mismatch_retries(monkeypatch):
    torch = _torch()
    device = ti.interop.torch_cuda_device()
    x = torch.ones(64, device=device)
    worker, last = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    with ti.interop.torch_cuda_retirements() as q, ti.interop.torch_cuda_retirements() as other:
        ticket = q.final_borrow(worker, lambda v: v, x, cleanup=lambda: None)
        with pytest.raises(ValueError, match="outstanding"), other.consume(ticket):
            pytest.fail("ticket belongs to another queue")
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "current_device", lambda: device.index + 1)
            with pytest.raises(RuntimeError, match="current Torch device"), q.consume(ticket):
                pytest.fail("consumer on wrong device")
            with pytest.raises(RuntimeError, match="current Torch device"):
                q.discard(ticket)
        scope = q.consume(ticket)
        with torch.cuda.stream(last), scope as (v,):
            assert torch.cuda.current_stream() == last
            result = v.sum()
    assert result.item() == 64


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_partial_borrowed_batch_keeps_consumer_when_marker_and_drain_fail(monkeypatch):
    torch = _torch()
    worker, last = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.ones(128, device="cuda")
    calls = []

    def fail(stream):
        assert stream == last
        raise LookupError("consumer")

    with ti.interop.torch_cuda_retirements() as q:
        ticket = q.final_borrow(worker, lambda v: v, x, cleanup=lambda: calls.append(1))
        with monkeypatch.context() as patch, torch.cuda.stream(last):
            patch.setattr(torch.cuda.Stream, "record_event", fail)
            with pytest.raises(ArithmeticError) as error, q.consume(ticket) as (v,):
                result = v.sum()
                raise ArithmeticError("partial")
            assert isinstance(error.value.__cause__, LookupError)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "query", lambda stream: False)
            patch.setattr(torch.cuda.Stream, "synchronize", fail)
            with pytest.raises(LookupError, match="consumer"):
                q.drain()
        assert not calls and q.pending == 1
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
            pytest.fail("unknown completion")
        q.drain()
    assert result.item() == 128 and calls == [1]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_external_borrowed_producer_and_consumer_prefixes(monkeypatch):
    torch = _torch()
    device = ti.interop.torch_cuda_device()
    source, submit, worker, last = [torch.cuda.Stream(device=device) for _ in range(4)]
    with torch.cuda.stream(source):
        x = torch.full((256,), 3, device=device)
    # External wrappers do not own the native streams. Keep all owners live.
    writer = torch.cuda.ExternalStream(source.cuda_stream, device=device)
    reader = torch.cuda.ExternalStream(last.cuda_stream, device=device)
    ready = []
    marked = []
    waits = []
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event

    def mark(stream):
        event = record(stream)
        if stream.cuda_stream == worker.cuda_stream:
            ready.append(event)
        if stream.cuda_stream == last.cuda_stream:
            marked.append(event)
        return event

    def edge(stream, event):
        if stream.cuda_stream == last.cuda_stream:
            waits.append(event)
        wait(stream, event)

    def close():
        assert marked[0].query()
        x.zero_()

    with ti.interop.torch_cuda_retirements() as queue:
        with monkeypatch.context() as patch, torch.cuda.stream(submit):
            patch.setattr(torch.cuda.Stream, "record_event", mark)
            patch.setattr(torch.cuda.Stream, "wait_event", edge)
            submit.wait_stream(writer)
            t = queue.final_borrow(worker, lambda v: (v[::2], v.sum()), x, cleanup=close)
            scope = queue.consume(t)
            tail = worker.record_event()
            with torch.cuda.stream(reader), scope as ((part, total),):
                result = part.sum() + total
            assert len(ready) == 2 and waits == [ready[0]] and tail not in waits
            assert len(marked) == 1
    assert result.item() == 1152 and not x.count_nonzero()
