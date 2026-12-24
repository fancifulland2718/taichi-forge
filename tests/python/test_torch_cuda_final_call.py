"""Device results can leave the last worker independently of host cleanup."""

import gc
import weakref
from threading import Thread

import pytest

import taichi_forge as ti
from taichi_forge.lang import impl
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_final_call_reuses_exact_prefix_and_keeps_inputs_until_collection(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_final_call"]
    producer, worker, reader = (torch.cuda.Stream() for _ in range(3))
    src = ti.ndarray(ti.i32, 256)
    ti.interop.torch_cuda_view(src).fill_(3)
    record = torch.cuda.Stream.record_event
    wait = torch.cuda.Stream.wait_event
    markers, orders, released = [], [], []

    def mark(stream):
        event = record(stream)
        if stream == worker:
            markers.append(event)
        return event

    def edge(stream, event):
        if stream == reader:
            orders.append(event)
        wait(stream, event)

    def compute(x, y):
        assert torch.cuda.current_stream() == worker
        assert y.stride() == (2,)
        torch.cuda._sleep(1000000)
        z = x + y
        return z[::2], None, z[1::2], z.sum()

    with ti.interop.torch_cuda_retirements() as queue:
        with torch.cuda.stream(producer), monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", mark)
            data = torch.full((512,), 5, device="cuda", dtype=torch.int32)
            ticket = queue.final_call(worker, compute, src, data[1::2], cleanup=lambda: released.append(1))
        assert len(markers) == 1
        tail = worker.record_event()
        with torch.cuda.stream(reader), monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", edge)
            patch.setattr(torch.cuda.Event, "synchronize", lambda *_: pytest.fail("host wait"))
            patch.setattr(torch.cuda.Stream, "synchronize", lambda *_: pytest.fail("worker wait"))
            left, missing, right, total = ticket.join()
            check = left + right
        assert orders == markers and tail not in orders
        assert missing is None and queue.pending == 1 and not released
        with pytest.raises(RuntimeError, match="already joined"):
            ticket.join()
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(src,)):
            pytest.fail("joining a result released a loan")
        reader.synchronize()
        assert check.eq(16).all() and total.item() == 2048
    assert released == [1]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_final_call_survives_reuse_reverse_join_and_cleanup_failure():
    torch = _torch()
    worker = torch.cuda.Stream()
    bank = torch.arange(64, device="cuda", dtype=torch.float32)
    expected = bank.square()
    calls = []

    def fail():
        calls.append(True)
        raise LookupError("partial cleanup")

    with ti.interop.torch_cuda_retirements(limit=1) as queue:
        a = queue.final_call(worker, torch.square, bank, cleanup=lambda: bank.zero_())
        b = queue.final_call(worker, torch.square, expected, cleanup=fail)
        assert queue.pending == 1
        with pytest.raises(LookupError, match="partial cleanup"):
            queue.drain()
        assert not queue.pending
    del queue
    gc.collect()
    torch.testing.assert_close(b.join(), expected.square())
    torch.testing.assert_close(a.join(), expected)
    assert not bank.count_nonzero() and calls == [True]


@pytest.mark.parametrize("bad", ["alias", "empty", "foreign", "unset", "grad", "error", "rebind"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_final_call_rejects_result_before_ownership_transfer(bad):
    torch = _torch()
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    worker = torch.cuda.Stream()
    released = []

    def operation(value):
        fresh = value.square()
        if bad == "alias":
            return fresh, value[4:]
        if bad == "empty":
            return value[:0]
        if bad == "foreign":
            return torch.from_dlpack(fresh)
        if bad == "unset":
            return None, None
        if bad == "grad":
            return fresh.requires_grad_()
        if bad == "rebind":
            value.set_(fresh)
            return x
        raise ValueError("operation")

    with ti.interop.torch_cuda_retirements() as queue:
        with pytest.raises(ValueError):
            queue.final_call(worker, operation, x, cleanup=lambda: released.append(1))
        assert not queue.pending and not released
        with ti.interop.torch_cuda_access(writes=(x,)):
            x.fill_(3)
        retry = queue.final_call(worker, torch.clone, x, cleanup=lambda: released.append(2))
    assert retry.join().eq(3).all() and released == [2]


@pytest.mark.parametrize("failure", ["wait", "record"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_final_join_retry_never_reexecutes_or_consumes_siblings(monkeypatch, failure):
    torch = _torch()
    worker = torch.cuda.Stream()
    x = torch.ones(64, device="cuda")
    attempts, calls = [], []
    record = torch.Tensor.record_stream

    def fail_wait(*_):
        raise LookupError("handoff")

    def fail_record(value, stream):
        attempts.append(stream)
        if len(attempts) == 2:
            raise LookupError("handoff")
        record(value, stream)

    def operation(value):
        calls.append(True)
        return value + 1, value + 2

    with ti.interop.torch_cuda_retirements() as queue:
        ticket = queue.final_call(worker, operation, x, cleanup=lambda: calls.append(False))
        with monkeypatch.context() as patch, pytest.raises(LookupError, match="handoff"):
            if failure == "wait":
                patch.setattr(torch.cuda.Stream, "wait_event", fail_wait)
            else:
                patch.setattr(torch.Tensor, "record_stream", fail_record)
            ticket.join()
        assert queue.pending == 1 and calls == [True]
    with torch.cuda.stream(worker):
        left, right = ticket.join()
    assert calls == [True, False] and left.eq(2).all() and right.eq(3).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_final_call_no_owner_retained_by_result_and_thread_check():
    torch = _torch()
    worker = torch.cuda.Stream()
    x = torch.ones(32, device="cuda")
    storage = weakref.ref(x.untyped_storage())
    errors = []

    def other_thread():
        with pytest.raises(RuntimeError, match="thread") as failure:
            ticket.join()
        errors.append(failure.type)

    with ti.interop.torch_cuda_retirements() as queue:
        ticket = queue.final_call(worker, torch.square, x, cleanup=lambda: None)
        del x
        gc.collect()
        assert storage() is not None
    assert storage() is None
    thread = Thread(target=other_thread)
    thread.start()
    thread.join()
    assert errors == [RuntimeError] and ticket.join().eq(1).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_final_call_discard_and_release_after_join():
    torch = _torch()
    worker, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    inputs = [torch.full((16384,), i, device="cuda", dtype=torch.int32) for i in range(8)]
    sums, closed = [], []

    def calculate(value):
        torch.cuda._sleep(500000)
        return value + 1

    with ti.interop.torch_cuda_retirements(limit=2) as queue:
        for i, x in enumerate(inputs):
            ticket = queue.final_call(worker, calculate, x, cleanup=lambda i=i: closed.append(i))
            if i % 2:
                with torch.cuda.stream(consumer):
                    result = ticket.join()
                    torch.cuda._sleep(2000000)
                    sums.append(result.sum())
                    del result
            del ticket
            # Pressure the allocation stream after dropping every wrapper.
            with torch.cuda.stream(worker):
                for _ in range(4):
                    torch.empty_like(x).fill_(-1)
    consumer.synchronize()
    assert sorted(closed) == list(range(8))
    assert [s.item() for s in sums] == [i * 16384 for i in (2, 4, 6, 8)]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_final_call_join_checks_capture_generation_and_reentry(monkeypatch):
    torch = _torch()
    worker = torch.cuda.Stream()
    x = torch.ones(8, device="cuda")
    with ti.interop.torch_cuda_retirements() as queue:
        ticket = queue.final_call(worker, torch.square, x, cleanup=lambda: None)
    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="capture"):
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        ticket.join()
    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="runtime"):
        patch.setattr(impl, "runtime_generation", lambda: -1)
        ticket.join()

    record = torch.Tensor.record_stream
    attempts = []

    def reenter(value, stream):
        with pytest.raises(RuntimeError, match="being joined"):
            ticket.join()
        attempts.append(stream)
        record(value, stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", reenter)
    assert ticket.join().eq(1).all()
    assert attempts == [torch.cuda.current_stream()]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_final_call_missing_event_and_failed_drain_do_not_publish(monkeypatch):
    torch = _torch()
    worker = torch.cuda.Stream()
    record = torch.cuda.Stream.record_event
    closed = []
    x = torch.ones(64, device="cuda")

    def fail_marker(stream):
        if stream == worker:
            raise LookupError("marker")
        return record(stream)

    def fail_wait(stream):
        assert stream == worker
        raise RuntimeError("cannot drain")

    with ti.interop.torch_cuda_retirements(limit=1) as queue:
        with monkeypatch.context() as patch, pytest.raises(LookupError, match="marker") as error:
            patch.setattr(torch.cuda.Stream, "record_event", fail_marker)
            patch.setattr(torch.cuda.Stream, "synchronize", fail_wait)
            queue.final_call(worker, torch.square, x, cleanup=lambda: closed.append(1))
        assert isinstance(error.value.__cause__, RuntimeError) and queue.pending == 1
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
            pytest.fail("the failed operation still has an outstanding read")
        queue.drain()
        assert not queue.pending and not closed
        with ti.interop.torch_cuda_access(writes=(x,)):
            x.fill_(3)
        ticket = queue.final_call(worker, torch.square, x, cleanup=lambda: closed.append(2))
    assert ticket.join().eq(9).all() and closed == [2]
