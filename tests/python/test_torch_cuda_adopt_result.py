"""Fresh CUDA results can become independent read-only publications."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_adopt_reuses_the_producer_event_and_protects_all_views(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_adopt_result"]
    worker, first, last = [torch.cuda.Stream() for _ in range(3)]
    native = ti.ndarray(ti.f32, 64)
    x = ti.interop.torch_cuda_view(native)
    x.fill_(3)
    marks, waits, addresses = [], [], []
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event

    def mark(stream):
        event = record(stream)
        marks.append((stream, event))
        return event

    def follow(stream, event):
        waits.append((stream, event))
        wait(stream, event)

    def produce(v):
        torch.cuda._sleep(500000)
        y = v + 1
        addresses.append(y.data_ptr())
        return y[1::2], None, y[:4], y[:0]

    with ti.interop.torch_cuda_retirements(limit=1) as q:
        monkeypatch.setattr(torch.cuda.Stream, "record_event", mark)
        monkeypatch.setattr(torch.cuda.Stream, "wait_event", follow)
        result = q.final_call(worker, produce, native, cleanup=x.zero_)
        producer, ready = marks[-1]
        assert producer == worker
        marks.clear()
        waits.clear()
        ticket = q.adopt_result(result)
        (other,) = q.fork(ticket)
        assert not marks and not waits and q.pending == 1 and ready.query()
        with pytest.raises(RuntimeError, match="adopted"):
            result.join()
        with pytest.raises(RuntimeError, match="adopted"):
            q.adopt_result(result)
        with torch.cuda.stream(first), q.consume(ticket) as (pair,):
            view, missing, head, empty = pair
            assert missing is None and not empty.numel()
            assert head.data_ptr() == addresses[0] and view.stride() == (2,)
            assert view.data_ptr() == addresses[0] + view.element_size()
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(head)
            torch.cuda._sleep(1000000)
            total = view.sum()
        assert q.collect() == 0
        with torch.cuda.stream(last), q.consume(other) as (pair,):
            second = pair[2].sum()
        assert waits == [(first, ready), (last, ready)]
        assert [s for s, _ in marks] == [first, last]
    assert all(event.query() for _, event in marks)
    assert total.item() == 128 and second.item() == 16 and not x.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_adopt_retries_after_capacity_capture_and_cleanup_failure(monkeypatch):
    torch = _torch()
    worker = torch.cuda.Stream()
    x = torch.ones(32, device="cuda")
    y = torch.ones_like(x)
    calls = []

    def fail():
        calls.append(1)
        with pytest.raises(RuntimeError, match="being joined"):
            result.join()
        raise LookupError("cleanup")

    with ti.interop.torch_cuda_retirements() as source:
        result = source.final_call(worker, lambda v: v + 2, x, cleanup=x.zero_)
    with pytest.raises(RuntimeError, match="closed"):
        source.adopt_result(result)
    with ti.interop.torch_cuda_retirements(limit=1) as q:
        old = q.final_borrow(worker, lambda v: v, y, cleanup=fail)
        with pytest.raises(TypeError, match="final result"):
            q.adopt_result(old)
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            with pytest.raises(RuntimeError, match="capture"):
                q.adopt_result(result)
        with pytest.raises(RuntimeError, match="full"):
            q.adopt_result(result)
        q.discard(old)
        with pytest.raises(LookupError, match="cleanup"):
            q.adopt_result(result)
        assert q.pending == 0 and calls == [1]
        ticket = q.adopt_result(result)
        with q.consume(ticket) as (v,):
            answer = v.sum()
    assert answer.item() == 96 and calls == [1]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_adopt_is_strict_and_join_remains_available():
    torch = _torch()
    worker = torch.cuda.Stream()
    x = torch.ones(16, device="cuda")

    def inference(v):
        with torch.inference_mode():
            return v + 2

    with ti.interop.torch_cuda_retirements() as q:
        result = q.final_call(worker, inference, x, cleanup=x.zero_)
        with pytest.raises(ValueError, match="version counter"):
            q.adopt_result(result)
        assert result.join().sum().item() == 48
        with pytest.raises(RuntimeError, match="already joined"):
            q.adopt_result(result)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_adopt_submitted_output_survives_input_and_failed_sibling():
    torch = _torch()
    worker, reader, other = [torch.cuda.Stream() for _ in range(3)]
    x = torch.ones(32, device="cuda")
    closed = []
    marks = []

    def release():
        x.zero_()
        closed.append(1)

    def partial(v):
        with pytest.raises(RuntimeError, match="reserved"):
            ti.interop.torch_cuda_zero(v)
        torch.cuda._sleep(500000)
        marks.append((v.sum(), reader.record_event()))
        raise LookupError("failed after launch")

    with ti.interop.torch_cuda_retirements(limit=1, command_limit=1) as q:
        original = q.final_borrow(worker, lambda v: v, x, cleanup=release)
        result = q.submit_read(reader, lambda v: v.square() + 2, original)
        first = q.adopt_result(result)
        assert closed == [1] and not q.pending_commands
        (second,) = q.fork(first)
        (third,) = q.fork(first)
        with pytest.raises(LookupError, match="after launch"):
            q.submit_read(reader, partial, first)
        with pytest.raises(ValueError, match="outstanding"):
            q.discard(first)
        q.discard(second)
        with q.readers(third) as reads:
            token = reads.defer_call(lambda v: v + 1)
        final = q.submit(token, stream=other)
        # Exit cancels only the unsubmitted reader, retaining production.
        q.adopt_result(final)
    assert marks[0][1].query() and marks[0][0].item() == 96
    assert not q.pending and not q.pending_commands and not x.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_adopt_detects_illegal_version_change_before_next_reader():
    torch = _torch()
    worker = torch.cuda.Stream()
    x = torch.ones(32, device="cuda")
    with ti.interop.torch_cuda_retirements() as q:
        ticket = q.adopt_result(q.final_call(worker, lambda v: v + 2, x, cleanup=x.zero_))
        (other,) = q.fork(ticket)
        with q.consume(ticket) as (view,):
            view.add_(1)
        with pytest.raises(RuntimeError, match="changed version"):
            with q.consume(other):
                pytest.fail("mutated output exposed")
        q.discard(other)
