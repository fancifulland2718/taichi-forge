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


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_batch_adoption_preserves_producer_events_and_ticket_order(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_adopt_results"]
    left, right, reader, other = [torch.cuda.Stream() for _ in range(4)]
    a = torch.full((32,), 2.0, device="cuda")
    b = torch.full_like(a, 3)
    marks, waits, addresses = [], [], []
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event

    def mark(stream):
        event = record(stream)
        marks.append(event)
        return event

    def follow(stream, event):
        waits.append((stream, event))
        wait(stream, event)

    def produce(x):
        y = x.square()
        addresses.append(y.data_ptr())
        return y[::2], None, y[:4]

    with ti.interop.torch_cuda_retirements(limit=2) as source, ti.interop.torch_cuda_retirements(limit=2) as dest:
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", mark)
            first = source.final_call(left, produce, a, cleanup=a.zero_)
            early = marks[-1]
            second = source.final_call(right, torch.neg, b, cleanup=b.zero_)
            late = marks[-1]
            marks.clear()
            patch.setattr(torch.cuda.Stream, "wait_event", follow)
            reverse, forward = dest.adopt_results(second, first)
            assert not waits and not marks and dest.pending == 2
            (sibling,) = dest.fork(forward)
            with torch.cuda.stream(reader), dest.consume(reverse, forward) as (v, sections):
                even, missing, head = sections
                assert missing is None and even.stride() == (2,)
                assert even.data_ptr() == head.data_ptr() == addresses[0]
                with pytest.raises(ti.interop.TorchCudaReservedWriteError):
                    ti.interop.torch_cuda_zero(v)
                total = v.sum() + even.sum()
            with torch.cuda.stream(other), dest.consume(sibling) as (sections,):
                torch.cuda._sleep(500000)
                tail = sections[2].sum()
            assert waits == [(reader, late), (reader, early), (other, early)]
    assert all(event.query() for event in marks)
    assert total.item() == -32 and tail.item() == 16
    assert not a.count_nonzero() and not b.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_batch_adoption_pressure_never_spends_a_prefix():
    torch = _torch()
    worker = torch.cuda.Stream()
    xs = [torch.full((8,), float(i), device="cuda") for i in range(4)]
    with ti.interop.torch_cuda_retirements() as source:
        results = [source.final_call(worker, torch.square, x, cleanup=x.zero_) for x in xs]
    with ti.interop.torch_cuda_retirements(limit=3) as dest:
        with pytest.raises(TypeError, match="final result"):
            dest.adopt_results()
        with pytest.raises(ValueError, match="limit"):
            dest.adopt_results(*results)
        with pytest.raises(RuntimeError, match="being joined"):
            dest.adopt_results(results[0], results[0])
        held = dest.adopt_result(results[-1])
        with pytest.raises(RuntimeError, match="full"):
            dest.adopt_results(*results[:3])
        assert dest.pending == 1 and not dest.capacity_waits
        dest.discard(held)
        tickets = dest.adopt_results(*results[:3])
        assert dest.pending == 3
        with dest.consume(*tickets) as values:
            assert [v[0].item() for v in values] == [0, 1, 4]
        for result in results:
            with pytest.raises(RuntimeError, match="already joined"):
                result.join()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_batch_adoption_invalid_last_result_preserves_join_and_retry():
    torch = _torch()
    worker = torch.cuda.Stream()
    a, b = [torch.ones(16, device="cuda") for _ in range(2)]

    def inference(x):
        with torch.inference_mode():
            return x + 3

    with ti.interop.torch_cuda_retirements() as q:
        good = q.final_call(worker, torch.neg, a, cleanup=a.zero_)
        bad = q.final_call(worker, inference, b, cleanup=b.zero_)
        q.drain()
        with pytest.raises(ValueError, match="version counter"):
            q.adopt_results(good, bad)
        assert not q.pending and bad.join().eq(4).all()
        with q.consume(q.adopt_result(good)) as (v,):
            assert v.eq(-1).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_batch_adoption_owns_all_results_during_cleanup_and_rolls_back():
    torch = _torch()
    worker = torch.cuda.Stream()
    xs = [torch.ones(32, device="cuda") for _ in range(3)]
    calls = []

    def fail():
        calls.append(1)
        for result in results:
            with pytest.raises(RuntimeError, match="being joined"):
                result.join()
        raise LookupError("cleanup error")

    with ti.interop.torch_cuda_retirements(limit=3) as q:
        results = tuple(
            q.final_call(worker, torch.neg, x, cleanup=fail if i == 1 else x.zero_) for i, x in enumerate(xs)
        )
        with pytest.raises(LookupError, match="cleanup error"):
            q.adopt_results(*results)
        assert calls == [1]
        tickets = q.adopt_results(*results)
        with q.consume(*tickets) as values:
            total = sum(v.sum() for v in values)
    assert total.item() == -96 and calls == [1] and not q.pending


@pytest.mark.parametrize("batch", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_adoption_releases_every_ticket_on_stream_restore_error(monkeypatch, batch):
    from contextlib import contextmanager

    torch = _torch()
    caller, worker = torch.cuda.Stream(), torch.cuda.Stream()
    stream = torch.cuda.stream

    @contextmanager
    def interrupted(target):
        with stream(target):
            yield
        raise LookupError("restore interrupted")

    xs = [torch.ones(8, device="cuda") for _ in range(2 if batch else 1)]
    with ti.interop.torch_cuda_retirements() as source:
        results = [source.final_call(worker, torch.square, x, cleanup=x.zero_) for x in xs]
    with torch.cuda.stream(caller), ti.interop.torch_cuda_retirements(limit=2) as dest:
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "stream", interrupted)
            with pytest.raises(LookupError, match="restore interrupted"):
                if batch:
                    dest.adopt_results(*results)
                else:
                    dest.adopt_result(results[0])
        assert not dest.pending
        with dest.consume(*dest.adopt_results(*results)) as values:
            assert all(v.eq(1).all() for v in values)


@pytest.mark.parametrize("cleanup_fails", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_failed_adoption_traceback_does_not_keep_retried_outputs(cleanup_fails):
    import gc

    torch = _torch()
    worker = torch.cuda.Stream()
    a, b, blocker = [torch.ones(4096, device="cuda") for _ in range(3)]

    def cleanup():
        if cleanup_fails:
            raise RuntimeError("failed cleanup")

    with ti.interop.torch_cuda_retirements(limit=2) as dest:
        held = dest.final_borrow(worker, lambda x: x, blocker, cleanup=cleanup)
        if cleanup_fails:
            dest.discard(held)
        gc.collect()
        baseline = torch.cuda.memory_allocated()
        with ti.interop.torch_cuda_retirements() as source:
            left = source.final_call(worker, torch.neg, a, cleanup=a.zero_)
            right = source.final_call(worker, torch.neg, b, cleanup=b.zero_)
        with pytest.raises(RuntimeError, match="full|failed cleanup") as diagnostic:
            dest.adopt_results(left, right)
        if not cleanup_fails:
            dest.discard(held)
        dest.discard(*dest.adopt_results(left, right))
        dest.drain()
        gc.collect()
        assert diagnostic.value.__traceback__ is not None
        assert torch.cuda.memory_allocated() == baseline
