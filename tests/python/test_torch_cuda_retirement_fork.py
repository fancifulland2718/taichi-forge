"""A borrowed result retires only after every declared reader."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_forked_readers_order_only_the_worker_and_keep_one_owner(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_fork"]
    worker, left, right = [torch.cuda.Stream() for _ in range(3)]
    source = ti.ndarray(ti.i32, 4096)
    base = ti.interop.torch_cuda_view(source)
    base.fill_(2)
    marks, waits, calls = [], [], []
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event

    def mark(stream):
        event = record(stream)
        if stream in (worker, left, right):
            marks.append(event)
        return event

    def edge(stream, event):
        if stream in (left, right):
            waits.append(event)
        wait(stream, event)

    def operation(x):
        calls.append("worker")
        return x[1::2], None, x.sum()

    def close():
        assert all(e.query() for e in marks)
        base.fill_(7)
        calls.append("close")

    with ti.interop.torch_cuda_retirements(limit=1) as q:
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", mark)
            patch.setattr(torch.cuda.Stream, "wait_event", edge)
            first = q.final_borrow(worker, operation, source, cleanup=close)
            (second,) = q.fork(first)
            with torch.cuda.stream(left), q.consume(first) as ((v, missing, total),):
                assert missing is None and v.data_ptr() == base[1:].data_ptr()
                a = v.sum() + total
            left.synchronize()
            assert q.pending == 1 and q.collect() == 0
            with pytest.raises(RuntimeError, match="full"):
                q.final_call(worker, torch.clone, torch.ones_like(base), cleanup=lambda: None)
            with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(base,)):
                pytest.fail("an independent reader remains")
            with pytest.raises(ValueError, match="outstanding"):
                q.fork(first)
            (third,) = q.fork(second)
            with torch.cuda.stream(right), q.consume(third, second) as (x, y):
                torch.cuda._sleep(1000000)
                b = x[0].sum() + y[2]
            assert len(marks) == 3 and waits == [marks[0], marks[0]]
            assert calls == ["worker"] and q.pending == 1
    assert a.item() == b.item() == 12288 and base.eq(7).all()
    assert calls == ["worker", "close"]


@pytest.mark.parametrize("cancel", ["first", "last", "all", "exit"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fork_discard_never_loses_submitted_readers(monkeypatch, cancel):
    torch = _torch()
    worker, reader = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.ones(128, device="cuda")
    calls, events = [], []
    record = torch.cuda.Stream.record_event

    def mark(stream):
        event = record(stream)
        if stream in (worker, reader):
            events.append(event)
        return event

    with ti.interop.torch_cuda_retirements() as q, monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Stream, "record_event", mark)
        t = q.final_borrow(worker, lambda v: v, x, cleanup=lambda: calls.append(True))
        (u,) = q.fork(t)
        if cancel == "all":
            q.discard(t, u)
        else:
            if cancel == "first":
                q.discard(u)
            with torch.cuda.stream(reader), q.consume(t) as (v,):
                result = v.sum()
            if cancel == "last":
                q.discard(u)
            if cancel == "exit":
                with pytest.raises(RuntimeError, match="discard"):
                    q.drain()
                assert not calls
        target = events[-1]
        query = torch.cuda.Event.query
        patch.setattr(torch.cuda.Event, "query", lambda e: False if e is target else query(e))
        assert not q.collect() and not calls
    assert calls == [True]
    if cancel != "all":
        assert result.item() == 128


@pytest.mark.parametrize("failed", ["first", "second", "same"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fork_consumer_failure_keeps_other_stream_and_retry(monkeypatch, failed):
    torch = _torch()
    w, a, b = [torch.cuda.Stream() for _ in range(3)]
    x = torch.ones(128, device="cuda")
    calls = []
    if failed == "same":
        b = a

    def fail(*_):
        raise LookupError("marker")

    with ti.interop.torch_cuda_retirements() as q:
        t = q.final_borrow(w, lambda v: v, x, cleanup=lambda: calls.append(True))
        (u,) = q.fork(t)
        with monkeypatch.context() as patch, pytest.raises(LookupError):
            patch.setattr(torch.cuda.Stream, "wait_event", fail)
            with torch.cuda.stream(a), q.consume(t):
                pytest.fail("failed entry spent a ticket")
        victim = b if failed == "second" else a
        for i, (ticket, stream) in enumerate(((t, a), (u, b))):
            if i == int(failed == "second"):
                with monkeypatch.context() as patch, pytest.raises(ArithmeticError) as exc:
                    patch.setattr(torch.cuda.Stream, "record_event", fail)
                    with torch.cuda.stream(stream), q.consume(ticket) as (v,):
                        result = v.sum()
                        raise ArithmeticError("body")
                assert isinstance(exc.value.__cause__, LookupError)
            else:
                with torch.cuda.stream(stream), q.consume(ticket) as (v,):
                    other = v.sum()
        with monkeypatch.context() as patch:
            query = torch.cuda.Stream.query
            patch.setattr(torch.cuda.Stream, "query", lambda s: False if s == victim else query(s))
            if failed == "same":
                a.synchronize()
                assert q.collect() == 1
            else:
                patch.setattr(torch.cuda.Stream, "synchronize", fail)
                with pytest.raises(LookupError):
                    q.drain()
                assert not calls and q.pending == 1
                with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
                    pytest.fail("unconfirmed reader")
    assert calls == [True] and result.item() == other.item() == 128


@pytest.mark.parametrize("which", [0, 1])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fork_bad_batch_and_version_conflict_are_recoverable(which):
    torch = _torch()
    w = torch.cuda.Stream()
    x, y = torch.ones(32, device="cuda"), torch.ones(64, device="cuda")
    calls = []
    with ti.interop.torch_cuda_retirements() as q:
        t = q.final_borrow(w, lambda v: (v, v + 1), x, cleanup=lambda: calls.append(1))
        u = q.final_borrow(w, lambda v: v, y, cleanup=lambda: calls.append(2))
        with pytest.raises(ValueError, match="outstanding"):
            q.fork(u, object())
        with pytest.raises(ValueError, match="Duplicate"):
            q.fork(u, u)
        v, z = q.fork(t, u)
        with q.consume(t) as (pair,):
            pair[which].add_(1)  # Deliberate read-only contract violation.
        with pytest.raises(RuntimeError, match="version"), q.consume(z, v):
            pytest.fail("changed value")
        q.discard(v, u)
        with q.consume(z) as (value,):
            result = value.sum()
        q.drain()
    assert result.item() == 64 and sorted(calls) == [1, 2]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fork_protects_fresh_results_against_checked_forge_writes():
    torch = _torch()

    @ti.kernel
    def overwrite(v: ti.types.ndarray(ti.i32, 1)):
        for i in v:
            v[i] = 9

    x = torch.full((32,), 3, device="cuda", dtype=torch.int32)
    worker, reader = torch.cuda.Stream(), torch.cuda.Stream()
    with ti.interop.torch_cuda_retirements() as q:
        t = q.final_borrow(worker, lambda v: (v[::2], v + 1), x, cleanup=lambda: None)
        (u,) = q.fork(t)
        with q.consume(t) as ((_, companion),):
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.launch_torch_batch([(overwrite, (companion,))])
            before = companion.sum()
        with torch.cuda.stream(reader), q.consume(u) as ((_, companion),):
            after = companion.sum()
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(companion,)):
            pytest.fail("consumer completion is unconfirmed")
        q.drain()
        # Probe guard removal only. Production consumers must not escape views.
        ti.interop.launch_torch_batch([(overwrite, (companion,))])
    assert before.item() == after.item() == 128 and companion.eq(9).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fork_reservation_failure_does_not_publish_partial_batch(monkeypatch):
    from taichi_forge.interop import _torch_cuda

    torch = _torch()
    x, y = torch.ones(64, device="cuda"), torch.ones(32, device="cuda")
    worker = torch.cuda.Stream()
    seen = []
    original = _torch_cuda._DeferredRead._pin

    def pin(loan, value):
        if seen:
            raise LookupError("pin")
        seen.append(value)
        return original(loan, value)

    with ti.interop.torch_cuda_retirements() as q:
        a, b = [q.final_borrow(worker, lambda v: (v, v + 1), src, cleanup=lambda: None) for src in (x, y)]
        with monkeypatch.context() as patch, pytest.raises(LookupError, match="pin"):
            patch.setattr(_torch_cuda._DeferredRead, "_pin", pin)
            q.fork(a, b)
        with ti.interop.torch_cuda_access(writes=tuple(seen)):
            pass
        q.discard(a, b)
        q.drain()
        assert not q.pending
