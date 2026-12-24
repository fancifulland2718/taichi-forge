"""Recorded commands need their own submission and completion boundary."""

from weakref import ref

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_prepared_call_orders_only_preparation_then_joins_real_submission(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_prepared_call"]
    worker, prep, execute, sink = [torch.cuda.Stream() for _ in range(4)]
    x = torch.full((128,), 3, device="cuda")
    y = torch.ones_like(x)
    records, waits, closed, owners = [], [], [], []
    mark, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event

    def record(stream):
        event = mark(stream)
        if stream in (prep, execute):
            records.append(event)
        return event

    def follow(stream, event):
        if stream in (execute, sink):
            waits.append(event)
        wait(stream, event)

    def build(other, pair):
        part, peak = pair
        assert part.data_ptr() == x[1:].data_ptr() and part.stride() == (2,)
        dst = torch.empty_like(part)
        dst.copy_(other)

        def launch():
            assert torch.cuda.current_stream() == execute
            torch.cuda._sleep(500000)
            dst.add_(part).add_(peak)
            return dst, None

        owners.append(ref(launch))
        return launch

    def release():
        assert records[2].query()
        x.zero_()
        closed.append("x")

    with ti.interop.torch_cuda_retirements(limit=2) as q, monkeypatch.context() as patch:
        a = q.final_borrow(worker, lambda v: (v[1::2], v.max()), x, cleanup=release)
        b = q.final_borrow(worker, lambda v: v[:64], y, cleanup=lambda: closed.append("y"))
        patch.setattr(torch.cuda.Stream, "record_event", record)
        patch.setattr(torch.cuda.Stream, "wait_event", follow)
        with q.readers(b, a) as readers, readers.on(prep):
            command = readers.prepare(None, build)
        prep.synchronize()
        assert len(records) == 2 and q.collect() == 0 and q.pending == 2
        with pytest.raises(RuntimeError, match="full"):
            q.defer(lambda: None)
        with pytest.raises(RuntimeError, match="reserved"):
            ti.interop.torch_cuda_zero(y)
        with pytest.raises(ValueError, match="outstanding"):
            q.fork(command)
        with torch.cuda.stream(execute):
            result = q.submit(command)
        assert waits == [records[0]] and owners[0]() is not None
        with pytest.raises(ValueError, match="prepared"):
            q.submit(command)
        with pytest.raises(ValueError, match="outstanding"):
            q.discard(command)
        q.drain()
        assert owners[0]() is None and closed == ["x", "y"]
        with torch.cuda.stream(sink):
            output, missing = result.join()
            assert missing is None and output.eq(7).all()
        assert waits == [records[0], records[2]]


@pytest.mark.parametrize("cancel", ["one", "all", "exit"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_multiple_prepared_calls_share_a_slot_and_keep_sibling_tail(cancel):
    torch = _torch()
    x = torch.ones(128, device="cuda")
    w, r, side = [torch.cuda.Stream() for _ in range(3)]
    closed, runs, marks = [], [], []

    def build(v):
        marks.append(r.record_event())

        def execute():
            runs.append(1)
            result = v.sum()
            marks.append(torch.cuda.current_stream().record_event())
            return result

        return execute

    def close():
        assert all(e.query() for e in marks)
        closed.append(1)

    with ti.interop.torch_cuda_retirements(limit=1) as q:
        t = q.final_borrow(w, lambda v: v, x, cleanup=close)
        (u,) = q.fork(t)
        with q.readers(t) as readers:
            a = readers.prepare(r, build)
            b = readers.prepare(r, build)
        with pytest.raises(ValueError, match="Duplicate"):
            q.discard(a, a)
        with pytest.raises(RuntimeError, match="discard"):
            q.drain()
        if cancel == "one":
            result = q.submit(b, stream=side)
            assert not q.collect()
            q.discard(a, u)
        elif cancel == "all":
            q.discard(u, b, a)
        assert not closed
    assert closed == [1] and q.pending == 0
    if cancel == "one":
        assert result.join().item() == 128 and runs == [1]
    else:
        assert not runs
    with pytest.raises(ValueError, match="prepared"):
        q.submit(a)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_prepared_call_entry_retry_and_changed_input(monkeypatch):
    torch = _torch()
    w, r = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.ones(64, device="cuda")
    runs = []

    def fail(*_):
        raise LookupError("wait")

    with ti.interop.torch_cuda_retirements() as q, ti.interop.torch_cuda_retirements() as other:
        t = q.final_borrow(w, lambda v: v, x, cleanup=lambda: None)
        with q.readers(t) as readers:
            with pytest.raises(TypeError, match="callable"):
                readers.prepare(w, lambda v: v)
            a = readers.prepare(w, lambda v: lambda: v.sum())
            b = readers.prepare(w, lambda v: lambda: runs.append(1))
        with pytest.raises(ValueError, match="prepared"):
            other.submit(a)
        with pytest.raises(TypeError, match="CUDA stream"):
            q.submit(a, stream=object())
        with monkeypatch.context() as patch, pytest.raises(LookupError):
            patch.setattr(torch.cuda.Stream, "wait_event", fail)
            q.submit(a, stream=r)
        with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="capture"):
            patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: torch.cuda.current_stream() == r)
            q.submit(a, stream=r)
        result = q.submit(a, stream=w)
        assert result.join().item() == 64
        x.add_(1)  # Deliberate out-of-contract mutation between phases.
        with pytest.raises(RuntimeError, match="version"):
            q.submit(b)
        q.discard(b)
        assert not runs


@pytest.mark.parametrize("stage", ["prepare", "submit"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_command_survives_marker_and_drain_failure(monkeypatch, stage):
    torch = _torch()
    w, p, r = [torch.cuda.Stream() for _ in range(3)]
    x = torch.ones(64, device="cuda")
    owners, closed = [], []

    def fail(*_):
        raise LookupError("marker")

    def build(v):
        def launch():
            v.sum()
            raise ArithmeticError("partial")

        owners.append(ref(launch))
        return launch

    with ti.interop.torch_cuda_retirements() as q:
        t = q.final_borrow(w, lambda v: v, x, cleanup=lambda: closed.append(1))
        with q.readers(t) as readers:
            if stage == "prepare":
                with monkeypatch.context() as patch, pytest.raises(LookupError):
                    patch.setattr(torch.cuda.Stream, "record_event", fail)
                    readers.prepare(p, build)
            else:
                command = readers.prepare(p, build)
        if stage == "submit":
            with monkeypatch.context() as patch, pytest.raises(ArithmeticError) as error:
                patch.setattr(torch.cuda.Stream, "record_event", fail)
                q.submit(command, stream=r)
            assert isinstance(error.value.__cause__, LookupError)
            with pytest.raises(ValueError, match="prepared"):
                q.submit(command)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "query", lambda s: False)
            patch.setattr(torch.cuda.Stream, "synchronize", fail)
            with pytest.raises(LookupError):
                q.drain()
            assert not closed and owners[0]() is not None
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(x)
    assert closed == [1]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_prepared_result_cannot_export_worker_or_input_storage():
    torch = _torch()
    w = torch.cuda.Stream()
    x = torch.ones(128, device="cuda")
    with ti.interop.torch_cuda_retirements() as q:
        t = q.final_borrow(w, lambda v: (v[:16], v + 1), x, cleanup=lambda: None)
        with q.readers(t) as readers:
            a = readers.prepare(w, lambda pair: lambda: pair[1][:8])
            b = readers.prepare(w, lambda pair: lambda: x[64:])
        for token in (a, b):
            with pytest.raises(ValueError, match="fresh"):
                q.submit(token)
            with pytest.raises(ValueError, match="prepared"):
                q.submit(token)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_prepared_command_cannot_mutate_loan_and_publish():
    torch = _torch()
    w = torch.cuda.Stream()
    x = torch.ones(128, device="cuda")
    with ti.interop.torch_cuda_retirements() as q:
        t = q.final_borrow(w, lambda v: v, x, cleanup=lambda: None)
        with q.readers(t) as readers:
            token = readers.prepare(w, lambda v: lambda: v.add_(1).sum())
        with pytest.raises(RuntimeError, match="version"):
            q.submit(token)
        with pytest.raises(ValueError, match="prepared"):
            q.submit(token)
