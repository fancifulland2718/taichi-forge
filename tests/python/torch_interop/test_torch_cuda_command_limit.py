"""Backpressure for individual calls sharing one or more publications."""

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
def test_command_limit_counts_builders_and_rejects_before_preparation():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_command_limit"]
    for limit in (0, -1, False, 1.5):
        with pytest.raises(ValueError, match="Command limit"), ti.interop.torch_cuda_retirements(command_limit=limit):
            pass
    x = torch.ones(32, device="cuda")
    w = torch.cuda.Stream()
    runs = []

    def nested(v):
        assert q.pending_commands == 1
        with pytest.raises(RuntimeError, match="Command limit"):
            readers.defer_call(torch.sum)
        return lambda: v.sum()

    with ti.interop.torch_cuda_retirements(limit=1, command_limit=1) as q:
        t = q.final_borrow(w, lambda a: a, x, cleanup=x.zero_)
        with q.readers(t) as readers:
            with pytest.raises(TypeError, match="callable"):
                readers.prepare(w, lambda v: None)
            assert q.pending_commands == 0
            token = readers.prepare(w, nested)
            with pytest.raises(RuntimeError, match="Command limit"):
                readers.prepare(w, lambda v: runs.append(v))
            direct = readers.call(w, torch.sum)
            assert q.pending_commands == 1 and q.command_waits == 0
        first = q.submit(token, stream=w)
    assert not runs and q.pending_commands == 0
    assert direct.join().item() == first.join().item() == 32


@pytest.mark.parametrize("finish", ["submit", "discard", "partial", "marker"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_command_pressure_waits_for_one_use_without_releasing_input(monkeypatch, finish):
    torch = _torch()
    x = torch.ones(64, device="cuda")
    w, p, r = [torch.cuda.Stream() for _ in range(3)]
    refs, closed = [], []

    def build(v):
        temp = v * 2

        def invoke():
            result = temp + v
            if finish == "partial":
                raise ArithmeticError("partial")
            return result

        refs.append(ref(invoke))
        return invoke

    def fail(*args):
        raise LookupError("marker")

    with ti.interop.torch_cuda_retirements(limit=1, command_limit=1) as q:
        t = q.final_borrow(w, lambda a: a, x, cleanup=lambda: closed.append(1))
        (tail,) = q.fork(t)
        with q.readers(t) as readers:
            token = readers.prepare(p, build)
        if finish == "discard":
            q.discard(token)
        elif finish == "partial":
            with pytest.raises(ArithmeticError):
                q.submit(token, stream=r)
        elif finish == "marker":
            with monkeypatch.context() as patch, pytest.raises(LookupError):
                patch.setattr(torch.cuda.Stream, "record_event", fail)
                q.submit(token, stream=r)
        else:
            result = q.submit(token, stream=r)
        marker = torch.cuda.Stream if finish == "marker" else torch.cuda.Event
        with q.readers(tail) as readers, monkeypatch.context() as patch:
            sync = marker.synchronize
            patch.setattr(marker, "query", lambda self: False)
            patch.setattr(marker, "synchronize", fail)
            with pytest.raises(LookupError):
                readers.defer_call(torch.sum)
            assert q.command_waits == 1 and q.pending_commands == 1 and refs[0]() is not None
            patch.setattr(marker, "synchronize", sync)
            last = readers.defer_call(torch.sum)
            assert q.command_waits == 2 and refs[0]() is None
            assert q.pending == q.pending_commands == 1 and not closed
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(x)
        q.discard(last)
        assert q.pending_commands == 0 and q.capacity_waits == 0 and not closed
    assert closed == [1]
    if finish == "submit":
        assert result.join().eq(3).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_command_pressure_polls_across_owners_and_counts_multi_input_once():
    torch = _torch()
    x, y = [torch.ones(32, device="cuda") for _ in range(2)]
    w = torch.cuda.Stream()
    with ti.interop.torch_cuda_retirements(limit=2, command_limit=2) as q:
        a = q.final_borrow(w, lambda t: t, x, cleanup=x.zero_)
        b = q.final_borrow(w, lambda t: t, y, cleanup=y.zero_)
        c, d = q.fork(a, b)
        with q.readers(a, b) as readers:
            pair = readers.defer_call(torch.add)
        with q.readers(d) as readers:
            token = readers.defer_call(torch.sum)
        assert q.pending_commands == 2
        first = q.submit(token, stream=w)
        w.synchronize()
        with q.readers(c) as readers:
            other = readers.defer_call(torch.sum)
            assert q.pending_commands == 2 and q.command_waits == 0
        q.discard(other)
        last = q.submit(pair, stream=w)
    assert q.pending_commands == q.pending == 0
    assert first.join().item() == 32 and last.join().eq(2).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_command_pressure_follows_actual_submission_order(monkeypatch):
    torch = _torch()
    x, y = [torch.ones(32, device="cuda") for _ in range(2)]
    w, r = torch.cuda.Stream(), torch.cuda.Stream()
    marks, waited = [], []
    record = torch.cuda.Stream.record_event
    sync = torch.cuda.Event.synchronize

    def track(stream):
        event = record(stream)
        if stream == r:
            marks.append(event)
        return event

    def observe(event):
        waited.append(event)
        sync(event)

    with ti.interop.torch_cuda_retirements(limit=2, command_limit=2) as q:
        a = q.final_borrow(w, lambda v: v, x, cleanup=x.zero_)
        b = q.final_borrow(w, lambda v: v, y, cleanup=y.zero_)
        (tail,) = q.fork(a)
        with q.readers(a) as readers:
            second = readers.prepare(w, lambda v: lambda: v.sum())
        with q.readers(b) as readers:
            first = readers.defer_call(torch.sum)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", track)
            left = q.submit(first, stream=r)
            right = q.submit(second, stream=r)
            patch.setattr(torch.cuda.Event, "query", lambda event: False)
            patch.setattr(torch.cuda.Event, "synchronize", observe)
            with q.readers(tail) as readers:
                extra = readers.defer_call(torch.sum)
            assert len(marks) == 2 and waited == marks[:1]
        q.discard(extra)
        assert q.command_waits == 1
    assert left.join().item() == right.join().item() == 32


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_prepared_call_keeps_slot_during_completion_recording(monkeypatch):
    torch = _torch()
    w, r = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.ones(8, device="cuda")
    record = torch.cuda.Stream.record_event
    observed = []

    def nested(stream):
        stream.synchronize()
        try:
            readers.defer_call(torch.sum)
        except RuntimeError as error:
            assert "Command limit" in str(error)
            observed.append("full")
        else:
            observed.append("admitted")
        return record(stream)

    with ti.interop.torch_cuda_retirements(command_limit=1) as q:
        t = q.final_borrow(w, lambda v: v, x, cleanup=x.zero_)
        with q.readers(t) as readers, monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", nested)
            token = readers.prepare(r, lambda v: v.sum)
        assert observed == ["full"] and q.pending_commands == 1
        result = q.submit(token, stream=w)
    assert result.join().item() == 8
