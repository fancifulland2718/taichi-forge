"""Direct retirement reads retain independent admission and completion."""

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
def test_submit_read_orders_publications_and_reuses_the_completion(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_submit_read"]
    w, p, r, sink = [torch.cuda.Stream() for _ in range(4)]
    native = ti.ndarray(ti.f32, 64)
    x = ti.interop.torch_cuda_view(native)
    x.fill_(2)
    y = torch.ones(32, device="cuda")
    marks, waits, closed = [], [], []
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event

    def mark(stream):
        e = record(stream)
        if stream == r:
            marks.append(e)
        return e

    def follow(stream, event):
        if stream == sink:
            waits.append(event)
        wait(stream, event)

    def apply(other, pair, repeated):
        part, extra = pair
        assert torch.cuda.current_stream() == r
        assert part.data_ptr() == x[1:].data_ptr() and part.stride() == (2,)
        assert repeated[0].data_ptr() == part.data_ptr() and other.data_ptr() == y.data_ptr()
        with pytest.raises(RuntimeError, match="reserved"):
            ti.interop.torch_cuda_zero(extra)
        torch.cuda._sleep(500000)
        return part + other + extra, None

    def release():
        assert marks[0].query()
        closed.append(1)
        x.zero_()

    with ti.interop.torch_cuda_retirements(limit=2, command_limit=1) as q:
        a = q.final_borrow(w, lambda v: (v[1::2], v.max()), native, cleanup=release)
        b = q.final_borrow(p, lambda v: v, y, cleanup=y.zero_)
        (t,) = q.fork(a)
        with pytest.raises(ValueError, match="Duplicate"):
            q.submit_read(r, apply, b, a, a)
        with pytest.raises(TypeError, match="callable"):
            q.submit_read(r, None, b)
        with pytest.raises(ValueError, match="outstanding"):
            q.submit_read(r, apply)
        monkeypatch.setattr(torch.cuda.Stream, "record_event", mark)
        monkeypatch.setattr(torch.cuda.Stream, "wait_event", follow)
        with torch.cuda.stream(r):
            result = q.submit_read(None, apply, b, a, t)
        assert len(marks) == 1 and q.pending_commands == 1
        with pytest.raises(ValueError, match="outstanding"):
            q.discard(a)
    assert closed == [1] and not x.count_nonzero() and not y.count_nonzero()
    with torch.cuda.stream(sink):
        value, missing = result.join()
        assert missing is None and value.eq(5).all()
    assert waits == marks


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_submit_read_retry_before_entry_preserves_tickets_and_capacity(monkeypatch):
    torch = _torch()
    x = torch.ones(32, device="cuda")
    w, r = torch.cuda.Stream(), torch.cuda.Stream()
    calls = []

    def run(v):
        calls.append(1)
        return v.sum()

    def fail(*args):
        raise LookupError("producer")

    with ti.interop.torch_cuda_retirements(limit=1, command_limit=1) as q:
        a = q.final_borrow(w, lambda v: v, x, cleanup=x.zero_)
        (b,) = q.fork(a)
        with q.readers(a) as readers:
            token = readers.defer_call(run)
        with pytest.raises(RuntimeError, match="Command limit"):
            q.submit_read(r, run, b)
        with pytest.raises(ValueError, match="outstanding"):
            q.submit_read(r, run, token)
        q.discard(token)
        with pytest.raises(TypeError, match="stream"):
            q.submit_read(object(), run, b)
        with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="capture"):
            patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: torch.cuda.current_stream() == r)
            q.submit_read(r, run, b)
        with monkeypatch.context() as patch, pytest.raises(LookupError):
            patch.setattr(torch.cuda.Stream, "wait_event", fail)
            q.submit_read(r, run, b)
        assert not q.pending_commands and not calls
        result = q.submit_read(r, run, b)
    assert result.join().item() == 32 and calls == [1]


@pytest.mark.parametrize("failure", ["alias", "mutation", "partial", "marker"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_submit_read_partial_failure_spends_only_entered_ticket(monkeypatch, failure):
    torch = _torch()
    x = torch.ones(32, device="cuda")
    w, r = torch.cuda.Stream(), torch.cuda.Stream()
    closed = []

    def fail(*args):
        raise LookupError("marker")

    def run(pair):
        v, extra = pair
        if failure == "alias":
            return extra[:1]
        if failure == "mutation":
            return v.add_(1).sum()
        v.sum()
        raise ArithmeticError("partial")

    owner = ref(run)
    error = {"alias": ValueError, "mutation": RuntimeError}.get(failure, ArithmeticError)
    with ti.interop.torch_cuda_retirements(command_limit=1) as q:
        a = q.final_borrow(w, lambda v: (v, v + 1), x, cleanup=lambda: closed.append(1))
        (b,) = q.fork(a)
        with monkeypatch.context() as patch, pytest.raises(error) as info:
            if failure == "marker":
                patch.setattr(torch.cuda.Stream, "record_event", fail)
            q.submit_read(r, run, a)
        if failure == "marker":
            assert isinstance(info.value.__cause__, LookupError)
        del info, run
        assert owner() is not None and q.pending_commands == 1
        with pytest.raises(ValueError, match="outstanding"):
            q.discard(a)
        if failure == "mutation":
            with pytest.raises(RuntimeError, match="version"):
                q.submit_read(w, lambda pair: pair[0].sum(), b)
            q.discard(b)
        else:
            last = q.submit_read(w, lambda pair: pair[0].sum(), b)
        assert not closed
    assert closed == [1] and q.pending_commands == 0
    if failure != "mutation":
        assert last.join().item() == 32
