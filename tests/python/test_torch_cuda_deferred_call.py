"""A future callback depends on the publications alone."""

import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_call_binds_at_submit_without_a_preparation_edge(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_deferred_call"]
    w, primary, late = [torch.cuda.Stream() for _ in range(3)]
    x = torch.full((32,), 2.0, device="cuda")
    y = torch.full_like(x, 3)
    seen, marks, waits = [], [], []
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event

    def mark(s):
        event = record(s)
        marks.append((s, event))
        return event

    def follow(s, event):
        if s == late:
            waits.append(event)
        wait(s, event)

    def bind(pair, a):
        assert torch.cuda.current_stream() == late
        seen.append(pair[0].data_ptr())
        return a + pair[0] + pair[1]

    with ti.interop.torch_cuda_retirements(limit=2) as q:
        monkeypatch.setattr(torch.cuda.Stream, "record_event", mark)
        monkeypatch.setattr(torch.cuda.Stream, "wait_event", follow)
        a = q.final_borrow(w, lambda t: t[1::2], x, cleanup=x.zero_)
        b = q.final_borrow(w, lambda t: (t[:16], t.sum()), y, cleanup=y.zero_)
        ready = [event for stream, event in marks if stream == w]
        with q.readers(b, a) as readers, readers.on(primary) as (_, part):
            assert part.stride() == (2,)
            before = len(marks)
            with pytest.raises(TypeError, match="callable"):
                readers.defer_call(3)
            first = readers.defer_call(bind)
            other = readers.defer_call(bind)
            assert len(marks) == before and not seen
        with pytest.raises(RuntimeError, match="scope"):
            readers.defer_call(bind)
        assert q.collect() == 0 and not seen
        q.discard(other)
        with pytest.raises(TypeError, match="stream"):
            q.submit(first, stream=1)
        result = q.submit(first, stream=late)
        assert seen == [y.data_ptr()]
        assert len(ready) == 2 and waits == ready[::-1]
    assert result.join().eq(101).all()
    assert not x.count_nonzero() and not y.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_call_no_work_on_cancel_and_no_retry_after_entry():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    w = torch.cuda.Stream()
    x = torch.ones(32, device="cuda")
    seen = []

    def partial(v):
        seen.append(v.sum())
        raise ArithmeticError("partial")

    with ti.interop.torch_cuda_retirements() as q:
        t = q.final_borrow(w, lambda a: a, x, cleanup=x.zero_)
        with q.readers(t) as readers:
            bad = readers.defer_call(partial)
            alias = readers.defer_call(lambda v: v)
            readers.defer_call(partial)
        with pytest.raises(ArithmeticError):
            q.submit(bad, stream=w)
        with pytest.raises(ValueError, match="prepared"):
            q.submit(bad)
        with pytest.raises(ValueError, match="fresh"):
            q.submit(alias)
    assert len(seen) == 1 and seen[0].item() == 32 and not x.count_nonzero()
