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


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_scoped_submit_selects_workers_in_argument_order(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_scoped_submit_read"]
    w, p, r, other = [torch.cuda.Stream() for _ in range(4)]
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    y = torch.ones(8, device="cuda")
    waits, markers = [], []
    wait, record = torch.cuda.Stream.wait_event, torch.cuda.Stream.record_event

    def follow(stream, event):
        waits.append((stream, event))
        wait(stream, event)

    def mark(stream):
        event = record(stream)
        markers.append(event)
        return event

    def combine(right, left, again):
        assert torch.cuda.current_stream() == r
        assert left.data_ptr() == again.data_ptr() == x[1:].data_ptr()
        assert left.stride() == (2,) and right.data_ptr() == y.data_ptr()
        return right + left + again

    with ti.interop.torch_cuda_retirements(limit=2, command_limit=2) as q:
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", mark)
            a = q.final_borrow(w, lambda v: v[1::2], x, cleanup=x.zero_)
            first = markers[-1]
            b = q.final_borrow(p, lambda v: v, y, cleanup=y.zero_)
            second = markers[-1]
        duplicate, unused = q.fork(a, b)
        with q.readers(a, b, duplicate) as readers:
            with monkeypatch.context() as patch:
                patch.setattr(torch.cuda.Stream, "wait_event", follow)
                direct = readers.submit_read(other, torch.neg, b)
                assert waits == [(other, second)]
                with readers.on(r) as (left, right, again):
                    assert right.data_ptr() == y.data_ptr()
                    combined = readers.submit_read(None, combine, b, a, duplicate)
                assert waits == [(other, second), (r, first), (r, second)]
                with readers.on(other):
                    pass
                # Extending an existing subset must add only the missing edge.
                assert waits == [(other, second), (r, first), (r, second), (other, first)]
            for wrong in ((), (unused,), (object(),), (a, a)):
                with pytest.raises(ValueError):
                    readers.submit_read(r, torch.sum, *wrong)
            with pytest.raises(TypeError, match="callable"):
                readers.submit_read(r, None, a)
        with pytest.raises(RuntimeError, match="scope"):
            readers.submit_read(r, torch.sum, b)
        with pytest.raises(ValueError, match="outstanding"):
            q.discard(a)
        q.discard(unused)
    assert direct.join().eq(-1).all() and combined.join().sum().item() == 136
    assert not x.count_nonzero() and not y.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_scoped_command_cannot_retire_while_callback_still_builds():
    torch = _torch()
    x = torch.ones(8, device="cuda")
    w, r = torch.cuda.Stream(), torch.cuda.Stream()

    def outer(v):
        assert q.pending_commands == 1
        # Even a completed prefix does not finish this callback.
        r.synchronize()
        for attempt in (lambda: readers.submit_read(r, torch.sum, a), lambda: readers.defer_call(torch.sum)):
            with pytest.raises(RuntimeError, match="Command limit"):
                attempt()
        return v.square()

    with ti.interop.torch_cuda_retirements(limit=1, command_limit=1) as q:
        a = q.final_borrow(w, lambda v: v, x, cleanup=x.zero_)
        with q.readers(a) as readers:
            first = readers.submit_read(r, outer, a)
            last = readers.submit_read(w, torch.sum, a)
            assert q.pending_commands == 1
    assert first.join().eq(1).all() and last.join().item() == 8


@pytest.mark.parametrize("marker_fails", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_scoped_command_partial_failure_retains_buffers_and_reader_tail(monkeypatch, marker_fails):
    torch = _torch()
    x = torch.ones(64, device="cuda")
    w, first, other = [torch.cuda.Stream() for _ in range(3)]
    seen = torch.empty_like(x)
    done = torch.cuda.Event()

    def interrupt(v):
        torch.cuda._sleep(1000000)
        seen.copy_(v)
        done.record(first)
        raise LookupError("interrupted")

    def fail(*args):
        raise ArithmeticError("marker")

    def cleanup():
        assert done.query()
        x.zero_()

    owner = ref(interrupt)
    with ti.interop.torch_cuda_retirements(limit=1, command_limit=1) as q:
        a = q.final_borrow(w, lambda v: v, x, cleanup=cleanup)
        with q.readers(a) as readers:
            with monkeypatch.context() as patch, pytest.raises(LookupError, match="interrupted") as error:
                if marker_fails:
                    patch.setattr(torch.cuda.Stream, "record_event", fail)
                readers.submit_read(first, interrupt, a)
            if marker_fails:
                assert isinstance(error.value.__cause__, ArithmeticError)
            del interrupt, error
            assert owner() is not None and q.pending_commands == 1
            last = readers.submit_read(other, torch.sum, a)
            assert done.query()
        assert q.pending == 1
    assert seen.eq(1).all() and last.join().item() == 64 and not x.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_scoped_submit_rejects_sibling_alias_and_allows_new_read_after_failed_wait(monkeypatch):
    torch = _torch()
    w, r, other = [torch.cuda.Stream() for _ in range(3)]
    x, y = [torch.ones(8, device="cuda") for _ in range(2)]

    def fail(*args):
        raise LookupError("wait")

    with ti.interop.torch_cuda_retirements(command_limit=1) as q:
        a = q.final_borrow(w, lambda v: (v, -v), x, cleanup=x.zero_)
        b = q.final_borrow(w, lambda v: v, y, cleanup=y.zero_)
        with q.readers(a, b) as readers:
            with monkeypatch.context() as patch, pytest.raises(LookupError, match="wait"):
                patch.setattr(torch.cuda.Stream, "wait_event", fail)
                readers.submit_read(r, torch.sum, a)
            assert not q.pending_commands
            with readers.on(other) as ((_, fresh), borrowed):
                with pytest.raises(ValueError, match="fresh storage"):
                    readers.submit_read(r, lambda v: fresh[:1], b)
                with pytest.raises(ti.interop.TorchCudaReservedWriteError):
                    ti.interop.torch_cuda_zero(fresh)
            final = readers.submit_read(r, lambda pair: pair[1].sum(), a)
    assert final.join().item() == -8


@pytest.mark.parametrize("prepare", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_scoped_admission_rechecks_capacity_after_reentrant_wait(monkeypatch, prepare):
    torch = _torch()
    w, r = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.ones(8, device="cuda")
    saved, invoked = [], []
    wait = torch.cuda.Stream.wait_event

    def reserve(stream, event):
        if not saved:
            saved.append(readers.defer_call(torch.sum))
        wait(stream, event)

    def run(v):
        invoked.append(1)
        return v.sum if prepare else v.sum()

    with ti.interop.torch_cuda_retirements(command_limit=1) as q:
        t = q.final_borrow(w, lambda v: v, x, cleanup=x.zero_)
        with q.readers(t) as readers:
            with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="Command limit"):
                patch.setattr(torch.cuda.Stream, "wait_event", reserve)
                if prepare:
                    readers.prepare(r, run)
                else:
                    readers.submit_read(r, run, t)
            assert not invoked and q.pending_commands == 1
        result = q.submit(saved.pop(), stream=w)
    assert result.join().item() == 8 and not x.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_scoped_reader_only_fences_selected_owners(monkeypatch):
    torch = _torch()
    w, r = torch.cuda.Stream(), torch.cuda.Stream()
    x, y = [torch.ones(8, device="cuda") for _ in range(2)]
    record, query = torch.cuda.Stream.record_event, torch.cuda.Event.query
    marks, closed = [], []

    def capture(stream):
        marks.append(record(stream))
        return marks[-1]

    with ti.interop.torch_cuda_retirements(limit=2, command_limit=1) as q:
        a = q.final_borrow(w, lambda v: v, x, cleanup=lambda: closed.append("x"))
        b = q.final_borrow(w, lambda v: v, y, cleanup=lambda: closed.append("y"))
        w.synchronize()
        with q.readers(a, b) as readers, monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", capture)
            result = readers.submit_read(r, torch.sum, b)
        assert len(marks) == 1
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "query", lambda e: False if e is marks[0] else query(e))
            assert q.collect() == 1 and closed == ["x"] and q.pending_commands == 1
    assert closed == ["x", "y"] and result.join().item() == 8
