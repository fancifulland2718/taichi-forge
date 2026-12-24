"""Select external readers while dispatching a borrowed result batch."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_dynamic_readers_wait_for_workers_once_and_retire_latest_prefixes(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_readers"]
    worker, parent, side = [torch.cuda.Stream() for _ in range(3)]
    alias = torch.cuda.ExternalStream(side.cuda_stream, device=side.device)
    data = ti.ndarray(ti.i32, 256)
    x = ti.interop.torch_cuda_view(data)
    x.fill_(3)
    y = torch.full_like(x, 2)
    marks, waits, closed = [], [], []
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event

    def mark(stream):
        event = record(stream)
        if stream.cuda_stream in (parent.cuda_stream, side.cuda_stream, worker.cuda_stream):
            marks.append((stream.cuda_stream, event))
        return event

    def follow(stream, event):
        if stream.cuda_stream in (parent.cuda_stream, side.cuda_stream):
            waits.append((stream.cuda_stream, event))
        wait(stream, event)

    def release():
        assert all(e.query() for _, e in marks)
        x.fill_(9)
        closed.append("native")

    with ti.interop.torch_cuda_retirements(limit=2) as q:
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", mark)
            patch.setattr(torch.cuda.Stream, "wait_event", follow)
            a = q.final_borrow(worker, lambda v: (v[1::2], None, v.max()), data, cleanup=release)
            b = q.final_borrow(worker, lambda v: v, y, cleanup=lambda: closed.append("torch"))
            with torch.cuda.stream(parent), q.readers(b, a) as readers:
                late = readers.on()
                with readers.on() as (first, (part, missing, peak)):
                    assert missing is None and part.data_ptr() == x[1:].data_ptr()
                    assert part.stride() == (2,) and torch.cuda.current_stream() == parent
                    with pytest.raises(RuntimeError, match="reserved"):
                        ti.interop.torch_cuda_zero(peak)
                    with pytest.raises(RuntimeError, match="reenter"):
                        q.collect()
                    if part.stride(0) > 1:
                        with readers.on(alias) as (second, (v, _, m)):
                            assert torch.cuda.current_stream().cuda_stream == side.cuda_stream
                            one = v.sum() + second.sum() + m
                    assert torch.cuda.current_stream() == parent
                    two = first.sum() + part.sum() + peak
                with torch.cuda.stream(side), late as (second, (v, _, m)):
                    torch.cuda._sleep(1000000)
                    three = second.sum() + v.sum() + m
                escaped = readers.on()
            with pytest.raises(RuntimeError, match="original scope"), escaped:
                pytest.fail("expired dispatch")
            assert len(marks) == 5
            assert waits == [(s.cuda_stream, e) for s in (parent, side) for _, e in (marks[1], marks[0])]
            query = torch.cuda.Event.query
            patch.setattr(torch.cuda.Event, "query", lambda e: False if e is marks[-1][1] else query(e))
            assert q.collect() == 0 and q.pending == 2 and not closed
        with pytest.raises(RuntimeError, match="reserved"):
            ti.interop.torch_cuda_zero(x)
    assert one.item() == two.item() == three.item() == 899
    assert x.eq(9).all() and closed == ["native", "torch"]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readers_entry_validation_no_read_and_sibling_ticket(monkeypatch):
    torch = _torch()
    device = ti.interop.torch_cuda_device()
    x = torch.ones(64, device=device)
    worker, reader = torch.cuda.Stream(), torch.cuda.Stream()
    closed = []
    with ti.interop.torch_cuda_retirements() as q:
        ticket = q.final_borrow(worker, lambda v: v, x, cleanup=lambda: closed.append(1))
        with pytest.raises(ValueError, match="Duplicate"), q.readers(ticket, ticket):
            pytest.fail("bad batch")
        spare, other = q.fork(ticket)[0], q.fork(ticket)[0]
        with q.readers(spare):
            pass
        with q.readers(ticket) as readers:
            with pytest.raises(TypeError, match="CUDA stream"), readers.on(object()):
                pytest.fail("not a stream")
            with monkeypatch.context() as patch:
                patch.setattr(torch.cuda, "current_device", lambda: device.index + 1)
                with pytest.raises(RuntimeError, match="current Torch device"), readers.on(reader):
                    pytest.fail("wrong device")
            with monkeypatch.context() as patch:
                patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: torch.cuda.current_stream() == reader)
                with pytest.raises(RuntimeError, match="capture"), readers.on(reader):
                    pytest.fail("capturing reader")
            with readers.on(worker) as (v,):
                value = v.sum()
        with pytest.raises(ValueError, match="outstanding"):
            q.discard(ticket)
        assert q.collect() == 0
        with q.consume(other) as (v,):
            tail = v.sum()
    assert value.item() == tail.item() == 64 and closed == [1]


@pytest.mark.parametrize("companion", [True, False])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readers_recheck_versions_on_returning_stream(companion):
    torch = _torch()
    worker = torch.cuda.Stream()
    x = torch.ones(64, device="cuda")
    with ti.interop.torch_cuda_retirements() as q:
        t = q.final_borrow(worker, lambda v: (v, v + 1), x, cleanup=lambda: None)
        with q.readers(t) as readers:
            with readers.on() as ((v, fresh),):
                (fresh if companion else v).add_(1)  # Deliberate contract violation.
            with pytest.raises(RuntimeError, match="version"), readers.on():
                pytest.fail("stale result")


@pytest.mark.parametrize("same", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_nested_marker_failure_keeps_outer_tail_and_preserves_error(monkeypatch, same):
    torch = _torch()
    worker, parent, side = [torch.cuda.Stream() for _ in range(3)]
    x = torch.ones(128, device="cuda")
    calls = []

    def fail(*_):
        raise LookupError("marker")

    with ti.interop.torch_cuda_retirements() as q:
        ticket = q.final_borrow(worker, lambda v: v, x, cleanup=lambda: calls.append(1))
        with monkeypatch.context() as patch, pytest.raises(ArithmeticError) as exc:
            with q.readers(ticket) as readers, readers.on(parent) as (v,):
                with readers.on(parent if same else side) as (z,):
                    inner = z.sum()
                partial = v.sum()
                patch.setattr(torch.cuda.Stream, "record_event", fail)
                raise ArithmeticError("body")
        assert isinstance(exc.value.__cause__, LookupError)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "query", lambda s: False)
            patch.setattr(torch.cuda.Stream, "synchronize", fail)
            with pytest.raises(LookupError):
                q.drain()
            assert q.pending == 1 and not calls
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(x)
    assert inner.item() == partial.item() == 128 and calls == [1]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readers_retry_partial_entry_and_discard_when_unused(monkeypatch):
    torch = _torch()
    x = torch.ones(128, device="cuda")
    w, r = torch.cuda.Stream(), torch.cuda.Stream()
    closed = []
    wait = torch.cuda.Stream.wait_event
    seen = []

    def interrupted(stream, event):
        seen.append(event)
        if len(seen) == 2:
            raise LookupError("second")
        wait(stream, event)

    with ti.interop.torch_cuda_retirements() as q:
        a, b, c = [q.final_borrow(w, lambda v: v, v, cleanup=lambda: closed.append(1)) for v in x.chunk(3)]
        with q.readers(c):
            pass
        with monkeypatch.context() as patch, q.readers(a, b) as readers:
            patch.setattr(torch.cuda.Stream, "wait_event", interrupted)
            with pytest.raises(LookupError), readers.on(r):
                pytest.fail("incomplete waits")
            with readers.on(r) as (u, v):
                result = u.sum() + v.sum()
            assert len(seen) == 4 and seen[0] is seen[2] and seen[1] is seen[3]
    assert result.item() == 86 and closed == [1, 1, 1]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_reader_call_returns_once_after_retirement_using_the_reader_event(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["retirement_reader_call"]
    worker, reader, consumer = [torch.cuda.Stream() for _ in range(3)]
    x = torch.full((128,), 3, device="cuda")
    y = torch.ones_like(x)
    marks, waits, registered = [], [], []
    record = torch.cuda.Stream.record_event
    wait = torch.cuda.Stream.wait_event
    register = torch.Tensor.record_stream

    def mark(stream):
        event = record(stream)
        if stream == reader:
            marks.append(event)
        return event

    def follow(stream, event):
        waits.append(event)
        wait(stream, event)

    def track(tensor, stream):
        registered.append(stream)
        register(tensor, stream)

    with ti.interop.torch_cuda_retirements() as q:
        a = q.final_borrow(worker, lambda v: (v[1::2], None, v.sum()), x, cleanup=lambda: x.fill_(7))
        b = q.final_borrow(worker, lambda v: v[::2], y, cleanup=lambda: y.fill_(9))
        with q.readers(a, b) as readers, monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", mark)
            result = readers.call(reader, lambda p, u: (p[0] + u, p[1], p[2] + 1))
            with readers.on(reader) as ((v, _, total), z):
                other = v.sum() + z.sum() + total
            assert len(marks) == 2
    assert x.eq(7).all() and y.eq(9).all()
    with torch.cuda.stream(consumer), monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Stream, "wait_event", follow)
        patch.setattr(torch.Tensor, "record_stream", track)
        values, missing, scalar = result.join()
        assert waits == [marks[0]] and registered == [consumer, consumer]
        with pytest.raises(RuntimeError, match="already joined"):
            result.join()
        # Queue drain preceded this new work. Read the scalar on its
        # actual consumer, even if another stream is current afterwards.
        torch.cuda._sleep(500000)
        answer = values.sum() + scalar
        assert missing is None and answer.item() == 641
    assert other.item() == 640


@pytest.mark.parametrize("bad", ["borrow", "companion", "hidden", "grad", "foreign", "empty", "raise"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_reader_call_rejects_bad_publication_and_keeps_submitted_reads(bad):
    torch = _torch()
    w, r = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.ones(256, device="cuda")
    events, calls = [], []

    def operation(pair):
        v, companion = pair
        torch.cuda._sleep(500000)
        temp = v + companion
        events.append(r.record_event())
        if bad == "raise":
            raise ArithmeticError("partial")
        if bad == "grad":
            return temp.requires_grad_()
        return {
            "borrow": v[:0],
            "companion": companion,
            "hidden": x[128:],
            "foreign": torch.from_dlpack(temp),
            "empty": (None,),
        }[bad]

    def retire():
        assert events[0].query()
        calls.append(1)

    with ti.interop.torch_cuda_retirements() as q:
        t = q.final_borrow(w, lambda v: (v[:128], v[:128] + 1), x, cleanup=retire)
        with q.readers(t) as readers:
            with pytest.raises(ArithmeticError if bad == "raise" else ValueError):
                readers.call(r, operation)
            with readers.on() as ((v, fresh),):
                valid = (v + fresh).sum()
        assert not calls
    assert calls == [1] and valid.item() == 384
