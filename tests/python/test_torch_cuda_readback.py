"""Explicit, independently owned Torch CUDA readbacks."""

import gc
import weakref

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_is_independent_and_preserves_offsets_shapes_and_duplicates():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["readback"]
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.arange(9, device="cuda", dtype=torch.int64)
        a, b = x[1:7].view(2, 3), x[-1]
        first = ti.interop.torch_cuda_readback([a, b, b])
        x.add_(50)
        second = ti.interop.torch_cuda_readback((b,))
        del x, a, b
        assert second.host_bytes == 8 and second.packed_bytes == 0
        assert first.host_bytes == first.packed_bytes == 64
        assert second.wait()[0].item() == 58
        result = first.wait()
        assert result is first.wait() and first.done() and second.done()
        assert all(t.is_pinned() for t in result)
        assert result[0].tolist() == [[1, 2, 3], [4, 5, 6]]
        assert result[1].shape == () and result[1].item() == result[2].item() == 8


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_orders_native_reuse_and_requires_published_outputs():
    torch = _torch()
    owner, side = torch.cuda.Stream(), torch.cuda.Stream()
    slot = ti.ndarray(ti.f32, 1024)
    view = ti.interop.torch_cuda_view(slot)
    view.fill_(2)
    with torch.cuda.stream(owner):
        x = torch.full_like(view, 3)
        with ti.interop.torch_cuda_workers() as workers:
            written = workers.apply(side, torch.square, x, out=slot)
            pending = ti.interop.defer_torch_cuda_read(x)
            with pytest.raises(RuntimeError, match="active external write"):
                ti.interop.torch_cuda_readback([pending, slot])
            assert not pending.closed
            workers.join(written)
            native = ti.interop.defer_torch_cuda_read(slot)
            torch.cuda._sleep(2000000)
            pair = ti.interop.torch_cuda_readback([pending, native, native])
            assert native.closed and pending.closed
            x.zero_()
    view.fill_(4)
    with torch.cuda.stream(side):
        torch.cuda._sleep(2000000)
        single = ti.interop.torch_cuda_readback((slot,))
    view.fill_(8)
    del slot, view
    gc.collect()
    assert single.wait()[0].eq(4).all()
    a, b, c = pair.wait()
    assert a.eq(3).all() and b.eq(9).all() and c.eq(9).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_validation_and_failure_consume_only_dispatched_reads(monkeypatch):
    torch = _torch()
    x = torch.arange(32, device="cuda", dtype=torch.float32)
    ticket = ti.interop.defer_torch_cuda_read(x)
    for values, error in (
        ([], TypeError),
        (x, TypeError),
        ([ticket, x.double()], TypeError),
        ([ticket, x[::2]], BufferError),
        ([ticket, x[:0]], ValueError),
        ([ticket, x.detach().requires_grad_()], ValueError),
        ([ticket, torch.from_dlpack(x)], ValueError),
        ([ticket, torch.ones(2)], TypeError),
    ):
        with pytest.raises(error):
            ti.interop.torch_cuda_readback(values)
        assert not ticket.closed

    def partial(*args, **kwargs):
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
            pytest.fail("input was released during packing")
        cat(*args, **kwargs)
        raise LookupError("partial pack")

    cat = torch.cat
    with monkeypatch.context() as patch:
        patch.setattr(torch, "cat", partial)
        with pytest.raises(LookupError, match="partial pack"):
            ti.interop.torch_cuda_readback([ticket, ticket])
    assert ticket.closed
    with ti.interop.torch_cuda_access(writes=(x,)):
        x.fill_(4)
    assert ti.interop.torch_cuda_readback([x]).wait()[0].eq(4).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_wait_targets_only_its_copy_and_retains_no_device_sources(monkeypatch):
    torch = _torch()
    owner = torch.cuda.Stream()
    events = []
    record = torch.cuda.Stream.record_event
    wait = torch.cuda.Event.synchronize

    def track(stream, event=None):
        marker = record(stream, event)
        events.append(marker)
        return marker

    def observe(event):
        assert event is events[0]
        wait(event)

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected stream dependency or broad host wait")

    with torch.cuda.stream(owner):
        x = torch.arange(128, device="cuda", dtype=torch.int32)
        ref = weakref.ref(x)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", track)
            patch.setattr(torch.cuda.Stream, "wait_stream", unexpected)
            patch.setattr(torch.cuda.Stream, "synchronize", unexpected)
            patch.setattr(torch.cuda, "synchronize", unexpected)
            patch.setattr(torch.cuda.Event, "synchronize", observe)
            first = ti.interop.torch_cuda_readback([x])
            del x
            assert ref() is None
            owner.record_event()
            assert len(events) == 2
            assert first.wait()[0].tolist() == list(range(128))
            assert first.done()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_survives_abandoned_copies_and_failed_event(monkeypatch):
    torch = _torch()
    side = torch.cuda.Stream()

    def fail(stream, event=None):
        raise LookupError("readback event")

    with torch.cuda.stream(side):
        values = torch.arange(1024, device="cuda", dtype=torch.int64)
        pending = ti.interop.defer_torch_cuda_read(values)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", fail)
            with pytest.raises(LookupError, match="readback event"):
                ti.interop.torch_cuda_readback([pending])
        assert pending.closed
        kept = []
        torch.cuda._sleep(2000000)
        for i in range(64):
            values.fill_(i)
            request = ti.interop.torch_cuda_readback([values])
            if i % 4 == 0:
                kept.append((i, request))
            del request
        values.zero_()
        for i, request in reversed(kept):
            assert request.wait()[0].eq(i).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_failed_native_return_drains_only_reader_before_releasing(monkeypatch):
    torch = _torch()
    default, side = torch.cuda.default_stream(), torch.cuda.Stream()
    slot = ti.ndarray(ti.f32, 64)
    view = ti.interop.torch_cuda_view(slot)
    view.fill_(5)
    read = ti.interop.defer_torch_cuda_read(slot)
    wait = torch.cuda.Stream.wait_stream
    sync = torch.cuda.Stream.synchronize
    drained = []

    def fail(stream, other):
        if stream == default and other == side:
            raise LookupError("return edge")
        wait(stream, other)

    def drain(stream):
        assert not read.closed
        drained.append(stream)
        sync(stream)

    with torch.cuda.stream(side), monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Stream, "wait_stream", fail)
        patch.setattr(torch.cuda.Stream, "synchronize", drain)
        with pytest.raises(LookupError, match="return edge"):
            ti.interop.torch_cuda_readback([read])
    assert read.closed and drained == [side]
    view.fill_(9)
    assert ti.interop.torch_cuda_readback([slot]).wait()[0].eq(9).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_value_tickets_release_pinned_buffers_and_survive_reverse_consumption(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["readback_values"]
    empty = torch.empty
    hosts = []

    def track(*args, **kwargs):
        dst = empty(*args, **kwargs)
        if kwargs.get("pin_memory"):
            hosts.append(weakref.ref(dst))
        return dst

    with torch.cuda.stream(torch.cuda.Stream()), monkeypatch.context() as patch:
        patch.setattr(torch, "empty", track)
        counts = torch.zeros(4, device="cuda", dtype=torch.int64)
        tickets = []
        for i in range(16):
            counts.fill_(2**58 + i)
            tickets.append(ti.interop.torch_cuda_readback((counts[:1], counts[2:]), pack=bool(i % 2), as_values=True))
        counts.zero_()
        assert len(hosts) == 16 and all(h() is not None for h in hosts)
        for i in reversed(range(16)):
            ticket = tickets[i]
            values = ticket.wait()
            assert values == (2**58 + i,) * 3
            assert values is ticket.wait() and ticket.done()
            assert ticket.host_bytes == 24 and ticket.packed_bytes == (24 if i % 2 else 0)
            assert ticket.copy_count == (1 if i % 2 else 2)
        assert not any(h() is not None for h in hosts)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_value_ticket_can_retry_and_does_not_reuse_the_last_read_event(monkeypatch):
    torch = _torch()
    src = torch.arange(4, device="cuda", dtype=torch.float64)
    pending = ti.interop.defer_torch_cuda_read(src)
    reader = torch.cuda.Stream()

    def fail(*args):
        raise LookupError("host materialization")

    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(TypeError, match="as_values"):
            pipe.readback([pending], as_values=1)
        assert not pending.closed
        with torch.cuda.stream(reader):
            first = pipe.readback([pending, src[0]], pack=False, as_values=True)
        assert pending.closed
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "tolist", fail)
            with pytest.raises(LookupError, match="host materialization"):
                first.wait()
        assert first.done() and first.wait() == (0.0, 1.0, 2.0, 3.0, 0.0)
        with pipe.access(writes=(src,)):
            src.fill_(8.5)
        with torch.cuda.stream(reader):
            second = pipe.readback([src.view(2, 2)], as_values=True)
        with pipe.access(writes=(src,)):
            src.zero_()
    assert second.wait() == (8.5,) * 4
    assert first.wait() == (0.0, 1.0, 2.0, 3.0, 0.0)


@pytest.mark.parametrize("defer", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_captures_native_prefix_tail_before_scan_reuse(defer):
    torch = _torch()
    data = ti.ndarray(ti.i64, 337)
    prefix = ti.interop.torch_cuda_view(data)
    side = torch.cuda.Stream()
    requests = []
    for i in range(8):
        prefix.fill_(i + 41)
        tail = prefix[-1:]
        with torch.cuda.stream(side):
            torch.cuda._sleep(500000)
            src = ti.interop.defer_torch_cuda_read(tail) if defer else tail
            req = ti.interop.torch_cuda_readback((src,), pack=False, as_values=True)
            assert (req.host_bytes, req.copy_count, req.packed_bytes) == (8, 1, 0)
            if defer:
                assert src.closed
            requests.append(req)
    prefix.zero_()
    del src, tail, data, prefix
    gc.collect()
    assert [r.wait() for r in reversed(requests)] == [(i + 41,) for i in reversed(range(8))]
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["readback_native_views"]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_rejects_rewrapped_native_views_and_noncompact_tails():
    torch = _torch()
    data = ti.ndarray(ti.i32, 16)
    view = ti.interop.torch_cuda_view(data)
    view.fill_(8)
    x = torch.full((1,), 3, device="cuda", dtype=torch.int32)
    first = ti.interop.defer_torch_cuda_read(x)
    with pytest.raises(BufferError, match="compact"):
        ti.interop.torch_cuda_readback([first, view[1::2]])
    other = torch.from_dlpack(view)
    assert other.data_ptr() == view.data_ptr()
    for src in (other, ti.interop.defer_torch_cuda_read(other)):
        with pytest.raises(ValueError, match="Torch-owned"):
            ti.interop.torch_cuda_readback([first, src])
    src.close()
    assert not first.closed
    req = ti.interop.torch_cuda_readback([first, view[-3:-1], view[-1:]], pack=False, as_values=True)
    assert first.closed and req.copy_count == 2 and req.host_bytes == 16 and req.packed_bytes == 0
    assert req.wait() == (3, 8, 8, 8)


@pytest.mark.parametrize("native", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_protects_later_counts_during_first_registration(monkeypatch, native):
    torch = _torch()
    x = torch.ones(1, device="cuda", dtype=torch.int64)
    if native:
        slot = ti.ndarray(ti.i64, 8)
        y = ti.interop.torch_cuda_view(slot)[-1:]
    else:
        y = torch.empty_like(x)
    y.fill_(777)
    record = torch.Tensor.record_stream
    calls = []

    def observe(value, stream):
        if not calls:
            calls.append(1)
            with pytest.raises(ti.interop.TorchCudaReservedWriteError):
                ti.interop.torch_cuda_zero(y)
        return record(value, stream)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "record_stream", observe)
        req = ti.interop.torch_cuda_readback((x, y), pack=False, as_values=True)
    assert calls == [1] and req.wait() == (1, 777)
    ti.interop.torch_cuda_zero(y)
    assert not y.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_releases_reservations_on_failed_registration(monkeypatch):
    torch = _torch()
    x = torch.ones(2, device="cuda")
    y = torch.ones_like(x)
    read = ti.interop.defer_torch_cuda_read(x)

    record = torch.Tensor.record_stream

    def fail(value, stream):
        if value.data_ptr() != x.data_ptr():
            return record(value, stream)
        with pytest.raises(ti.interop.TorchCudaReservedWriteError):
            ti.interop.torch_cuda_zero(y)
        raise LookupError("registration")

    with monkeypatch.context() as patch, pytest.raises(LookupError, match="registration"):
        patch.setattr(torch.Tensor, "record_stream", fail)
        ti.interop.torch_cuda_readback((read, y))
    assert not read.closed
    ti.interop.torch_cuda_zero(y)
    assert ti.interop.torch_cuda_readback((read, y), as_values=True).wait() == (1, 1, 0, 0)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_native_view_requires_current_runtime_after_reset():
    torch = _torch()
    data = ti.ndarray(ti.i64, 32)
    tail = ti.interop.torch_cuda_view(data)[-1:]
    tail.fill_(19)
    completed = ti.interop.torch_cuda_readback([tail], as_values=True)
    assert completed.wait() == (19,)
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    other = ti.interop.defer_torch_cuda_read(torch.ones(1, dtype=torch.int64, device="cuda"))
    with pytest.raises(ValueError, match="current Forge CUDA export"):
        ti.interop.torch_cuda_readback([other, tail])
    assert not other.closed
    fresh = ti.ndarray(ti.i64, 32)
    current = ti.interop.torch_cuda_view(fresh)[-1:]
    current.fill_(23)
    assert ti.interop.torch_cuda_readback([other, current], as_values=True).wait() == (1, 23)
    assert completed.wait() == (19,)
