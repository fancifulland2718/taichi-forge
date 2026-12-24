"""Read CUDA pipeline counters without taking unrelated stream tails."""

import gc
import weakref

import pytest

import taichi_forge as ti
from taichi_forge._lib import core
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_peer_readback_waits_for_actual_writer_and_keeps_independent_snapshots():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_readback"]
    producer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    counters = torch.full((4,), 7, dtype=torch.int64, device="cuda")
    with ti.interop.torch_cuda_pipeline() as root:
        with ti.interop.torch_cuda_pipeline(share=root) as peer:
            with torch.cuda.stream(producer), root.access(writes=(counters,)):
                torch.cuda._sleep(3000000)
                counters.fill_(19)
            with torch.cuda.stream(reader):
                old = peer.readback([counters])
            peer.return_only()
        with root.access(writes=(counters[:2],)):
            counters[:2].fill_(23)
        new = root.readback([counters[:2], counters[2:]])
    counters.zero_()
    assert new.host_bytes == new.packed_bytes == 32
    assert [part.tolist() for part in new.wait()] == [[23, 23], [19, 19]]
    assert old.packed_bytes == 0 and old.wait()[0].tolist() == [19] * 4
    with pytest.raises(RuntimeError, match="closed"):
        root.readback([counters])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_returns_native_pack_before_transfer_and_only_on_overlap(monkeypatch):
    torch = _torch()
    bank = ti.ndarray(ti.i32, 64)
    ti.interop.torch_cuda_view(bank).fill_(5)
    other = torch.zeros(8, device="cuda", dtype=torch.int32)
    reader = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event
    recorded, waited = [], []

    def watch_record(stream, event=None):
        marker = record(stream, event)
        if stream == reader:
            recorded.append(marker)
        return marker

    def watch_wait(stream, event):
        if stream == default:
            waited.append(event)
        return wait(stream, event)

    with ti.interop.torch_cuda_pipeline() as pipe, monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Stream, "record_event", watch_record)
        patch.setattr(torch.cuda.Stream, "wait_event", watch_wait)
        q = ti.interop.defer_torch_cuda_read(bank)
        with torch.cuda.stream(reader):
            ticket = pipe.readback([q, q])
            assert q.closed
            reader.record_event()
        assert len(recorded) == 3
        with pipe.access(writes=(other,)):
            other.zero_()
        assert not waited
        with pipe.access(writes=(bank,)) as (dst,):
            dst.fill_(9)
        assert waited == [recorded[0]]
        with torch.cuda.stream(reader):
            direct = pipe.readback([bank])
        assert len(recorded) == 4
        with pipe.access(writes=(bank,)) as (dst,):
            dst.fill_(13)
        assert waited == [recorded[0], recorded[3]]
    assert direct.wait()[0].eq(9).all()
    assert all(t.eq(5).all() for t in ticket.wait())


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_readback_protects_dropped_native_sources():
    torch = _torch()
    side = torch.cuda.Stream()
    with ti.interop.torch_cuda_pipeline() as pipe:
        for i in range(12):
            a = ti.ndarray(ti.i32, 4096)
            ref = weakref.ref(a)
            with pipe.access(writes=(a,)) as (dst,):
                dst.fill_(i)
            del dst
            with torch.cuda.stream(side):
                torch.cuda._sleep(1000000)
                t = pipe.readback([a])
            del a
            assert ref() is None
            if not i:
                first = t
            del t
        gc.collect()
    assert first.wait()[0].eq(0).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_readback_validation_retries_and_partial_pack(monkeypatch):
    torch = _torch()
    x = torch.arange(16, device="cuda", dtype=torch.int32)
    side = torch.cuda.Stream()
    q = ti.interop.defer_torch_cuda_read(x)
    cat = torch.cat

    def fail(*args):
        cat(*args)
        raise LookupError("partial pack")

    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with pytest.raises(BufferError, match="compact"):
            pipe.readback([q, x[::2]])
        assert not q.closed
        with pipe.access(reads=(x,)):
            with pytest.raises(RuntimeError, match="nested"):
                pipe.readback([q])
        assert not q.closed
        with torch.cuda.stream(side), monkeypatch.context() as patch:
            patch.setattr(torch, "cat", fail)
            with pytest.raises(LookupError, match="partial pack"):
                pipe.readback([q, q])
        assert q.closed
        with pipe.access(writes=(x,)):
            x.fill_(37)
        result = pipe.readback([x])
    assert result.wait()[0].eq(37).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_direct_copies_merge_only_consecutive_slices_and_keep_shapes(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["direct_readback"]
    data = torch.arange(24, device="cuda", dtype=torch.int64)
    other = data.clone() + 100
    src = (data[1], data[2:6].view(2, 2), data[6:8], data[9:11], other[11:13], data[9:11], data[8])
    expected = tuple(x.cpu() for x in src)
    copy = torch.Tensor.copy_
    lengths = []

    def trace(dst, value, **kwargs):
        assert dst.is_pinned() and kwargs["non_blocking"]
        lengths.append(value.numel())
        return copy(dst, value, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", trace)
        patch.setattr(torch, "cat", lambda *_: pytest.fail("unexpected packing"))
        ticket = ti.interop.torch_cuda_readback(src, pack=False)
    data.zero_()
    other.zero_()
    assert lengths == [7, 2, 2, 2, 1]
    assert ticket.copy_count == 5 and ticket.packed_bytes == 0 and ticket.host_bytes == 112
    torch.testing.assert_close(ticket.wait(), expected, rtol=0, atol=0)
    assert ticket.wait() is ticket.wait()
    legacy = ti.interop.torch_cuda_readback(src)
    assert legacy.copy_count == 1 and legacy.packed_bytes == legacy.host_bytes == 112


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_direct_readback_uses_final_copy_event_for_all_inputs(monkeypatch):
    torch = _torch()
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    native = ti.ndarray(ti.i32, 64)
    x = torch.zeros(64, device="cuda", dtype=torch.int32)
    record, wait, copy = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event, torch.Tensor.copy_
    markers, waits, copies = [], [], []

    def emit(stream, event=None):
        if stream == reader:
            assert len(copies) == 3
            markers.append(event)
        return record(stream, event)

    def observe(stream, event):
        if event in markers:
            waits.append(event)
        wait(stream, event)

    def transfer(dst, src, **kwargs):
        copies.append(src.numel())
        return copy(dst, src, **kwargs)

    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(writer), pipe.access(writes=(native, x)) as (a, b):
            torch.cuda._sleep(2000000)
            a.fill_(13)
            b.fill_(17)
        q = ti.interop.defer_torch_cuda_read(native)
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "copy_", transfer)
            patch.setattr(torch.cuda.Stream, "record_event", emit)
            patch.setattr(torch.cuda.Stream, "wait_event", observe)
            with torch.cuda.stream(reader):
                ticket = pipe.readback([q, x, q], pack=False)
                assert q.closed and ticket.copy_count == 3 and ticket.packed_bytes == 0
                assert len(markers) == 1 and markers[0] is not None
            with pipe.access(writes=(native, x)) as (a, b):
                a.zero_()
                b.zero_()
            assert waits == markers
    assert [v[0].item() for v in ticket.wait()] == [13, 17, 13]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_direct_readback_partial_failure_keeps_the_read_dependency(monkeypatch):
    torch = _torch()
    x = torch.ones(32, device="cuda")
    side = torch.cuda.Stream()
    copy = torch.Tensor.copy_
    copied = []

    def fail(dst, src, **kwargs):
        if copied:
            raise LookupError("second transfer")
        torch.cuda._sleep(3000000)
        copy(dst, src, **kwargs)
        copied.append(dst)

    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        pending = ti.interop.defer_torch_cuda_read(x)
        with pytest.raises(TypeError, match="pack"):
            pipe.readback([pending], pack=0)
        with pytest.raises(BufferError, match="compact"):
            pipe.readback([pending, x[::2]], pack=False)
        assert not pending.closed
        with torch.cuda.stream(side), monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "copy_", fail)
            with pytest.raises(LookupError, match="second transfer"):
                pipe.readback([pending, pending], pack=False)
        assert pending.closed
        with pipe.access(writes=(x,)):
            x.fill_(9)
    torch.cuda.default_stream().synchronize()
    assert copied[0].eq(1).all()


@pytest.mark.parametrize("pack", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_wait_releases_only_observed_prefix_across_peer_exit(pack, monkeypatch):
    torch = _torch()
    producer, reader, unrelated = (torch.cuda.Stream() for _ in range(3))
    old, later, other = (ti.ndarray(ti.i32, 32) for _ in range(3))
    with ti.interop.torch_cuda_pipeline() as root:
        with ti.interop.torch_cuda_pipeline(share=root) as peer:
            with torch.cuda.stream(producer), root.access(writes=(old,)) as (dst,):
                dst.fill_(7)
            with torch.cuda.stream(unrelated), root.access(writes=(other,)) as (dst,):
                dst.fill_(11)
            with torch.cuda.stream(reader):
                first = peer.readback([old, old], pack=pack)
            peer.return_only()
        with torch.cuda.stream(producer), root.access(writes=(later,)) as (dst,):
            dst.fill_(13)
        with torch.cuda.stream(reader):
            second = root.readback([later], as_values=True)
        assert len(root._loans) == 5
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "query", lambda *_: pytest.fail("unrelated query"))
            assert all(t.eq(7).all() for t in first.wait())
            assert len(root._loans) == 3
            assert second.wait() == (13,) * 32
            assert len(root._loans) == 1
            assert next(iter(root._loans))[0] == unrelated.cuda_stream
        assert root.readback([other], as_values=True).wait() == (11,) * 32
        assert not root._loans


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_wait_inside_another_stage_cannot_release_a_new_use():
    torch = _torch()
    side = torch.cuda.Stream()
    src = ti.ndarray(ti.i32, 32)
    ti.interop.torch_cuda_view(src).fill_(19)
    with ti.interop.torch_cuda_pipeline() as pipe, torch.cuda.stream(side):
        ticket = pipe.readback([src], as_values=True)
        with pipe.access(reads=(src,)) as (a,):
            assert ticket.wait() == (19,) * 32
            assert len(pipe._loans) == 1
            with pytest.raises(RuntimeError, match="nested"):
                pipe.retire_completed()
            result = a.clone()
        assert ticket.wait() == (19,) * 32
        assert len(pipe._loans) == 1
    assert result.eq(19).all()
    with pytest.raises(RuntimeError, match="closed"):
        pipe.retire_completed()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_manual_retirement_preserves_unfinished_peer_and_live_reservation(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_retire_completed"]
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    src = ti.ndarray(ti.i32, 64)
    ti.interop.torch_cuda_view(src).fill_(41)
    pending = ti.interop.defer_torch_cuda_read(src)
    with ti.interop.torch_cuda_pipeline() as outer, ti.interop.torch_cuda_pipeline(share=outer) as peer:
        with torch.cuda.stream(a):
            first = outer.readback([src])
        with torch.cuda.stream(b):
            second = peer.readback([src])
        a.synchronize()
        active = outer._tails[b.cuda_stream][1]
        query = torch.cuda.Event.query
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "query", lambda e: e is not active and query(e))
            patch.setattr(torch.cuda.Event, "synchronize", lambda *_: pytest.fail("unexpected host wait"))
            patch.setattr(torch.cuda.Stream, "wait_event", lambda *_: pytest.fail("unexpected dependency"))
            assert peer.retire_completed() == 1
            assert outer.retire_completed() == 0
            assert next(iter(outer._loans))[0] == b.cuda_stream
            assert outer.write_status(src) == "protected"
        assert first.wait()[0].eq(41).all()
        assert len(outer._loans) == 1
        assert second.wait()[0].eq(41).all()
        assert not outer._loans and not pending.closed
        pending.close()


@pytest.mark.parametrize("tail_only", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_ticket_wait_releases_last_native_pin_even_before_pipeline_exit(monkeypatch, tail_only):
    torch = _torch()
    side = torch.cuda.Stream()
    with ti.interop.torch_cuda_pipeline() as pipe:
        a = ti.ndarray(ti.i32, 8192)
        ti.interop.torch_cuda_view(a).fill_(5)
        ti.sync()
        before = core.query_int64("cuda_async_free_calls")
        with torch.cuda.stream(side):
            request = pipe.readback([ti.interop.torch_cuda_view(a)[-1:] if tail_only else a])
        del a
        gc.collect()

        def fail(*args):
            raise LookupError("missing completion")

        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "synchronize", fail)
            with pytest.raises(LookupError, match="missing completion"):
                request.wait()
        assert core.query_int64("cuda_async_free_calls") == before
        assert request.wait()[0].eq(5).all()
        assert core.query_int64("cuda_async_free_calls") == before + 1
        assert request.wait() is request.wait()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_retirement_failure_preserves_loans_and_ticket_does_not_hold_pipeline(monkeypatch):
    torch = _torch()
    side = torch.cuda.Stream()
    src = ti.ndarray(ti.i32, 32)
    ti.interop.torch_cuda_view(src).fill_(17)
    with ti.interop.torch_cuda_pipeline() as pipe, torch.cuda.stream(side):
        ref = weakref.ref(pipe._order)
        request = pipe.readback([src])

        def fail(*args):
            raise LookupError("query failed")

        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Event, "query", fail)
            with pytest.raises(LookupError, match="query failed"):
                pipe.retire_completed()
        assert len(pipe._loans) == 1
        with pipe.access(writes=(src,)) as (dst,):
            dst.zero_()
    del pipe
    gc.collect()
    assert ref() is None
    assert request.wait()[0].eq(17).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_through_reduction_inherits_only_recorded_dependencies(monkeypatch):
    torch = _torch()
    writer, worker, reader = (torch.cuda.Stream() for _ in range(3))
    old, newer = (ti.ndarray(ti.f32, 128) for _ in range(2))
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(writer), pipe.access(writes=(old,)) as (dst,):
            dst.fill_(3)
        with torch.cuda.stream(worker):
            first = pipe.apply(torch.sum, old)
        # Advance both streams before submitting the first readback. A
        # lookup in the real-time wait table would retire newer early.
        with torch.cuda.stream(writer), pipe.access(writes=(newer,)) as (dst,):
            dst.fill_(7)
        with torch.cuda.stream(worker):
            second = pipe.apply(torch.sum, newer)
        with torch.cuda.stream(reader):
            ticket = pipe.readback([first], as_values=True)
        assert len(pipe._loans) == 4
        assert ticket.wait() == (384.0,)
        assert len(pipe._loans) == 2
        assert {k[1] for k in pipe._loans} == {dst.data_ptr()}

        waits = []
        wait = torch.cuda.Stream.wait_event

        def trace(stream, event):
            if stream == reader:
                waits.append(event)
            return wait(stream, event)

        with monkeypatch.context() as patch, torch.cuda.stream(reader):
            patch.setattr(torch.cuda.Stream, "wait_event", trace)
            # The indirect wait already covered the old writer.
            again = pipe.readback([old], as_values=True)
            assert not waits
            last = pipe.readback([second], as_values=True)
            assert waits == [pipe._tails[worker.cuda_stream][1]]
        assert last.wait() == (896.0,)
        assert not pipe._loans
        assert again.wait() == (3.0,) * 128


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_failed_indirect_wait_does_not_claim_a_producer(monkeypatch):
    torch = _torch()
    a, b, c = (torch.cuda.Stream() for _ in range(3))
    src = ti.ndarray(ti.f32, 8)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(a), pipe.access(writes=(src,)) as (v,):
            v.fill_(5)
        with torch.cuda.stream(b):
            loss = pipe.apply(torch.sum, src)
        event = pipe._tails[b.cuda_stream][1]
        wait = torch.cuda.Stream.wait_event

        def fail(stream, marker):
            if marker is event:
                raise LookupError("failed wait")
            return wait(stream, marker)

        with torch.cuda.stream(c), monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", fail)
            with pytest.raises(LookupError, match="failed wait"):
                pipe.readback([loss])
            assert a.cuda_stream not in pipe._seen[c.cuda_stream]
            assert b.cuda_stream not in pipe._seen[c.cuda_stream]
            assert len(pipe._loans) == 2
        with torch.cuda.stream(c):
            assert pipe.readback([loss], as_values=True).wait() == (40.0,)
        assert not pipe._loans


@pytest.mark.parametrize("pack", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_readback_native_views_track_only_selected_bytes(monkeypatch, pack):
    torch = _torch()
    data = ti.ndarray(ti.i64, 32)
    values = ti.interop.torch_cuda_view(data)
    values.fill_(13)
    side, default = torch.cuda.Stream(), torch.cuda.default_stream()
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event
    marks, waits = [], []

    def track(stream, event=None):
        marker = record(stream, event)
        if stream == side:
            marks.append(marker)
        return marker

    def follow(stream, event):
        if stream == default:
            waits.append(event)
        wait(stream, event)

    with ti.interop.torch_cuda_pipeline() as pipe, monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Stream, "record_event", track)
        patch.setattr(torch.cuda.Stream, "wait_event", follow)
        tail = ti.interop.defer_torch_cuda_read(values[-1:])
        with torch.cuda.stream(side):
            torch.cuda._sleep(800000)
            req = pipe.readback([values[-2:-1], tail], pack=pack, as_values=True)
        assert tail.closed and req.copy_count == 1
        assert req.host_bytes == 16 and req.packed_bytes == (16 if pack else 0)
        with pipe.access(writes=(values[:-2],)):
            values[:-2].zero_()
        assert not waits
        with pipe.access(writes=(values[-2:],)):
            values[-2:].fill_(21)
        assert waits == [marks[0]]
    assert req.wait() == (13, 13)
    assert values[-2:].eq(21).all()
