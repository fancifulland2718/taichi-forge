"""Read CUDA pipeline counters without taking unrelated stream tails."""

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
