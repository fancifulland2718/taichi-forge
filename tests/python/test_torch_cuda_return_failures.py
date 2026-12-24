"""Recover the submitted prefix before releasing caller or native storage."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_record_failure_drains_plain_torch_stream(monkeypatch):
    torch = _torch()
    side = torch.cuda.Stream()
    value = torch.full((16,), 7, device="cuda")
    record, sync = torch.cuda.Stream.record_event, torch.cuda.Stream.synchronize
    drained = []

    def fail(stream, *args):
        if stream == side:
            raise LookupError("worker record")
        return record(stream, *args)

    def trace(stream):
        drained.append(stream)
        sync(stream)

    with monkeypatch.context() as patch, ti.interop.torch_cuda_workers() as workers:
        patch.setattr(torch.cuda.Stream, "record_event", fail)
        patch.setattr(torch.cuda.Stream, "synchronize", trace)
        with pytest.raises(LookupError, match="worker record"), workers.on(side):
            torch.cuda._sleep(2000000)
            value.fill_(23)
    assert drained == [side]
    assert value.eq(23).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_failed_final_wait_covers_all_unreturned_prefixes(monkeypatch):
    torch = _torch()
    owner, side, third = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    default = torch.cuda.default_stream()
    bank = ti.ndarray(ti.i32, 16)
    wait, sync = torch.cuda.Stream.wait_event, torch.cuda.Event.synchronize
    drained = []

    def fail(stream, event):
        if stream == owner:
            raise LookupError("owner wait")
        wait(stream, event)

    def trace(event):
        drained.append(event)
        sync(event)

    with torch.cuda.stream(owner):
        value = torch.full((16,), 7, device="cuda", dtype=torch.int32)
        extra = torch.empty_like(value)
        with monkeypatch.context() as patch, pytest.raises(LookupError, match="owner wait"):
            with ti.interop.torch_cuda_workers() as workers:
                # This native write needs only the owner return edge.
                result = workers.apply(default, torch.neg, value, out=bank)
                with workers.on(side):
                    torch.cuda._sleep(2000000)
                    extra.fill_(23)
                unrelated = side.record_event()
                square = workers.apply(third, torch.square, value)
                patch.setattr(torch.cuda.Stream, "wait_event", fail)
                patch.setattr(torch.cuda.Event, "synchronize", trace)
        assert len(drained) == 3 and unrelated not in drained
        assert result.eq(-7).all() and extra.eq(23).all() and square.eq(49).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_failed_return_preserves_native_and_later_torch_access(monkeypatch):
    torch = _torch()
    owner, side = torch.cuda.Stream(), torch.cuda.Stream()
    default = torch.cuda.default_stream()
    bank = ti.ndarray(ti.i32, 16)
    wait, sync = torch.cuda.Stream.wait_event, torch.cuda.Event.synchronize
    drained = []

    def fail(stream, event):
        if stream == default:
            raise LookupError("native wait")
        wait(stream, event)

    def trace(event):
        drained.append(event)
        sync(event)

    with torch.cuda.stream(owner):
        x = torch.full((16,), 7, device="cuda", dtype=torch.int32)
        extra = torch.empty_like(x)
        with monkeypatch.context() as patch, pytest.raises(LookupError, match="native wait"):
            with ti.interop.torch_cuda_workers() as workers:
                out = workers.apply(side, torch.neg, x, out=bank)
                with workers.on(side):
                    torch.cuda._sleep(2000000)
                    extra.fill_(23)
                later = side.record_event()
                patch.setattr(torch.cuda.Stream, "wait_event", fail)
                patch.setattr(torch.cuda.Event, "synchronize", trace)
        assert len(drained) == 1 and later not in drained
        assert extra.eq(23).all() and out.eq(-7).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_access_and_batch_failed_return_drain_only_the_issuing_stream(monkeypatch):
    torch = _torch()
    default, side = torch.cuda.default_stream(), torch.cuda.Stream()
    bank = ti.ndarray(ti.i32, 16)
    wait, sync = torch.cuda.Stream.wait_stream, torch.cuda.Stream.synchronize
    drained = []

    @ti.kernel
    def fill(dst: ti.types.ndarray(ti.i32, 1)):
        for i in dst:
            dst[i] = 31

    def fail(stream, source):
        if stream == recipient:
            raise LookupError("return")
        wait(stream, source)

    def trace(stream):
        drained.append(stream)
        sync(stream)

    with monkeypatch.context() as patch, torch.cuda.stream(side):
        patch.setattr(torch.cuda.Stream, "wait_stream", fail)
        patch.setattr(torch.cuda.Stream, "synchronize", trace)
        recipient = default
        with pytest.raises(LookupError, match="return"), ti.interop.torch_cuda_access(writes=(bank,)) as (x,):
            torch.cuda._sleep(2000000)
            x.fill_(23)
        assert drained == [side] and x.eq(23).all()
        recipient = side
        with pytest.raises(LookupError, match="return"):
            ti.interop.launch_torch_batch([(fill, (bank,))])
        assert drained == [side, default] and x.eq(31).all()
