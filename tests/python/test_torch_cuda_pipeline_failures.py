"""Lost completion markers must not allow early reuse of CUDA storage."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_failed_marker_drains_writer_before_peer_read_and_selective_return(monkeypatch):
    torch = _torch()
    side = torch.cuda.Stream()
    bank = ti.ndarray(ti.i64, 32)
    view = ti.interop.torch_cuda_view(bank)
    view.fill_(7)
    sync = torch.cuda.Stream.synchronize
    waits = []

    def fail(*args):
        raise LookupError("record failed")

    def observe(stream):
        waits.append(stream)
        sync(stream)

    with ti.interop.torch_cuda_pipeline() as root:
        with ti.interop.torch_cuda_pipeline(share=root) as peer:
            with monkeypatch.context() as patch:
                patch.setattr(torch.cuda.Stream, "record_event", fail)
                patch.setattr(torch.cuda.Stream, "synchronize", observe)
                with pytest.raises(LookupError, match="record failed"):
                    with torch.cuda.stream(side), peer.access(writes=(bank,)) as (dst,):
                        torch.cuda._sleep(2000000)
                        dst.fill_(23)
            assert waits == [side]
            peer.return_only(bank)
        with root.access(reads=(bank,)) as (value,):
            assert value.eq(23).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_failed_pipeline_return_waits_for_submitted_prefix(monkeypatch):
    torch = _torch()
    default, side = torch.cuda.default_stream(), torch.cuda.Stream()
    slot = ti.ndarray(ti.i32, 32)
    view = ti.interop.torch_cuda_view(slot)
    view.fill_(3)
    wait = torch.cuda.Stream.wait_event
    sync = torch.cuda.Event.synchronize
    failed, drained = [], []

    def fail(stream, event):
        if stream == default:
            failed.append(event)
            raise LookupError("return failed")
        wait(stream, event)

    def observe(event):
        drained.append(event)
        sync(event)

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Stream, "wait_event", fail)
        patch.setattr(torch.cuda.Event, "synchronize", observe)
        with pytest.raises(LookupError, match="return failed"):
            with ti.interop.torch_cuda_pipeline() as pipe:
                with torch.cuda.stream(side), pipe.access(writes=(slot,)) as (dst,):
                    torch.cuda._sleep(2000000)
                    dst.fill_(5)
        assert len(failed) == 1 and drained == failed
    assert view.eq(5).all()
