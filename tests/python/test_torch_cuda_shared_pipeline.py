"""Explicit cooperation between independent CUDA pipeline scopes."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@ti.kernel
def _fill(a: ti.types.ndarray(ti.f32, 1), value: ti.f32):
    for i in a:
        a[i] = value


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_shared_pipeline_waits_for_last_reader_not_worker_tail(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["shared_pipeline_order"]
    worker = torch.cuda.Stream()
    slot = ti.ndarray(ti.f32, 128)
    alias = ti.interop.torch_cuda_view(slot)
    out = torch.empty_like(alias)
    ti.interop.launch_torch_batch([(_fill, (slot, 2.0))])
    with ti.interop.torch_cuda_pipeline() as producer, ti.interop.torch_cuda_pipeline(share=producer) as consumer:
        token = ti.interop.defer_torch_cuda_read(slot)
        with pytest.raises(ArithmeticError):
            with torch.cuda.stream(worker), consumer.access(reads=(token,), writes=(out,)) as (src, dst):
                torch.square(src, out=dst)
                raise ArithmeticError
        assert token.closed
        reader = consumer._tails[worker.cuda_stream][1]
        with torch.cuda.stream(worker), consumer.access(reads=(out,)):
            pass
        waits = []
        wait = torch.cuda.Stream.wait_event

        def trace(stream, event):
            waits.append(event)
            return wait(stream, event)

        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", trace)
            patch.setattr(type(reader), "query", lambda event: event is not reader)
            assert producer.write_status(slot) == "pending"
            assert not waits
            producer.launch_batch([(_fill, (slot, 9.0))])
            assert waits == [reader]
    assert out.eq(4).all() and alias.eq(9).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_shared_last_backward_and_snapshot():
    torch = _torch()
    trainer, writer = torch.cuda.Stream(), torch.cuda.Stream()
    slot = torch.empty(1024, device="cuda")
    x = torch.ones_like(slot, requires_grad=True)
    with ti.interop.torch_cuda_pipeline() as sim, ti.interop.torch_cuda_pipeline(share=sim) as train:
        values = []
        for snapshot in (False, True):
            with torch.cuda.stream(writer), sim.access(writes=(slot,)):
                torch.cuda._sleep(1000000)
                slot.fill_(2)
            with torch.cuda.stream(trainer), train.access(reads=(slot, x)):
                with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(slot,) if snapshot else ()) as group:
                    loss = (slot * x).sum()
            assert group.snapshot_bytes == slot.nbytes * int(snapshot)
            if snapshot:
                sim.launch_batch([(_fill, (slot, 9.0))])
            for retain in (True, False):
                if not snapshot:
                    assert sim.write_status(slot) == "protected"
                    with pytest.raises(RuntimeError, match="saved for backward"):
                        sim.launch_batch([(_fill, (slot, 9.0))])
                with torch.cuda.stream(trainer), group.consume(pipeline=train):
                    torch.cuda._sleep(1000000)
                    (grad,) = torch.autograd.grad(loss, x, retain_graph=retain)
                    train.publish(grad)
                if not retain and not snapshot:
                    sim.launch_batch([(_fill, (slot, 9.0))])
                with torch.cuda.stream(writer):
                    value = sim.apply(torch.square, grad)
                values.append(value)
    assert all(v.eq(4).all() for v in values) and slot.eq(9).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_shared_entry_and_exit_refresh_worker_dependencies():
    torch = _torch()
    owner, worker = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.full((256,), 3.0, device="cuda")
    with ti.interop.torch_cuda_pipeline() as outer:
        with torch.cuda.stream(worker):
            initial = outer.apply(torch.neg, x)
        with torch.cuda.stream(owner):
            torch.cuda._sleep(1000000)
            ready = torch.full_like(x, 2.0)
            with ti.interop.torch_cuda_pipeline(share=outer) as inner:
                with torch.cuda.stream(worker):
                    square = outer.apply(torch.square, ready)
                with ti.interop.torch_cuda_pipeline(share=inner) as third:
                    last = third.apply(torch.add, square, initial)
            returned = last.clone()
        with torch.cuda.stream(worker):
            final = outer.apply(torch.square, last)
        with pytest.raises(RuntimeError, match="closed"):
            inner.apply(torch.square, x)
    assert returned.eq(1).all() and final.eq(1).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_sharing_keeps_scope_validation_and_strict_layout():
    torch = _torch()
    x = torch.ones(128, device="cuda")
    with pytest.raises(TypeError, match="pipeline"):
        with ti.interop.torch_cuda_pipeline(share=True):
            pass
    with ti.interop.torch_cuda_pipeline() as sim, ti.interop.torch_cuda_pipeline(share=sim, allow_strided=True) as other:
        with sim.access(reads=(x,)):
            with pytest.raises(RuntimeError, match="nested"):
                other.apply(torch.neg, x)
            with pytest.raises(RuntimeError, match="nested"):
                with ti.interop.torch_cuda_pipeline(share=other):
                    pass
            with pytest.raises(RuntimeError, match="active"):
                other.publish(x.clone())
        with pytest.raises(BufferError, match="compact"):
            sim.apply(torch.neg, x[::2])
        result = other.apply(torch.neg, x[::2])
    with pytest.raises(RuntimeError, match="closed"):
        with ti.interop.torch_cuda_pipeline(share=sim):
            pass
    assert result.eq(-1).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_shared_retirement_and_handoff_after_peer_exit(monkeypatch):
    torch = _torch()
    default, writer, reader = torch.cuda.default_stream(), torch.cuda.Stream(), torch.cuda.Stream()
    data = torch.zeros(512, device="cuda")
    old = data.detach()
    with ti.interop.torch_cuda_pipeline() as outer:
        with ti.interop.torch_cuda_pipeline(share=outer) as peer:
            # Force several history sweeps from both sides of the handoff.
            for i in range(256):
                scope = peer if i % 2 else outer
                with scope.access(writes=(data[i:i + 1],)):
                    data[i].fill_(i)
                if i % 32 == 0:
                    default.synchronize()
            assert len(outer._history) < 128
            with ti.interop.from_dlpack(data) as imported:
                data.set_(torch.ones_like(old))
                with torch.cuda.stream(writer), peer.access(writes=(imported,)) as (dest,):
                    dest.fill_(5)
                stamp = peer._tails[writer.cuda_stream][1]
                token = ti.interop.defer_torch_cuda_read(imported)
        # A return edge to the default stream does not cover a different
        # worker that was already eligible to submit in the outer scope.
        waits = []
        wait = torch.cuda.Stream.wait_event

        def trace(stream, event):
            waits.append(event)
            return wait(stream, event)

        monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace)
        with torch.cuda.stream(reader):
            result = outer.apply(torch.square, token)
        assert stamp in waits
    assert result.eq(25).all() and data.eq(1).all()
