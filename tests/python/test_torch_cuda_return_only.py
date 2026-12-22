"""Return only selected ranges from a linked CUDA scope."""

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


def _trace_default(torch, monkeypatch):
    default = torch.cuda.default_stream()
    waits = []
    wait = torch.cuda.Stream.wait_event

    def trace(stream, event):
        if stream == default:
            waits.append(event)
        return wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace)
    return waits


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_return_includes_peer_readers_but_excludes_unrelated_tail(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_return_only"]
    data = torch.full((128,), 2.0, device="cuda")
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    waits = _trace_default(torch, monkeypatch)
    with ti.interop.torch_cuda_pipeline() as parent:
        with ti.interop.torch_cuda_pipeline(share=parent, allow_strided=True) as child:
            child.return_only(data[-2:-1])
            with torch.cuda.stream(a):
                square = child.apply(torch.square, data[::2])
                first = child._tails[a.cuda_stream][1]
                negated = child.apply(torch.neg, data[:16])
                later = child._tails[a.cuda_stream][1]
            with torch.cuda.stream(b):
                second = parent.apply(torch.neg, data[-8:])
                peer = parent._tails[b.cuda_stream][1]
            assert not waits
        assert waits == [first, peer]
        parent.launch_batch([(_fill, (data, 9.0))])
        assert waits == [first, peer, later]
    assert square.eq(4).all() and negated.eq(-2).all() and second.eq(-2).all()
    assert data.eq(9).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_nondefault_return_releases_only_ordered_loans():
    torch = _torch()
    owner, a, b = (torch.cuda.Stream() for _ in range(3))
    chosen, delayed = [ti.ndarray(ti.f32, 256) for _ in range(2)]
    with ti.interop.torch_cuda_pipeline() as parent:
        with torch.cuda.stream(owner), ti.interop.torch_cuda_pipeline(share=parent) as child:
            for stream, target, value in ((a, chosen, 2), (b, delayed, 3)):
                with torch.cuda.stream(stream), child.access(writes=(target,)) as (dst,):
                    torch.cuda._sleep(1000000)
                    dst.fill_(value)
            assert len(parent._loans) == 2
            child.return_only(chosen)
        assert len(parent._loans) == 1 and next(iter(parent._loans))[0] == b.cuda_stream
        with torch.cuda.stream(owner):
            delivered = ti.interop.torch_cuda_view(chosen).square()
        result = parent.apply(torch.square, delayed)
    assert not parent._loans
    owner.synchronize()
    assert delivered.eq(4).all() and result.eq(9).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_empty_return_retires_only_previous_default_stream_loans():
    torch = _torch()
    worker = torch.cuda.Stream()
    dest = torch.empty(128, device="cuda")
    results = []
    with ti.interop.torch_cuda_pipeline() as parent:
        for i in range(8):
            src = torch.from_dlpack(torch.full_like(dest, i + 1))
            with ti.interop.torch_cuda_pipeline(share=parent) as child:
                with torch.cuda.stream(worker), child.access(reads=(src,), writes=(dest,)):
                    torch.square(src, out=dest)
                del src
                child.return_only()
            # The previous result went back to the default stream, but
            # the latest read on the same worker has no return edge yet.
            assert len(parent._loans) == 1
            key = next(iter(parent._loans))
            assert parent._history[key] == parent._tails[worker.cuda_stream]
            results.append(parent.apply(torch.neg, dest))
    assert not parent._loans
    for i, result in enumerate(results):
        assert result.eq(-((i + 1) ** 2)).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_empty_return_transfers_last_backward_and_deferred_result():
    torch = _torch()
    worker = torch.cuda.Stream()
    slot = torch.full((128,), 2.0, device="cuda")
    x = torch.ones_like(slot, requires_grad=True)
    with ti.interop.torch_cuda_pipeline() as engine:
        with ti.interop.torch_cuda_pipeline(share=engine) as forward:
            with torch.cuda.stream(worker), forward.access(reads=(slot, x)):
                with ti.interop.torch_cuda_saved_group(protect=True) as saves:
                    loss = (x * slot).sum()
            forward.return_only(slot)
        for keep in (True, False):
            with pytest.raises(RuntimeError, match="saved for backward"):
                engine.launch_batch([(_fill, (slot, 9.0))])
            with ti.interop.torch_cuda_pipeline(share=engine) as train:
                with torch.cuda.stream(worker), saves.consume(pipeline=train):
                    torch.cuda._sleep(1000000)
                    (grad,) = torch.autograd.grad(loss, x, retain_graph=keep)
                    (reader,) = train.defer_results(grad)
                if keep:
                    train.return_only(reader)
                else:
                    train.return_only()
            assert not reader.closed
            with pytest.raises(RuntimeError, match="deferred"):
                engine.launch_batch([(_fill, (grad, 9.0))])
            if keep:
                first = engine.apply(torch.square, reader)
            else:
                engine.launch_batch([(_fill, (slot, 9.0))])
                last = engine.apply(torch.square, reader)
    assert first.eq(4).all() and last.eq(4).all() and slot.eq(9).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_exceptions_and_last_exit_restore_full_join(monkeypatch):
    torch = _torch()
    data = torch.ones(128, device="cuda")
    worker = torch.cuda.Stream()
    waits = _trace_default(torch, monkeypatch)
    with ti.interop.torch_cuda_pipeline() as root:
        with pytest.raises(RuntimeError, match="linked"):
            root.return_only()
        with pytest.raises(ArithmeticError):
            with ti.interop.torch_cuda_pipeline(share=root) as child:
                child.return_only()
                with torch.cuda.stream(worker), child.access(writes=(data,)):
                    data.add_(1)
                    raise ArithmeticError
        assert len(waits) == 1
        with ti.interop.torch_cuda_pipeline(share=root) as child:
            with child.access(reads=(data,)):
                with pytest.raises(RuntimeError, match="nested"):
                    root.return_only()
            with pytest.raises(TypeError):
                child.return_only(data, torch.empty(1))
            child.return_only()
            with pytest.raises(RuntimeError, match="already"):
                child.return_only(data)
            root.return_only()
            with torch.cuda.stream(worker), child.access(writes=(data,)):
                data.add_(2)
        assert len(waits) == 1
    assert len(waits) == 2 and data.eq(4).all()
    with pytest.raises(RuntimeError, match="closed"):
        child.return_only(data)
