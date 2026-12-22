"""Order backward outputs within the same CUDA pipeline as their consumers."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@ti.kernel
def _sum(a: ti.types.ndarray(ti.f32, 1), b: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
    for i in out:
        out[i] = a[i] + b[i]


@ti.kernel
def _fill(x: ti.types.ndarray(ti.f32, 1), value: ti.f32):
    for i in x:
        x[i] = value


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_publish_joint_gradients_waits_for_producer_once(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_publish"]
    worker = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    x = torch.full((1024,), 3.0, device="cuda")
    w = torch.full_like(x, 2, requires_grad=True)
    v = torch.full_like(x, 4, requires_grad=True)
    late = torch.full_like(x, 5)
    out = torch.empty_like(x)
    other = torch.empty_like(x)
    waits = []
    events = []
    wait, record = torch.cuda.Stream.wait_event, torch.cuda.Stream.record_event

    def trace(stream, event):
        if stream.cuda_stream == default.cuda_stream:
            waits.append(event)
        return wait(stream, event)

    def capture(stream, *args, **kwargs):
        event = record(stream, *args, **kwargs)
        if stream.cuda_stream == worker.cuda_stream:
            events.append(event)
        return event

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace)
    monkeypatch.setattr(torch.cuda.Stream, "record_event", capture)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(worker), pipe.access(reads=(x, w, v)):
            with ti.interop.torch_cuda_saved_group(protect=True) as group:
                y = x * w + v * w
        token = ti.interop.defer_torch_cuda_read(late)
        with pytest.raises(LookupError, match="after publication"):
            with torch.cuda.stream(worker), group.consume(pipeline=pipe, reads=(token,)):
                torch.cuda._sleep(2000000)
                dw, dv = torch.autograd.grad(y, (w, v), grad_outputs=token.tensor)
                pipe.publish(dw, dv)
                raise LookupError("after publication")
        assert token.closed
        ready = events[-1]
        with torch.cuda.stream(worker), pipe.access(writes=(late,)):
            late.zero_()
        waits.clear()
        pipe.launch_batch([(_fill, (other, 7.0))])
        assert not waits
        pipe.launch_batch([(_sum, (dw, dv, out))])
        pipe.launch_batch([(_sum, (dv, dw, other))])
        assert waits == [ready]
    assert waits == [ready, events[-1]]
    torch.testing.assert_close(out, torch.full_like(out, 45))
    torch.testing.assert_close(other, out)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_publish_sibling_on_new_storage_and_delayed_external_reader():
    torch = _torch()
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.full((128,), 2.0, device="cuda")
        out = torch.empty_like(x)
        with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
            with torch.cuda.stream(first), pipe.access(reads=(x,)):
                torch.cuda._sleep(2000000)
                pair = torch.stack((x, x + 2), dim=1)
                pipe.publish(pair[:, 0])
            other = pair[:, 1]
            future = ti.interop.defer_torch_cuda_read(other, allow_strided=True)
            with pytest.raises(RuntimeError, match="deferred"):
                pipe.launch_batch([(_fill, (pair.flatten(), -1.0))])
            with torch.cuda.stream(second), pipe.access(reads=(future,), writes=(out,)) as (source, target):
                torch.cuda._sleep(2000000)
                target.copy_(source)
            assert future.closed
            pipe.launch_batch([(_fill, (pair.flatten(), -1.0))])
        torch.testing.assert_close(out, torch.full_like(out, 4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_publish_rejects_invalid_ownership_stream_and_cotangent_alias():
    torch = _torch()
    x = torch.ones(64, device="cuda")
    w = torch.ones_like(x, requires_grad=True)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(RuntimeError, match="active"):
            pipe.publish(x)
        with pipe.access(reads=(x[:8],)):
            with pytest.raises(ValueError, match="fresh"):
                pipe.publish(x[8:])
            with pytest.raises(TypeError, match="Torch"):
                pipe.publish(torch.ones_like(x), None)
            with pytest.raises(BufferError, match="compact"):
                pipe.publish(torch.ones_like(x)[::2])
            with pytest.raises(ValueError, match="Torch-owned"):
                pipe.publish(torch.from_dlpack(torch.ones_like(x)))
            with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"):
                pipe.publish(x)
        with pipe.access(reads=(w,)), ti.interop.torch_cuda_saved_values() as saves:
            y = w + 1
        with saves.consume(pipeline=pipe, reads=(x,)):
            (grad,) = torch.autograd.grad(y, w, grad_outputs=x)
            assert grad.data_ptr() == x.data_ptr()
            with pytest.raises(ValueError, match="fresh"):
                pipe.publish(grad)
    with pytest.raises(RuntimeError, match="active"):
        pipe.publish(x)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_declared_backward_accumulation_and_preflight():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["backward_writes"]
    w = torch.ones(128, device="cuda", requires_grad=True)
    x = torch.full_like(w, 3)
    late = torch.full_like(w, 2)
    buf = torch.zeros_like(w)
    w.grad = buf
    out = torch.empty_like(w)
    worker = torch.cuda.Stream()
    with ti.interop.torch_cuda_pipeline() as pipe:
        pipe.launch_batch([(_fill, (buf, 5.0))])
        with torch.cuda.stream(worker), pipe.access(reads=(x, w)), ti.interop.torch_cuda_saved_group(protect=True) as g:
            result = x * w
        with torch.cuda.stream(worker):
            token = ti.interop.defer_torch_cuda_read(late)
            with pytest.raises(TypeError, match="writes"), g.consume(pipeline=pipe, writes=buf):
                pytest.fail("single write")
            with pytest.raises(RuntimeError, match="saved"), g.consume(pipeline=pipe, reads=(token,), writes=(x,)):
                pytest.fail("write to save")
            with pytest.raises(BufferError, match="disjoint"), g.consume(pipeline=pipe, reads=(out,), writes=(out,)):
                pytest.fail("cotangent alias")
            assert not token.closed
            with g.consume(pipeline=pipe, reads=(token,), writes=(buf,)) as (dest,):
                assert dest is buf
                torch.cuda._sleep(2000000)
                result.backward(token.tensor)
                assert w.grad is dest
                with pytest.raises(RuntimeError, match="external write"):
                    ti.interop.launch_torch_batch([(_sum, (dest, dest, out))])
        assert token.closed
        pipe.launch_batch([(_sum, (buf, buf, out))])
    torch.testing.assert_close(out, torch.full_like(out, 22))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_backward_import_retains_old_destination_and_returns_on_failure():
    torch = _torch()
    w = torch.ones(64, device="cuda", requires_grad=True)
    x = torch.full_like(w, 7)
    storage = torch.zeros_like(w)
    owner = storage.detach()
    fresh = torch.zeros_like(w)
    out = torch.empty_like(w)
    worker = torch.cuda.Stream()
    with ti.interop.from_dlpack(owner) as imported:
        owner.set_(fresh)
        with torch.cuda.stream(worker), ti.interop.torch_cuda_access(w, x):
            with ti.interop.torch_cuda_saved_values() as saves:
                y = x * w
        with torch.cuda.stream(worker):
            with pytest.raises(BufferError, match="disjoint"), saves.consume(writes=(storage, imported)):
                pytest.fail("two aliases")
            with pytest.raises(LookupError, match="partial"):
                with saves.consume(writes=(imported,)) as (dest,):
                    torch.cuda._sleep(2000000)
                    (grad,) = torch.autograd.grad(y.sum(), w)
                    dest[:32].copy_(grad[:32])
                    raise LookupError("partial")
    ti.interop.launch_torch_batch([(_sum, (storage, fresh, out))])
    torch.testing.assert_close(out[:32], torch.full_like(out[:32], 7))
    torch.testing.assert_close(out[32:], torch.zeros_like(out[32:]))
    torch.testing.assert_close(fresh, torch.zeros_like(fresh))
