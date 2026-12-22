"""Explicit last uses on independent CUDA streams."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_uses_latest_event_even_on_partial_failure(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["worker_handoff"]

    @ti.kernel
    def observe(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            y[i] = x[i] + 1

    owner, first, second = (torch.cuda.Stream() for _ in range(3))
    src = torch.full((128,), 3.0, device="cuda")
    dst = torch.zeros_like(src)
    result = torch.empty_like(src)
    observe(dst, result)
    read = ti.interop.defer_torch_cuda_read(src)
    recorded, joined = [], []
    record = torch.cuda.Stream.record_event
    wait = torch.cuda.Stream.wait_event

    def trace_record(stream, *args, **kwargs):
        event = record(stream, *args, **kwargs)
        if stream in (first, second):
            recorded.append(event)
        return event

    def trace_wait(stream, event):
        if stream == owner:
            joined.append(event)
        return wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "record_event", trace_record)
    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace_wait)
    with pytest.raises(LookupError, match="partial"), torch.cuda.stream(owner):
        with ti.interop.torch_cuda_access(reads=(read,), writes=(dst,)) as (x, y):
            joined.clear()
            with ti.interop.torch_cuda_workers() as workers:
                try:
                    with workers.on(first):
                        y[:64].zero_()
                    with workers.on(first):
                        torch.square(x[:64], out=y[:64])
                    with workers.on(second):
                        torch.cuda._sleep(2000000)
                        torch.square(x[64:], out=y[64:])
                        raise LookupError("partial")
                finally:
                    assert torch.cuda.current_stream() == owner
                    assert not joined and not read.closed
                    second.record_event()  # Unrelated tail, outside the last shared use.
    assert read.closed and len(recorded) == 4
    assert joined == [recorded[1], recorded[2]]
    ti.interop.launch_torch_batch([(observe, (dst, result))])
    torch.testing.assert_close(result, torch.full_like(result, 10))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_workers_and_backward_use_owning_stream():
    torch = _torch()
    owner, first, second = (torch.cuda.Stream() for _ in range(3))
    src = torch.full((128,), 2.0, device="cuda")
    target = torch.empty_like(src)
    weight = torch.ones_like(src, requires_grad=True)
    late = torch.full_like(src, 3)
    upstream = torch.empty_like(src)
    read = ti.interop.defer_torch_cuda_read(src)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(owner), pipe.access(reads=(read,), writes=(target,)) as (x, y):
            with ti.interop.torch_cuda_workers() as workers:
                for stream, a, b in zip((first, second), x.chunk(2), y.chunk(2)):
                    with workers.on(stream):
                        torch.square(a, out=b)
    assert read.closed
    extra = ti.interop.defer_torch_cuda_read(late)
    with torch.cuda.stream(owner):
        with ti.interop.torch_cuda_saved_values() as saves:
            loss = target * weight
        with saves.consume(reads=(extra,)):
            with ti.interop.torch_cuda_workers() as workers:
                with workers.on(second):
                    with pytest.raises(RuntimeError, match="saved for backward"):
                        with ti.interop.torch_cuda_access(writes=(target.detach(),)):
                            pytest.fail("saved target was writable")
                    torch.square(extra.tensor, out=upstream)
            (grad,) = torch.autograd.grad(loss, weight, grad_outputs=upstream)
    assert extra.closed
    torch.testing.assert_close(grad, torch.full_like(grad, 36))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_scope_rejects_invalid_submissions_and_restores_owner():
    torch = _torch()
    owner = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    with ti.interop.torch_cuda_workers() as workers:
        with pytest.raises(TypeError, match="CUDA stream"), workers.on(object()):
            pytest.fail("invalid stream")
        with torch.cuda.stream(side), pytest.raises(RuntimeError, match="entering stream"), workers.on(owner):
            pytest.fail("wrong caller")
        with workers.on(side):
            assert torch.cuda.current_stream() == side
            with pytest.raises(RuntimeError, match="nest"), workers.on(side):
                pytest.fail("nested submission")
        with workers.on(owner):
            assert torch.cuda.current_stream() == owner
    with pytest.raises(RuntimeError, match="closed"), workers.on(side):
        pytest.fail("reuse after close")
