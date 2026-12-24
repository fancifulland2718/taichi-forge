"""Reentrant checked access during CUDA backward and external handoff."""

from contextlib import nullcontext

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


def _observe_registration(torch, monkeypatch, visit):
    original = torch.Tensor.record_stream
    observed = []

    def register(tensor, stream):
        if not observed:
            observed.append(tensor.data_ptr())
            visit()
        return original(tensor, stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", register)
    return observed


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_backward_reserves_all_late_inputs_before_registering_first_save(monkeypatch, pipeline, accumulate):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["guarded_handoff_registration"]
    weight = torch.ones(32, device="cuda", requires_grad=True)
    saved = torch.full_like(weight, 3)
    storage = torch.full((64,), 5.0, device="cuda")
    upstream = storage[::2]
    outputs = ()
    if accumulate:
        weight.grad = torch.full_like(weight, 2)
        outputs = (weight.grad,)
    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        result = weight * saved

    def observe():
        with pytest.raises(ti.interop.TorchCudaReservedWriteError):
            ti.interop.torch_cuda_zero(storage[-2:])
        if accumulate:
            with pytest.raises(RuntimeError, match="external write"):
                with ti.interop.torch_cuda_access(reads=outputs):
                    pytest.fail("observed an active gradient destination")
        ti.interop.torch_cuda_zero(storage[-1:])

    scope = ti.interop.torch_cuda_pipeline(allow_strided=True) if pipeline else nullcontext()
    with scope as pipe, monkeypatch.context() as patch:
        first = _observe_registration(torch, patch, observe)
        with group.consume(pipeline=pipe, reads=(upstream,), writes=outputs) as targets:
            if accumulate:
                assert targets[0] is weight.grad
                result.backward(upstream)
                grad = weight.grad
            else:
                assert targets is None
                (grad,) = torch.autograd.grad(result, weight, upstream)
        assert first == [saved.data_ptr()]
    assert not storage[-1] and upstream.eq(5).all()
    assert grad.eq(17 if accumulate else 15).all()
    ti.interop.torch_cuda_zero(storage, grad)


@pytest.mark.parametrize("pipeline", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_failed_registration_releases_late_guard_and_preserves_pending_input(monkeypatch, pipeline):
    torch = _torch()
    upstream = torch.full((32,), 5.0, device="cuda")
    other = torch.ones_like(upstream)
    token = ti.interop.defer_torch_cuda_read(other)
    weight = torch.ones_like(upstream, requires_grad=True)
    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        value = weight * other

    def fail():
        with pytest.raises(ti.interop.TorchCudaReservedWriteError):
            ti.interop.torch_cuda_zero(upstream)
        raise ValueError("registration stopped")

    scope = ti.interop.torch_cuda_pipeline() if pipeline else nullcontext()
    with scope as pipe:
        with monkeypatch.context() as patch:
            _observe_registration(torch, patch, fail)
            with pytest.raises(ValueError, match="registration stopped"), group.consume(pipeline=pipe, reads=(token, upstream)):
                pytest.fail("entered backward")
        assert not token.closed and upstream.eq(5).all()
        ti.interop.torch_cuda_zero(upstream)
        with group.consume(pipeline=pipe, reads=(token, upstream)):
            (grad,) = torch.autograd.grad(value, weight, token.tensor)
            assert grad.eq(1).all()
        assert token.closed


@pytest.mark.parametrize("pipeline", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_declared_external_inputs_are_guarded_during_registration(monkeypatch, pipeline):
    torch = _torch()
    left = torch.full((32,), 3.0, device="cuda")
    right = torch.full_like(left, 5)

    def visit():
        with pytest.raises(ti.interop.TorchCudaReservedWriteError):
            ti.interop.torch_cuda_zero(right)

    with monkeypatch.context() as patch:
        first = _observe_registration(torch, patch, visit)
        if pipeline:
            with ti.interop.torch_cuda_pipeline() as pipe:
                result = pipe.apply(torch.add, left, right)
        else:
            with ti.interop.torch_cuda_access(reads=(left, right)):
                result = left + right
    assert first == [left.data_ptr()] and result.eq(8).all()
    ti.interop.torch_cuda_zero(right)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_late_native_input_guard_spans_both_stream_edges(monkeypatch):
    torch = _torch()
    worker = torch.cuda.Stream()
    weight = torch.ones(32, device="cuda", requires_grad=True)
    saved = torch.full_like(weight, 3)
    late = ti.ndarray(ti.f32, 32)
    late.fill(5)
    upstream = ti.interop.torch_cuda_view(late)
    worker.wait_stream(torch.cuda.default_stream())
    with torch.cuda.stream(worker), ti.interop.torch_cuda_saved_group(protect=True) as group:
        value = weight * saved

    edges = []
    wait = torch.cuda.Stream.wait_stream

    def observe(stream, source):
        edges.append(stream.cuda_stream)
        with pytest.raises(ti.interop.TorchCudaReservedWriteError):
            late.fill(0)
        return wait(stream, source)

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Stream, "wait_stream", observe)
        with torch.cuda.stream(worker), group.consume(reads=(late,)):
            (grad,) = torch.autograd.grad(value, weight, upstream)
    assert edges == [worker.cuda_stream, torch.cuda.default_stream().cuda_stream]
    late.fill(0)
    assert grad.eq(15).all()


@pytest.mark.parametrize("defer", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_guards_borrowed_result_until_next_reader(monkeypatch, defer):
    torch = _torch()
    x = torch.full((32,), 4.0, device="cuda")
    y = torch.full_like(x, 9)
    result = torch.empty_like(x)

    def visit():
        with pytest.raises(ti.interop.TorchCudaReservedWriteError):
            ti.interop.torch_cuda_zero(y)

    def register():
        visit()
        if not defer:
            with pytest.raises(RuntimeError, match="external write"):
                with ti.interop.torch_cuda_access(reads=(result,)):
                    pytest.fail("exposed a destination during registration")

    with ti.interop.torch_cuda_pipeline() as pipe:
        with monkeypatch.context() as patch:
            first = _observe_registration(torch, patch, register)
            if defer:
                (pending,) = pipe.defer_call(lambda a, b: b[1:], x, y)
            else:
                with pipe.access(reads=(x, y), writes=(result,)):
                    visit()
                    # The declared writer now owns the destination.
                    ti.interop.torch_cuda_zero(result)
                    result.add_(x + y)
                    (pending,) = pipe.defer_results(y[1:])
            assert first == [x.data_ptr()]
        with pytest.raises(ti.interop.TorchCudaReservedWriteError):
            ti.interop.torch_cuda_zero(y)
        with pipe.access(reads=(pending,)) as (view,):
            observed = view.clone()
        assert pending.closed
        with pipe.access(writes=(y,)):
            y.zero_()
    assert observed.eq(9).all() and not y.count_nonzero()
    if not defer:
        assert result.eq(13).all()
