"""A coordinator can request backward without taking ownership of the forward stream."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@pytest.mark.parametrize("role", ["distinct", "default_caller", "default_forward", "local"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_group_dispatches_joint_backward_on_forward_stream(monkeypatch, role):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["saved_group_call_backward"]
    default = torch.cuda.default_stream()
    caller = default if role == "default_caller" else torch.cuda.Stream()
    owner = default if role == "default_forward" else caller if role == "local" else torch.cuda.Stream()
    with torch.cuda.stream(owner):
        a = torch.full((256,), 3.0, device="cuda")
        b = torch.full_like(a, 5.0)
        w = torch.ones_like(a, requires_grad=True)
        with ti.interop.torch_cuda_saved_group(protect=True) as first:
            x = a * w
        with ti.interop.torch_cuda_saved_group(protect=True) as second:
            y = b * w
        loss = x + y

    with torch.cuda.stream(caller):
        torch.cuda._sleep(1000000)
        tail = torch.full((512,), 2.0, device="cuda")[::2]
        token = ti.interop.defer_torch_cuda_read(tail, allow_strided=True)
        seen = []
        register = torch.Tensor.record_stream

        def record(t, stream):
            if stream == caller and t is gradient[0]:
                seen.append(t.data_ptr())
                with pytest.raises(RuntimeError, match="reserved"):
                    ti.interop.torch_cuda_zero(a)
            register(t, stream)

        gradient = [None]

        def backward(dy):
            assert torch.cuda.current_stream() == owner
            assert dy is token.tensor and dy.data_ptr() == tail.data_ptr() and dy.stride() == (2,)
            (gradient[0],) = torch.autograd.grad(loss, w, dy)
            return None, gradient[0]

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "record_stream", record)
            patch.setattr(torch.cuda.Stream, "synchronize", lambda *_: pytest.fail("host wait"))
            empty, grad = first.call_backward(backward, token, also=(second,))
        assert seen == ([] if owner == caller else [grad.data_ptr()])
        assert token.closed and empty is None and torch.cuda.current_stream() == caller
        ti.interop.torch_cuda_zero(a, b, tail)
        torch.testing.assert_close(grad, torch.full_like(grad, 16.0))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_group_rejects_cross_owner_and_aliased_results():
    torch = _torch()
    other = torch.cuda.Stream()
    with torch.cuda.stream(other):
        a = torch.ones(4, device="cuda")
        w = torch.ones_like(a, requires_grad=True)
        with ti.interop.torch_cuda_saved_group(protect=True) as first:
            y = a * w
    with ti.interop.torch_cuda_saved_group(protect=True) as second:
        other_leaf = torch.ones(4, device="cuda", requires_grad=True)
        z = other_leaf.square()
    with pytest.raises(RuntimeError, match="collecting thread"):
        first.call_backward(lambda: pytest.fail("mixed owners"), also=(second,))
    with pytest.raises(RuntimeError, match="collecting thread"), first.consume():
        pytest.fail("ordinary consume still requires the owner")
    tail = torch.ones_like(w)
    token = ti.interop.defer_torch_cuda_read(tail)
    with pytest.raises(TypeError, match="callable"):
        first.call_backward(None, token)
    with pytest.raises(ValueError, match="storage|export"):
        first.call_backward(lambda _: pytest.fail("foreign alias"), torch.from_dlpack(tail))
    with ti.interop.torch_cuda_saved_values() as unknown:
        with pytest.raises(RuntimeError, match="saved groups"):
            first.call_backward(lambda: pytest.fail("unknown stream"), also=(unknown,))
        with pytest.raises(RuntimeError, match="saved group"):
            unknown.call_backward(lambda: pytest.fail("no collector"))
    assert not token.closed
    for result in (a, tail, a[:0], tail[1:]):
        with pytest.raises(ValueError, match="fresh"):
            first.call_backward(lambda _: result, tail)
    with pytest.raises(ValueError, match="detached"):
        first.call_backward(lambda: y.clone())
    (grad,) = first.call_backward(lambda dy: torch.autograd.grad(y, w, dy), token)
    assert token.closed and grad.eq(1).all()
    assert second.call_backward(lambda: torch.autograd.grad(z.sum(), other_leaf))[0].eq(2).all()


@pytest.mark.parametrize("fail", ["entry", "operation", "registration", "return"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_group_backward_protects_late_reads_through_failed_handoff(monkeypatch, fail):
    torch = _torch()
    caller, owner = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(owner):
        a = torch.ones(16, device="cuda")
        w = torch.ones_like(a, requires_grad=True)
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            y = w * a
    with torch.cuda.stream(caller):
        tail = torch.full_like(a, 2)
        token = ti.interop.defer_torch_cuda_read(tail)
        wait, sync, register = torch.cuda.Stream.wait_stream, torch.cuda.Stream.synchronize, torch.Tensor.record_stream
        seen = []

        def protected():
            for t in (a, tail):
                with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(t,)):
                    pytest.fail("early reuse")

        def edge(dst, src):
            if (dst, src) == (owner, caller) and fail == "entry":
                protected()
                raise LookupError(fail)
            if (dst, src) == (caller, owner):
                protected()
                if fail == "return":
                    raise LookupError(fail)
            return wait(dst, src)

        def drain(stream):
            assert stream == owner
            protected()
            seen.append("drain")
            return sync(stream)

        def record(t, stream):
            if stream == caller and fail == "registration":
                protected()
                raise LookupError(fail)
            register(t, stream)

        def run(v):
            seen.append("body")
            result = torch.autograd.grad(y, w, v)
            if fail == "operation":
                raise LookupError(fail)
            return result

        with monkeypatch.context() as patch, pytest.raises(LookupError, match=fail):
            patch.setattr(torch.cuda.Stream, "wait_stream", edge)
            patch.setattr(torch.cuda.Stream, "synchronize", drain)
            patch.setattr(torch.Tensor, "record_stream", record)
            group.call_backward(run, token)
        assert torch.cuda.current_stream() == caller
        assert seen == ([] if fail == "entry" else ["body", "drain"] if fail == "return" else ["body"])
        if fail == "entry":
            assert not token.closed
            group.call_backward(run, token)
        assert token.closed
        ti.interop.torch_cuda_zero(a, tail)
