"""Read-only CUDA inputs captured by a mixed submission."""

import gc
import weakref
from contextlib import nullcontext

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_captured_views_share_registration_but_guard_each_range(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["submission_reads"]
    caller, default = torch.cuda.Stream(), torch.cuda.default_stream()
    record, wait = torch.Tensor.record_stream, torch.cuda.Stream.wait_stream
    events, registrations = [], []

    def handoff(dst, src):
        events.append((dst, src))
        wait(dst, src)

    def track(t, stream):
        registrations.append((id(t), stream))
        record(t, stream)

    with torch.cuda.stream(caller):
        a = torch.ones(4, device="cuda")
        buf = torch.arange(32, device="cuda", dtype=torch.float32)
        first, second = buf[:8:2], buf[16:24:2]
        state = [first, second, None, a[1:]]

        def body(value, optional):
            assert value is a and optional is None and torch.cuda.current_stream() == default
            assert registrations == [(id(a), default), (id(first), default)]
            # Nested access probes register their own inputs independently.
            patch.setattr(torch.Tensor, "record_stream", record)
            for t in (first, second, a):
                with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(t,)):
                    pytest.fail("unguarded capture")
            with ti.interop.torch_cuda_access(writes=(buf[8:16],)):
                buf[8:16].zero_()
            patch.setattr(torch.Tensor, "record_stream", track)
            state.clear()
            return value + first + second

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "record_stream", track)
            patch.setattr(torch.cuda.Stream, "wait_stream", handoff)
            result = ti.interop.torch_cuda_call(body, a, None, reads=state)
        assert events == [(default, caller), (caller, default)]
        assert registrations == [(id(a), default), (id(first), default), (id(result), caller)]
        buf.zero_()
        torch.testing.assert_close(result, torch.tensor([17, 21, 25, 29], device="cuda", dtype=torch.float32))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_capture_preflight_rejects_conflicts_and_alias_results(monkeypatch):
    torch = _torch()
    call = ti.interop.torch_cuda_call
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.ones(16, device="cuda")
        first, second = x[:4], x[8:]
        with ti.interop.torch_cuda_access(writes=(second,)), monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_stream", lambda *_: pytest.fail("early handoff"))
            with pytest.raises(RuntimeError, match="active external write"):
                call(lambda: pytest.fail("called"), reads=(first, second))
            for bad in (x, None, (first, object()), (torch.ones(1, device="cpu"),)):
                with pytest.raises(TypeError):
                    call(lambda: pytest.fail("called"), reads=bad)
        for result in (second, second[:0]):
            items = [first]

            def alias():
                items.clear()
                return result

            with pytest.raises(ValueError, match="fresh"):
                call(alias, reads=items)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_capture_native_storage_after_owner_drop_and_rewrap(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["submission_native_views"]
    a = ti.ndarray(ti.i32, 128)
    x = ti.interop.torch_cuda_view(a)
    x.fill_(5)
    alias = x[2::2].detach()
    storage = weakref.ref(alias.untyped_storage())
    del a, x
    gc.collect()
    assert storage() is alias.untyped_storage()
    caller = torch.cuda.Stream()
    with torch.cuda.stream(caller):
        foreign = torch.from_dlpack(alias)
        assert foreign.data_ptr() == alias.data_ptr()
        with pytest.raises(ValueError, match="Torch-owned"):
            ti.interop.torch_cuda_call(torch.clone, alias)
        with pytest.raises(ValueError, match="current Forge"):
            ti.interop.torch_cuda_call(lambda: pytest.fail("independent wrapper"), reads=(foreign,))
        del foreign
        record = torch.Tensor.record_stream

        def track(t, stream):
            assert t.untyped_storage() is not storage()
            record(t, stream)

        def op():
            torch.cuda._sleep(1000000)
            return alias.clone()

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "record_stream", track)
            out = ti.interop.torch_cuda_call(op, reads=(alias,))
        del alias
        gc.collect()
        assert storage() is None
        assert out.eq(5).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_previous_runtime_capture_rejected_even_on_same_device():
    torch = _torch()
    old = ti.interop.torch_cuda_view(ti.ndarray(ti.f32, 32))
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    with pytest.raises(ValueError, match="current Forge"):
        with ti.interop.torch_cuda_submission(reads=(old,)):
            pytest.fail("previous runtime")
    current = ti.interop.torch_cuda_view(ti.ndarray(ti.f32, 32))
    current.fill_(5)
    with ti.interop.torch_cuda_submission(reads=(current,)):
        assert current.eq(5).all()


@pytest.mark.parametrize("snapshot", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_captured_version_for_independently_wrapped_save(snapshot):
    torch = _torch()
    weight = torch.ones(16, device="cuda", requires_grad=True)
    x = torch.full_like(weight, 2.0)
    with ti.interop.torch_cuda_submission(reads=(x,)):
        with ti.interop.torch_cuda_saved_values(snapshot=(x,) if snapshot else ()) as saves:
            loss = (weight * torch.from_dlpack(x)).sum()
    x.zero_()
    with saves.consume():
        if snapshot:
            (grad,) = torch.autograd.grad(loss, weight)
            torch.testing.assert_close(grad, torch.full_like(weight, 2))
        else:
            with pytest.raises(RuntimeError, match="Declared CUDA input changed version"):
                torch.autograd.grad(loss, weight)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_capture_registration_failure_exits_and_retries(monkeypatch):
    torch = _torch()
    caller = torch.cuda.Stream()
    record = torch.Tensor.record_stream
    with torch.cuda.stream(caller):
        x, y = (torch.ones(16, device="cuda") for _ in range(2))

        def fail(value, stream):
            if value is y:
                raise LookupError("second input")
            record(value, stream)

        with monkeypatch.context() as patch, pytest.raises(LookupError, match="second input"):
            patch.setattr(torch.Tensor, "record_stream", fail)
            ti.interop.torch_cuda_call(lambda: pytest.fail("called"), reads=(x, y))
        assert torch.cuda.current_stream() == caller
        with ti.interop.torch_cuda_access(writes=(x, y)):
            y.fill_(3)
        assert ti.interop.torch_cuda_call(lambda: x + y, reads=(x, y)).eq(4).all()


@pytest.mark.parametrize("protect", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_native_cotangent_with_unused_output_and_saved_input(protect):
    torch = _torch()

    class Pair(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.set_materialize_grads(False)
            ctx.state = ti.interop.torch_cuda_save_workspace(ctx, object(), x)
            return x.square(), x * 3

        @staticmethod
        def backward(ctx, dy, unused):
            _, (saved,) = ctx.state.unpack(ctx)
            assert unused is None
            assert dy.untyped_storage() is expected_storage and dy.stride() == (2,)
            return ti.interop.torch_cuda_call(lambda: dy * saved * 2, reads=(saved, dy, unused))

    caller = torch.cuda.Stream()
    with torch.cuda.stream(caller):
        x = torch.arange(16, device="cuda", dtype=torch.float32, requires_grad=True)
        with ti.interop.torch_cuda_saved_group(protect=True) if protect else nullcontext() as group:
            y, sibling = Pair.apply(x)
    for retain, scale in [(True, 2), (False, 5)]:
        grad = ti.interop.torch_cuda_view(ti.ndarray(ti.f32, 32))[1::2]
        grad.fill_(scale)
        expected_storage = grad.untyped_storage()
        caller.wait_stream(torch.cuda.default_stream())
        with torch.cuda.stream(caller):
            with group.consume() if protect else nullcontext():
                (dx,) = torch.autograd.grad(y, x, grad, retain_graph=retain)
            torch.testing.assert_close(dx, x * (2 * scale))
    assert sibling.shape == x.shape
