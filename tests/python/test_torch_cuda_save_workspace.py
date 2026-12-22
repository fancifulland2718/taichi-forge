"""Opaque workspace owners follow autograd saves, including retained graphs."""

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


def _operator(torch, live):
    class Lease:
        def __init__(self, scale):
            self.scale = scale
            live.add(self)

    class Scale(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, scale):
            ctx.state = ti.interop.torch_cuda_save_workspace(ctx, Lease(scale), x, None)
            return x.square() * scale

        @staticmethod
        def backward(ctx, dy):
            lease, (x, unused) = ctx.state.unpack(ctx)
            assert unused is None
            return dy * x * (2 * lease.scale), None

    return Scale.apply


@pytest.mark.parametrize("protect", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_follows_saves_not_outputs(protect):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["saved_workspace"]
    live = weakref.WeakSet()
    op = _operator(torch, live)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.ones(12, device="cuda", requires_grad=True)
        with ti.interop.torch_cuda_saved_group(protect=True) if protect else nullcontext() as group:
            a, b = op(x, 3), op(x, 4)
        assert len(live) == 2
        if protect:
            assert (group.saved_count, group.snapshot_bytes) == (2, 0)
        for y, scale, retain, remaining in [(b, 4, True, 2), (a, 3, False, 1), (b, 4, False, 0)]:
            with group.consume() if protect else nullcontext():
                (grad,) = torch.autograd.grad(y.sum(), x, retain_graph=retain)
            torch.testing.assert_close(grad, x * (2 * scale))
            assert len(live) == remaining
        with pytest.raises(RuntimeError, match="second time|freed"):
            torch.autograd.grad(b.sum(), x)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_discard_and_graphless_execution():
    torch = _torch()
    live = weakref.WeakSet()
    op = _operator(torch, live)
    x = torch.ones(12, device="cuda", requires_grad=True)
    with torch.no_grad():
        detached = op(x, 3)
    assert not live and not detached.requires_grad
    y = op(x, 5)
    assert len(live) == 1
    del y
    gc.collect()
    assert not live


@pytest.mark.parametrize("protect", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_preserves_version_checks(protect):
    torch = _torch()
    live = weakref.WeakSet()
    op = _operator(torch, live)
    x = torch.ones(12, device="cuda", requires_grad=True)
    with ti.interop.torch_cuda_saved_values() if protect else nullcontext():
        y = op(x, 3)
    x.detach().add_(1)
    with pytest.raises(RuntimeError, match="version|inplace"):
        torch.autograd.grad(y.sum(), x)
    del y
    gc.collect()
    assert not live


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_foreign_context_or_copied_marker_rejected():
    torch = _torch()
    live = weakref.WeakSet()
    op = _operator(torch, live)
    x = torch.ones(4, device="cuda", requires_grad=True)
    a, b = op(x, 1), op(x, 2)
    with pytest.raises(RuntimeError, match="original context"):
        a.grad_fn.state.unpack(b.grad_fn)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().clone(), lambda t: t):
        c = op(x, 3)
    with pytest.raises(RuntimeError, match="storage-preserving"):
        torch.autograd.grad(c.sum(), x)
    (grad,) = torch.autograd.grad((a + b).sum(), x)
    torch.testing.assert_close(grad, 6 * x)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_rejects_misplaced_arguments():
    torch = _torch()
    save = ti.interop.torch_cuda_save_workspace
    with pytest.raises(TypeError, match="context"):
        save(None, object())
    ctx = torch.autograd.function.FunctionCtx()
    with pytest.raises(TypeError, match="non-tensor"):
        save(ctx, torch.ones(1, device="cuda"))
    with pytest.raises(TypeError, match="saved tensors"):
        save(ctx, object(), torch.ones(1, device="cpu"))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_marker_is_separate_from_saved_snapshots():
    torch = _torch()
    live = weakref.WeakSet()
    op = _operator(torch, live)
    x = torch.full((8,), 2.0, device="cuda", requires_grad=True)
    with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(x,)) as group:
        y = op(x, 3)
    assert (group.saved_count, group.snapshot_count, group.snapshot_bytes) == (1, 1, x.nbytes)
    x.detach().fill_(10)
    with group.consume():
        (grad,) = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(grad, torch.full_like(x, 12))
    assert not live


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_failed_backward_never_reuses_a_live_lease():
    torch = _torch()
    live = weakref.WeakSet()

    class Lease:
        pass

    class FailOnce(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            lease = Lease()
            live.add(lease)
            ctx.state = ti.interop.torch_cuda_save_workspace(ctx, lease)
            return x.clone()

        @staticmethod
        def backward(ctx, dy):
            lease, saved = ctx.state.unpack(ctx)
            assert not saved
            if not hasattr(lease, "failed"):
                lease.failed = True
                raise RuntimeError("injected failure")
            return dy

    x = torch.ones(4, device="cuda", requires_grad=True)
    y = FailOnce.apply(x)
    with pytest.raises(RuntimeError, match="injected failure"):
        torch.autograd.grad(y.sum(), x)
    assert len(live) == 1
    (grad,) = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(grad, x)
    assert not live


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_generation_is_checked_before_reuse():
    torch = _torch()
    live = weakref.WeakSet()
    op = _operator(torch, live)
    x = torch.ones(4, device="cuda", requires_grad=True)
    y = op(x, 3)
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    with pytest.raises(RuntimeError, match="another Forge runtime"):
        torch.autograd.grad(y.sum(), x)
    del y
    gc.collect()
    assert not live
    (grad,) = torch.autograd.grad(op(x, 4).sum(), x)
    torch.testing.assert_close(grad, 8 * x)
