"""Workspace backward submissions must follow actual saves, including replacements."""

from types import SimpleNamespace

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


def _pair(torch, adjoint, on_error=None):
    class Pair(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.set_materialize_grads(False)
            workspace = SimpleNamespace(scale=2)
            ctx.state = ti.interop.torch_cuda_save_workspace(ctx, workspace, x, None)
            return x.square(), x * 3

        @staticmethod
        def backward(ctx, *dy):
            return ctx.state.call(ctx, adjoint, *dy, on_error=on_error)

    return Pair.apply


@pytest.mark.parametrize("when", ["forward", "late", "never"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_retained_workspace_uses_current_saves_and_late_native_gradient(when):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["saved_workspace_call"]
    default, caller = torch.cuda.default_stream(), torch.cuda.Stream()
    gradient = ti.interop.torch_cuda_view(ti.ndarray(ti.f32, 32))[::2]
    gradient.fill_(3)
    caller.wait_stream(default)
    calls = []

    def adjoint(workspace, saved, dy, unused):
        value, missing = saved
        assert missing is None and unused is None
        assert torch.cuda.current_stream() == default
        assert (value.data_ptr() == x.data_ptr()) == (when == "never")
        assert dy.data_ptr() == gradient.data_ptr() and dy.stride() == (2,)
        for item in (value, dy):
            with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(item,)):
                pytest.fail("unguarded input")
        calls.append(value.data_ptr())
        return workspace.scale * value * dy

    with torch.cuda.stream(caller):
        x = torch.arange(32, dtype=torch.float32, device="cuda")[::2].requires_grad_()
        expected = x.detach().clone() * 6
        with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(x,) if when == "forward" else ()) as group:
            y, sibling = _pair(torch, adjoint)(x)
        assert group.snapshot_bytes == (x.nbytes if when == "forward" else 0)
        if when == "late":
            with ti.interop.torch_cuda_pipeline() as pipe, pytest.raises(BufferError, match="compact"):
                pipe.snapshot_saved([group], before_writing=(x,))
            with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
                assert pipe.snapshot_saved([group], before_writing=(x,)) == x.nbytes
        if when != "never":
            with ti.interop.torch_cuda_access(writes=(x,)):
                x.detach().zero_()
        for retain in (True, False):
            with group.consume():
                (grad,) = torch.autograd.grad(y, x, gradient, retain_graph=retain)
            assert torch.cuda.current_stream() == caller
            torch.testing.assert_close(grad, expected)
        assert len(calls) == 2 and calls[0] == calls[1]
        assert sibling.shape == x.shape
        with pytest.raises(RuntimeError, match="second time|freed"):
            torch.autograd.grad(y, x, gradient)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_call_rechecks_versions_on_every_backward():
    torch = _torch()
    calls = []

    def adjoint(workspace, saved, dy, unused):
        calls.append(True)
        return saved[0] * dy * 2

    x = torch.ones(16, device="cuda", requires_grad=True)
    y, _ = _pair(torch, adjoint)(x)
    torch.autograd.grad(y.sum(), x, retain_graph=True)
    x.detach().zero_()
    with pytest.raises(RuntimeError, match="inplace|version"):
        torch.autograd.grad(y.sum(), x)
    assert calls == [True]


@pytest.mark.parametrize("failure", ["conflict", "alias", "partial", "cleanup"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_call_rejects_bad_submissions_and_retries(failure):
    torch = _torch()
    caller = torch.cuda.Stream()
    failed = []
    attempts = []

    def invalidate(workspace):
        assert torch.cuda.current_stream() == caller
        failed.append(workspace)
        if failure == "cleanup":
            raise ValueError("secondary")

    def adjoint(workspace, saved, dy, unused):
        attempts.append(workspace)
        if not failed and failure == "alias":
            return saved[0]
        result = dy * saved[0] * workspace.scale
        if not failed:
            raise LookupError("partial")
        return result

    with torch.cuda.stream(caller):
        x = torch.ones(8, device="cuda", requires_grad=True)
        dy = torch.full_like(x, 3)
        y, _ = _pair(torch, adjoint, invalidate)(x)
        if failure == "conflict":
            with ti.interop.torch_cuda_access(writes=(dy,)), pytest.raises(RuntimeError, match="active external write"):
                torch.autograd.grad(y, x, dy)
            assert not attempts
        elif failure == "alias":
            with pytest.raises(ValueError, match="fresh"):
                torch.autograd.grad(y, x, dy)
        else:
            with pytest.raises(LookupError, match="partial") as info:
                torch.autograd.grad(y, x, dy)
            if failure == "cleanup":
                assert isinstance(info.value.__cause__, ValueError)
        assert len(failed) == 1
        with ti.interop.torch_cuda_access(writes=(dy,)):
            dy.fill_(4)
        (grad,) = torch.autograd.grad(y, x, dy)
        assert all(w is failed[0] for w in attempts)
        torch.testing.assert_close(grad, torch.full_like(x, 8))


@ti.kernel
def _first_adjoint(x: ti.types.ndarray(ti.f32, 1), dy: ti.types.ndarray(ti.f32, 1), dx: ti.types.ndarray(ti.f32, 1)):
    for i in x:
        dx[i] = 2 * x[i] * dy[i]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_prepares_first_forge_kernel_in_backward():
    torch = _torch()
    from taichi_forge.lang import impl

    assert ti.interop.capabilities()["providers"]["torch_cuda"]["saved_workspace_prepare_backward"]

    def adjoint(plan, saved, dy):
        (value,) = saved
        dx = torch.empty_like(value)
        ti.interop.launch_torch_batch([(_first_adjoint, (value.detach(), dy, dx))])
        return dx

    class Square(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, prepare):
            ctx.state = ti.interop.torch_cuda_save_workspace(ctx, object(), x, prepare_backward=prepare)
            return x.square()

        @staticmethod
        def backward(ctx, dy):
            return ctx.state.call(ctx, adjoint, dy), None

    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.arange(16, dtype=torch.float32, device="cuda", requires_grad=True)
        with pytest.raises(TypeError, match="prepare_backward"):
            Square.apply(x, 1)
        Square.apply(x, False)
        assert not impl.get_runtime().materialized
        for _ in range(2):
            y = Square.apply(x, True)
            assert impl.get_runtime().materialized
            (grad,) = torch.autograd.grad(y, x, torch.full_like(x, 3))
            torch.testing.assert_close(grad, x * 6)
