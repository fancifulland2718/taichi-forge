"""Fixed read-only workspace aliases follow the autograd marker."""

import gc
from types import SimpleNamespace

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


def _scale(torch, *, save_x=False, operation=None):
    def adjoint(plan, saved, dy):
        assert len(saved) == int(save_x)
        return dy * plan.weight

    class Scale(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight):
            plan = SimpleNamespace(weight=weight.detach())
            declared = [weight]
            ctx.state = ti.interop.torch_cuda_save_workspace(ctx, plan, *((x,) if save_x else ()), fixed_reads=declared)
            declared.clear()
            return x * weight

        @staticmethod
        def backward(ctx, dy):
            return ctx.state.call(ctx, operation or adjoint, dy), None

    return Scale.apply


def _blocked(t):
    with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(t,)):
        pytest.fail("fixed storage was writable")


@pytest.mark.parametrize("native", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fixed_reads_without_cuda_saves_follow_marker_and_outer_return(native):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["saved_workspace_fixed_reads"]
    if native:
        owner = ti.ndarray(ti.f32, 64)
        buf = ti.interop.torch_cuda_view(owner)
        del owner
    else:
        buf = torch.empty(64, device="cuda")
    buf.fill_(3)
    caller = torch.cuda.Stream()
    caller.wait_stream(torch.cuda.default_stream())
    with torch.cuda.stream(caller):
        x = torch.ones(8, device="cuda", requires_grad=True)
        weight = buf[4:20:2]
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            y = _scale(torch)(x, weight)
        assert group.saved_count == group.snapshot_bytes == 0
        _blocked(buf[5:6])
        _blocked(buf[18:19])
        with ti.interop.torch_cuda_access(writes=(buf[20:],)):
            pass
        for retain in (True, False):
            with group.consume():
                (dx,) = torch.autograd.grad(y.sum(), x, retain_graph=retain)
                _blocked(weight)
            torch.testing.assert_close(dx, torch.full_like(x, 3))
            if retain:
                _blocked(weight)
        with ti.interop.torch_cuda_access(writes=(weight,)):
            weight.zero_()
        assert y.eq(3).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_dispatch_with_only_fixed_reads_keeps_owner_until_return(monkeypatch):
    torch = _torch()
    caller, collector = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(collector):
        x = torch.ones(8, device="cuda", requires_grad=True)
        weight = torch.full_like(x, 3.0)
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            y = _scale(torch)(x, weight)
    assert not group.saved_count
    wait = torch.cuda.Stream.wait_stream
    returned = []

    def edge(dst, src):
        if dst == caller and src == collector:
            _blocked(weight)
            returned.append(True)
        wait(dst, src)

    with torch.cuda.stream(caller):
        with pytest.raises(ValueError, match="fresh"):
            group.call_backward(lambda: weight)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_stream", edge)
            for retain in (True, False):
                (dx,) = group.call_backward(lambda: torch.autograd.grad(y.sum(), x, retain_graph=retain))
                torch.testing.assert_close(dx, torch.full_like(x, 3.0))
        assert returned == [True, True]
        ti.interop.torch_cuda_zero(weight)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fixed_reads_no_hook_multiple_owners_and_discard():
    torch = _torch()
    x = torch.ones(8, device="cuda", requires_grad=True)
    w = torch.ones_like(x)
    op = _scale(torch)
    with torch.no_grad():
        out = op(x, w)
    with ti.interop.torch_cuda_access(writes=(w,)):
        w.fill_(3)
    first, second = op(x, w), op(x, w)
    _blocked(w)
    torch.autograd.grad(second.sum(), x)
    _blocked(w)
    del first
    gc.collect()
    with ti.interop.torch_cuda_access(writes=(w,)):
        w.zero_()
    assert second.eq(3).all() and out.eq(1).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fixed_inputs_reject_early_and_late_redirection_but_allow_other_snapshots():
    torch = _torch()
    x = torch.ones(8, device="cuda", requires_grad=True)
    w = torch.full_like(x, 2)
    op = _scale(torch, save_x=True)
    with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(w,)):
        with pytest.raises(RuntimeError, match="fixed workspace"):
            op(x, w)
    with ti.interop.torch_cuda_saved_group(protect=True) as outer:
        with ti.interop.torch_cuda_saved_group(protect=True) as inner:
            y = op(x, w)
    with ti.interop.torch_cuda_pipeline() as pipe:
        for scope in (outer, inner):
            with pytest.raises(RuntimeError, match="fixed workspace"):
                pipe.snapshot_saved([scope], before_writing=(x, w))
        _blocked(x)
        assert pipe.snapshot_saved([inner, outer], before_writing=(x,)) == x.nbytes
    with ti.interop.torch_cuda_access(writes=(x,)):
        x.detach().zero_()
    _blocked(w)
    with outer.consume(also=(inner,)):
        (dx,) = torch.autograd.grad(y.sum(), x)
        _blocked(w)
    torch.testing.assert_close(dx, w)
    with ti.interop.torch_cuda_access(writes=(w,)):
        w.zero_()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fixed_input_version_checked_by_unpack_and_call():
    torch = _torch()
    x = torch.ones(8, device="cuda", requires_grad=True)
    w = torch.ones_like(x)
    y = _scale(torch)(x, w)
    torch.autograd.grad(y.sum(), x, retain_graph=True)
    w.zero_()
    with pytest.raises(RuntimeError, match="workspace input changed version"):
        y.grad_fn.state.unpack(y.grad_fn)
    with pytest.raises(RuntimeError, match="workspace input changed version"):
        torch.autograd.grad(y.sum(), x)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fixed_input_rejects_aliased_return_and_pins_retry():
    torch = _torch()
    x = torch.ones(8, device="cuda", requires_grad=True)
    buf = torch.full((16,), 3.0, device="cuda")
    fail = True

    def op(plan, saved, dy):
        return buf[8:] if fail else plan.weight * dy

    y = _scale(torch, operation=op)(x, buf[:8])
    with pytest.raises(ValueError, match="fresh") as caught:
        torch.autograd.grad(y.sum(), x)
    _blocked(buf)
    fail = False
    (dx,) = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(dx, buf[:8])
    assert caught.value is not None
    with ti.interop.torch_cuda_access(writes=(buf,)):
        buf.zero_()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fixed_input_validation_is_atomic():
    torch = _torch()
    ctx = torch.autograd.function.FunctionCtx()
    save = ti.interop.torch_cuda_save_workspace
    w = torch.ones(16, device="cuda")
    with torch.inference_mode():
        inference = torch.ones_like(w)
    with pytest.raises(BufferError, match="version counters"):
        save(ctx, object(), fixed_reads=(w, inference))
    for invalid in (w, None, [w, None], (w, torch.ones(1))):
        with pytest.raises(TypeError):
            save(ctx, object(), fixed_reads=invalid)
    with pytest.raises(ValueError, match="current Forge"):
        save(ctx, object(), fixed_reads=(w, torch.from_dlpack(w)))
    with ti.interop.torch_cuda_access(writes=(w[8:],)), pytest.raises(RuntimeError, match="active external write"):
        save(ctx, object(), fixed_reads=(w[:8], w[8:]))
    with ti.interop.torch_cuda_access(writes=(w,)):
        w.fill_(3)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_marker_only_worker_forward_checks_the_declared_stream():
    torch = _torch()
    op = _scale(torch)
    left, right = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.ones(16, device="cuda", requires_grad=True)
    weight = torch.full_like(x, 5)
    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        shared = x.view_as(x)
        right.wait_stream(torch.cuda.current_stream())
        with ti.interop.torch_cuda_workers(saves=group) as workers:
            with workers.on(left), torch.cuda.stream(right), pytest.raises(RuntimeError, match="same device"):
                op(shared, weight)
            y = workers.apply(left, op, shared, weight)
            z = workers.apply(right, op, shared, weight)
        loss = (y + z).sum()
    assert group.saved_count == 0
    for retain in (True, False):
        _blocked(weight)
        with group.consume():
            (dx,) = torch.autograd.grad(loss, x, retain_graph=retain)
            _blocked(weight)
        assert dx.eq(10).all()
    ti.interop.torch_cuda_zero(weight)
