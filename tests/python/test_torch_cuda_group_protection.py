"""The schedule can span ordinary Torch operations and independently guarded modules."""

import gc
import weakref

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@ti.kernel
def _fill(x: ti.types.ndarray(ti.f32, 1), level: ti.f32):
    for i in x:
        x[i] = level


@ti.kernel
def _read(x: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
    for i in out:
        out[i] = x[i] + 1


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_group_protects_ordinary_and_nested_on_reverse_reuse():
    torch = _torch()
    caps = ti.interop.capabilities()["providers"]["torch_cuda"]
    assert caps["saved_group_protection"] and caps["saved_group_snapshot"]
    worker = torch.cuda.Stream()
    w = torch.ones(256, device="cuda", requires_grad=True)
    a, b = torch.empty_like(w), torch.empty_like(w)
    jobs = []
    with ti.interop.torch_cuda_pipeline() as pipe:
        for level in (2.0, 3.0):
            pipe.launch_batch([(_fill, (a, level)), (_fill, (b, 4.0))] if not jobs else [(_fill, (a, level))])
            with torch.cuda.stream(worker), pipe.access(reads=(a, b, w)):
                with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(a,)) as group:
                    with ti.interop.torch_cuda_saved_values() as local:
                        left = a * w
                    result = left + b * w
            assert (group.saved_count, group.snapshot_count, group.snapshot_bytes) == (2, 1, a.nbytes)
            assert local.snapshot_bytes == a.nbytes
            jobs.append((result, group, level))
            pipe.launch_batch([(_fill, (a, -9.0))])
        for result, group, level in reversed(jobs):
            with pytest.raises(RuntimeError, match="saved for backward"):
                pipe.launch_batch([(_fill, (torch.from_dlpack(b), -9.0))])
            with torch.cuda.stream(worker), group.consume(pipeline=pipe):
                (grad,) = torch.autograd.grad(result.sum(), w)
            with torch.cuda.stream(worker):
                torch.testing.assert_close(grad, torch.full_like(w, level + 4))
        pipe.launch_batch([(_fill, (b, -9.0))])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_group_selects_queued_view_without_consuming_either_reader():
    torch = _torch()
    x = torch.full((128,), 3.0, device="cuda")
    w = torch.ones(64, device="cuda", requires_grad=True)
    out = torch.empty_like(w)
    first, last = [ti.interop.defer_torch_cuda_read(x[1::2], allow_strided=True) for _ in range(2)]
    with ti.interop.torch_cuda_saved_group(snapshot=(first,)) as owner:
        assert not first.closed
        with ti.interop.torch_cuda_access(first) as (view,):
            assert view.data_ptr() == x[1:].data_ptr()
            with ti.interop.torch_cuda_saved_values():
                result = view * w
    assert owner.snapshot_bytes == out.nbytes and first.closed and not last.closed
    batch = ti.interop.launch_torch_batch
    with pytest.raises(RuntimeError, match="deferred"):
        batch([(_fill, (x, -1.0))])
    assert batch([(_read, (last, out))], pack_inputs=True) == out.nbytes
    assert last.closed
    batch([(_fill, (x, -1.0))])
    with owner.consume():
        (grad,) = torch.autograd.grad(result.sum(), w)
    torch.testing.assert_close(grad, torch.full_like(w, 3))
    torch.testing.assert_close(out, torch.full_like(out, 4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_group_nested_selectors_copy_once_per_save_and_expire(monkeypatch):
    torch = _torch()
    w = torch.ones(64, device="cuda", requires_grad=True)
    a, b, c = [torch.full_like(w, v) for v in (2, 3, 4)]
    copies = []
    clone = torch.Tensor.clone

    def trace(tensor, *args, **kwargs):
        copies.append(tensor.data_ptr())
        return clone(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", trace)
    with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(a,)) as owner:
        with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(a, b)) as sub:
            with ti.interop.torch_cuda_saved_values(snapshot=(a,)) as local:
                first = a * w
            second = b * w
        third = c * w
        again = b * w
    assert copies == [a.data_ptr(), b.data_ptr()]
    assert (owner.saved_count, owner.snapshot_count) == (4, 2)
    assert (sub.saved_count, sub.snapshot_count) == (2, 2)
    assert (local.saved_count, local.snapshot_count) == (1, 1)
    ti.interop.launch_torch_batch([(_fill, (a, -1.0))])
    with pytest.raises(RuntimeError, match="saved"):
        ti.interop.launch_torch_batch([(_fill, (b, -1.0))])
    with owner.consume(also=(sub,)):
        (grad,) = torch.autograd.grad((first + second + third + again).sum(), w)
    torch.testing.assert_close(grad, torch.full_like(w, 12))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_group_rebinding_import_and_partial_forward_restore_hooks():
    torch = _torch()
    w = torch.ones(64, device="cuda", requires_grad=True)
    a, b = torch.full_like(w, 3), torch.full_like(w, 4)
    producer = a.detach()
    with ti.interop.from_dlpack(producer) as imported:
        producer.set_(b)
        with pytest.raises(LookupError, match="partial"):
            with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(imported,)) as group:
                result = w * a + w * b
                raise LookupError("partial")
    assert group.snapshot_bytes == a.nbytes
    with ti.interop.torch_cuda_saved_group() as observer:
        unrelated = w * b
    assert observer.saved_count == 0
    del unrelated
    ti.interop.launch_torch_batch([(_fill, (a, -1.0))])
    for keep in (True, False):
        with pytest.raises(RuntimeError, match="saved"):
            ti.interop.launch_torch_batch([(_fill, (b, -1.0))])
        with pytest.raises(LookupError, match="return"):
            with group.consume():
                (grad,) = torch.autograd.grad(result.sum(), w, retain_graph=keep)
                raise LookupError("return")
        torch.testing.assert_close(grad, torch.full_like(w, 7))
    ti.interop.launch_torch_batch([(_fill, (b, -1.0))])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_group_selection_validation_storage_lifetime_and_version():
    torch = _torch()
    group = ti.interop.torch_cuda_saved_group
    w = torch.ones(32, device="cuda", requires_grad=True)
    source = torch.ones_like(w)
    pending = ti.interop.defer_torch_cuda_read(source)
    with pytest.raises(TypeError, match="bool"), group(protect=1):
        pytest.fail("implicit enable")
    with pytest.raises(TypeError, match="sequence"), group(snapshot=source):
        pytest.fail("unwrapped tensor")
    with pytest.raises(TypeError, match="snapshot"), group(snapshot=(pending, torch.ones(4))):
        pytest.fail("partial validation")
    assert not pending.closed
    pending.close()
    with pytest.raises(RuntimeError, match="closed"), group(snapshot=(pending,)):
        pytest.fail("closed selector")
    selected = torch.ones_like(w)
    ref = weakref.ref(selected.untyped_storage())
    with group(protect=True, snapshot=(selected,)) as observed:
        selected.set_(torch.zeros_like(selected))
        gc.collect()
        assert ref() is not None
        result = selected * w
    gc.collect()
    assert ref() is None and observed.snapshot_count == 0
    selected.add_(1)
    with pytest.raises(RuntimeError, match="version"), observed.consume():
        torch.autograd.grad(result.sum(), w)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_group_repeated_publication_does_not_cache_snapshot_by_address():
    torch = _torch()
    x = ti.ndarray(ti.f32, 64)
    try:
        view = ti.interop.torch_cuda_view(x)
    except ValueError as exc:
        if "stream-ordered runtime storage" in str(exc):
            pytest.skip("requires CUDA stream-ordered allocations")
        raise
    w = torch.ones_like(view, requires_grad=True)
    with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(x,)) as group:
        ti.interop.launch_torch_batch([(_fill, (x, 2.0))])
        first = w * view
        version = view._version
        ti.interop.launch_torch_batch([(_fill, (x, 5.0))])
        assert view._version == version
        with ti.interop.torch_cuda_saved_values():
            second = w * view
    ti.interop.launch_torch_batch([(_fill, (x, -1.0))])
    assert group.snapshot_count == 2 and group.snapshot_bytes == 2 * view.nbytes
    with group.consume():
        (grad,) = torch.autograd.grad((first + 3 * second).sum(), w)
    torch.testing.assert_close(grad, torch.full_like(w, 17))


def _workspace_product(torch, x, weight):
    class Product(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, coefficient):
            # A custom solver retains an independent view of the coefficient.
            ctx.save_for_backward(value)
            ctx.coefficient = coefficient.detach()
            return value * coefficient

        @staticmethod
        def backward(ctx, dy):
            (value,) = ctx.saved_tensors
            return dy * ctx.coefficient, dy * value

    return Product.apply(x, weight)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_borrow_tracks_real_saves_and_orders_hidden_reads():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["saved_group_workspace"]
    x = torch.ones(32, device="cuda", requires_grad=True)
    weight = torch.full_like(x, 3)
    alias = torch.from_dlpack(weight)[-1:]
    worker = torch.cuda.Stream()
    late = torch.full_like(x, 2)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(worker), pipe.access(reads=(x, weight)):
            with ti.interop.torch_cuda_saved_group() as outer:
                with outer.workspace(weight) as (operand,):
                    assert operand is weight
                    with ti.interop.torch_cuda_saved_values() as first:
                        a = _workspace_product(torch, x, operand)
                    with ti.interop.torch_cuda_saved_values() as second:
                        b = _workspace_product(torch, x, operand)
        assert outer.saved_count == 2 and outer.workspace_snapshot_bytes == 0
        for loss, local, retain in ((b, second, True), (b, second, False), (a, first, False)):
            assert pipe.write_status(alias) == "protected"
            with pytest.raises(RuntimeError, match="saved"):
                pipe.launch_batch([(_fill, (alias, 9.0))])
            with torch.cuda.stream(worker):
                with pytest.raises(RuntimeError, match="saved"), local.consume(pipeline=pipe, writes=(weight,)):
                    pytest.fail("declared workspace write")
                with local.consume(pipeline=pipe, reads=(late,)):
                    (grad,) = torch.autograd.grad(loss, x, late, retain_graph=retain)
                    pipe.publish(grad)
                    with pytest.raises(RuntimeError, match="saved"):
                        ti.interop.launch_torch_batch([(_fill, (late, -1.0))])
                    with pytest.raises(RuntimeError, match="saved"):
                        ti.interop.launch_torch_batch([(_fill, (alias, -1.0))])
            with pipe.access(reads=(grad,)):
                torch.testing.assert_close(grad, torch.full_like(x, 6))
        pipe.launch_batch([(_fill, (weight, 7.0))])
    torch.testing.assert_close(weight, torch.full_like(weight, 7))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_snapshots_before_call_and_preserves_gradients():
    torch = _torch()
    with torch.cuda.stream(torch.cuda.Stream()):
        storage = torch.full((32,), 3.0, device="cuda", requires_grad=True)
        w = storage[1::2]
        x = torch.full_like(w, 2, requires_grad=True)
        with ti.interop.torch_cuda_saved_group(snapshot=(storage[-1:],)) as outer:
            with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(x,)) as inner:
                with inner.workspace(x, w, w) as (v, a, b):
                    assert a is b and a is not w and v is not x
                    loss = (_workspace_product(torch, v, a) + _workspace_product(torch, v, b)).sum()
        for group in (outer, inner):
            assert group.saved_count == 2 and group.snapshot_bytes == 0
            assert group.workspace_snapshot_bytes == w.nbytes + x.nbytes
        ti.interop.launch_torch_batch([(_fill, (storage.detach(), 8.0)), (_fill, (x.detach(), 9.0))])
        for retain in (True, False):
            with outer.consume(also=(inner,)):
                dx, dw = torch.autograd.grad(loss, (x, storage), retain_graph=retain)
            torch.testing.assert_close(dx, torch.full_like(x, 6))
            torch.testing.assert_close(dw[1::2], torch.full_like(x, 4))
            torch.testing.assert_close(dw[::2], torch.zeros_like(x))
        ti.interop.launch_torch_batch([(_fill, (a.detach(), 5.0))])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_failure_discard_and_unrelated_graph():
    torch = _torch()
    x = torch.ones(8, device="cuda", requires_grad=True)
    w = torch.full_like(x, 2)
    launch = ti.interop.launch_torch_batch
    write = [(_fill, (w, 3.0))]
    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        other = x.square()
        with pytest.raises(RuntimeError, match="live nonempty"), group.workspace(w):
            _ = x + w
        launch(write)
        with pytest.raises(LookupError, match="early"), group.workspace(w):
            raise LookupError("early")
        launch(write)
        with pytest.raises(LookupError, match="partial"), group.workspace(w) as (value,):
            pending = _workspace_product(torch, x, value)
            raise LookupError("partial")
        with pytest.raises(RuntimeError, match="saved"):
            launch(write)
        del pending
        gc.collect()
        launch(write)
        with group.workspace(w) as (operand,):
            result = _workspace_product(torch, x, operand)
    with pytest.raises(RuntimeError, match="collecting group"), group.workspace(w):
        pytest.fail("closed group")
    with pytest.raises(LookupError, match="return"), group.consume():
        (grad,) = torch.autograd.grad(result.sum(), x)
        raise LookupError("return")
    torch.testing.assert_close(grad, torch.full_like(w, 3))
    launch(write)
    with group.consume():
        torch.autograd.grad(other.sum(), x)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_preflight_version_and_reset():
    torch = _torch()
    x = torch.ones(8, device="cuda", requires_grad=True)
    w = torch.full_like(x, 2)
    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        with torch.no_grad(), pytest.raises(ValueError, match="recording"), group.workspace(w):
            pytest.fail("disabled gradients")
        with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"), group.workspace(w):
            pytest.fail("wrong stream")
        with ti.interop.torch_cuda_access(writes=(w,)):
            with pytest.raises(RuntimeError, match="external write"), group.workspace(w):
                pytest.fail("active writer")
        with pytest.raises(TypeError, match="workspace"), group.workspace(x, torch.ones(2)):
            pytest.fail("host input")
        with group.workspace(w) as (value,):
            loss = _workspace_product(torch, x, value).sum()
    w.add_(1)
    with pytest.raises(RuntimeError, match="workspace input changed version"), group.consume():
        pytest.fail("stale workspace")
    with ti.interop.torch_cuda_saved_group(protect=True) as fresh:
        with fresh.workspace(w) as (value,):
            live = _workspace_product(torch, x, value)
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    with pytest.raises(RuntimeError, match="previous runtime"), fresh.consume():
        pytest.fail("foreign generation")
    del loss, live


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_workspace_validation_traceback_does_not_own_the_graph_loan():
    torch = _torch()
    x = torch.ones(8, device="cuda", requires_grad=True)
    w = torch.ones_like(x)
    launch = ti.interop.launch_torch_batch
    outer = torch.full_like(w, 4)
    for phase in ("forward", "consume"):
        with pytest.raises(RuntimeError, match="workspace input changed version") as diagnostic:
            with ti.interop.torch_cuda_saved_group(protect=True) as group:
                with group.workspace(outer), group.workspace(w) as (operand,):
                    loss = _workspace_product(torch, x, operand).sum()
                    if phase == "forward":
                        w.add_(1)
            w.add_(1)
            with group.consume():
                pytest.fail("invalid operand")
        with pytest.raises(RuntimeError, match="saved"):
            launch([(_fill, (w, 5.0))])
        del loss
        gc.collect()
        # The application keeps the error for diagnosis after dropping the graph.
        assert diagnostic.value.__traceback__ is not None
        launch([(_fill, (w, 5.0)), (_fill, (outer, 6.0)), (_fill, (x.detach(), 1.0))])
