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
