"""Snapshot queued readers after distribution without changing their handles."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@ti.kernel
def _fill(a: ti.types.ndarray(ti.f32, 1), v: ti.f32):
    for i in a:
        a[i] = v


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_snapshot_preserves_queued_readers_and_orders_both_edges():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_snapshot_reads"]
    writer, copier, monitor = (torch.cuda.Stream() for _ in range(3))
    slot = ti.ndarray(ti.f32, 1024)
    view = ti.interop.torch_cuda_view(slot)
    reserve = ti.interop.defer_torch_cuda_read
    with ti.interop.torch_cuda_pipeline() as engine:
        with torch.cuda.stream(writer), engine.access(writes=(slot,)) as (dst,):
            torch.cuda._sleep(2000000)
            dst.fill_(3)
        a = reserve(slot)
        b = reserve(a)
        c = reserve(view)
        with ti.interop.torch_cuda_pipeline(share=engine) as child:
            with torch.cuda.stream(copier), torch.inference_mode():
                assert child.snapshot_reads([a, b, a], before_writing=(slot,)) == view.nbytes
            child.return_only()
        assert not a.overlaps(view) and not b.overlaps(slot) and c.overlaps(slot)
        with pytest.raises(RuntimeError, match="deferred"):
            engine.launch_batch([(_fill, (slot, 8.0))])
        c.close()
        engine.launch_batch([(_fill, (slot, 8.0))])
        with torch.cuda.stream(monitor), engine.access(reads=(b,)) as (second,):
            ptr = second.data_ptr()
            neg = second.neg()
        with engine.access(reads=(a,)) as (first,):
            assert first.data_ptr() == ptr and ptr != view.data_ptr()
            square = first.square()
    assert a.closed and b.closed and a.snapshot_bytes == b.snapshot_bytes == view.nbytes
    assert square.eq(9).all() and neg.eq(-3).all() and view.eq(8).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_only_matching_views_move_and_live_saves_still_block():
    torch = _torch()
    data = torch.arange(128, device="cuda", dtype=torch.float32)
    x = torch.ones_like(data, requires_grad=True)
    reserve = ti.interop.defer_torch_cuda_read
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with pipe.access(reads=(x, data)), ti.interop.torch_cuda_saved_group(protect=True) as saves:
            y = x * data
        tile = data[:64].view(8, 8)
        a, b, c = (reserve(v, allow_strided=True) for v in (tile, tile.t(), data[64:]))
        assert pipe.snapshot_reads((a, b, c), before_writing=(data[:1],)) == 2 * tile.nbytes
        assert pipe.snapshot_reads((a, b, c), before_writing=(data[:1],)) == 0
        assert not c.snapshot_bytes and c.overlaps(data)
        with pytest.raises(RuntimeError, match="saved for backward"):
            pipe.launch_batch([(_fill, (data[:64], 5.0))])
        with saves.consume(pipeline=pipe):
            (grad,) = torch.autograd.grad(y.sum(), x)
        pipe.launch_batch([(_fill, (data[:64], 5.0))])
        with pipe.access(reads=(a, b, c)) as (p, q, r):
            assert p.data_ptr() != q.data_ptr() and r.data_ptr() == data[64:].data_ptr()
            result = p + q
    ref = torch.arange(128, device="cuda", dtype=torch.float32)
    torch.testing.assert_close(grad, ref)
    expected = ref[:64].view(8, 8)
    torch.testing.assert_close(result, expected + expected.t())


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_failed_snapshot_keeps_original_protection_and_can_retry(monkeypatch):
    torch = _torch()
    data = torch.ones(64, device="cuda")
    left, right = data.chunk(2)
    a, b = map(ti.interop.defer_torch_cuda_read, (left, right))
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(TypeError):
            pipe.snapshot_reads((a, right), before_writing=(data,))
        with pytest.raises(TypeError):
            pipe.snapshot_reads((a, b), before_writing=data)
        with pipe.access(reads=(data,)), pytest.raises(RuntimeError, match="nested"):
            pipe.snapshot_reads((a,), before_writing=(data,))
        clone = torch.Tensor.clone

        def partial(value):
            if value.data_ptr() == right.data_ptr():
                raise ArithmeticError("second copy")
            return clone(value)

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "clone", partial)
            with pytest.raises(ArithmeticError, match="second copy"):
                pipe.snapshot_reads([a, b], before_writing=(data,))
        assert a.overlaps(left) and b.overlaps(right) and a.snapshot_bytes == b.snapshot_bytes == 0
        with pytest.raises(RuntimeError, match="deferred"):
            pipe.launch_batch([(_fill, (left, 4.0))])
        assert pipe.snapshot_reads([a, b], before_writing=(data,)) == data.nbytes
        a.close()
        with pytest.raises(RuntimeError, match="closed"):
            pipe.snapshot_reads([b, a], before_writing=(data,))
        pipe.launch_batch([(_fill, (data, 4.0))])
        result = pipe.apply(torch.neg, b)
    assert result.eq(-1).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_repeated_snapshot_rechecks_versions_and_rejects_stale_readers():
    torch = _torch()
    data = torch.ones(128, device="cuda")
    a = ti.interop.defer_torch_cuda_read(data[::2], allow_strided=True)
    b = ti.interop.defer_torch_cuda_read(data)
    with ti.interop.torch_cuda_pipeline() as compact:
        with pytest.raises(BufferError, match="compact"):
            compact.snapshot_reads([b, a], before_writing=(data,))
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        assert pipe.snapshot_reads([a, b], before_writing=(data,)) == data.nbytes * 3 // 2
        assert pipe.snapshot_reads([a, b], before_writing=(a,)) == data.nbytes // 2
        assert a.snapshot_bytes == b.snapshot_bytes == data.nbytes
        with pipe.access(reads=(a,)) as (copy,):
            assert copy.is_contiguous() and copy.eq(1).all()
        changed = ti.interop.defer_torch_cuda_read(data)
        data.add_(1)
        with pytest.raises(RuntimeError, match="version"):
            pipe.snapshot_reads([b, changed], before_writing=(b,))
        assert b.snapshot_bytes == data.nbytes
        changed.close()
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    with ti.interop.torch_cuda_pipeline() as current:
        with pytest.raises(RuntimeError, match="runtime"):
            current.snapshot_reads([b], before_writing=(data,))
        b.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_snapshot_registration_failure_rolls_back_without_merging_dlpack_owners(monkeypatch):
    torch = _torch()
    data = torch.full((64,), 3.0, device="cuda")
    alias = torch.from_dlpack(data)
    a, b = map(ti.interop.defer_torch_cuda_read, (data, alias))
    staged = []

    def reject(tensor):
        staged.append(tensor)
        raise MemoryError("second reservation")

    with ti.interop.torch_cuda_pipeline() as pipe:
        with monkeypatch.context() as patch:
            pin = a._pin

            def remember(tensor):
                staged.append(tensor)
                return pin(tensor)

            patch.setattr(a, "_pin", remember)
            patch.setattr(b, "_pin", reject)
            with pytest.raises(MemoryError, match="second reservation"):
                pipe.snapshot_reads([a, b], before_writing=(data,))
        assert a.overlaps(data) and b.overlaps(data)
        assert len(staged) == 2 and staged[0].data_ptr() != staged[1].data_ptr()
        assert all(pipe.write_status(tensor) != "protected" for tensor in staged)
        assert pipe.snapshot_reads([a, b], before_writing=(data,)) == data.nbytes * 2
        pipe.launch_batch([(_fill, (data, 7.0))])
        with pipe.access(reads=(a, b)) as (left, right):
            value = left + right
    assert value.eq(6).all() and data.eq(7).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_snapshot_saved_selects_live_packs_and_preserves_repeated_backward():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_snapshot_saved"]
    data = torch.arange(128, device="cuda", dtype=torch.float32).reshape(2, 64)
    ref = data.clone()
    weight = torch.ones(32, device="cuda", requires_grad=True)
    worker = torch.cuda.Stream()
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with torch.cuda.stream(worker), pipe.access(reads=(data, weight)):
            with ti.interop.torch_cuda_saved_group() as outer:
                with ti.interop.torch_cuda_saved_group(protect=True) as inner:
                    a = (weight * torch.from_dlpack(data[0, 1::2])).sum()
                    b = (weight * data[1, ::2]).sum()
        groups = (inner, outer, inner)
        with pytest.raises(RuntimeError, match="stream"):
            pipe.snapshot_saved(groups, before_writing=(data,))
        with torch.cuda.stream(worker):
            with pytest.raises(RuntimeError, match="nested"), pipe.access(reads=(data,)):
                pipe.snapshot_saved(groups, before_writing=(data,))
            with torch.inference_mode():
                assert pipe.snapshot_saved(groups, before_writing=(data[0, 3:4],)) == 128
            assert pipe.snapshot_saved(groups, before_writing=(data[0],)) == 0
        assert outer.snapshot_bytes == inner.snapshot_bytes == 0
        assert pipe.write_status(data[1]) == "protected"
        pipe.launch_batch([(_fill, (data[0], -1.0))])
        for retain in (True, False):
            with torch.cuda.stream(worker), outer.consume(pipeline=pipe):
                (grad,) = torch.autograd.grad(a + b, weight, retain_graph=retain)
                pipe.publish(grad)
            with pipe.access(reads=(grad,)):
                torch.testing.assert_close(grad, ref[0, 1::2] + ref[1, ::2])
            if retain:
                with torch.cuda.stream(worker), pytest.raises(RuntimeError, match="unpack"):
                    pipe.snapshot_saved(groups, before_writing=(data[1],))
        pipe.launch_batch([(_fill, (data[1], -1.0))])
    assert data.eq(-1).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_snapshot_saved_leaves_other_readers_and_checks_source_versions():
    torch = _torch()
    data = torch.full((64,), 3.0, device="cuda")
    weight = torch.ones_like(data, requires_grad=True)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pipe.access(reads=(data,)):
            with ti.interop.torch_cuda_saved_group(protect=True) as first:
                a = (weight * data).sum()
            with ti.interop.torch_cuda_saved_group(protect=True) as second:
                b = (weight * torch.from_dlpack(data)).sum()
        read = ti.interop.defer_torch_cuda_read(data)
        assert pipe.snapshot_saved([first], before_writing=(data,)) == data.nbytes
        with pytest.raises(RuntimeError, match="saved"):
            pipe.launch_batch([(_fill, (data, 7.0))])
        read.close()
        assert pipe.write_status(data) == "protected"
        data.add_(4)
        with pytest.raises(RuntimeError, match="version"):
            pipe.snapshot_saved([second], before_writing=(data,))
        with first.consume(pipeline=pipe):
            (grad,) = torch.autograd.grad(a, weight)
        torch.testing.assert_close(grad, torch.full_like(grad, 3))
        with pytest.raises(RuntimeError, match="version"), second.consume(pipeline=pipe):
            torch.autograd.grad(b, weight)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_snapshot_saved_partial_failure_is_retryable_and_rejects_active_use(monkeypatch):
    torch = _torch()
    bank = torch.full((2, 64), 2.0, device="cuda")
    w = torch.ones_like(bank[0], requires_grad=True)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            loss = (w * bank[0] + w * bank[1]).sum()
            with pytest.raises(RuntimeError, match="between stages"):
                pipe.snapshot_saved((group,), before_writing=(bank,))
        with group.consume(), pytest.raises(RuntimeError, match="between stages"):
            pipe.snapshot_saved((group,), before_writing=(bank,))
        clone = torch.Tensor.clone
        calls = []

        def fail(t):
            calls.append(t.data_ptr())
            if len(calls) == 2:
                raise LookupError("partial")
            return clone(t)

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "clone", fail)
            with pytest.raises(LookupError, match="partial"):
                pipe.snapshot_saved([group], before_writing=(bank,))
        assert all(pipe.write_status(row) == "protected" for row in bank)
        assert pipe.snapshot_saved([group], before_writing=(bank,)) == bank.nbytes
        pipe.launch_batch([(_fill, (bank.flatten(), 9.0))])
        with group.consume(pipeline=pipe):
            (grad,) = torch.autograd.grad(loss, w)
    torch.testing.assert_close(grad, torch.full_like(w, 4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_snapshot_saved_cannot_redirect_workspace_or_plain_hooks():
    torch = _torch()
    a = torch.full((32,), 2.0, device="cuda")
    w = torch.ones_like(a, requires_grad=True)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with ti.interop.torch_cuda_saved_group(protect=True) as group, group.workspace(a) as (value,):
            with ti.interop.torch_cuda_saved_values() as hooks:
                y = value * w
        with pytest.raises(TypeError, match="group"):
            pipe.snapshot_saved([hooks], before_writing=(a,))
        with pytest.raises(RuntimeError, match="workspace"):
            pipe.snapshot_saved([group], before_writing=(a,))
        assert pipe.write_status(a) == "protected"
        with group.consume(pipeline=pipe):
            (grad,) = torch.autograd.grad(y.sum(), w)
        torch.testing.assert_close(grad, a)
        assert pipe.snapshot_saved([group], before_writing=(a,)) == 0


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_snapshot_saved_rechecks_declared_versions_after_clone(monkeypatch):
    torch = _torch()
    data = torch.full((32,), 4.0, device="cuda")
    w = torch.ones_like(data, requires_grad=True)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pipe.access(reads=(data,)), ti.interop.torch_cuda_saved_group(protect=True) as group:
            loss = (w * torch.from_dlpack(data)).sum()

        clone = torch.Tensor.clone

        def mutate(t):
            result = clone(t)
            data.add_(1)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "clone", mutate)
            with pytest.raises(RuntimeError, match="version"):
                pipe.snapshot_saved([group], before_writing=[data])
        assert pipe.write_status(data) == "protected"
        with pytest.raises(RuntimeError, match="version"), group.consume(pipeline=pipe):
            torch.autograd.grad(loss, w)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_snapshot_saved_failed_registration_keeps_original_graph(monkeypatch):
    from taichi_forge.lang import _torch_saved

    torch = _torch()
    data = torch.full((2, 32), 3.0, device="cuda")
    w = torch.ones_like(data[0], requires_grad=True)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            loss = (w * data[0] + w * data[1]).sum()
        registered = len(_torch_saved._live)
        original = _torch_saved.finalize
        calls = 0

        def fail(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise MemoryError("register")
            return original(*args)

        with monkeypatch.context() as patch:
            patch.setattr(_torch_saved, "finalize", fail)
            with pytest.raises(MemoryError, match="register"):
                pipe.snapshot_saved((group,), before_writing=(data,))
        assert len(_torch_saved._live) == registered
        assert all(pipe.write_status(row) == "protected" for row in data)
        with group.consume(pipeline=pipe):
            (grad,) = torch.autograd.grad(loss, w)
        torch.testing.assert_close(grad, torch.full_like(w, 6))
        assert pipe.write_status(data) != "protected"
