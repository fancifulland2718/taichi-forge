"""A compact deferred input can serve multiple consumers of the same value."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@ti.kernel
def _copy(src: ti.types.ndarray(ti.f32, 2), dst: ti.types.ndarray(ti.f32, 2)):
    for i, j in dst:
        dst[i, j] = src[i, j]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pack_once_and_fork_transpose_after_source_reuse(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["deferred_read_packing"]
    reserve = ti.interop.defer_torch_cuda_read
    worker, reader = torch.cuda.Stream(), torch.cuda.Stream()
    buf = ti.ndarray(ti.f32, (32, 64))
    x = ti.interop.torch_cuda_view(buf).t()
    out = torch.empty(x.shape, device="cuda")
    expected = torch.arange(x.numel(), device="cuda", dtype=x.dtype).view_as(x)
    clone = torch.Tensor.clone
    copies = []

    def count(source, **kwargs):
        copies.append(source.data_ptr())
        return clone(source, **kwargs)

    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with torch.cuda.stream(worker), pipe.access(writes=(x,)):
            torch.cuda._sleep(1000000)
            x.copy_(expected)
        with monkeypatch.context() as patch, torch.cuda.stream(reader), torch.inference_mode():
            patch.setattr(torch.Tensor, "clone", count)
            first = reserve(x, pack=True, snapshot=(buf,), pipeline=pipe)
            second = reserve(first, pack=True, pipeline=pipe)
        assert copies == [x.data_ptr()]
        assert first.snapshot_bytes == x.nbytes and not second.snapshot_bytes
        assert not first.overlaps(buf)
        with torch.cuda.stream(worker), pipe.access(writes=(buf,)) as (alias,):
            alias.zero_()
        pipe.launch_batch([(_copy, (second, out))])
        with torch.cuda.stream(worker), pipe.access(reads=(first,)) as (value,):
            assert value.is_contiguous() and not value.is_inference()
            result = value.square()
            pipe.publish(result)
    assert first.closed and second.closed
    torch.testing.assert_close(result, expected.square())
    torch.testing.assert_close(out, expected)
    assert not x.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_packing_is_opt_in_and_does_not_snapshot_compact_inputs():
    torch = _torch()
    reserve = ti.interop.defer_torch_cuda_read
    x = torch.ones((8, 16), device="cuda")
    with pytest.raises(TypeError, match="bool"):
        reserve(x, pack=1)
    with pytest.raises(ValueError, match="detached"):
        reserve(x.t().requires_grad_(), pack=True)
    with pytest.raises(BufferError, match="compact"):
        reserve(x.t())
    with pytest.raises(BufferError, match="untransformed"):
        reserve(torch._neg_view(x.t()), pack=True)
    original = reserve(x.t(), allow_strided=True, snapshot=(x,))
    with ti.interop.torch_cuda_access(reads=(original,)) as (preserved,):
        assert preserved.stride() == x.t().stride()
    with ti.interop.torch_cuda_pipeline() as pipe, pytest.raises(BufferError, match="compact"):
        reserve(x.t(), pack=True, pipeline=pipe)
    pending = reserve(x, pack=True)
    assert not pending.snapshot_bytes and pending.overlaps(x)
    with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
        pytest.fail("compact input was not borrowed")
    selected = reserve(pending, pack=True, snapshot=(x,))
    assert selected.snapshot_bytes == x.nbytes and not selected.overlaps(x)
    x.add_(1)
    with pytest.raises(RuntimeError, match="version"):
        reserve(pending, pack=True)
    pending.close()
    with ti.interop.torch_cuda_access(reads=(selected,)) as (value,):
        assert value.eq(1).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_packed_label_survives_replacement_and_retained_backward():
    torch = _torch()
    reserve = ti.interop.defer_torch_cuda_read
    with torch.cuda.stream(torch.cuda.Stream()):
        bank = torch.arange(32, device="cuda", dtype=torch.float32)
        weight = torch.ones(16, device="cuda", requires_grad=True)
        pending = []
        for target in (bank[::2], bank[1::2], bank[:1].expand(16)):
            read = reserve(target, pack=True)
            assert read.snapshot_bytes == target.nbytes
            with ti.interop.torch_cuda_access(reads=(read,)) as (label,):
                with ti.interop.torch_cuda_saved_group(protect=True) as saves:
                    loss = (weight * label).sum()
            assert read.closed
            pending.append((loss, saves, label, target.clone()))
        with ti.interop.torch_cuda_access(writes=(bank,)):
            bank.zero_()
        for loss, saves, label, expected in reversed(pending):
            for retain in (True, False):
                with pytest.raises(RuntimeError, match="saved"), ti.interop.torch_cuda_access(writes=(label,)):
                    pytest.fail("a packed save became writable too soon")
                with saves.consume():
                    (grad,) = torch.autograd.grad(loss, weight, retain_graph=retain)
                torch.testing.assert_close(grad, expected)
            with ti.interop.torch_cuda_access(writes=(label,)):
                label.zero_()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pack_failure_keeps_pending_input_and_orders_retry(monkeypatch):
    torch = _torch()
    reserve = ti.interop.defer_torch_cuda_read
    clone = torch.Tensor.clone
    caller = torch.cuda.Stream()

    def fail(tensor, **kwargs):
        clone(tensor, **kwargs)
        raise ArithmeticError("after packing")

    with torch.cuda.stream(caller):
        x = torch.ones(128, device="cuda")
        source = reserve(x[::2], allow_strided=True)
        with monkeypatch.context() as patch, pytest.raises(ArithmeticError, match="after packing"):
            patch.setattr(torch.Tensor, "clone", fail)
            reserve(source, pack=True)
        assert not source.closed and torch.cuda.current_stream() == caller
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
            pytest.fail("reader lost")
        packed = reserve(source, pack=True)
        source.close()
        with ti.interop.torch_cuda_access(writes=(x,)):
            x.zero_()
        with ti.interop.torch_cuda_access(reads=(packed,)) as (result,):
            assert result.eq(1).all()
