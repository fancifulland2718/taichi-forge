"""Select additional Torch or Forge readers after producer handoff."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@ti.kernel
def _add(a: ti.types.ndarray(ti.f32, 1), b: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
    for i in out:
        out[i] = a[i] + b[i]


@ti.kernel
def _fill(a: ti.types.ndarray(ti.f32, 1), value: ti.f32):
    for i in a:
        a[i] = value


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_independent_cancellation_and_last_reader():
    torch = _torch()
    caps = ti.interop.capabilities()["providers"]["torch_cuda"]
    assert caps["deferred_read_fanout"] and caps["deferred_read_snapshot"]
    x = torch.ones(256, device="cuda")
    reserve = ti.interop.defer_torch_cuda_read
    original = reserve(x)
    later = reserve(original)
    cancelled = reserve(later)
    cancelled.close()
    assert later.snapshot_bytes == cancelled.snapshot_bytes == 0
    with ti.interop.torch_cuda_access(reads=(original,)) as (value,):
        assert value.data_ptr() == x.data_ptr()
        with pytest.raises(RuntimeError, match="active"):
            reserve(original)
    with pytest.raises(RuntimeError, match="closed"):
        reserve(original)
    with pytest.raises(RuntimeError, match="deferred"):
        ti.interop.launch_torch_batch([(_fill, (x, 9.0))])
    with pytest.raises(ArithmeticError):
        with ti.interop.torch_cuda_access(reads=(later,)) as (value,):
            assert value.data_ptr() == x.data_ptr()
            raise ArithmeticError
    assert later.closed
    ti.interop.launch_torch_batch([(_fill, (x, 9.0))])
    assert x.eq(9).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_after_backward_fanout_before_forge_reuse():
    torch = _torch()
    worker, side = torch.cuda.Stream(), torch.cuda.Stream()
    x, y = [torch.ones(1024, device="cuda", requires_grad=True) for _ in range(2)]
    slot = ti.ndarray(ti.f32, x.numel())
    out = torch.empty_like(x)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(worker), ti.interop.torch_cuda_saved_group(protect=True) as saves:
            loss = pipe.apply(lambda u, v: u - v.square(), x, y)
        with torch.cuda.stream(worker), pipe.access(writes=(slot,)) as (value,):
            torch.cuda._sleep(1000000)
            value.fill_(2)
        with torch.cuda.stream(worker), saves.consume(pipeline=pipe, reads=(slot,)):
            grads = torch.autograd.grad(loss, (x, y), grad_outputs=value)
            a, b = pipe.defer_results(*grads)
        del grads
        with torch.cuda.stream(side):
            late, fresh = [ti.interop.defer_torch_cuda_read(t, snapshot=(slot,), pipeline=pipe) for t in (a, b)]
        assert late.snapshot_bytes == x.nbytes and fresh.snapshot_bytes == 0
        with pytest.raises(RuntimeError, match="deferred"):
            pipe.launch_batch([(_fill, (slot, 9.0))])
        pipe.launch_batch([(_add, (a, b, out))])
        pipe.launch_batch([(_fill, (slot, 9.0))])
        with torch.cuda.stream(worker):
            result = pipe.apply(torch.sub, late, fresh)
    assert a.closed and b.closed and late.closed and fresh.closed
    assert late.snapshot_bytes == x.nbytes
    assert result.eq(6).all() and out.eq(-2).all() and value.eq(9).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_reserve_tracks_import_generation_and_partial_overlap():
    torch = _torch()
    reserve = ti.interop.defer_torch_cuda_read
    producer = torch.full((128,), 2.0, device="cuda")
    old = producer.detach()
    replacement = torch.zeros_like(old)
    with ti.interop.from_dlpack(producer) as imported:
        producer.set_(replacement)
        first = reserve(imported)
    other = reserve(first, snapshot=(producer,))
    with torch.inference_mode():
        copy = reserve(other, snapshot=(old[-1:],))
    assert other.snapshot_bytes == 0 and copy.snapshot_bytes == old.nbytes
    first.close()
    with ti.interop.torch_cuda_access(reads=(other,)) as (v,):
        assert v.data_ptr() == old.data_ptr()
    ti.interop.launch_torch_batch([(_fill, (old, 7.0))])
    with ti.interop.torch_cuda_access(reads=(copy,)) as (v,):
        assert not v.is_inference() and v.eq(2).all()
    assert old.eq(7).all() and producer.eq(0).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_failed_selection_preserves_pending_strided_reader():
    torch = _torch()
    reserve = ti.interop.defer_torch_cuda_read
    x = torch.ones(128, device="cuda")
    token = reserve(x[::2], allow_strided=True)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(BufferError, match="compact"):
            reserve(token)
        with pytest.raises(BufferError):
            reserve(token, allow_strided=True, snapshot=(token,), pipeline=pipe)
        with pipe.access(reads=(x,)):
            with pytest.raises(RuntimeError, match="nested"):
                reserve(token, allow_strided=True, pipeline=pipe)
    with pytest.raises(RuntimeError, match="closed"):
        reserve(token, allow_strided=True, pipeline=pipe)
    with pytest.raises(TypeError, match="sequence"):
        reserve(token, allow_strided=True, snapshot=x)
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        # The conservative span includes holes but excludes the trailing element.
        strict = reserve(token, allow_strided=True, snapshot=(x[-1:],), pipeline=pipe)
        assert strict.snapshot_bytes == 0
        strict.close()
        copy = reserve(token, allow_strided=True, snapshot=(x[1:2],), pipeline=pipe)
        assert copy.snapshot_bytes == x.nbytes // 2 and not token.closed
        result = pipe.apply(torch.square, copy)
    x.add_(1)
    with pytest.raises(RuntimeError, match="version"):
        reserve(token, allow_strided=True, snapshot=(x,))
    token.close()
    assert result.eq(1).all()
