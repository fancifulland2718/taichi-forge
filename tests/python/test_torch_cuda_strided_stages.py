"""Torch-side strided views retain their storage and stream dependencies."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_fresh_output_rejects_independent_offset_storage():
    torch = _torch()
    bank = torch.ones(128, device="cuda")
    for enable in (False, True):
        with ti.interop.torch_cuda_pipeline(allow_strided=enable) as pipe:
            with pytest.raises(ValueError, match="fresh"):
                pipe.apply(lambda x: torch.from_dlpack(x[32:]), bank)
            with pytest.raises(ValueError, match="fresh"):
                pipe.apply(lambda x: torch.from_dlpack(bank), torch.from_dlpack(bank[32:]))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_strided_pipeline_orders_far_end_of_reads_and_partial_writes():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["strided_torch_stages"]

    @ti.kernel
    def copy(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            y[i] = x[i]

    @ti.kernel
    def clear(x: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            x[i] = -1

    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    bank = ti.ndarray(ti.f32, 256)
    value = ti.interop.torch_cuda_view(bank)
    value.fill_(3)
    odd = value[1::2]
    tail = torch.from_dlpack(value[-1:])
    out = torch.zeros_like(tail)
    sample = torch.zeros_like(odd)
    ti.interop.launch_torch_batch([(copy, (tail, out)), (clear, (sample,))])
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with torch.cuda.stream(first), pytest.raises(LookupError, match="partial"):
            with pipe.access(writes=(odd,)):
                torch.cuda._sleep(3000000)
                odd.fill_(7)
                raise LookupError("partial")
        pipe.launch_batch([(copy, (tail, out))])
        with torch.cuda.stream(second), pipe.access(reads=(odd,), writes=(sample,)):
            torch.cuda._sleep(3000000)
            sample.copy_(odd)
        pipe.launch_batch([(clear, (tail,))])
    torch.testing.assert_close(out, torch.full_like(out, 7))
    torch.testing.assert_close(sample, torch.full_like(sample, 7))
    torch.testing.assert_close(tail, torch.full_like(tail, -1))
    torch.testing.assert_close(value[::2], torch.full_like(odd, 3))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_strided_stages_keep_strict_kernels_and_protect_backward():
    torch = _torch()

    @ti.kernel
    def flatten(a: ti.types.ndarray(ti.f32, 2), b: ti.types.ndarray(ti.f32, 2)):
        for i, j in a:
            b[i, j] = a[i, j]

    bank = torch.arange(128, device="cuda", dtype=torch.float32)
    value = bank.view(8, 16).t()
    target = torch.empty((16, 8), device="cuda")
    w = torch.ones_like(value, requires_grad=True)
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with torch.cuda.stream(first):
            view = pipe.apply(lambda t: t.square().t(), bank.view(8, 16))
            assert not view.is_contiguous()
        with pytest.raises(BufferError, match="compact"):
            pipe.launch_batch([(flatten, (view, target))])
        assert pipe.launch_batch([(flatten, (view, target))], pack_inputs=True) == target.nbytes
        with torch.cuda.stream(second), pipe.access(reads=(value, w)):
            with ti.interop.torch_cuda_saved_values() as saved:
                loss = value * w
        with pytest.raises(RuntimeError, match="saved for backward"), pipe.access(writes=(bank[1::2],)):
            pytest.fail("overlapping saved value was writable")
        upstream = bank[1:2].expand_as(value)
        with torch.cuda.stream(second), saved.consume(pipeline=pipe, reads=(upstream,)):
            (grad,) = torch.autograd.grad(loss, w, grad_outputs=upstream)
    torch.testing.assert_close(grad, value)
    torch.testing.assert_close(target, value.square())


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_strided_stages_reject_broadcast_writes_and_cover_fresh_siblings():
    torch = _torch()
    with pytest.raises(TypeError, match="bool"), ti.interop.torch_cuda_pipeline(allow_strided="no"):
        pytest.fail("invalid opt-in")
    x = torch.arange(256, device="cuda", dtype=torch.float32)
    first, second = torch.cuda.Stream(), torch.cuda.Stream()

    def sliced(t):
        torch.cuda._sleep(3000000)
        return t.square()[::4]

    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        for bad in (x[0].expand(8), x.as_strided((4, 4), (2, 2))):
            with pytest.raises(BufferError, match="non-overlapping"), pipe.access(writes=(bad,)):
                pytest.fail("overlapping destination")
        with torch.cuda.stream(first):
            part = pipe.apply(sliced, x)
        with torch.cuda.stream(second):
            sibling = part.as_strided((1,), (1,), storage_offset=255)
            result = pipe.apply(torch.neg, sibling)
    torch.testing.assert_close(result, -x[-1:].square())
