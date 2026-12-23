"""Multiple consumers on one stream with late replacement of disjoint saves."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_shared_targets_and_late_model_overwrite(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["reads_across_stages"]
    reserve = ti.interop.defer_torch_cuda_read
    caller, default = torch.cuda.Stream(), torch.cuda.default_stream()
    events = []
    wait = torch.cuda.Stream.wait_stream

    def trace(dst, src):
        events.append((dst, src))
        wait(dst, src)

    with torch.cuda.stream(caller):
        x = torch.arange(16, device="cuda", dtype=torch.float32)
        y = torch.full_like(x, 3)
        model = torch.full_like(x, 2, requires_grad=True)
        original = model.detach().clone()
        a = reserve(x)
        b = reserve(y[:1].expand_as(y), pack=True)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_stream", trace)
            with ti.interop.torch_cuda_access(reads=(a, b), across_stages=True) as (first, second):
                assert events == [(caller, default)]
                with ti.interop.torch_cuda_saved_group(protect=True) as group:
                    loss = ((model * first).sum() + model.square().sum())
                with ti.interop.torch_cuda_pipeline() as pipe:
                    with pytest.raises(RuntimeError, match="between stages"), ti.interop.torch_cuda_access(reads=(y,)):
                        pipe.snapshot_saved([group], before_writing=(model,))
                    with pytest.raises(RuntimeError, match="shared across stages"):
                        pipe.snapshot_saved([group], before_writing=(model, first))
                    assert pipe.snapshot_saved([group], before_writing=(model,)) == model.nbytes
                with ti.interop.torch_cuda_access(writes=(model,)):
                    model.detach().fill_(7)
                with ti.interop.torch_cuda_saved_group(protect=True) as later:
                    next_loss = (model * second).sum()
                assert not a.closed and not b.closed
                with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
                    pytest.fail("source became writable")
                events.clear()
            assert events == [(default, caller)]
        assert a.closed and b.closed
        with later.consume():
            (new,) = torch.autograd.grad(next_loss, model)
        for retain in (True, False):
            with group.consume():
                (old,) = torch.autograd.grad(loss, model, retain_graph=retain)
            torch.testing.assert_close(old, x + 2 * original)
        torch.testing.assert_close(new, y)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_shared_read_blocks_partial_save_and_preserves_alias_checks():
    torch = _torch()
    bank = torch.ones(32, device="cuda")
    w = torch.ones_like(bank, requires_grad=True)
    read = ti.interop.defer_torch_cuda_read(bank[:8])
    with ti.interop.torch_cuda_access(reads=(read,), across_stages=True):
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            loss = (w * torch.from_dlpack(bank)).sum()
        with ti.interop.torch_cuda_pipeline() as pipe, pytest.raises(RuntimeError, match="shared across stages"):
            pipe.snapshot_saved([group], before_writing=(bank[-1:],))
    bank.add_(1)
    with group.consume(), pytest.raises(RuntimeError, match="Declared CUDA input changed version"):
        torch.autograd.grad(loss, w)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_shared_read_preflight_failure_and_partial_submission():
    torch = _torch()
    x = torch.ones(32, device="cuda")
    read = ti.interop.defer_torch_cuda_read(x)
    access = ti.interop.torch_cuda_access
    for kwargs in (dict(reads=(read, x)), dict(reads=(read,), writes=(x,)), dict(reads=())):
        with pytest.raises(TypeError, match="deferred reads"), access(across_stages=True, **kwargs):
            pytest.fail("invalid multi-stage loan")
    with pytest.raises(TypeError, match="bool"):
        access(reads=(read,), across_stages=1)
    assert not read.closed
    with torch.cuda.stream(torch.cuda.Stream()):
        with pytest.raises(ArithmeticError), access(reads=(read,), across_stages=True) as (value,):
            torch.cuda._sleep(1000000)
            copied = value.clone()
            raise ArithmeticError
    assert read.closed
    with access(writes=(x,)):
        x.zero_()
    assert copied.eq(1).all()


@ti.kernel
def _copy(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
    for i in dst:
        dst[i] = src[i]


@pytest.mark.parametrize("mode", ["shared", "access", "pipeline", "batch", "readback"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_read_rechecks_replacement_during_stream_registration(monkeypatch, mode):
    torch = _torch()
    x = torch.ones(16, device="cuda")
    read = ti.interop.defer_torch_cuda_read(x)
    out = torch.zeros_like(x)
    record = torch.Tensor.record_stream
    changed = []

    def rebind(t, stream):
        if not changed:
            changed.append(True)
            with ti.interop.torch_cuda_pipeline() as pipe:
                assert pipe.snapshot_reads([read], before_writing=(x,)) == x.nbytes
        record(t, stream)

    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="changed during"):
        patch.setattr(torch.Tensor, "record_stream", rebind)
        if mode == "batch":
            ti.interop.launch_torch_batch([(_copy, (read, out))])
        elif mode == "pipeline":
            with ti.interop.torch_cuda_pipeline() as pipe:
                pipe.apply(torch.clone, read)
        elif mode == "readback":
            ti.interop.torch_cuda_readback([read])
        else:
            with ti.interop.torch_cuda_access(reads=(read,), across_stages=mode == "shared"):
                pytest.fail("stale source")
    assert not read.closed and not out.count_nonzero()
    x.zero_()
    with ti.interop.torch_cuda_access(reads=(read,), across_stages=True) as (result,):
        assert result.eq(1).all()
