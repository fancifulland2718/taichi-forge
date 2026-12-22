"""Inspect declared reuse hazards without disturbing pipeline ordering."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@ti.kernel
def _fill(a: ti.types.ndarray(ti.f32, 1), value: ti.f32):
    for i in a:
        a[i] = value


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_write_status_distinguishes_live_and_submitted_readers(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_write_status"]
    worker, other = torch.cuda.Stream(), torch.cuda.Stream()
    slot = ti.ndarray(ti.f32, 256)
    alias = ti.interop.torch_cuda_view(slot)
    out = torch.empty_like(alias)
    with ti.interop.torch_cuda_pipeline() as pipe:
        pipe.launch_batch([(_fill, (slot, 2.0))])
        first = ti.interop.defer_torch_cuda_read(slot)
        second = ti.interop.defer_torch_cuda_read(first)
        first.close()
        assert pipe.write_status(alias) == "protected"
        with pytest.raises(RuntimeError, match="deferred"):
            pipe.launch_batch([(_fill, (slot, 9.0))])
        with pytest.raises(ArithmeticError):
            with torch.cuda.stream(worker), pipe.access(reads=(second,), writes=(out,)) as (src, dst):
                torch.square(src, out=dst)
                raise ArithmeticError
        assert second.closed
        reader = pipe._tails[worker.cuda_stream][1]
        with torch.cuda.stream(worker), pipe.access(reads=(out,)):
            pass  # Unrelated later work must not determine slot readiness.
        queried = []

        def query(event):
            queried.append(event)
            return event is not reader

        def forbidden(*args, **kwargs):
            raise AssertionError("inspection must not record events, wait or synchronize")

        with monkeypatch.context() as patch:
            patch.setattr(type(reader), "query", query)
            for method in ("wait_event", "record_event", "synchronize"):
                patch.setattr(torch.cuda.Stream, method, forbidden)
            assert pipe.write_status(slot) == "pending"
            with torch.cuda.stream(worker):
                assert pipe.write_status(alias) == "ordered"
            with torch.cuda.stream(other):
                assert pipe.write_status(alias) == "pending"
            assert reader in queried and pipe._tails[worker.cuda_stream][1] not in queried

        waits = []
        wait = torch.cuda.Stream.wait_event

        def watch(stream, event):
            waits.append(event)
            return wait(stream, event)

        monkeypatch.setattr(torch.cuda.Stream, "wait_event", watch)
        pipe.launch_batch([(_fill, (slot, 9.0))])
        assert waits == [reader]
        with monkeypatch.context() as patch:
            patch.setattr(type(reader), "query", forbidden)
            assert pipe.write_status(alias) == "ordered"
    assert out.eq(4).all() and alias.eq(9).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_write_status_saved_values_holes_and_rebinding():
    torch = _torch()
    bank = torch.full((128,), 3.0, device="cuda")
    alias = torch.from_dlpack(bank)
    x = torch.ones(64, device="cuda", requires_grad=True)
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with pipe.access(reads=(x, bank)), ti.interop.torch_cuda_saved_group(protect=True) as saves:
            loss = (x * bank[::2]).sum()
        assert pipe.write_status(alias[1:2]) == "protected"
        assert pipe.write_status(alias[-2:]) == "protected"
        assert pipe.write_status(alias[-1:]) == "ordered"
        with saves.consume(pipeline=pipe):
            torch.autograd.grad(loss, x, retain_graph=True)
        assert pipe.write_status(alias) == "protected"
        with saves.consume(pipeline=pipe):
            (grad,) = torch.autograd.grad(loss, x)
        assert pipe.write_status(alias) == "ordered"
        with ti.interop.from_dlpack(bank) as imported:
            token = ti.interop.defer_torch_cuda_read(imported)
            bank.set_(torch.zeros_like(bank))
            assert pipe.write_status(imported) == "protected"
            assert pipe.write_status(bank) == "ordered"
        assert pipe.write_status(alias) == "protected"
        token.close()
        assert pipe.write_status(alias) == "ordered"
    assert grad.eq(3).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_write_status_does_not_reserve_or_admit_writes():
    torch = _torch()
    x = torch.ones(32, device="cuda")
    with ti.interop.torch_cuda_pipeline() as pipe:
        assert pipe.write_status(x) == "ordered"
        with ti.interop.torch_cuda_access(reads=(x,)):
            assert pipe.write_status(x) == "protected"
        with pipe.access(writes=(x,)):
            with pytest.raises(RuntimeError, match="nested"):
                pipe.write_status(x)
        with pytest.raises(TypeError):
            pipe.write_status(torch.zeros(4))
        assert pipe.write_status(x[::2]) == "ordered"
        with pytest.raises(BufferError, match="compact"):
            with pipe.access(writes=(x[::2],)):
                pass
        token = ti.interop.defer_torch_cuda_read(x)
        with pytest.raises(TypeError):
            pipe.write_status(token)
        with pytest.raises(RuntimeError, match="deferred"):
            with pipe.access(writes=(x,)):
                pass
        token.close()
    with pytest.raises(RuntimeError, match="closed"):
        pipe.write_status(x)
