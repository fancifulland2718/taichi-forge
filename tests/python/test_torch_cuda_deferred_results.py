"""Transfer a batch of borrowed and fresh Torch results to independent CUDA readers."""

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
def test_mixed_adjoint_transfers_reservation_before_cotangent_release():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["deferred_results"]
    worker = torch.cuda.Stream()
    x, y, unused = [torch.ones(256, device="cuda", requires_grad=True) for _ in range(3)]
    scale = torch.full_like(x, 3)
    late = torch.empty_like(x)
    outputs = [torch.empty_like(x) for _ in range(2)]
    with ti.interop.torch_cuda_pipeline() as pipe:
        for i, out in enumerate(outputs):
            pipe.launch_batch([(_fill, (late, 2.0 + i))])
            with torch.cuda.stream(worker), pipe.access(reads=(x, y, scale)):
                with ti.interop.torch_cuda_saved_group(protect=True) as saves:
                    value = y + scale * x if i else x + scale * y
            token = ti.interop.defer_torch_cuda_read(late)
            with torch.cuda.stream(worker), saves.consume(pipeline=pipe, reads=(token,)):
                grads = torch.autograd.grad(value, (x, y, unused), grad_outputs=token.tensor, allow_unused=True)
                assert grads[i].data_ptr() == late.data_ptr()
                with pytest.raises(ValueError, match="fresh"):
                    pipe.publish(*grads[:2])
                a, b, absent = pipe.defer_results(*grads)
                assert absent is None and not token.closed
            del grads
            assert token.closed and not a.closed and not b.closed
            with pytest.raises(RuntimeError, match="deferred"):
                pipe.launch_batch([(_fill, (late, 9.0))])
            pipe.launch_batch([(_add, (a, b, out))])
            assert a.closed and b.closed
    for i, out in enumerate(outputs):
        torch.testing.assert_close(out, torch.full_like(out, 4 * (2 + i)))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_borrowed_result_keeps_original_writer_without_extra_reader_wait(monkeypatch):
    torch = _torch()
    writer, producer, consumer = (torch.cuda.Stream() for _ in range(3))
    x = torch.empty(64, device="cuda")
    waits = []
    records = []
    wait, record = torch.cuda.Stream.wait_event, torch.cuda.Stream.record_event

    def trace(stream, event):
        if stream.cuda_stream == consumer.cuda_stream:
            waits.append(event)
        return wait(stream, event)

    def capture(stream, *args, **kwargs):
        event = record(stream, *args, **kwargs)
        records.append(event)
        return event

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace)
    monkeypatch.setattr(torch.cuda.Stream, "record_event", capture)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(writer), pipe.access(writes=(x,)):
            torch.cuda._sleep(2000000)
            x.fill_(5)
        original = records[-1]
        with pytest.raises(LookupError, match="late failure"):
            with torch.cuda.stream(producer), pipe.access(reads=(x,)):
                torch.cuda._sleep(2000000)
                a, b, c = pipe.defer_results(x[:32], x.square(), x[16:48])
                raise LookupError("late failure")
        produced = records[-1]
        with torch.cuda.stream(consumer):
            first = pipe.apply(torch.square, a)
            assert original in waits and produced not in waits
            with pytest.raises(RuntimeError, match="deferred"):
                pipe.launch_batch([(_fill, (x[31:32], -1.0))])
            second = pipe.apply(torch.sqrt, b)
            assert waits.count(produced) == 1
            with pytest.raises(LookupError, match="reader"), pipe.access(reads=(c,)) as (view,):
                third = view.clone()
                raise LookupError("reader")
        assert a.closed and b.closed and c.closed
        pipe.launch_batch([(_fill, (x, -1.0))])
    for result, value in ((first, 25), (second, 5), (third, 5)):
        torch.testing.assert_close(result, torch.full_like(result, value))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_mixed_results_reject_uncovered_or_foreign_storage_as_a_unit():
    torch = _torch()
    x = torch.ones(128, device="cuda")
    dest = torch.empty_like(x)
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with pytest.raises(RuntimeError, match="active"):
            pipe.defer_results(x)
        with pipe.access(reads=(x[2:66],), writes=(dest,)):
            fresh = x[2:66].square()
            for bad in (x[:4], x[65:67], x[3:8].view(torch.int32), torch.from_dlpack(x[3:8])):
                with pytest.raises(ValueError, match="covered"):
                    pipe.defer_results(fresh, x[3:8], bad)
            with pytest.raises(ValueError, match="destination"):
                pipe.defer_results(x[4:6], dest[::2])
            with pytest.raises(ValueError, match="Torch-owned"):
                pipe.defer_results(torch.from_dlpack(fresh))
            with pytest.raises(ValueError, match="detached"):
                pipe.defer_results(torch.ones_like(x, requires_grad=True))
            with pytest.raises(TypeError, match="Torch"):
                pipe.defer_results(x[3:4], 0)
        # Invalid tuples left no protection, even on their valid prefix.
        pipe.launch_batch([(_fill, (x, 3.0)), (_fill, (fresh, -1.0))])
        with pipe.access(reads=(x[::2],)):
            with pytest.raises(ValueError, match="covered"):
                pipe.defer_results(x[1:63:2])
            (expanded,) = pipe.defer_results(x[::2].expand(2, -1))
        with pipe.access(reads=(expanded,)) as (alias,):
            assert alias.data_ptr() == x.data_ptr() and alias.stride() == (0, 2)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_strided_results_retain_layout_and_require_explicit_packing():
    torch = _torch()
    x = torch.arange(64, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x[::2])
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pipe.access(reads=(x,)), pytest.raises(BufferError, match="compact"):
            pipe.defer_results(x[::2])
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with pipe.access(reads=(x,)):
            a, b = pipe.defer_results(x[::2], x[1:2].expand(32))
        with pytest.raises(BufferError, match="compact"):
            pipe.launch_batch([(_add, (a, b, out))])
        assert not a.closed and not b.closed
        assert pipe.launch_batch([(_add, (a, b, out))], pack_inputs=True) == 2 * out.nbytes
    torch.testing.assert_close(out, x[::2] + 1)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_mixed_results_keep_original_import_and_independent_versions():
    torch = _torch()
    old = torch.full((64,), 4.0, device="cuda")
    owner = old.detach()
    replacement = torch.full_like(old, 7)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with ti.interop.from_dlpack(owner) as imported:
            owner.set_(replacement)
            with pipe.access(reads=(imported,)) as (source,):
                first, second, fresh = pipe.defer_results(source, source, source.square())
        first.close()
        with pytest.raises(RuntimeError, match="deferred"):
            pipe.launch_batch([(_fill, (old, -1.0))])
        pipe.launch_batch([(_add, (second, fresh, replacement))])
        with pipe.access(reads=(old,)):
            (stale,) = pipe.defer_results(old)
        old.add_(1)
        with pytest.raises(RuntimeError, match="version"):
            pipe.apply(torch.square, stale)
        stale.close()
    torch.testing.assert_close(owner, torch.full_like(owner, 20))
