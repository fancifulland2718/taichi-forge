"""The next external reader can be outstanding before it submits any work."""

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


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_completed_graph_still_has_a_deferred_reader_then_backward():
    torch = _torch()

    @ti.kernel
    def publish(dst: ti.types.ndarray(ti.f32, 1), value: ti.f32):
        for i in dst:
            dst[i] = value

    b = ti.graph.GraphBuilder()
    b.dispatch(
        publish,
        ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=1),
        ti.graph.Arg(ti.graph.ArgKind.SCALAR, "value", ti.f32),
    )
    graph = b.compile()
    storage = torch.empty(128, device="cuda")
    base = storage[:64]
    producer = base.detach()
    worker = torch.cuda.Stream()
    w = torch.ones_like(base, requires_grad=True)
    with ti.interop.from_dlpack(producer) as view:
        ticket = graph.submit(dict(dst=view, value=2.0))
        producer.set_(torch.zeros_like(producer))
        future = ti.interop.defer_torch_cuda_read(view)
    ticket.wait()
    assert ticket.done()
    with ti.interop.from_dlpack(storage[63:]) as overlap:
        bound = graph.bind(dict(dst=overlap, value=-9.0))
        with pytest.raises(RuntimeError, match="deferred"):
            graph.submit(bound)
        ti.interop.launch_torch_batch([(publish, (storage[64:], 5.0))])
        with torch.cuda.stream(worker), ti.interop.torch_cuda_access(future, w) as (x, param):
            assert x.data_ptr() == base.data_ptr() and not future.closed
            with ti.interop.torch_cuda_saved_values() as saves:
                result = param * x
        assert future.closed and saves.snapshot_bytes == 0
        with pytest.raises(RuntimeError, match="saved for backward"):
            graph.submit(bound)
        with torch.cuda.stream(worker), saves.consume():
            (grad,) = torch.autograd.grad(result.sum(), w)
        graph.submit(bound).wait()
    torch.testing.assert_close(grad, torch.full_like(w, 2))
    torch.testing.assert_close(producer, torch.zeros_like(producer))
    graph.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_cancel_retry_reentry_and_independent_readers():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["deferred_read"]
    x = torch.ones(64, device="cuda")
    first = ti.interop.defer_torch_cuda_read(x)
    second = ti.interop.defer_torch_cuda_read(x)
    with pytest.raises(RuntimeError, match="inside"):
        _ = first.tensor
    with pytest.raises(TypeError), ti.interop.torch_cuda_access(first, torch.ones(4)):
        pytest.fail("invalid access")
    assert not first.closed
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(TypeError), pipe.access(writes=(first,)):
            pytest.fail("read as write")
        with pytest.raises(RuntimeError, match="deferred"), pipe.access(reads=(first,), writes=(x,)):
            pytest.fail("alias write")
        with pipe.access(reads=(first, first)) as (a, b):
            assert a is b is first.tensor
            with pytest.raises(RuntimeError, match="active"):
                first.close()
            with pytest.raises(RuntimeError, match="active"), ti.interop.torch_cuda_access(first):
                pytest.fail("reentry")
        assert first.closed and not second.closed
        with pytest.raises(RuntimeError, match="closed"), pipe.access(reads=(first,)):
            pytest.fail("reuse")
        with pytest.raises(RuntimeError, match="deferred"), pipe.access(writes=(x,)):
            pytest.fail("other outstanding reader")
        second.close()
        second.close()
        pending = ti.interop.defer_torch_cuda_read(x)
        ref = weakref.ref(pending)
        del pending
        gc.collect()
        assert ref() is None
        with pipe.access(writes=(x,)):
            x.zero_()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_loan_orders_only_conflicts_even_on_error(monkeypatch):
    torch = _torch()
    data = ti.ndarray(ti.f32, 1024)
    try:
        read = ti.interop.defer_torch_cuda_read(data)
    except ValueError as exc:
        if "stream-ordered runtime storage" in str(exc):
            pytest.skip("requires CUDA stream-ordered allocations")
        raise
    other = torch.empty(1024, device="cuda")
    worker = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    waits = []
    wait = torch.cuda.Stream.wait_event

    def record(stream, event):
        if stream.cuda_stream == default.cuda_stream:
            waits.append(event)
        return wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", record)
    with pytest.raises(RuntimeError, match="deferred"):
        data.fill(3)
    read.close()
    data.fill(4)
    with ti.interop.torch_cuda_pipeline() as pipe:
        read = ti.interop.defer_torch_cuda_read(data)
        with pytest.raises(LookupError, match="partial"):
            with torch.cuda.stream(worker), pipe.access(reads=(read,)) as (values,):
                torch.cuda._sleep(2000000)
                result = values.square()
                raise LookupError("partial")
        assert read.closed
        waits.clear()
        with pipe.access(writes=(other,)):
            other.zero_()
        assert not waits
        with pipe.access(writes=(data,)) as (target,):
            target.zero_()
        assert len(waits) == 1
    torch.testing.assert_close(result, torch.full_like(other, 16))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_cotangent_and_strict_validation():
    torch = _torch()
    w = torch.ones(64, device="cuda", requires_grad=True)
    late = torch.full_like(w, 3)
    worker = torch.cuda.Stream()
    with pytest.raises(ValueError, match="detached"):
        ti.interop.defer_torch_cuda_read(w)
    with pytest.raises(BufferError, match="compact"):
        ti.interop.defer_torch_cuda_read(late[::2])
    with pytest.raises(TypeError):
        ti.interop.defer_torch_cuda_read(torch.zeros(2))
    with torch.cuda.stream(worker), ti.interop.torch_cuda_access(w):
        with ti.interop.torch_cuda_saved_values() as saves:
            result = w.square()
    stale = ti.interop.defer_torch_cuda_read(late)
    late.add_(1)
    with pytest.raises(RuntimeError, match="version"), ti.interop.torch_cuda_access(stale):
        pytest.fail("Torch mutation")
    stale.close()
    read = ti.interop.defer_torch_cuda_read(late)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(worker), saves.consume(reads=(read,), pipeline=pipe):
            (grad,) = torch.autograd.grad(result, w, grad_outputs=read.tensor)
        assert read.closed
        with pipe.access(writes=(late,)):
            late.zero_()
    torch.testing.assert_close(grad, torch.full_like(w, 8))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_apply_keeps_storage_without_the_torch_wrapper():
    torch = _torch()
    worker = torch.cuda.Stream()
    source = torch.full((2048,), 3.0, device="cuda")
    ptr = source.data_ptr()
    reference = weakref.ref(source)
    pending = ti.interop.defer_torch_cuda_read(source)
    del source
    gc.collect()
    assert reference() is None

    def transform(value):
        assert value.data_ptr() == ptr
        return value.square()

    with ti.interop.torch_cuda_pipeline() as pipe, torch.cuda.stream(worker):
        output = pipe.apply(transform, pending)
    assert pending.closed
    torch.testing.assert_close(output, torch.full_like(output, 9))
