"""Declared immediate handoffs for an external Torch CUDA writer."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_independent_alias_write_rejected_before_any_external_work():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["declared_access"]
    a = torch.full((64,), 2.0, device="cuda")
    independent = torch.from_dlpack(a)
    assert independent.data_ptr() == a.data_ptr()
    w = torch.ones_like(a, requires_grad=True)
    other = torch.zeros_like(a)
    with ti.interop.torch_cuda_saved_values() as saves:
        pred = a * w
    pending = ti.interop.defer_torch_cuda_read(other)
    scratch = torch.zeros_like(a)
    with pytest.raises(RuntimeError, match="saved for backward"):
        with ti.interop.torch_cuda_access(reads=(pending,), writes=(scratch, independent[63:])):
            scratch.fill_(1)
            independent.fill_(-9)
    assert not pending.closed
    torch.testing.assert_close(scratch, torch.zeros_like(scratch))
    with ti.interop.torch_cuda_access(reads=(pending, independent), writes=(scratch,)) as (src, x, dst):
        torch.add(src, x, out=dst)
    assert pending.closed
    torch.testing.assert_close(scratch, a)
    for keep in (True, False):
        with saves.consume():
            (grad,) = torch.autograd.grad(pred.sum(), w, retain_graph=keep)
            with pytest.raises(RuntimeError, match="saved for backward"), ti.interop.torch_cuda_access(writes=(independent,)):
                pytest.fail("writer entered during backward")
        torch.testing.assert_close(grad, torch.full_like(w, 2))
    with ti.interop.torch_cuda_access(writes=[independent]) as resolved:
        assert resolved is None
        independent.zero_()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_declared_read_write_reentry_and_exception_order(monkeypatch):
    torch = _torch()

    @ti.kernel
    def copy(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            y[i] = x[i]

    default = torch.cuda.default_stream()
    worker = torch.cuda.Stream()
    bank = torch.full((3072,), 3.0, device="cuda")
    src, dst, other = bank.chunk(3)
    result = torch.empty_like(src)
    copy(src, result)
    waits = []
    wait = torch.cuda.Stream.wait_stream

    def trace(stream, other_stream):
        waits.append((stream.cuda_stream, other_stream.cuda_stream))
        return wait(stream, other_stream)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", trace)
    read = ti.interop.defer_torch_cuda_read(src)
    with pytest.raises(LookupError, match="partial"):
        with torch.cuda.stream(worker), ti.interop.torch_cuda_access(reads=(read,), writes=(dst,)) as (x, y):
            torch.cuda._sleep(2000000)
            torch.square(x, out=y)
            with torch.cuda.stream(default):
                with pytest.raises(RuntimeError, match="external write"):
                    ti.interop.launch_torch_batch([(copy, (dst, result))])
                with pytest.raises(RuntimeError, match="external write"):
                    copy(other, dst)
                with pytest.raises(RuntimeError, match="external"), ti.interop.torch_cuda_access(reads=(dst,)):
                    pytest.fail("reader entered before return")
                with pytest.raises(RuntimeError, match="external"), ti.interop.torch_cuda_access(writes=(src,)):
                    pytest.fail("writer entered before return")
                ti.interop.launch_torch_batch([(copy, (src, other))])
            raise LookupError("partial")
    assert read.closed
    assert waits == [(worker.cuda_stream, default.cuda_stream), (default.cuda_stream, worker.cuda_stream)]
    ti.interop.launch_torch_batch([(copy, (dst, result))])
    torch.testing.assert_close(result, torch.full_like(result, 9))
    torch.testing.assert_close(other, torch.full_like(other, 3))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_declared_writer_blocks_only_overlapping_graph_reads():
    torch = _torch()

    @ti.kernel
    def consume(src: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
        for i in src:
            out[i] = 1 + src[i]

    b = ti.graph.GraphBuilder()
    args = [ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.f32, ndim=1) for name in ("src", "out")]
    b.dispatch(consume, *args)
    graph = b.compile()
    storage = torch.full((32,), 3.0, device="cuda")
    out = torch.empty(16, device="cuda")
    with (
        ti.interop.from_dlpack(storage[:16]) as left,
        ti.interop.from_dlpack(storage[16:]) as right,
        ti.interop.from_dlpack(out) as target,
    ):
        frame = dict(src=left, out=target)
        bound = graph.bind(frame)
        assert bound.fast_path_qualified
        graph.submit(bound).wait()
        with torch.cuda.stream(torch.cuda.Stream()), ti.interop.torch_cuda_access(writes=(left,)) as (dst,):
            assert dst.data_ptr() == storage.data_ptr()
            dst.fill_(6)
            for entry in (frame, bound):
                with pytest.raises(RuntimeError, match="external write"):
                    graph.submit(entry)
            graph.submit(dict(src=right, out=target)).wait()
        torch.testing.assert_close(out, torch.full_like(out, 4))
        graph.submit(bound).wait()
        torch.testing.assert_close(out, torch.full_like(out, 7))
    graph.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_declared_access_validates_sequences_and_respects_deferred_inputs():
    torch = _torch()
    a = torch.ones(64, device="cuda")
    other = torch.zeros_like(a)
    pending = ti.interop.defer_torch_cuda_read(a[:32])
    with pytest.raises(TypeError, match="tuples or lists"), ti.interop.torch_cuda_access(writes=other):
        pytest.fail("bare tensor")
    with pytest.raises(TypeError, match="positional"), ti.interop.torch_cuda_access(a, writes=(other,)):
        pytest.fail("mixed conventions")
    with pytest.raises(TypeError, match="read input"), ti.interop.torch_cuda_access(writes=(pending,)):
        pytest.fail("write to deferred handle")
    with pytest.raises(RuntimeError, match="deferred"), ti.interop.torch_cuda_access(writes=(a[31:],)):
        pytest.fail("overlap")
    assert not pending.closed
    with ti.interop.torch_cuda_access(reads=(pending,), writes=(other[:32],)) as (src, dst):
        dst.copy_(src)
    with ti.interop.torch_cuda_access(a) as legacy:
        assert legacy is None
        a.zero_()
    torch.testing.assert_close(other[:32], torch.ones_like(other[:32]))
