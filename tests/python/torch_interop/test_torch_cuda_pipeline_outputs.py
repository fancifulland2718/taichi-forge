"""Order writes into one or more Forge destinations in a CUDA pipeline."""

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
def test_sort_and_consume_native_results_on_different_streams(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_forge_out"]
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.tensor([2.0, 1.0, 1.0, -1.0], device="cuda")
    a, b = ti.ndarray(ti.f32, 4), ti.ndarray(ti.i64, 4)
    aliases = tuple(map(ti.interop.torch_cuda_view, (a, b)))
    records = []
    original = torch.cuda.Stream.record_event

    def record(stream, event=None):
        marker = original(stream, event)
        if stream == writer:
            records.append(marker)
        return marker

    def sort(t, *, out):
        torch.cuda._sleep(2000000)
        return torch.sort(t, stable=True, out=out)

    with ti.interop.torch_cuda_pipeline() as pipe:
        q = ti.interop.defer_torch_cuda_read(x)
        with torch.cuda.stream(writer), monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", record)
            result = pipe.apply(sort, q, out=(a, b))
        assert q.closed and len(records) == 1
        assert result.values.is_set_to(aliases[0]) and result.indices.is_set_to(aliases[1])
        with torch.cuda.stream(reader), ti.interop.torch_cuda_pipeline(share=pipe) as peer:
            before = peer.readback([b])
            squared = peer.apply(torch.square, result.values)
            peer.return_only()
        with pipe.access(writes=(x,)):
            x.fill_(7)
        neg = pipe.apply(torch.neg, x, out=a)
        assert neg.is_set_to(result.values) and neg is not result.values
        with pipe.access(writes=(b,)) as (target,):
            target.zero_()
    assert before.wait()[0].tolist() == [3, 1, 2, 0]
    assert squared.tolist() == [1, 1, 1, 4]
    assert neg.eq(-7).all() and aliases[1].eq(0).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_out_validation_before_consumption_and_saved_gradient():
    torch = _torch()
    side = torch.cuda.Stream()
    a, b = ti.ndarray(ti.f32, 8), ti.ndarray(ti.f32, 8)
    left, right = map(ti.interop.torch_cuda_view, (a, b))
    right.fill_(5)
    x = torch.ones_like(left, requires_grad=True)
    with ti.interop.torch_cuda_saved_group(protect=True) as saves:
        loss = (x * right).sum()
    q = ti.interop.defer_torch_cuda_read(x.detach())

    def unexpected(*args, **kwargs):
        pytest.fail("dispatched an invalid operation")

    with ti.interop.torch_cuda_pipeline() as pipe:
        for invalid in ((), (a, a), (a, x), [a]):
            with pytest.raises((TypeError, ValueError), match="Pipeline out"):
                pipe.apply(unexpected, q, out=invalid)
        with pytest.raises(BufferError, match="disjoint"):
            pipe.apply(unexpected, q, torch.from_dlpack(left[2:]), out=a)
        with pytest.raises(RuntimeError, match="saved for backward"):
            pipe.apply(unexpected, q, out=(a, b))
        assert not q.closed
        with saves.consume(pipeline=pipe):
            (grad,) = torch.autograd.grad(loss, x)
            pipe.publish(grad)
        with torch.cuda.stream(side):
            value = pipe.apply(torch.add, grad, q, out=b)
        assert q.closed
    assert grad.eq(5).all() and value.eq(6).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_partial_or_rebound_targets_still_order_the_next_read():
    torch = _torch()
    worker = torch.cuda.Stream()
    slots = ti.ndarray(ti.i32, 8), ti.ndarray(ti.i32, 8)
    x = torch.full((8,), 17, dtype=torch.int32, device="cuda")

    def broken(t, *, out):
        with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(
            reads=(slots[1],)
        ):
            pytest.fail("reentrant read")
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
            pytest.fail("reentrant write")
        torch.cuda._sleep(2000000)
        out[0].copy_(t)
        if fault == "partial":
            raise LookupError("partial")
        out[1].fill_(23)
        if fault == "reverse":
            return out[::-1]
        if fault == "rebind":
            out[1].set_(torch.zeros_like(t))
            return out
        return out[:1]

    with ti.interop.torch_cuda_pipeline() as pipe:
        for fault in ("partial", "reverse", "short", "rebind"):
            with pipe.access(writes=slots) as (a, b):
                a.zero_()
                b.zero_()
            q = ti.interop.defer_torch_cuda_read(x)
            with torch.cuda.stream(worker), pytest.raises(
                (ValueError, LookupError), match="original pipeline out|partial"
            ):
                pipe.apply(broken, q, out=slots)
            assert q.closed
            first, second = pipe.readback(slots).wait()
            assert first.eq(17).all() and second.eq(0 if fault == "partial" else 23).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_dropped_arrays_and_external_last_use():
    torch = _torch()
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    values = torch.arange(4096, dtype=torch.int32, device="cuda")
    with ti.interop.torch_cuda_pipeline() as pipe:
        x = ti.ndarray(ti.i32, 4096)
        ref = weakref.ref(x)
        with torch.cuda.stream(writer):
            view = pipe.apply(torch.neg, values, out=x)
        with torch.cuda.stream(reader):
            torch.cuda._sleep(3000000)
            result = pipe.apply(torch.neg, view)
        del x, view
        gc.collect()
        assert ref() is None
        for _ in range(8):
            scratch = ti.ndarray(ti.i32, 4096)
            pipe.apply(torch.square, values, out=scratch)
    assert result.equal(values)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_apply_rejects_foreign_results_and_keeps_rejected_alias_a_read(monkeypatch):
    torch = _torch()
    producer = torch.cuda.Stream()
    src = torch.ones(32, device="cuda")
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(producer):
            with pytest.raises(ValueError, match="Torch-owned"):
                pipe.apply(lambda x: torch.from_dlpack(x.clone()), src)
            with pytest.raises(ValueError, match="fresh"):
                pipe.apply(lambda x: src[:4], src[8:])
        # Reading the same allocation on the default stream does not
        # conflict with either read. A write must still wait for them.
        wait = torch.cuda.Stream.wait_event
        edges = []

        def trace(stream, event):
            edges.append(stream)
            wait(stream, event)

        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", trace)
            value = pipe.apply(torch.neg, src)
            assert not edges
            with pipe.access(writes=(src,)):
                src.zero_()
            assert edges == [torch.cuda.default_stream()]
    assert value.eq(-1).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_apply_protects_reads_and_accepts_a_fresh_saved_output():
    torch = _torch()
    src = torch.ones(64, device="cuda", requires_grad=True)
    dst = torch.empty_like(src)

    def forward(x):
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x.detach()[8:],)):
            pytest.fail("reentrant write")
        return torch.sigmoid(x)

    with ti.interop.torch_cuda_pipeline() as pipe:
        with ti.interop.torch_cuda_access(writes=(dst,)):
            with pytest.raises(RuntimeError, match="active external write"):
                pipe.apply(lambda _: dst, src)
        with ti.interop.torch_cuda_saved_group(protect=True) as saves:
            out = pipe.apply(forward, src)
        with pytest.raises(RuntimeError, match="saved"), pipe.access(writes=(out,)):
            pytest.fail("saved output overwritten")
        with saves.consume(pipeline=pipe):
            (grad,) = torch.autograd.grad(out.sum(), src)
            pipe.publish(grad)
        with pipe.access(writes=(src.detach(),)):
            src.detach().zero_()
    torch.testing.assert_close(grad, out * (1 - out))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fresh_tuple_orders_named_results_and_siblings_with_one_event(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_fresh_tuple"]
    source = ti.ndarray(ti.f32, 4)
    view = ti.interop.torch_cuda_view(source)
    view.copy_(torch.tensor([2.0, 1.0, 1.0, -1.0], device="cuda"))
    writer, first, second = (torch.cuda.Stream() for _ in range(3))
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event
    markers, waits = [], []

    def emit(stream, event=None):
        event = record(stream, event)
        if stream == writer:
            markers.append(event)
        return event

    def observe(stream, event):
        if event in markers:
            waits.append((stream, event))
        wait(stream, event)

    def sort(t):
        torch.cuda._sleep(2000000)
        return torch.sort(t, stable=True)

    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with ti.interop.torch_cuda_pipeline(share=pipe, allow_strided=True) as peer:
            ticket = ti.interop.defer_torch_cuda_read(source)
            with monkeypatch.context() as patch:
                patch.setattr(torch.cuda.Stream, "record_event", emit)
                patch.setattr(torch.cuda.Stream, "wait_event", observe)
                with torch.cuda.stream(writer):
                    result = pipe.apply(sort, ticket, allow_tuple=True)
                assert ticket.closed and len(markers) == 1
                with torch.cuda.stream(first):
                    order = peer.apply(torch.clone, result.indices)
                with torch.cuda.stream(second):
                    values = pipe.apply(torch.clone, result.values)
                assert waits == [(first, markers[0]), (second, markers[0])]
            peer.return_only()
        with torch.cuda.stream(writer):
            even, odd, unused = pipe.apply(lambda t: (*t.square().view(2, 2).t(), None), values, allow_tuple=True)
        assert unused is None
        with torch.cuda.stream(first):
            combined = pipe.apply(torch.add, odd, even, allow_tuple=True)
        with pipe.access(writes=(source,)) as (dst,):
            dst.zero_()
    assert order.tolist() == [3, 1, 2, 0]
    assert values.tolist() == [-1, 1, 1, 2]
    assert combined.tolist() == [2, 5]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_fresh_tuple_rejects_alias_or_foreign_member_without_publishing_a_prefix(monkeypatch):
    torch = _torch()
    src = torch.ones(64, device="cuda")
    q = ti.interop.defer_torch_cuda_read(src)
    side = torch.cuda.Stream()
    other = ti.ndarray(ti.f32, 64)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(TypeError, match="bool"):
            pipe.apply(torch.clone, q, allow_tuple=1)
        with pytest.raises(ValueError, match="out"):
            pipe.apply(torch.clone, q, out=other, allow_tuple=True)
        assert not q.closed
        with torch.cuda.stream(side):
            with pytest.raises(ValueError, match="fresh"):
                pipe.apply(lambda x: (x.clone(), None, x[4:]), q, allow_tuple=True)
            assert q.closed
            prefix = src.clone()
            for result in ((), (None,), (prefix, src[:0]), (prefix, torch.from_dlpack(src.clone()))):
                with pytest.raises(ValueError, match="fresh"):
                    pipe.apply(lambda _: result, src, allow_tuple=True)
            with pytest.raises(TypeError):
                pipe.apply(lambda x: (x.clone(), (x.clone(),)), src, allow_tuple=True)
            empty = src.new_empty(0)
            with pytest.raises(ValueError, match="fresh"):
                pipe.apply(lambda x: (x,), empty, allow_tuple=True)
            (fresh,) = pipe.apply(lambda x: (x.clone(),), empty, allow_tuple=True)
            assert fresh.numel() == 0
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", lambda *_: pytest.fail("spurious writer"))
            pipe.apply(torch.clone, src)
            # Inspect dependencies without consuming a rejected result.
            patch.setattr(torch.cuda.Event, "query", lambda _: False)
            assert pipe.write_status(prefix) == "ordered"
        with pipe.access(writes=(src,)):
            src.zero_()
    assert src.eq(0).all()
