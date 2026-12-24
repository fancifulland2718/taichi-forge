"""Hand independent CUDA worker results to host consumers."""

import gc
import weakref
from threading import Thread

import pytest

import taichi_forge as ti
from taichi_forge._lib import core
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@ti.kernel
def _clear(x: ti.types.ndarray(ti.f32, 1)):
    for i in x:
        x[i] = 0


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_readback_orders_only_the_requested_reader(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["worker_readback"]
    owner, worker, reader = (torch.cuda.Stream() for _ in range(3))
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event
    recorded, waited = [], []

    def emit(s, *args, **kwargs):
        event = record(s, *args, **kwargs)
        if s == worker:
            recorded.append(event)
        return event

    def observe(s, event):
        if s == owner or s == reader:
            waited.append((s, event))
        return wait(s, event)

    with torch.cuda.stream(owner), ti.interop.torch_cuda_workers() as group:
        x = torch.arange(64, device="cuda", dtype=torch.float32)
        pending = ti.interop.defer_torch_cuda_read(x)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "record_event", emit)
            patch.setattr(torch.cuda.Stream, "wait_event", observe)
            ticket = group.readback(worker, torch.sum, pending, reader=reader, as_values=True)
            assert pending.closed
            worker.record_event()
            assert waited == [(reader, recorded[0])]
            assert group.join_reads(x) == 1
            assert waited == [(reader, recorded[0]), (owner, recorded[0])]
        x.zero_()
        assert not group._calls
    assert ticket.wait() == (2016.0,)
    assert ticket.done() and ticket.wait() is ticket.wait()


@pytest.mark.parametrize("pack", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_reverse_worker_waits_keep_other_guards_and_release_native_inputs(pack):
    torch = _torch()
    worker, reader = torch.cuda.Stream(), torch.cuda.Stream()
    older, newer = (ti.ndarray(ti.f32, 128) for _ in range(2))
    ti.interop.torch_cuda_view(older).fill_(7)
    ti.interop.torch_cuda_view(newer).fill_(11)
    ti.sync()
    before = core.query_int64("cuda_async_free_calls")

    def stats(x):
        return x.sum(), x[:2].clone()

    with ti.interop.torch_cuda_workers() as group:
        first = group.readback(worker, stats, older, reader=reader, pack=pack)
        second = group.readback(reader, stats, newer, as_values=True)
        del newer
        assert second.wait() == (1408.0, 11.0, 11.0)
        assert core.query_int64("cuda_async_free_calls") == before + 1
        with pytest.raises(RuntimeError, match="reserved"):
            ti.interop.launch_torch_batch([(_clear, (older,))])
        assert first.host_bytes == 12
        assert first.packed_bytes == (12 if pack else 0)
        assert first.copy_count == (1 if pack else 2)
        total, pair = first.wait()
        assert not group._calls
        ti.interop.launch_torch_batch([(_clear, (older,))])
    assert total.item() == 896 and pair.tolist() == [7, 7]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_readback_from_owner_and_delayed_copy_after_exit():
    torch = _torch()
    owner, reader = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(owner):
        x = torch.arange(1024, dtype=torch.int64, device="cuda")
        with torch.cuda.stream(reader):
            torch.cuda._sleep(4000000)
        with ti.interop.torch_cuda_workers() as group:
            ref = weakref.ref(group)
            ticket = group.readback(owner, lambda t: t + 2**57, x, reader=reader)
        del group
        gc.collect()
        assert ref() is None
        for _ in range(8):
            torch.full_like(x, -1)
    assert ticket.wait()[0].tolist() == [2**57 + i for i in range(1024)]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_host_decision_preserves_backward_and_pending_output():
    torch = _torch()
    side = torch.cuda.Stream()
    a = torch.full((32,), 3.0, device="cuda")
    x = torch.ones_like(a, requires_grad=True)
    with ti.interop.torch_cuda_saved_group(protect=True) as saved:
        loss = (x * a).sum()
    with ti.interop.torch_cuda_workers() as group:
        r = group.apply(side, torch.neg, a)
        with pytest.raises(ValueError, match="join"):
            group.readback(side, torch.sum, r)
        t = group.readback(side, torch.sum, a)
        assert t.wait()[0].item() == 96
        with pytest.raises(RuntimeError, match="saved"):
            ti.interop.launch_torch_batch([(_clear, (a,))])
        with pytest.raises(RuntimeError, match="active external write"):
            ti.interop.torch_cuda_readback([r])
        group.join(r)
    with saved.consume():
        (grad,) = torch.autograd.grad(loss, x)
    ti.interop.launch_torch_batch([(_clear, (a,))])
    assert grad.eq(3).all() and r.eq(-3).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_readback_failed_copy_holds_inputs_and_retry_is_independent(monkeypatch):
    torch = _torch()
    side, reader = torch.cuda.Stream(), torch.cuda.Stream()
    src = torch.full((64,), 2.0, device="cuda")
    q = ti.interop.defer_torch_cuda_read(src)
    transfer = torch.Tensor.copy_
    submitted = []

    def partial(dst, value, **kwargs):
        if submitted:
            raise LookupError("second copy")
        transfer(dst, value, **kwargs)
        submitted.append(dst)

    with ti.interop.torch_cuda_workers() as group:
        with pytest.raises(TypeError, match="reader"):
            group.readback(side, torch.sum, q, reader=1)
        with pytest.raises(TypeError, match="bool"):
            group.readback(side, torch.sum, q, as_values=1)
        assert not q.closed
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "copy_", partial)
            with pytest.raises(LookupError, match="second copy"):
                group.readback(side, lambda x: (x.sum(), x.max()), q, reader=reader, pack=False)
        assert q.closed
        retry = group.readback(side, torch.sum, src, as_values=True)
        assert retry.wait() == (128.0,)
        with pytest.raises(RuntimeError, match="failed worker"):
            group.join_reads(src)
        with pytest.raises(RuntimeError, match="reserved"):
            ti.interop.launch_torch_batch([(_clear, (src,))])
    ti.interop.launch_torch_batch([(_clear, (src,))])
    reader.synchronize()
    assert submitted[0].item() == 128


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_readback_foreign_alias_and_layout_rejected():
    torch = _torch()
    side = torch.cuda.Stream()
    x = torch.ones(16, device="cuda")
    with ti.interop.torch_cuda_workers() as group:
        with pytest.raises(ValueError, match="fresh"):
            group.readback(side, lambda t: t[:4], x)
        with pytest.raises(ValueError, match="Torch-owned"):
            group.readback(side, lambda t: torch.from_dlpack(t.clone()), x)
        with pytest.raises(BufferError, match="compact"):
            group.readback(side, lambda t: t.square()[::2], x)
        with pytest.raises(ValueError, match="detached"):
            group.readback(side, lambda t: t.clone().requires_grad_(), x)
    ti.interop.launch_torch_batch([(_clear, (x,))])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_wait_in_callback_or_other_thread_does_not_change_group():
    torch = _torch()
    side = torch.cuda.Stream()
    x = torch.ones(16, device="cuda")
    with ti.interop.torch_cuda_workers() as group:
        ticket = group.readback(side, torch.sum, x, as_values=True)
        results = []
        thread = Thread(target=lambda: results.append(ticket.wait()))
        thread.start()
        thread.join()
        assert results == [(16.0,)]
        with group.on(side):
            assert ticket.wait() == (16.0,)
        assert len(group._calls) == 1
        assert ticket.wait() == (16.0,)
        assert not group._calls


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_wait_for_sample_retires_earlier_inputs_but_not_results_or_later_work():
    torch = _torch()
    worker, reader = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.arange(128, dtype=torch.float32, device="cuda")
    late = torch.ones_like(x)
    with ti.interop.torch_cuda_workers() as group:
        pending = group.apply(worker, torch.neg, late)
        with torch.cuda.stream(reader):
            torch.cuda._sleep(4000000)
        first = group.readback(worker, torch.square, x, reader=reader)
        for _ in range(24):
            group.readback(worker, torch.sum, x)
        sample = group.readback(worker, torch.sum, x, as_values=True)
        last = group.readback(worker, torch.sum, late, as_values=True)
        assert sample.wait() == (8128.0,)
        assert len(group._calls) == 2
        ti.interop.launch_torch_batch([(_clear, (x,))])
        with pytest.raises(RuntimeError, match="reserved"):
            ti.interop.launch_torch_batch([(_clear, (late,))])
        assert last.wait() == (128.0,)
        assert not group._readbacks
        with pytest.raises(RuntimeError, match="active external write"):
            ti.interop.torch_cuda_readback([pending])
        group.join(pending)
    assert first.wait()[0].tolist() == [i * i for i in range(128)]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_retire_worker_readbacks_polls_producers_atomically(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["worker_retire_readbacks"]
    a, b, reader = (torch.cuda.Stream() for _ in range(3))
    x = torch.arange(128, dtype=torch.float32, device="cuda")
    with ti.interop.torch_cuda_workers() as group:
        first = group.readback(a, torch.sum, x, reader=reader)
        group.readback(b, torch.sum, x)
        last = group.readback(a, torch.sum, x)
        a.synchronize()
        b.synchronize()
        paused = group._events[a.cuda_stream]
        failed = group._events[b.cuda_stream]
        query = torch.cuda.Event.query

        def poll(event):
            if event is failed:
                raise LookupError("query failed")
            return query(event)

        def forbid(*args):
            raise AssertionError("unexpected wait")

        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", forbid)
            patch.setattr(torch.cuda.Event, "synchronize", forbid)
            patch.setattr(torch.cuda.Event, "query", poll)
            with pytest.raises(LookupError, match="query failed"):
                group.retire_readbacks()
            assert len(group._calls) == 3
            patch.setattr(torch.cuda.Event, "query", lambda e: e is not paused and query(e))
            assert group.retire_readbacks() == 2
            assert group.retire_readbacks() == 0
            assert len(group._calls) == 1
        assert group.retire_readbacks() == 1
        assert first.wait()[0].item() == last.wait()[0].item() == 8128
        assert not group._calls
    with pytest.raises(RuntimeError, match="closed"):
        group.retire_readbacks()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_readback_retirement_does_not_release_failed_submit_or_native_alias():
    torch = _torch()
    a = torch.cuda.Stream()
    x = ti.ndarray(ti.f32, 32)
    ti.interop.torch_cuda_view(x).fill_(5)
    with ti.interop.torch_cuda_workers() as group:
        with pytest.raises(ValueError, match="fresh"):
            group.readback(a, lambda t: t, torch.ones(32, device="cuda"))
        tickets = [group.readback(a, torch.sum, x) for _ in range(32)]
        assert group.join_reads(x) == len(tickets)
        assert not group._readbacks
        assert group.retire_readbacks() == 0
        assert len(group._calls) == 1
        ti.interop.launch_torch_batch([(_clear, (x,))])
        assert all(t.wait()[0].item() == 160 for t in tickets)
