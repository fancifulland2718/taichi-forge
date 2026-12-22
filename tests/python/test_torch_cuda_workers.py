"""Explicit last uses on independent CUDA streams."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_uses_latest_event_even_on_partial_failure(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["worker_handoff"]

    @ti.kernel
    def observe(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            y[i] = x[i] + 1

    owner, first, second = (torch.cuda.Stream() for _ in range(3))
    src = torch.full((128,), 3.0, device="cuda")
    dst = torch.zeros_like(src)
    result = torch.empty_like(src)
    observe(dst, result)
    read = ti.interop.defer_torch_cuda_read(src)
    recorded, joined = [], []
    record = torch.cuda.Stream.record_event
    wait = torch.cuda.Stream.wait_event

    def trace_record(stream, *args, **kwargs):
        event = record(stream, *args, **kwargs)
        if stream in (first, second):
            recorded.append(event)
        return event

    def trace_wait(stream, event):
        if stream == owner:
            joined.append(event)
        return wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "record_event", trace_record)
    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace_wait)
    with pytest.raises(LookupError, match="partial"), torch.cuda.stream(owner):
        with ti.interop.torch_cuda_access(reads=(read,), writes=(dst,)) as (x, y):
            joined.clear()
            with ti.interop.torch_cuda_workers() as workers:
                try:
                    with workers.on(first):
                        y[:64].zero_()
                    with workers.on(first):
                        torch.square(x[:64], out=y[:64])
                    with workers.on(second):
                        torch.cuda._sleep(2000000)
                        torch.square(x[64:], out=y[64:])
                        raise LookupError("partial")
                finally:
                    assert torch.cuda.current_stream() == owner
                    assert not joined and not read.closed
                    second.record_event()  # Unrelated tail, outside the last shared use.
    assert read.closed and len(recorded) == 4
    assert joined == [recorded[1], recorded[2]]
    ti.interop.launch_torch_batch([(observe, (dst, result))])
    torch.testing.assert_close(result, torch.full_like(result, 10))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_workers_and_backward_use_owning_stream():
    torch = _torch()
    owner, first, second = (torch.cuda.Stream() for _ in range(3))
    src = torch.full((128,), 2.0, device="cuda")
    target = torch.empty_like(src)
    weight = torch.ones_like(src, requires_grad=True)
    late = torch.full_like(src, 3)
    upstream = torch.empty_like(src)
    read = ti.interop.defer_torch_cuda_read(src)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(owner), pipe.access(reads=(read,), writes=(target,)) as (x, y):
            with ti.interop.torch_cuda_workers() as workers:
                for stream, a, b in zip((first, second), x.chunk(2), y.chunk(2)):
                    with workers.on(stream):
                        torch.square(a, out=b)
    assert read.closed
    extra = ti.interop.defer_torch_cuda_read(late)
    with torch.cuda.stream(owner):
        with ti.interop.torch_cuda_saved_values() as saves:
            loss = target * weight
        with saves.consume(reads=(extra,)):
            with ti.interop.torch_cuda_workers() as workers:
                with workers.on(second):
                    with pytest.raises(RuntimeError, match="saved for backward"):
                        with ti.interop.torch_cuda_access(writes=(target.detach(),)):
                            pytest.fail("saved target was writable")
                    torch.square(extra.tensor, out=upstream)
            (grad,) = torch.autograd.grad(loss, weight, grad_outputs=upstream)
    assert extra.closed
    torch.testing.assert_close(grad, torch.full_like(grad, 36))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_scope_rejects_invalid_submissions_and_restores_owner():
    torch = _torch()
    owner = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    with ti.interop.torch_cuda_workers() as workers:
        with pytest.raises(TypeError, match="CUDA stream"), workers.on(object()):
            pytest.fail("invalid stream")
        with torch.cuda.stream(side), pytest.raises(RuntimeError, match="entering stream"), workers.on(owner):
            pytest.fail("wrong caller")
        with workers.on(side):
            assert torch.cuda.current_stream() == side
            with pytest.raises(RuntimeError, match="nest"), workers.on(side):
                pytest.fail("nested submission")
        with workers.on(owner):
            assert torch.cuda.current_stream() == owner
    with pytest.raises(RuntimeError, match="closed"), workers.on(side):
        pytest.fail("reuse after close")


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_apply_transfers_temporary_tensors_and_strided_gradients(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["worker_apply"]
    owner, first, second = (torch.cuda.Stream() for _ in range(3))
    records = []
    record = torch.Tensor.record_stream

    def trace(tensor, stream):
        records.append((tensor.data_ptr(), stream))
        record(tensor, stream)

    def objective(x):
        assert torch.cuda.current_stream() == second
        y = x.detach().requires_grad_()
        loss = y.square().sum()
        (gradient,) = torch.autograd.grad(loss, y)
        return loss.detach(), gradient

    monkeypatch.setattr(torch.Tensor, "record_stream", trace)
    with torch.cuda.stream(owner):
        src = torch.full((2 * 98304,), 3.0, device="cuda")[::2]
        dest = torch.empty_like(src)
        with ti.interop.torch_cuda_workers() as workers:
            result = workers.apply(first, torch.square, src + 1)
            loss, grad = workers.apply(second, objective, src)
        assert (src.data_ptr(), second) in records
        for tensor in (loss, grad, result):
            assert (tensor.data_ptr(), owner) in records
        del tensor
        torch.cuda._sleep(4000000)
        dest.copy_(result)
        del result
        # The producer may request the same block before the copy executes.
        with torch.cuda.stream(first):
            replacement = torch.full_like(src, 7)
        torch.testing.assert_close(dest, torch.full_like(dest, 16))
        torch.testing.assert_close(grad, torch.full_like(src, 6))
        assert loss.item() == 9 * src.numel()
        assert replacement.device == src.device


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_apply_rejects_borrowed_results_and_early_reuse():
    torch = _torch()
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    src = torch.ones(32, device="cuda")
    imported = torch.from_dlpack(src)
    with ti.interop.torch_cuda_workers() as workers:
        with pytest.raises(TypeError, match="Torch CUDA"):
            workers.apply(first, torch.square, torch.ones(1))
        with pytest.raises(ValueError, match="Torch-owned"):
            workers.apply(first, torch.square, imported)
        with pytest.raises(ValueError, match="Torch-owned"):
            workers.apply(first, lambda x: torch.from_dlpack(x.square()), src)
        with pytest.raises(ValueError, match="fresh"):
            workers.apply(first, lambda x: x[1:], src)
        with pytest.raises(ValueError, match="fresh"):
            workers.apply(first, lambda x: (), src)
        out = workers.apply(first, torch.square, src)
        with pytest.raises(ValueError, match="fresh"):
            workers.apply(second, lambda x: src, src.clone())
        with pytest.raises(ValueError, match="after group exit"):
            workers.apply(second, torch.square, out.view(-1))
        with pytest.raises(RuntimeError, match="active external write"):
            with ti.interop.torch_cuda_access(reads=(out,)):
                pytest.fail("read before join")
    with ti.interop.torch_cuda_access(reads=(out,)):
        torch.testing.assert_close(out, src)
    with pytest.raises(RuntimeError, match="closed"):
        workers.apply(first, torch.square, src)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_apply_keeps_read_until_join_after_error():
    torch = _torch()
    worker = torch.cuda.Stream()
    src = torch.full((128,), 5.0, device="cuda")
    outputs = []

    @ti.kernel
    def overwrite(x: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            x[i] = 0

    def fail(x):
        torch.cuda._sleep(2000000)
        outputs.append(x.square())
        raise LookupError("partial")

    with pytest.raises(LookupError, match="partial"):
        with ti.interop.torch_cuda_workers() as workers:
            try:
                workers.apply(worker, fail, src[::2])
            finally:
                with pytest.raises(RuntimeError, match="reserved"):
                    ti.interop.launch_torch_batch([(overwrite, (src,))])
    ti.interop.launch_torch_batch([(overwrite, (src,))])
    torch.testing.assert_close(outputs[0], torch.full_like(outputs[0], 25))
    torch.testing.assert_close(src, torch.zeros_like(src))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_picks_submission_not_stream_tail(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["worker_join"]
    owner = torch.cuda.current_stream()
    worker, other = torch.cuda.Stream(), torch.cuda.Stream()
    recorded, waits = [], []
    record = torch.cuda.Stream.record_event
    wait = torch.cuda.Stream.wait_event

    def trace_record(stream, *args, **kwargs):
        event = record(stream, *args, **kwargs)
        if stream == worker:
            recorded.append(event)
        return event

    def trace_wait(stream, event):
        if stream == owner:
            waits.append(event)
        return wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "record_event", trace_record)
    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace_wait)
    data = torch.full((2, 128), 3.0, device="cuda")

    def stats(row):
        return row.square(), row.sum()

    def tail(row):
        torch.cuda._sleep(2000000)
        return row + 1

    with ti.interop.torch_cuda_workers() as workers:
        a, total = workers.apply(worker, stats, data[0])
        b = workers.apply(worker, torch.neg, data[1])
        c = workers.apply(worker, tail, data[1])
        workers.join(b, a, a)
        assert waits == [recorded[1]]
        with ti.interop.torch_cuda_access(writes=(data[0],)):
            data[0].zero_()
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(data[1],)):
            pytest.fail("unselected reader lost its reservation")
        with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=(c,)):
            pytest.fail("worker tail visible before join")
        result = workers.apply(other, torch.add, a, b)
        with pytest.raises(ValueError, match="pending"):
            workers.join(total)
        observed = total.clone()
    assert len(waits) == 3 and waits[1] is recorded[2]
    assert observed.item() == 384
    torch.testing.assert_close(result, torch.full_like(result, 6))
    torch.testing.assert_close(c, torch.full_like(c, 4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_rejects_invalid_selection_before_releasing_any_guard():
    torch = _torch()
    owner, side = torch.cuda.current_stream(), torch.cuda.Stream()
    x = torch.ones(32, device="cuda")
    with ti.interop.torch_cuda_workers() as workers:
        y = workers.apply(side, torch.square, x)
        with pytest.raises(ValueError, match="pending"):
            workers.join()
        with torch.cuda.stream(side), pytest.raises(RuntimeError, match="entering stream"):
            workers.join(y)
        with workers.on(owner), pytest.raises(RuntimeError, match="nest"):
            workers.join(y)
        with ti.interop.torch_cuda_workers() as another:
            z = another.apply(owner, torch.neg, x)
            for invalid in (z, x, y.detach(), y[1:]):
                with pytest.raises(ValueError, match="pending"):
                    workers.join(y, invalid)
            another.join(z)
        with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=(y,)):
            pytest.fail("partial join")
        workers.join(y)
        with ti.interop.torch_cuda_access(reads=(y,), writes=(x,)):
            x.add_(y)
    with pytest.raises(RuntimeError, match="closed"):
        workers.join(y)
    torch.testing.assert_close(x, torch.full_like(x, 2))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_retains_failed_reads_and_saved_values():
    torch = _torch()
    stream = torch.cuda.Stream()
    x = torch.full((64,), 3.0, device="cuda")
    w = torch.ones_like(x, requires_grad=True)
    groups = []

    def forward(row, weights):
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            groups.append(group)
            return (weights * torch.from_dlpack(row)).sum()

    def fail(row):
        row.square()
        raise LookupError("partial")

    other = x.clone()
    with ti.interop.torch_cuda_workers() as workers:
        loss = workers.apply(stream, forward, x, w)
        with pytest.raises(LookupError, match="partial"):
            workers.apply(stream, fail, other)
        workers.join(loss)
        for tensor in (x, other):
            with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(tensor,)):
                pytest.fail("premature reuse")
    with ti.interop.torch_cuda_access(writes=(other,)):
        other.zero_()
    with torch.cuda.stream(stream), groups[0].consume():
        (grad,) = torch.autograd.grad(loss, w)
        grad.record_stream(torch.cuda.default_stream())
    torch.testing.assert_close(grad, torch.full_like(w, 3))
    with ti.interop.torch_cuda_access(writes=(x,)):
        x.zero_()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_retries_wait_and_keeps_earlier_call_guarded(monkeypatch):
    torch = _torch()
    owner = torch.cuda.current_stream()
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.ones(32, device="cuda")
    wait = torch.cuda.Stream.wait_event
    waits = []

    def fail_second(stream, event):
        if stream == owner:
            waits.append(event)
            if len(waits) == 2:
                raise LookupError("wait")
        wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", fail_second)
    with ti.interop.torch_cuda_workers() as workers:
        earlier = workers.apply(first, torch.square, x)
        a = workers.apply(first, torch.neg, x)
        b = workers.apply(second, torch.neg, x)
        with pytest.raises(LookupError, match="wait"):
            workers.join(a, b)
        for result in (a, b):
            with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=(result,)):
                pytest.fail("partial release")
        workers.join(b, a)
        with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=(earlier,)):
            pytest.fail("unrequested earlier result")
        workers.join(earlier)
    assert len(waits) == 4 and set(map(id, waits[:2])) == set(map(id, waits[2:]))
    torch.testing.assert_close(earlier + a + b, -x)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_tracks_shared_storage_across_many_results():
    torch = _torch()
    streams = [torch.cuda.Stream() for _ in range(4)]
    bank = torch.arange(128, device="cuda", dtype=torch.float32).reshape(16, 8)
    reference = bank.square()
    with ti.interop.torch_cuda_workers() as workers:
        outputs = [workers.apply(streams[i % 4], torch.square, bank[i % 16]) for i in range(128)]
        for i in reversed(range(16, 128)):
            workers.join(outputs[i])
        # The oldest reader of each row still has an independent reservation.
        with pytest.raises(ValueError, match="fresh"):
            workers.apply(streams[0], lambda: bank[0])
        workers.join(*outputs[:16])
        with ti.interop.torch_cuda_access(writes=(bank,)):
            bank.zero_()
        empty = workers.apply(streams[0], lambda: torch.empty(0, device="cuda"))
        with pytest.raises(ValueError, match="fresh"):
            workers.apply(streams[1], lambda: empty)
        workers.join(empty)
    torch.testing.assert_close(torch.stack(outputs), reference.repeat(8, 1))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_reads_returns_shared_inputs_without_publishing_results(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["worker_join_reads"]
    owner = torch.cuda.current_stream()
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    bank = torch.full((2, 64), 3.0, device="cuda")
    bias = torch.ones_like(bank[0, ::2])
    alias = torch.from_dlpack(bank[0])
    recorded, waits = [], []
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event

    def trace_record(stream, *args, **kwargs):
        event = record(stream, *args, **kwargs)
        if stream in (first, second):
            recorded.append(event)
        return event

    def trace_wait(stream, event):
        if stream == owner:
            waits.append(event)
        wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "record_event", trace_record)
    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace_wait)
    with ti.interop.torch_cuda_workers() as workers:
        a = workers.apply(first, torch.add, bank[0, ::2], bias)
        b = workers.apply(second, torch.square, bank[0, 1::2])
        c = workers.apply(first, torch.neg, bank[1])
        assert workers.join_reads(alias[:0]) == 0
        # Column 5 lies inside both spans, including the gap of the even view.
        assert workers.join_reads(alias[5:6], bank[0, 5:6]) == 2
        assert workers.join_reads(bank[0], bias) == 0
        assert waits == recorded[:2]
        with ti.interop.torch_cuda_access(writes=(bank[0], bias)):
            bank[0].zero_()
            bias.zero_()
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(bank[1],)):
            pytest.fail("unrelated row was released")
        with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=(a,)):
            pytest.fail("input return published result")
        workers.join(b, a)
        assert waits == recorded[:2]
        assert workers.join_reads(c) == 0
    assert waits == recorded
    torch.testing.assert_close(a, torch.full_like(a, 4))
    torch.testing.assert_close(b, torch.full_like(b, 9))
    torch.testing.assert_close(c, torch.full_like(c, -3))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_reads_validates_before_wait_and_preserves_failed_call():
    torch = _torch()
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.full((64,), 3.0, device="cuda")

    def fail(value):
        value.square()
        raise LookupError("partial")

    with ti.interop.torch_cuda_workers() as workers:
        a = workers.apply(first, torch.square, x[:32])
        with pytest.raises(ValueError, match="buffer"):
            workers.join_reads()
        with torch.cuda.stream(first), pytest.raises(RuntimeError, match="entering stream"):
            workers.join_reads(x)
        with pytest.raises(TypeError, match="tensor"):
            workers.join_reads(x, torch.ones(1))
        with pytest.raises(LookupError, match="partial"):
            workers.apply(second, fail, x[32:])
        with pytest.raises(RuntimeError, match="failed worker"):
            workers.join_reads(x)
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x[:32],)):
            pytest.fail("valid prefix was released")
        assert workers.join_reads(x[:32]) == 1
        with ti.interop.torch_cuda_access(writes=(x[:32],)):
            x[:32].zero_()
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
            pytest.fail("failed reader released too early")
    with pytest.raises(RuntimeError, match="closed"):
        workers.join_reads(x)
    torch.testing.assert_close(a, torch.full_like(a, 9))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_reads_does_not_release_tickets_other_groups_or_backward():
    torch = _torch()
    stream = torch.cuda.Stream()
    x = torch.full((32,), 2.0, device="cuda")
    w = torch.ones_like(x, requires_grad=True)
    groups = []

    def forward(row, weight):
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            groups.append(group)
            return (weight * torch.from_dlpack(row)).sum()

    read = ti.interop.defer_torch_cuda_read(x)
    with ti.interop.torch_cuda_workers() as outer:
        other = outer.apply(stream, torch.neg, x)
        with ti.interop.torch_cuda_workers() as inner:
            loss = inner.apply(stream, forward, x, w)
            assert inner.join_reads(x) == 1
            inner.join(loss)
        with torch.cuda.stream(stream), groups[0].consume():
            (grad,) = torch.autograd.grad(loss, w)
            grad.record_stream(torch.cuda.default_stream())
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
            pytest.fail("other readers were released")
        assert outer.join_reads(x) == 1
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
            pytest.fail("pending ticket was released")
        read.close()
        with ti.interop.torch_cuda_access(writes=(x,)):
            x.zero_()
    torch.testing.assert_close(grad, torch.full_like(grad, 2))
    torch.testing.assert_close(other, torch.full_like(other, -2))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_reads_indexes_overlapping_ranges_and_later_submissions():
    torch = _torch()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    bank = torch.full((48, 16), 3.0, device="cuda")
    with ti.interop.torch_cuda_workers() as workers:
        enclosing = workers.apply(streams[0], torch.sum, bank)
        rows = [workers.apply(streams[i % 2], torch.square, row) for i, row in enumerate(bank)]
        assert workers.join_reads(bank[40], bank[41], bank[40]) == 3
        assert workers.join_reads(bank[40]) == 0
        workers.join(rows[3])
        assert workers.join_reads(bank[3]) == 0
        later = workers.apply(streams[1], torch.neg, bank[40])
        assert workers.join_reads(bank[40]) == 1
        assert workers.join_reads(bank[41]) == 0
        with ti.interop.torch_cuda_access(writes=(bank[40:42],)):
            bank[40:42].zero_()
        assert workers.join_reads(bank) == 45
        with ti.interop.torch_cuda_access(writes=(bank,)):
            bank.zero_()
        workers.join(enclosing, later)
    assert enclosing.item() == 48 * 16 * 3
    torch.testing.assert_close(later, torch.full_like(later, -3))
    torch.testing.assert_close(torch.stack(rows), torch.full_like(bank, 9))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_reads_leaves_a_saved_subview_protected_until_backward():
    torch = _torch()
    worker = torch.cuda.Stream()
    bank = torch.full((2, 32), 3.0, device="cuda")
    weight = torch.ones_like(bank[0], requires_grad=True)
    groups = []

    def forward(values, scale):
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            groups.append(group)
            return (scale * torch.from_dlpack(values[1])).sum()

    @ti.kernel
    def recycle(row: ti.types.ndarray(ti.f32, 1)):
        for i in row:
            row[i] = -5.0

    with ti.interop.torch_cuda_workers() as workers:
        loss = workers.apply(worker, forward, bank, weight)
        assert workers.join_reads(bank[0]) == 1
        assert workers.join_reads(bank[1]) == 0
        ti.interop.launch_torch_batch([(recycle, (bank[0],))])
        with pytest.raises(RuntimeError, match="saved for backward"):
            ti.interop.launch_torch_batch([(recycle, (bank[1],))])
        workers.join(loss)
    with torch.cuda.stream(worker), groups[0].consume():
        (grad,) = torch.autograd.grad(loss, weight)
        grad.record_stream(torch.cuda.default_stream())
    ti.interop.launch_torch_batch([(recycle, (bank[1],))])
    torch.testing.assert_close(grad, torch.full_like(grad, 3))
    torch.testing.assert_close(bank, torch.full_like(bank, -5))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_join_reads_retry_preserves_all_reads_when_a_wait_fails(monkeypatch):
    torch = _torch()
    bank = torch.full((2, 32), 3.0, device="cuda")
    owner = torch.cuda.current_stream()
    wait = torch.cuda.Stream.wait_event
    attempts = []

    def fail_second(stream, event):
        if stream == owner:
            attempts.append(event)
            if len(attempts) == 2:
                raise LookupError("return edge")
        wait(stream, event)

    with ti.interop.torch_cuda_workers() as workers:
        results = [workers.apply(torch.cuda.Stream(), torch.square, row) for row in bank]
        monkeypatch.setattr(torch.cuda.Stream, "wait_event", fail_second)
        with pytest.raises(LookupError, match="return edge"):
            workers.join_reads(bank)
        for row in bank:
            with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(row,)):
                pytest.fail("partial release")
        assert workers.join_reads(bank) == 2
        with ti.interop.torch_cuda_access(writes=(bank,)):
            bank.zero_()
        workers.join(*results)
    assert len(attempts) == 4
    torch.testing.assert_close(torch.stack(results), torch.full_like(bank, 9))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_forge_input_returns_to_default_independently_of_caller(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["worker_forge_inputs"]
    default = torch.cuda.default_stream()
    owner, worker = torch.cuda.Stream(), torch.cuda.Stream()
    bank = ti.ndarray(ti.f32, 128)
    alias = ti.interop.torch_cuda_view(bank)
    alias.fill_(3)
    recorded, waits = [], []
    record, wait = torch.cuda.Stream.record_event, torch.cuda.Stream.wait_event

    def trace_record(stream, *args, **kwargs):
        event = record(stream, *args, **kwargs)
        if stream == worker:
            recorded.append(event)
        return event

    def trace_wait(stream, event):
        if stream in (owner, default):
            waits.append((stream, event))
        wait(stream, event)

    def delayed(x, scale):
        assert x.data_ptr() == alias.data_ptr()
        torch.cuda._sleep(2000000)
        return x * scale

    monkeypatch.setattr(torch.cuda.Stream, "record_event", trace_record)
    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace_wait)
    with torch.cuda.stream(owner):
        scale = torch.full((128,), 2.0, device="cuda")
        with ti.interop.torch_cuda_workers() as workers:
            result = workers.apply(worker, delayed, bank, scale)
            later = workers.apply(worker, torch.neg, scale)
            with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(bank,)):
                pytest.fail("native write while worker reads")
            workers.join(later)
            assert waits == [(owner, recorded[1])]
            assert workers.join_reads(alias[32:]) == 1
            assert waits == [(owner, recorded[1]), (default, recorded[0])]
            workers.join(result)
            assert len(waits) == 2
        with torch.cuda.stream(default):
            alias.fill_(8)
        torch.testing.assert_close(result, torch.full_like(result, 6))
        torch.testing.assert_close(later, -scale)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_native_last_reference_waits_for_join_even_on_error():
    import gc

    from taichi_forge._lib.utils import ti_python_core as core

    torch = _torch()
    default = torch.cuda.default_stream()
    owner, side = torch.cuda.Stream(), torch.cuda.Stream()

    def late(x):
        torch.cuda._sleep(2000000)
        return x.square()

    def failed(x):
        late(x)
        raise LookupError("partial")

    for caller, worker in ((default, side), (owner, owner), (owner, default), (owner, side)):
        for error in (True, False):
            x = ti.ndarray(ti.f32, 8192)
            ti.interop.torch_cuda_view(x).fill_(5)
            gc.collect()
            before = core.query_int64("cuda_async_free_calls")
            with torch.cuda.stream(caller):
                with ti.interop.torch_cuda_workers() as workers:
                    if error:
                        with pytest.raises(LookupError, match="partial"):
                            workers.apply(worker, failed, x)
                    else:
                        out = workers.apply(worker, late, x)
                    del x
                    gc.collect()
                    assert core.query_int64("cuda_async_free_calls") == before
                    if not error:
                        workers.join(out)
                        assert core.query_int64("cuda_async_free_calls") == before + 1
                assert core.query_int64("cuda_async_free_calls") == before + 1
                if not error:
                    torch.testing.assert_close(out, torch.full_like(out, 25))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_accepts_only_proven_native_inputs_and_fresh_torch_outputs():
    torch = _torch()
    stream = torch.cuda.Stream()
    bank = ti.ndarray(ti.f32, 32)
    alias = ti.interop.torch_cuda_view(bank)
    alias.fill_(2)
    with ti.interop.torch_cuda_workers() as workers:
        with pytest.raises(TypeError, match="gradients"):
            workers.apply(stream, torch.neg, ti.ndarray(ti.f32, 32, needs_grad=True))
        with pytest.raises(ValueError, match="Torch-owned"):
            workers.apply(stream, torch.add, bank, alias)
        with pytest.raises(ValueError, match="Torch-owned"):
            workers.apply(stream, lambda x: x[::2], bank)
        out = workers.apply(stream, torch.square, bank)
        with pytest.raises(RuntimeError, match="failed worker"):
            workers.join_reads(bank)
    torch.testing.assert_close(out, torch.full_like(out, 4))



@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_native_input_join_retries_both_streams_after_failed_return(monkeypatch):
    torch = _torch()
    default = torch.cuda.default_stream()
    owner, worker = torch.cuda.Stream(), torch.cuda.Stream()
    x = ti.ndarray(ti.f32, 64)
    alias = ti.interop.torch_cuda_view(x)
    alias.fill_(3)
    wait = torch.cuda.Stream.wait_event
    calls = []

    def fail_return(stream, event):
        calls.append(stream)
        if stream == default and len(calls) == 2:
            raise LookupError("return to Forge")
        wait(stream, event)

    with torch.cuda.stream(owner), ti.interop.torch_cuda_workers() as group:
        y = group.apply(worker, torch.square, x)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", fail_return)
            with pytest.raises(LookupError, match="return to Forge"):
                group.join(y)
            with torch.cuda.stream(default):
                with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(alias,)):
                    pytest.fail("native storage released after partial join")
            assert group.join_reads(x) == 1
            group.join(y)
            assert calls == [owner, default, owner, default]
        with torch.cuda.stream(default):
            alias.fill_(7)
        torch.testing.assert_close(y, torch.full_like(y, 9))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_native_worker_saved_view_outlives_input_return():
    torch = _torch()
    side = torch.cuda.Stream()
    bank = ti.ndarray(ti.f32, (2, 32))
    alias = ti.interop.torch_cuda_view(bank)
    alias.fill_(4)
    w = torch.ones_like(alias[0], requires_grad=True)
    groups = []

    def forward(x, weights):
        with ti.interop.torch_cuda_saved_group(protect=True) as saved:
            groups.append(saved)
            return (torch.from_dlpack(x[1]) * weights).sum()

    @ti.kernel
    def reset_all(x: ti.types.ndarray(ti.f32, 2)):
        for i, j in x:
            x[i, j] = -1

    with ti.interop.torch_cuda_workers() as workers:
        loss = workers.apply(side, forward, bank, w)
        assert workers.join_reads(alias[0]) == 1
        # Both rows share a Torch version counter. Leave it unchanged.
        with ti.interop.torch_cuda_access(writes=(alias[0],)):
            pass
        with pytest.raises(RuntimeError, match="saved for backward"):
            ti.interop.launch_torch_batch([(reset_all, (bank,))])
        workers.join(loss)
    with torch.cuda.stream(side), groups[0].consume():
        (grad,) = torch.autograd.grad(loss, w)
        grad.record_stream(torch.cuda.default_stream())
    ti.interop.launch_torch_batch([(reset_all, (bank,))])
    torch.testing.assert_close(grad, torch.full_like(grad, 4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_native_worker_failed_exit_drains_only_on_error(monkeypatch):
    torch = _torch()
    default = torch.cuda.default_stream()
    owner, worker = torch.cuda.Stream(), torch.cuda.Stream()
    x = ti.ndarray(ti.f32, 64)
    ti.interop.torch_cuda_view(x).fill_(3)
    sync = torch.cuda.Event.synchronize
    wait = torch.cuda.Stream.wait_event
    drained = []

    def trace(event):
        drained.append(event)
        return sync(event)

    def fail(stream, event):
        if stream == default:
            raise LookupError("final wait")
        wait(stream, event)

    monkeypatch.setattr(torch.cuda.Event, "synchronize", trace)
    with torch.cuda.stream(owner):
        with ti.interop.torch_cuda_workers() as workers:
            workers.apply(worker, torch.square, x)
        assert not drained
        with pytest.raises(LookupError, match="final wait"), ti.interop.torch_cuda_workers() as workers:
            workers.apply(worker, torch.square, x)
            monkeypatch.setattr(torch.cuda.Stream, "wait_event", fail)
    assert len(drained) == 1


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_native_worker_failed_record_drains_issuing_stream(monkeypatch):
    torch = _torch()
    worker = torch.cuda.Stream()
    x = ti.ndarray(ti.f32, 64)
    ti.interop.torch_cuda_view(x).fill_(3)
    sync = torch.cuda.Stream.synchronize
    record = torch.cuda.Stream.record_event
    drained = []

    def trace(stream):
        drained.append(stream)
        return sync(stream)

    def fail(stream, *args, **kwargs):
        if stream == worker:
            raise LookupError("worker record")
        return record(stream, *args, **kwargs)

    with ti.interop.torch_cuda_workers() as workers:
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "synchronize", trace)
            patch.setattr(torch.cuda.Stream, "record_event", fail)
            with pytest.raises(LookupError, match="worker record"):
                workers.apply(worker, torch.square, x)
        assert drained == [worker]
        with pytest.raises(RuntimeError, match="failed worker"):
            workers.join_reads(x)
    with ti.interop.torch_cuda_access(writes=(x,)):
        pass


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_queued_native_slice_returns_only_declared_range():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["worker_deferred_reads"]
    default = torch.cuda.default_stream()
    owner, side = torch.cuda.Stream(), torch.cuda.Stream()
    bank = ti.ndarray(ti.f32, (2, 128))
    alias = ti.interop.torch_cuda_view(bank)
    alias.fill_(3)
    original = ti.interop.defer_torch_cuda_read(bank)

    def delayed(x, y):
        assert x is ticket.tensor and x is y
        assert x.data_ptr() == alias[1].data_ptr() and x.stride() == (2,)
        with pytest.raises(RuntimeError, match="active"):
            ticket.close()
        torch.cuda._sleep(2000000)
        return x * y

    with torch.cuda.stream(owner):
        with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
            (row,) = pipe.defer_call(lambda x: x[1], original)
            (view,) = pipe.defer_call(lambda x: torch.from_dlpack(x[::2]), row, rebind_aliases=True)
        assert original.closed and row.closed
        ticket = ti.interop.defer_torch_cuda_read(view, allow_strided=True)
        assert ticket.snapshot_bytes == 0
        with ti.interop.torch_cuda_workers() as workers:
            out = workers.apply(side, delayed, ticket, ticket)
            assert ticket.closed and not view.closed
            assert workers.join_reads(alias[0]) == 0
            with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(alias[1],)):
                pytest.fail("queued reader lost at dispatch")
            assert workers.join_reads(alias[1]) == 1
            with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(bank,)):
                pytest.fail("independent reader lost at join")
            view.close()
            with torch.cuda.stream(default), ti.interop.torch_cuda_access(writes=(bank,)):
                alias.fill_(7)
            workers.join(out)
        torch.testing.assert_close(out, torch.full_like(out, 9))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_deferred_validation_is_atomic_and_foreign_storage_stays_foreign():
    torch = _torch()
    side = torch.cuda.Stream()
    bank = ti.ndarray(ti.f32, 64)
    alias = ti.interop.torch_cuda_view(bank)
    alias.fill_(4)
    ready = ti.interop.defer_torch_cuda_read(bank)
    unknown = ti.interop.defer_torch_cuda_read(torch.from_dlpack(alias))
    x = torch.ones_like(alias)
    stale = ti.interop.defer_torch_cuda_read(x)
    x.add_(1)
    with ti.interop.torch_cuda_workers() as workers:
        with pytest.raises(ValueError, match="Torch-owned"):
            workers.apply(side, torch.add, ready, unknown)
        with pytest.raises(RuntimeError, match="changed version"):
            workers.apply(side, torch.add, ready, stale)
        assert not ready.closed and not stale.closed and not unknown.closed
        stale.close()
        unknown.close()
        fresh = ti.interop.defer_torch_cuda_read(x)
        y = workers.apply(side, torch.add, ready, fresh)
        assert ready.closed and fresh.closed
        with pytest.raises(RuntimeError, match="closed"):
            workers.apply(side, torch.square, ready)
        assert workers.join_reads(x) == 1
        assert workers.join_reads(bank) == 0
        workers.join(y)
    torch.testing.assert_close(y, torch.full_like(y, 6))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_deferred_error_retains_native_loan_until_close():
    import gc

    from taichi_forge._lib.utils import ti_python_core as core

    torch = _torch()
    owner, side = torch.cuda.Stream(), torch.cuda.Stream()
    bank = ti.ndarray(ti.f32, 8192)
    ti.interop.torch_cuda_view(bank).fill_(4)
    ticket = ti.interop.defer_torch_cuda_read(bank)

    def partial(t):
        torch.cuda._sleep(2000000)
        t.sum()
        raise LookupError("partial read")

    gc.collect()
    before = core.query_int64("cuda_async_free_calls")
    with torch.cuda.stream(owner), ti.interop.torch_cuda_workers() as workers:
        with pytest.raises(LookupError, match="partial read"):
            workers.apply(side, partial, ticket)
        assert ticket.closed
        with pytest.raises(RuntimeError, match="failed worker"):
            workers.join_reads(bank)
        del bank
        gc.collect()
        assert core.query_int64("cuda_async_free_calls") == before
    assert core.query_int64("cuda_async_free_calls") == before + 1


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_deferred_snapshot_drops_native_return(monkeypatch):
    torch = _torch()
    default = torch.cuda.default_stream()
    owner, side = torch.cuda.Stream(), torch.cuda.Stream()
    bank = ti.ndarray(ti.f32, 64)
    alias = ti.interop.torch_cuda_view(bank)
    alias.fill_(5)
    a = ti.interop.defer_torch_cuda_read(bank)
    b = ti.interop.defer_torch_cuda_read(a)
    with ti.interop.torch_cuda_pipeline() as pipe:
        assert pipe.snapshot_reads([a, b], before_writing=(bank,)) == alias.nbytes
    alias.fill_(1)
    waited = []
    wait = torch.cuda.Stream.wait_event

    def trace(stream, event):
        waited.append(stream)
        wait(stream, event)

    with torch.cuda.stream(owner), ti.interop.torch_cuda_workers() as workers:
        y = workers.apply(side, torch.add, a, b)
        assert a.closed and b.closed and a.snapshot_bytes == b.snapshot_bytes == alias.nbytes
        assert workers.join_reads(bank) == 0
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", trace)
            workers.join(y)
        assert waited == [owner] and default not in waited
        torch.testing.assert_close(y, torch.full_like(y, 10))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_deferred_allocator_failure_keeps_reader_retryable(monkeypatch):
    torch = _torch()
    worker = torch.cuda.Stream()
    x = ti.ndarray(ti.f32, 128)
    ti.interop.torch_cuda_view(x).fill_(2)
    ticket = ti.interop.defer_torch_cuda_read(x)
    other = torch.arange(128, device="cuda", dtype=torch.float)
    record = torch.Tensor.record_stream

    def fail(tensor, stream):
        if tensor is other:
            raise LookupError("allocator")
        record(tensor, stream)

    with ti.interop.torch_cuda_workers() as group:
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "record_stream", fail)
            with pytest.raises(LookupError, match="allocator"):
                group.apply(worker, torch.add, ticket, other)
        assert not ticket.closed
        assert group.join_reads(x, other) == 0
        with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(x,)):
            pytest.fail("the original reservation should survive")
        out = group.apply(worker, torch.add, ticket, other)
        assert ticket.closed and group.join_reads(x) == 1
        group.join(out)
    torch.testing.assert_close(out, other + 2)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_rechecks_deferred_binding_after_allocator_callback(monkeypatch):
    torch = _torch()
    side = torch.cuda.Stream()
    x = ti.ndarray(ti.f32, 128)
    alias = ti.interop.torch_cuda_view(x)
    alias.fill_(3)
    ticket = ti.interop.defer_torch_cuda_read(x)
    other = torch.ones_like(alias)
    record = torch.Tensor.record_stream

    def redirect(tensor, stream):
        record(tensor, stream)
        if tensor is other:
            with ti.interop.torch_cuda_pipeline() as pipe:
                assert pipe.snapshot_reads([ticket], before_writing=(x,)) == alias.nbytes

    with ti.interop.torch_cuda_workers() as group:
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "record_stream", redirect)
            with pytest.raises(RuntimeError, match="changed during"):
                group.apply(side, torch.add, ticket, other)
        assert not ticket.closed and ticket.snapshot_bytes == alias.nbytes
        assert group.join_reads(x, other) == 0
        # The snapshot was produced on side. Retry on that same stream.
        out = group.apply(side, torch.add, ticket, other)
        assert ticket.closed
        group.join(out)
    torch.testing.assert_close(out, torch.full_like(out, 4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_queued_worker_saved_operand_survives_consumer_failure_and_retry():
    torch = _torch()
    side = torch.cuda.Stream()
    x = ti.ndarray(ti.f32, 64)
    alias = ti.interop.torch_cuda_view(x)
    alias.fill_(3)
    weight = torch.ones_like(alias, requires_grad=True)
    ticket = ti.interop.defer_torch_cuda_read(x)
    scopes = []

    def objective(t, w):
        with ti.interop.torch_cuda_saved_group(protect=True) as saved:
            scopes.append(saved)
            return (torch.from_dlpack(t) * w).sum()

    with ti.interop.torch_cuda_workers() as group:
        loss = group.apply(side, objective, ticket, weight)
        assert ticket.closed
        assert group.join_reads(x) == 1
        with pytest.raises(RuntimeError, match="saved for backward"), ti.interop.torch_cuda_access(writes=(x,)):
            pytest.fail("lost the saved operand")
        group.join(loss)
    with torch.cuda.stream(side):
        with pytest.raises(LookupError, match="interrupted"), scopes[0].consume():
            raise LookupError("interrupted")
        with scopes[0].consume():
            (grad,) = torch.autograd.grad(loss, weight)
            grad.record_stream(torch.cuda.default_stream())
    with ti.interop.torch_cuda_access(writes=(x,)):
        alias.zero_()
    torch.testing.assert_close(grad, torch.full_like(grad, 3))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_recycles_a_plane_before_dispatching_another_queued_plane():
    torch = _torch()
    owner, worker = torch.cuda.Stream(), torch.cuda.Stream()
    images = ti.ndarray(ti.f32, (2, 256))
    view = ti.interop.torch_cuda_view(images)
    view[0].fill_(3)
    view[1].fill_(5)

    @ti.kernel
    def clear(row: ti.types.ndarray(ti.f32, 1)):
        for i in row:
            row[i] = 0

    def select(x):
        return torch.from_dlpack(x[0, ::2]), torch.from_dlpack(x[1, 1::2])

    with torch.cuda.stream(owner):
        with ti.interop.torch_cuda_pipeline(allow_strided=True) as producer:
            first, later = producer.defer_call(select, images, rebind_aliases=True)
        with ti.interop.torch_cuda_workers() as workers:
            a = workers.apply(worker, torch.square, first)
            assert workers.join_reads(view[0]) == 1
            ti.interop.launch_torch_batch([(clear, (view[0],))])
            # No submitted worker reads the second plane yet. A queued
            # reservation is a separate reason to refuse an overwrite.
            assert workers.join_reads(view[1]) == 0
            with pytest.raises(RuntimeError, match="deferred"):
                ti.interop.launch_torch_batch([(clear, (view[1],))])
            assert not later.closed
            b = workers.apply(worker, torch.square, later)
            workers.join(b, a)
            ti.interop.launch_torch_batch([(clear, (view[1],))])
        torch.testing.assert_close(a, torch.full_like(a, 9))
        torch.testing.assert_close(b, torch.full_like(b, 25))
        assert not view.any().item()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_consumes_borrowed_and_fresh_gradients_after_pipeline_exit():
    torch = _torch()
    default = torch.cuda.default_stream()
    owner, forward, worker = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    cotangent = ti.ndarray(ti.f32, 1024)
    upstream = ti.interop.torch_cuda_view(cotangent)
    with torch.cuda.stream(owner):
        x, y = [torch.ones_like(upstream, requires_grad=True) for _ in range(2)]
        with ti.interop.torch_cuda_pipeline() as pipe:
            with torch.cuda.stream(forward), ti.interop.torch_cuda_saved_group(protect=True) as saved:
                result = pipe.apply(lambda a, b: a - b.square(), x, y)
            with pipe.access(writes=(cotangent,)) as (value,):
                value.fill_(2)
            with torch.cuda.stream(forward), saved.consume(pipeline=pipe, reads=(cotangent,)):
                dx, dy = torch.autograd.grad(result, (x, y), grad_outputs=upstream)
                assert dx.data_ptr() == upstream.data_ptr()
                borrowed, fresh = pipe.defer_results(dx, dy)
            del dx, dy, value, result
        assert borrowed.overlaps(cotangent) and not fresh.overlaps(cotangent)
        with ti.interop.torch_cuda_workers() as group:
            feedback = group.apply(worker, torch.sub, borrowed, fresh)
            assert borrowed.closed and fresh.closed
            assert group.join_reads(cotangent) == 1
            with torch.cuda.stream(default), ti.interop.torch_cuda_access(writes=(cotangent,)):
                upstream.zero_()
            group.join(feedback)
        torch.testing.assert_close(feedback, torch.full_like(feedback, 6))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_writes_forge_slot_without_publishing_at_input_join():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["worker_forge_out"]
    owner, side = torch.cuda.Stream(), torch.cuda.Stream()
    slot = ti.ndarray(ti.f32, 256)
    alias = ti.interop.torch_cuda_view(slot)

    @ti.kernel
    def consume(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
        for i in y:
            y[i] = x[i] + 1

    def write(x, *, out):
        assert out.data_ptr() == alias.data_ptr()
        with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=(slot,)):
            pytest.fail("unprotected reentrant access")
        torch.cuda._sleep(2000000)
        return torch.square(x, out=out)

    with torch.cuda.stream(owner):
        x = torch.full_like(alias, 3)
        result = torch.empty_like(x)
        ticket = ti.interop.defer_torch_cuda_read(x)
        with ti.interop.torch_cuda_workers() as group:
            first = group.apply(side, write, ticket, out=slot)
            assert ticket.closed and first.data_ptr() == alias.data_ptr()
            assert group.join_reads(slot) == 0
            assert group.join_reads(x) == 1
            x.fill_(5)
            with pytest.raises(RuntimeError, match="active external write"):
                ti.interop.launch_torch_batch([(consume, (slot, result))])
            with pytest.raises(RuntimeError, match="active external write"):
                group.apply(side, torch.square, x, out=slot)
            with pytest.raises(ValueError, match="original pending"):
                group.join(alias)
            group.join(first)
            ti.interop.launch_torch_batch([(consume, (slot, result))])
            second = group.apply(side, write, x, out=slot)
            assert first is not second
            with pytest.raises(ValueError, match="original pending"):
                group.join(first)
            group.join(second)
            last = group.apply(side, torch.neg, slot)
        torch.testing.assert_close(result, torch.full_like(result, 10))
        torch.testing.assert_close(last, torch.full_like(last, -25))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_out_rejects_readers_and_backward_before_dispatch():
    torch = _torch()
    side = torch.cuda.Stream()
    slot = ti.ndarray(ti.f32, 128)
    alias = ti.interop.torch_cuda_view(slot)
    alias.fill_(3)
    w = torch.ones_like(alias, requires_grad=True)
    ticket = ti.interop.defer_torch_cuda_read(torch.full_like(alias, 5))
    with ti.interop.torch_cuda_saved_group(protect=True) as saved:
        loss = (alias * w).sum()

    def unexpected(*args, **kwargs):
        pytest.fail("write should be rejected before dispatch")

    with ti.interop.torch_cuda_workers() as group:
        with pytest.raises(RuntimeError, match="saved for backward"):
            group.apply(side, unexpected, ticket, out=slot)
        assert not ticket.closed
        with saved.consume():
            (grad,) = torch.autograd.grad(loss, w)
        with pytest.raises(RuntimeError, match="reserved"):
            group.apply(side, unexpected, slot, out=slot)
        with pytest.raises(TypeError, match="Forge ndarray"):
            group.apply(side, unexpected, ticket, out=alias)
        with pytest.raises(TypeError, match="gradients"):
            group.apply(side, unexpected, ticket, out=ti.ndarray(ti.f32, 128, needs_grad=True))
        later = ti.interop.defer_torch_cuda_read(slot)
        with pytest.raises(RuntimeError, match="deferred"):
            group.apply(side, unexpected, ticket, out=slot)
        assert not ticket.closed
        later.close()
        result = group.apply(side, torch.neg, ticket, out=slot)
    assert ticket.closed
    torch.testing.assert_close(grad, torch.full_like(grad, 3))
    torch.testing.assert_close(result, torch.full_like(result, -5))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_out_failure_keeps_partial_write_until_exit():
    torch = _torch()
    side = torch.cuda.Stream()
    slot = ti.ndarray(ti.f32, (2, 128))
    alias = ti.interop.torch_cuda_view(slot)

    def partial(t, *, out):
        torch.cuda._sleep(2000000)
        out[0].copy_(t[0])
        raise LookupError("partial write")

    def wrong(t, *, out):
        out.copy_(t)
        return out.detach()

    def reshape(t, *, out):
        return out.transpose_(0, 1)

    for operation, error in ((partial, LookupError), (wrong, ValueError), (reshape, ValueError)):
        alias.zero_()
        x = torch.full_like(alias, 7)
        ticket = ti.interop.defer_torch_cuda_read(x)
        with ti.interop.torch_cuda_workers() as group:
            with pytest.raises(error, match="partial write|original worker out"):
                group.apply(side, operation, ticket, out=slot)
            assert ticket.closed
            with pytest.raises(RuntimeError, match="failed worker"):
                group.join_reads(x)
            with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=(slot,)):
                pytest.fail("failed write returned too early")
        if operation is partial:
            assert alias[0].eq(7).all() and alias[1].eq(0).all()
        with ti.interop.torch_cuda_workers() as group:
            result = group.apply(side, torch.neg, x, out=slot)
        torch.testing.assert_close(result, -x)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_out_retries_write_after_failed_return(monkeypatch):
    torch = _torch()
    default = torch.cuda.default_stream()
    owner, worker = torch.cuda.Stream(), torch.cuda.Stream()
    slot = ti.ndarray(ti.f32, 128)
    wait = torch.cuda.Stream.wait_event
    calls = []

    def fail(stream, event):
        calls.append(stream)
        if stream == default and len(calls) == 2:
            raise LookupError("output return")
        wait(stream, event)

    with torch.cuda.stream(owner), ti.interop.torch_cuda_workers() as group:
        x = torch.full((128,), 2.0, device="cuda")
        token = group.apply(worker, torch.square, x, out=slot)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", fail)
            with pytest.raises(LookupError, match="output return"):
                group.join(token)
            with pytest.raises(RuntimeError, match="active external write"):
                with ti.interop.torch_cuda_access(reads=(slot,)):
                    pytest.fail("destination published after one wait")
            group.join(token)
        assert calls == [owner, default, owner, default]
        torch.testing.assert_close(token, torch.full_like(x, 4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_out_releases_last_reference_only_after_return():
    import gc

    from taichi_forge._lib.utils import ti_python_core as core

    torch = _torch()
    default = torch.cuda.default_stream()
    owner, worker = torch.cuda.Stream(), torch.cuda.Stream()

    def delayed(x, *, out):
        torch.cuda._sleep(2000000)
        return torch.neg(x, out=out)

    for caller, side in ((owner, worker), (owner, owner), (owner, default), (default, worker)):
        with torch.cuda.stream(caller):
            x = torch.full((8192,), 2.0, device="cuda")
            slot = ti.ndarray(ti.f32, 8192)
            gc.collect()
            before = core.query_int64("cuda_async_free_calls")
            with ti.interop.torch_cuda_workers() as group:
                result = group.apply(side, delayed, x, out=slot)
                del slot
                assert group.join_reads(x) == 1
                gc.collect()
                assert core.query_int64("cuda_async_free_calls") == before
                group.join(result)
                torch.testing.assert_close(result, -x)
                del result
                gc.collect()
                assert core.query_int64("cuda_async_free_calls") == before + 1


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_out_rejects_rebinding_and_protects_original_bytes():
    torch = _torch()
    side = torch.cuda.Stream()
    slot = ti.ndarray(ti.f32, 64)
    alias = ti.interop.torch_cuda_view(slot)
    x = torch.full_like(alias, 2)

    def replace_storage(t, *, out):
        out.copy_(t)
        return out.set_(t)

    with ti.interop.torch_cuda_workers() as group:
        with pytest.raises(ValueError, match="original worker out"):
            group.apply(side, replace_storage, x, out=slot)
        with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(writes=(alias,)):
            pytest.fail("original slot no longer protected")
    assert ti.interop.torch_cuda_view(slot).is_set_to(alias)
    torch.testing.assert_close(alias, x)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_out_parallel_targets_and_independent_late_consumer():
    torch = _torch()
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.full((256,), 3.0, device="cuda")
    first = ti.ndarray(ti.f32, 256)
    second = ti.ndarray(ti.f32, 256)
    with ti.interop.torch_cuda_workers() as producers:
        y = producers.apply(a, torch.square, x, out=first)
        z = producers.apply(b, torch.neg, x, out=second)
        producers.join(z)
        with pytest.raises(RuntimeError, match="active external write"), ti.interop.torch_cuda_access(reads=(first,)):
            pytest.fail("independent write published early")
        late = ti.interop.defer_torch_cuda_read(second)
        with pytest.raises(RuntimeError, match="deferred"):
            producers.apply(a, torch.square, x, out=second)
        producers.join(y)
    with ti.interop.torch_cuda_workers() as consumers:
        combined = consumers.apply(b, torch.add, first, late)
        assert late.closed and consumers.join_reads(second) == 1
        replaced = consumers.apply(a, torch.square, first, out=second)
        consumers.join(replaced, combined)
    torch.testing.assert_close(combined, torch.full_like(x, 6))
    torch.testing.assert_close(replaced, torch.full_like(x, 81))
