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


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_split_cotangent_hands_off_only_the_borrowed_rows():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["strided_result_subviews"]
    worker, monitor = torch.cuda.Stream(), torch.cuda.Stream()
    x, y = [torch.ones(64, device="cuda", requires_grad=True) for _ in range(2)]
    out = torch.empty_like(x)
    for step in (1, 2):
        pool = torch.full((2, 64 * step + 8), -1.0, device="cuda")
        late = pool[:, : 64 * step : step]
        late[0].fill_(2)
        late[1].fill_(3)
        with ti.interop.torch_cuda_pipeline(allow_strided=True) as engine:
            with ti.interop.torch_cuda_pipeline(share=engine, allow_strided=True) as model:
                with torch.cuda.stream(worker), model.access(reads=(x, y)):
                    with ti.interop.torch_cuda_saved_group(protect=True) as saves:
                        result = torch.stack((y, x - y.square()))
                token = ti.interop.defer_torch_cuda_read(late, allow_strided=True)
                with torch.cuda.stream(worker), saves.consume(pipeline=model, reads=(token,)):
                    ga, gb = torch.autograd.grad(result, (x, y), grad_outputs=token.tensor)
                    assert ga.data_ptr() == late[1].data_ptr()
                    first, second, diagnostic = model.defer_results(ga, gb, ga)
                model.return_only(first, second)
            del ga, gb
            assert token.closed and not diagnostic.overlaps(pool[0])
            engine.launch_batch([(_fill, (pool[0], -5.0))])
            if step == 2:
                with pytest.raises(BufferError, match="compact"):
                    engine.launch_batch([(_add, (first, second, out))])
                assert not first.closed and not second.closed
            packed = engine.launch_batch([(_add, (first, second, out))], pack_inputs=step == 2)
            assert packed == (out.nbytes if step == 2 else None)
            with pytest.raises(RuntimeError, match="deferred"):
                engine.launch_batch([(_fill, (pool[1], -5.0))])
            with torch.cuda.stream(monitor):
                check = engine.apply(torch.square, diagnostic)
            engine.launch_batch([(_fill, (pool[1], -5.0))])
        assert out.eq(-1).all() and check.eq(9).all() and pool.eq(-5).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_strided_subview_requires_element_coverage_before_reserving_any_result():
    torch = _torch()
    data = torch.arange(96, device="cuda", dtype=torch.float32)
    rows = data.view(6, 16)[1:5, 2:12:2]
    crop = rows[1::2, 1:].t().unsqueeze(0).expand(2, -1, -1)
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with pipe.access(reads=(rows,)):
            for bad in (
                data[19:22:2],  # holes inside the first row
                data[26:37:2],  # starts and ends in bounds but crosses padding
                data.as_strided((3, 3), (4, 2), 18),  # axes individually fit, their sum does not
                data[2:10:2],
                torch.from_dlpack(rows[1, 1:]),
                rows[1].view(torch.int32),
            ):
                with pytest.raises(ValueError, match="covered"):
                    pipe.defer_results(crop, bad)
        assert pipe.write_status(data) != "protected"
        with pipe.access(reads=(rows,)):
            selected, diagonal = pipe.defer_results(crop, rows.diagonal())
        with pipe.access(reads=(selected, diagonal)) as (a, b):
            assert a.stride() == crop.stride() and a.data_ptr() == crop.data_ptr()
            assert b.data_ptr() == rows.data_ptr()
        assert selected.closed and diagonal.closed


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_subview_reader_cannot_cross_reset():
    torch = _torch()
    bank = torch.ones((2, 40), device="cuda")
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as old:
        with old.access(reads=(bank[:, :32],)):
            (stale,) = old.defer_results(bank[1, :32])
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as fresh:
        with pytest.raises(RuntimeError, match="runtime"):
            fresh.apply(torch.neg, stale)
        assert not stale.closed
        stale.close()
        with fresh.access(reads=(bank[:, :32],)):
            (current,) = fresh.defer_results(bank[1, :32])
        result = fresh.apply(torch.neg, current)
    assert current.closed and result.eq(-1).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_foreign_return_uses_the_declared_storage_and_version():
    import weakref

    torch = _torch()
    caps = ti.interop.capabilities()["providers"]["torch_cuda"]
    assert caps["rebind_result_aliases"] and caps["deferred_call"]
    worker = torch.cuda.Stream()
    bank = torch.arange(96, device="cuda", dtype=torch.float32).view(6, 16)
    source = bank[1:, 2::2]
    returned = []

    def module(x):
        assert x is not source and torch.cuda.current_stream() == worker
        crop = torch.from_dlpack(x[1:4, 1::2].T)
        returned.append(weakref.ref(crop))
        return crop, x.square(), None, crop

    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with torch.cuda.stream(worker):
            with pytest.raises(ValueError, match="covered"):
                pipe.defer_call(module, source)
            a, fresh, missing, b = pipe.defer_call(module, source, rebind_aliases=True)
        assert returned[-1]() is None and missing is None
        assert a.snapshot_bytes == b.snapshot_bytes == 0
        assert a.overlaps(bank[2]) and not a.overlaps(bank[1])
        with pipe.access(reads=(b, fresh)) as (view, squared):
            expected = source[1:4, 1::2].T
            assert view.untyped_storage() is bank.untyped_storage()
            assert view.stride() == expected.stride() and view.data_ptr() == expected.data_ptr()
            torch.testing.assert_close(view, expected)
            torch.testing.assert_close(squared, source.square())
        assert b.closed and fresh.closed
        with pytest.raises(RuntimeError, match="deferred"):
            pipe.launch_batch([(_fill, (bank[2], -1.0))])
        bank.add_(1)  # Direct Torch writes bypass Forge.
        with pytest.raises(RuntimeError, match="version"):
            pipe.apply(torch.square, a)
        a.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_foreign_return_rejects_holes_dtype_destinations_and_ambiguous_owners():
    torch = _torch()
    x = torch.arange(128, device="cuda", dtype=torch.float32)
    out = torch.zeros_like(x)
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with pipe.access(reads=(x[2:66:2],), writes=(out,)):
            valid = torch.from_dlpack(x[4:20:4])
            fresh = x.square()
            for bad in (x[3:11:2], x[:2], x[62:68:2], x[4:8].view(torch.int32)):
                with pytest.raises(ValueError, match="covered"):
                    pipe.defer_results(fresh, valid, torch.from_dlpack(bad), rebind_aliases=True)
            with pytest.raises(ValueError, match="destination"):
                pipe.defer_results(torch.from_dlpack(out[2:]), rebind_aliases=True)
            with pytest.raises(ValueError, match="Torch-owned"):
                pipe.defer_results(torch.from_dlpack(fresh), rebind_aliases=True)
        with pipe.access(reads=(x, torch.from_dlpack(x[2:]))):
            with pytest.raises(ValueError, match="Ambiguous"):
                pipe.defer_results(valid, rebind_aliases=True)
        pipe.launch_batch([(_fill, (x, -1.0)), (_fill, (fresh, -2.0))])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_defer_call_transfers_native_loan_and_handles_partial_failure():
    torch = _torch()
    worker = torch.cuda.Stream()
    src = ti.ndarray(ti.f32, 128)
    dst = torch.zeros(64, device="cuda")

    def project(x):
        with pytest.raises(RuntimeError, match="external access"):
            ti.interop.launch_torch_batch([(_fill, (src, -5.0))])
        return torch.from_dlpack(x[::2])

    def fail(x):
        torch.cuda._sleep(1000000)
        x.square()
        raise LookupError("partial")

    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        pipe.launch_batch([(_fill, (src, 4.0))])
        with torch.cuda.stream(worker):
            (pending,) = pipe.defer_call(project, src, rebind_aliases=True)
            with pytest.raises(TypeError, match="bool"):
                pipe.defer_call(fail, pending, rebind_aliases=1)
            assert not pending.closed
            with pytest.raises(LookupError, match="partial"):
                pipe.defer_call(fail, pending)
            assert pending.closed
            a, b = pipe.defer_call(lambda x: (torch.from_dlpack(x[::2]), x[1::2]), src, rebind_aliases=True)
        with pytest.raises(BufferError, match="compact"):
            pipe.launch_batch([(_add, (a, b, dst))])
        assert not a.closed and not b.closed
        assert pipe.launch_batch([(_add, (a, b, dst))], pack_inputs=True) == 2 * dst.nbytes
        pipe.launch_batch([(_fill, (src, 0.0))])
        with pytest.raises(RuntimeError, match="modified"):
            pipe.defer_call(lambda value: value.transpose_(0, 0), dst)
    torch.testing.assert_close(dst, torch.full_like(dst, 8))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_foreign_result_needs_an_owner_and_survives_import_replacement():
    torch = _torch()
    old = torch.arange(64, device="cuda", dtype=torch.float32)
    owner = old.detach()
    replacement = torch.full_like(old, 9)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(ValueError, match="Torch-owned"):
            pipe.defer_call(torch.from_dlpack, torch.from_dlpack(old), rebind_aliases=True)
        with ti.interop.from_dlpack(owner) as imported:
            owner.set_(replacement)
            (read,) = pipe.defer_call(lambda x: torch.from_dlpack(x[16:]), imported, rebind_aliases=True)
        assert read.overlaps(old) and not read.overlaps(owner)
        with pipe.access(reads=(read,)) as (value,):
            torch.testing.assert_close(value, old[16:])
            assert value.untyped_storage() is old.untyped_storage()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_foreign_cotangent_keeps_saved_inputs_and_independent_last_readers():
    torch = _torch()
    x = torch.arange(32, device="cuda", dtype=torch.float32, requires_grad=True)
    weights = torch.full_like(x, 2)
    bank = torch.full((2, 32), 3.0, device="cuda")
    stream = torch.cuda.Stream()
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(stream):
            with pipe.access(reads=(x, weights)):
                with ti.interop.torch_cuda_saved_group(protect=True) as saves:
                    loss = x * weights
            with saves.consume(pipeline=pipe, reads=(bank,)):
                (grad,) = torch.autograd.grad(loss, x, grad_outputs=bank[1])
                external = torch.from_dlpack(bank[1])
                a, b, c = pipe.defer_results(external, grad, external, rebind_aliases=True)
        del external
        with pytest.raises(RuntimeError, match="deferred"):
            pipe.launch_batch([(_fill, (bank[1], -1.0))])
        c.close()
        out = torch.empty_like(x)
        pipe.launch_batch([(_add, (a, b, out))])
        pipe.launch_batch([(_fill, (bank[1], -1.0))])
    torch.testing.assert_close(out, torch.full_like(out, 9))
