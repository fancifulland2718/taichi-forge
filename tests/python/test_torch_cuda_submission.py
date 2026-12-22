"""A single caller handoff around mixed Torch and Forge batches."""

from uuid import UUID

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_submission_batches_mixed_work_and_registers_late_inputs(monkeypatch):
    torch = _torch()
    caps = ti.interop.capabilities()["providers"]["torch_cuda"]
    assert caps["device_query"] and caps["submission"]
    device = ti.interop.torch_cuda_device()
    assert UUID(str(torch.cuda.get_device_properties(device).uuid)).bytes == ti.interop.current_cuda_device_uuid()
    caller, default = torch.cuda.Stream(), torch.cuda.default_stream()

    @ti.kernel
    def add(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            y[i] = x[i] + 1.0

    wait = torch.cuda.Stream.wait_stream
    record = torch.Tensor.record_stream
    waits, records = [], []

    def trace(stream, source):
        waits.append((stream, source))
        wait(stream, source)

    def track(tensor, stream):
        if tensor is grad:
            records.append(stream)
        record(tensor, stream)

    with torch.cuda.stream(caller):
        grad = torch.empty(128, device=device)[::2]
        torch.cuda._sleep(2000000)
        grad.fill_(3)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_stream", trace)
            patch.setattr(torch.Tensor, "record_stream", track)
            with ti.interop.torch_cuda_submission(device, (grad, None)) as owner:
                assert owner == caller and torch.cuda.current_stream() == default
                assert records == [default]
                with pytest.raises(RuntimeError, match="reserved"), ti.interop.torch_cuda_access(writes=(grad,)):
                    pytest.fail("submission input exposed to a writer")
                y = torch.empty(64, device=device)
                cmd = [(add, (grad, y))]
                with pytest.raises(BufferError, match="compact"):
                    ti.interop.launch_torch_batch(cmd)
                assert ti.interop.launch_torch_batch(cmd, pack_inputs=True) == grad.nbytes
                with ti.interop.torch_cuda_submission() as nested:
                    assert nested is None
                    z = y.square()
                    ti.interop.launch_torch_batch([(add, (z, y))])
                y.record_stream(owner)
            assert torch.cuda.current_stream() == caller
        assert waits == [(default, caller), (caller, default)]
        grad.zero_()
        assert y.eq(17).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_submission_validates_before_handoff_and_restores_after_failure(monkeypatch):
    torch = _torch()
    caller, default = torch.cuda.Stream(), torch.cuda.default_stream()
    with torch.cuda.stream(caller):
        x = torch.full((32,), 5, device="cuda")
        foreign = torch.from_dlpack(x)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_stream", lambda *_: pytest.fail("unexpected wait"))
            for device in ("cpu", torch.device("cuda", caller.device.index + 1)):
                with pytest.raises(ValueError, match="Forge CUDA"), ti.interop.torch_cuda_submission(device):
                    pytest.fail("device mismatch")
            for inputs in (x, [torch.ones(3)], [x, object()], [foreign]):
                with pytest.raises((TypeError, ValueError)), ti.interop.torch_cuda_submission(inputs=inputs):
                    pytest.fail("invalid input")
            patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: torch.cuda.current_stream() == default)
            with pytest.raises(RuntimeError, match="capture"), ti.interop.torch_cuda_submission():
                pytest.fail("capturing destination")
        assert torch.cuda.current_stream() == caller
        with pytest.raises(LookupError, match="partial"), ti.interop.torch_cuda_submission("cuda", (x,)) as owner:
            torch.cuda._sleep(2000000)
            copy = x.clone()
            copy.record_stream(owner)
            raise LookupError("partial")
        assert torch.cuda.current_stream() == caller
        x.zero_()
        assert copy.eq(5).all()
        with ti.interop.torch_cuda_access(writes=(x,)):
            x.fill_(9)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_submission_failed_return_drains_before_retry(monkeypatch):
    torch = _torch()
    caller, default = torch.cuda.Stream(), torch.cuda.default_stream()
    wait, sync = torch.cuda.Stream.wait_stream, torch.cuda.Stream.synchronize
    drained = []

    def fail(stream, source):
        if stream == caller:
            raise LookupError("return")
        wait(stream, source)

    def trace(stream):
        drained.append(stream)
        sync(stream)

    with torch.cuda.stream(caller):
        x = torch.full((32,), 7, device="cuda")
        with monkeypatch.context() as patch, pytest.raises(LookupError, match="return"):
            patch.setattr(torch.cuda.Stream, "wait_stream", fail)
            patch.setattr(torch.cuda.Stream, "synchronize", trace)
            with ti.interop.torch_cuda_submission(inputs=[x]):
                torch.cuda._sleep(2000000)
                y = x.clone()
        assert torch.cuda.current_stream() == caller and drained == [default]
        with ti.interop.torch_cuda_submission(inputs=[x]):
            torch.testing.assert_close(x, y)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_submission_preserves_saved_values_through_reverse_consumption():
    torch = _torch()
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        weight = torch.ones(32, device="cuda", requires_grad=True)
        records = []
        for n in (3, 5):
            value = torch.full_like(weight, n)
            with ti.interop.torch_cuda_submission(inputs=(value, weight)) as caller:
                with ti.interop.torch_cuda_saved_group(protect=True) as saved:
                    loss = (weight * value).sum()
                loss.record_stream(caller)
                records.append((n, value, saved, loss))
        for n, value, saved, loss in reversed(records):
            with pytest.raises(RuntimeError, match="saved"), ti.interop.torch_cuda_access(writes=(value,)):
                pytest.fail("overwriting a live save")
            with ti.interop.torch_cuda_submission() as caller, saved.consume():
                (grad,) = torch.autograd.grad(loss, weight)
                grad.record_stream(caller)
            assert grad.eq(n).all()
            with ti.interop.torch_cuda_access(writes=(value,)):
                value.zero_()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_submission_tracks_declared_versions_across_dlpack_saves():
    torch = _torch()
    for stream in (torch.cuda.default_stream(), torch.cuda.Stream()):
        with torch.cuda.stream(stream):
            for snapshot in (False, True):
                source = torch.full((64,), 3.0, device="cuda")
                view = source[::2]
                weight = torch.ones(32, device="cuda", requires_grad=True)
                with ti.interop.torch_cuda_submission(inputs=(None, view)):
                    with ti.interop.torch_cuda_saved_values(snapshot=(source,) if snapshot else ()) as saved:
                        with ti.interop.torch_cuda_submission():
                            loss = (torch.from_dlpack(view) * weight).sum()
                    assert saved.snapshot_bytes == (view.nbytes if snapshot else 0)
                source.fill_(9)
                with ti.interop.torch_cuda_submission():
                    if snapshot:
                        (grad,) = torch.autograd.grad(loss, weight)
                        assert grad.eq(3).all()
                    else:
                        with pytest.raises(RuntimeError, match="Declared CUDA input changed version"):
                            torch.autograd.grad(loss, weight)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_call_hands_back_all_results_and_keeps_optional_positions(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["submission_call"]
    default = torch.cuda.default_stream()
    record, wait = torch.Tensor.record_stream, torch.cuda.Stream.wait_stream
    for caller in (torch.cuda.Stream(), default):
        with torch.cuda.stream(caller):
            x = torch.full((128,), 3, device="cuda")[::2]
            records, edges = [], []

            def track(value, stream):
                records.append((id(value), stream))
                record(value, stream)

            def edge(target, source):
                edges.append((target, source))
                wait(target, source)

            def pair(src, unused):
                assert src is x and unused is None
                assert torch.cuda.current_stream() == default
                y = src + 1
                return y[::2], None, y[1::2], y.sum()

            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, "record_stream", track)
                patch.setattr(torch.cuda.Stream, "wait_stream", edge)
                a, missing, b, total = ti.interop.torch_cuda_call(pair, x, None, device=x.device)
            assert missing is None and a.untyped_storage() is b.untyped_storage()
            assert edges == ([(default, caller), (caller, default)] if caller != default else [])
            expected = [(id(x), default)]
            if caller != default:
                expected.extend((id(t), caller) for t in (a, b, total))
            assert records == expected
            x.zero_()
            assert a.eq(4).all() and b.eq(4).all() and total.item() == 256


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_call_rejects_unsafe_results_and_returns_even_after_registration_error(monkeypatch):
    torch = _torch()
    caller = torch.cuda.Stream()
    with torch.cuda.stream(caller):
        x = torch.full((128,), 7.0, device="cuda")
        for bad in (lambda _: (), lambda _: (None,), lambda _: x[64:], torch.from_dlpack, lambda _: x[:0]):
            with pytest.raises(ValueError):
                ti.interop.torch_cuda_call(bad, x[:32])
        with pytest.raises(ValueError, match="fresh"):
            ti.interop.torch_cuda_call(lambda t: t, x.new_empty(0))
        for bad in (lambda t: (t.clone(), torch.ones(1)), lambda t: [t.clone()], lambda t: (t.clone(), (t,))):
            with pytest.raises(TypeError):
                ti.interop.torch_cuda_call(bad, x)
        with ti.interop.torch_cuda_access(writes=(x,)):
            with pytest.raises(RuntimeError, match="active external write"):
                ti.interop.torch_cuda_call(lambda: x)
        record = torch.Tensor.record_stream
        copies = []

        def delayed(src):
            torch.cuda._sleep(4000000)
            copies.append(src.clone())
            return copies[0], src + 1

        def fail(value, stream):
            if stream == caller and value is not copies[0]:
                raise LookupError("second result")
            record(value, stream)

        with monkeypatch.context() as patch, pytest.raises(LookupError, match="second result"):
            patch.setattr(torch.Tensor, "record_stream", fail)
            ti.interop.torch_cuda_call(delayed, x)
        assert torch.cuda.current_stream() == caller
        with ti.interop.torch_cuda_access(writes=(x,)):
            x.zero_()
        assert copies[0].eq(7).all()
        assert ti.interop.torch_cuda_call(torch.clone, x).eq(0).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_call_keeps_saved_outputs_and_reverse_gradients_on_their_own_callers():
    torch = _torch()
    work = []
    for n in (1.0, 2.0):
        caller = torch.cuda.Stream()

        def forward(value):
            with ti.interop.torch_cuda_saved_group(protect=True) as group:
                result = torch.sigmoid(value)
            work.append((caller, value, result, group))
            return result

        with torch.cuda.stream(caller):
            x = torch.full((128,), n, device="cuda", requires_grad=True)
            with pytest.raises(RuntimeError, match="same device and CUDA stream"):
                with ti.interop.torch_cuda_saved_group(protect=True):
                    ti.interop.torch_cuda_call(torch.sigmoid, x)
            assert ti.interop.torch_cuda_call(forward, x) is work[-1][2]
    for caller, x, y, saved in reversed(work):
        with torch.cuda.stream(caller):
            with pytest.raises(RuntimeError, match="saved"), ti.interop.torch_cuda_access(writes=(y,)):
                pytest.fail("overwriting a saved result")

            def backward(dy):
                with saved.consume():
                    return torch.autograd.grad(y, x, dy)

            (grad,) = ti.interop.torch_cuda_call(backward, torch.ones_like(y))
            torch.testing.assert_close(grad, y * (1 - y))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_mixed_call_passes_sibling_views_to_delayed_workers(monkeypatch):
    torch = _torch()
    caller, first, second = (torch.cuda.Stream() for _ in range(3))

    @ti.kernel
    def project(x: ti.types.ndarray(ti.i32, 1), y: ti.types.ndarray(ti.i32, 1)):
        for j in x:
            y[j] = x[j] + 3

    def forward(src):
        out = torch.empty_like(src)
        ti.interop.launch_torch_batch([(project, (src, out))])
        out.add_(5)
        return out[::2], out[1::2]

    def delayed(x):
        torch.cuda._sleep(2000000)
        return x.clone()

    with torch.cuda.stream(caller):
        x = torch.arange(4096, dtype=torch.int32, device="cuda")
        even, odd = ti.interop.torch_cuda_call(forward, x)
        x.zero_()
        allocation = even.untyped_storage().data_ptr()
        readers = set()
        record = torch.Tensor.record_stream

        def trace(value, stream):
            if value.untyped_storage().data_ptr() == allocation:
                readers.add(stream)
            record(value, stream)

        monkeypatch.setattr(torch.Tensor, "record_stream", trace)
        with ti.interop.torch_cuda_workers() as workers:
            left = workers.apply(first, delayed, even)
            right = workers.apply(second, torch.clone, odd)
            del even, odd
            workers.join(right)
            actual = [right.clone()]
        assert {first, second} <= readers
        actual.append(left.clone())
        # Reuse on the allocating stream can race an unregistered consumer.
        with torch.cuda.stream(torch.cuda.default_stream()):
            other = torch.full_like(x, -1)
        expected = torch.arange(4096, dtype=torch.int32, device="cuda") + 8
        torch.testing.assert_close(actual[0], expected[1::2], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[::2], rtol=0, atol=0)
        del other
