"""CUDA event dependencies through ordinary Forge batches and Torch stages."""

import gc
import weakref

import pytest

import taichi_forge as ti
from taichi_forge.lang import impl
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_fan_out_then_overwrite_uses_only_conflicting_events(monkeypatch):
    torch = _torch()

    @ti.kernel
    def fill(dst: ti.types.ndarray(ti.i32, 1), value: ti.i32):
        for i in dst:
            dst[i] = value

    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    default = torch.cuda.default_stream()
    data = torch.zeros(64, device="cuda", dtype=torch.int32)
    left, right = data.chunk(2)
    a, b = torch.empty_like(left), torch.empty_like(left)
    ti.interop.launch_torch_batch([(fill, (data, 0))])
    waits, records = [], []
    wait, record = torch.cuda.Stream.wait_event, torch.cuda.Stream.record_event

    def watch_wait(stream, event):
        waits.append((stream.cuda_stream, event))
        return wait(stream, event)

    def watch_record(stream, *args, **kwargs):
        event = record(stream, *args, **kwargs)
        records.append(event)
        return event

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", watch_wait)
    monkeypatch.setattr(torch.cuda.Stream, "record_event", watch_record)
    with ti.interop.torch_cuda_pipeline() as pipe:
        pipe.launch_batch([(fill, (data, 5))])
        published = records[-1]
        with torch.cuda.stream(first), pipe.access(reads=(left,), writes=(a,)):
            torch.cuda._sleep(1000000)
            a.copy_(left)
        reader1 = records[-1]
        with torch.cuda.stream(second), pipe.access(reads=(left.detach(),), writes=(b,)):
            b.copy_(left)
        reader2 = records[-1]
        pipe.launch_batch([(fill, (right, 6))])
        assert waits == [(first.cuda_stream, published), (second.cuda_stream, published)]
        waits.clear()
        # Later unrelated work on the first stream must not delay this write.
        with torch.cuda.stream(first), pipe.access(writes=(a,)):
            a.add_(1)
        later = records[-1]
        pipe.launch_batch([(fill, (data[31:33], 7))])
        assert waits == [(default.cuda_stream, reader1), (default.cuda_stream, reader2)]
        waits.clear()
    assert waits == [(default.cuda_stream, later)]
    torch.testing.assert_close(a, torch.full_like(a, 6))
    torch.testing.assert_close(b, torch.full_like(b, 5))
    torch.testing.assert_close(data[31:33], torch.full_like(data[31:33], 7))
    torch.testing.assert_close(data[33:], torch.full_like(data[33:], 6))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_partial_failure_retyped_alias_and_nondefault_owner():
    torch = _torch()

    @ti.kernel
    def copy(src: ti.types.ndarray(ti.i32, 1), dst: ti.types.ndarray(ti.i32, 1)):
        for i in dst:
            dst[i] = src[i]

    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.zeros(64, device="cuda", dtype=torch.int32)
        out = torch.empty_like(x)
        raw = x.view(torch.uint8)[4:12]
        with pytest.raises(LookupError, match="last stage"):
            with ti.interop.torch_cuda_pipeline() as pipe:
                with pytest.raises(ValueError, match="partial"):
                    with torch.cuda.stream(first), pipe.access(writes=(raw,)):
                        torch.cuda._sleep(1000000)
                        raw.fill_(1)
                        raise ValueError("partial")
                with torch.cuda.stream(second), pipe.access(writes=(x[2:4],)):
                    x[2:4].add_(3)
                pipe.launch_batch([(copy, (x, out))])
                with torch.cuda.stream(first), pipe.access(writes=(out[3:4],)):
                    out[3].mul_(2)
                    raise LookupError("last stage")
        expected = torch.zeros_like(out)
        expected[1:3].fill_(0x01010101)
        expected[2].add_(3)
        expected[3].fill_(6)
        torch.testing.assert_close(out, expected)
        with pytest.raises(RuntimeError, match="closed"):
            pipe.launch_batch([])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_rejects_invalid_stages_before_launch():
    torch = _torch()

    @ti.kernel
    def bump(x: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            x[i] += 1

    x = torch.zeros(8, device="cuda")
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(BufferError):
            pipe.launch_batch([(bump, (x,)), (bump, (x[::2],))])
        for arg, error in (((), ValueError), (x, TypeError), ((x.cpu(),), TypeError), ((x[::2],), BufferError)):
            with pytest.raises(error), pipe.access(reads=arg):
                pytest.fail("invalid stage entered")
        with pipe.access(writes=(x,)):
            with pytest.raises(RuntimeError, match="nested"):
                pipe.launch_batch([(bump, (x,))])
            x.add_(2)
    torch.testing.assert_close(x, torch.full_like(x, 2))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_releases_storage_and_orders_repeated_consumers():
    torch = _torch()

    @ti.kernel
    def sample(src: ti.types.ndarray(ti.i32, 1), dst: ti.types.ndarray(ti.i32, 1), index: ti.i32):
        dst[index] = src[0]

    def counts():
        stats = impl.get_runtime().prog._runtime_statistics_snapshot()["synchronization"]
        return stats["program_syncs"], stats["completion_waits"]

    worker = torch.cuda.Stream()
    with torch.cuda.stream(torch.cuda.Stream()):
        out = torch.zeros(128, dtype=torch.int32, device="cuda")
        ti.interop.launch_torch_batch([(sample, (out, out, 0))])
        before = counts()
        baseline = torch.cuda.memory_allocated()
        for i in range(out.numel()):
            x = torch.full((8192,), i, dtype=out.dtype, device="cuda")
            with ti.interop.torch_cuda_pipeline() as pipe:
                with torch.cuda.stream(worker), pipe.access(writes=(x,)):
                    x.add_(1)
                pipe.launch_batch([(sample, (x, out, i))])
                ref = weakref.ref(x)
                del x
                assert ref() is None
                torch.empty(8192, dtype=out.dtype, device="cuda").fill_(-1)
        assert counts() == before
        torch.testing.assert_close(out, torch.arange(1, 129, device="cuda", dtype=out.dtype))
        gc.collect()
        assert torch.cuda.memory_allocated() == baseline


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_tracks_new_torch_outputs_across_streams_and_forge():
    torch = _torch()

    @ti.kernel
    def scale(src: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
        for i in src:
            out[i] = 2 * src[i]

    def delayed_sum(a, b):
        torch.cuda._sleep(1000000)
        return a + b

    owner, producer, consumer = (torch.cuda.Stream() for _ in range(3))
    with torch.cuda.stream(owner):
        x = torch.arange(1024, device="cuda", dtype=torch.float32)
        y = torch.ones_like(x)
        out = torch.empty_like(x)
        with ti.interop.torch_cuda_pipeline() as pipe:
            with torch.cuda.stream(producer):
                value = pipe.apply(delayed_sum, x, y)
            with torch.cuda.stream(consumer):
                squared = pipe.apply(torch.square, value)
            pipe.launch_batch([(scale, (squared, out))])
            ref = weakref.ref(squared)
            del squared
            assert ref() is None
            with torch.cuda.stream(consumer):
                torch.empty_like(x).fill_(-1)
        torch.testing.assert_close(value, x + y)
        torch.testing.assert_close(out, 2 * (x + y).square())


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_apply_rejects_alias_and_unsupported_outputs():
    torch = _torch()
    x = torch.ones((8, 8), device="cuda")
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(ValueError, match="fresh"):
            pipe.apply(lambda t: t.detach()[1:], x)
        with pytest.raises(BufferError, match="compact"):
            pipe.apply(lambda t: t.clone().T, x)
        with pytest.raises(TypeError, match="tensors"):
            pipe.apply(lambda t: (t, t), x)
        with pytest.raises(RuntimeError, match="nested"):
            pipe.apply(lambda t: pipe.apply(torch.neg, t), x)
        out = pipe.apply(torch.neg, x)
    torch.testing.assert_close(out, -x)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_long_pipeline_retires_finished_slices_but_keeps_pending_reader(monkeypatch):
    torch = _torch()

    @ti.kernel
    def fill(x: ti.types.ndarray(ti.i32, 1)):
        for i in x:
            x[i] = -1

    data = torch.arange(512, device="cuda", dtype=torch.int32)
    saved = torch.empty_like(data[:4])
    worker = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    ti.interop.launch_torch_batch([(fill, (data[-1:],))])
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(worker), pipe.access(reads=(data[:4],), writes=(saved,)):
            saved.copy_(data[:4])
        # Hold one event logically pending regardless of GPU speed. The
        # default stream samples below are known complete at the next sweep.
        reader = pipe._tails[worker.cuda_stream][1]
        event_type = type(reader)
        query = event_type.query
        monkeypatch.setattr(event_type, "query", lambda event: event is not reader and query(event))
        for i in range(4, len(data)):
            with pipe.access(writes=(data[i:i + 1],)):
                data[i].add_(1)
            if i % 32 == 0:
                default.synchronize()
        assert len(pipe._history) < len(data) // 2
        waits = []
        wait = torch.cuda.Stream.wait_event

        def trace(stream, event):
            waits.append(event)
            return wait(stream, event)

        monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace)
        pipe.launch_batch([(fill, (data[3:5],))])
        assert waits == [reader]
    torch.testing.assert_close(saved, torch.arange(4, device="cuda", dtype=data.dtype))
    torch.testing.assert_close(data[3:5], torch.full_like(data[3:5], -1))
