"""Bind implicit Warp launches at the actual CUDA access boundary."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace

import pytest

import taichi_forge as ti
from tests import test_utils


def _providers():
    torch = pytest.importorskip("torch")
    wp = pytest.importorskip("warp")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    wp.init()
    return torch, wp, wp.device_from_torch(ti.interop.torch_cuda_device())


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_warp_stream_tracks_entry_and_restores_nested_device(monkeypatch):
    torch, wp, device = _providers()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["warp_stream_scope"]
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    outer = wp.Stream(device=device)
    enter = ti.interop.torch_cuda_warp_stream
    scope = enter()
    changes = []
    original = wp.set_stream

    def track(stream, device, sync):
        changes.append((stream.cuda_stream, sync))
        original(stream, device=device, sync=sync)

    with wp.ScopedStream(outer, sync_enter=False), wp.ScopedDevice("cpu"), monkeypatch.context() as patch:
        patch.setattr(wp, "set_stream", track)
        with torch.cuda.stream(a), scope as first:
            assert wp.get_device() == device
            assert wp.get_stream() is first and first.cuda_stream == a.cuda_stream
            with enter() as same:
                assert first is same
            with pytest.raises(ArithmeticError), torch.cuda.stream(b), enter() as second:
                assert wp.get_stream() is second and second.cuda_stream == b.cuda_stream
                raise ArithmeticError("external operation")
            assert wp.get_stream() is first
            with ThreadPoolExecutor(max_workers=1) as pool:
                with pytest.raises(RuntimeError, match="Concurrent"):
                    pool.submit(enter().__enter__).result()
        assert wp.get_device().is_cpu and wp.get_stream(device) is outer
    assert changes == [(s.cuda_stream, False) for s in (a, b, a, outer)]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_warp_current_stream_drift_and_default_handle():
    torch, wp, device = _providers()
    owner = torch.cuda.Stream()
    for stream in (owner, torch.cuda.default_stream(), owner):
        external = wp.Stream(device=device)
        with wp.ScopedStream(external, sync_enter=False), torch.cuda.stream(stream):
            with ti.interop.torch_cuda_warp_stream() as active:
                assert (active.cuda_stream or 0) == stream.cuda_stream
                assert wp.get_stream(device) is active
            assert wp.get_stream(device) is external


@pytest.mark.parametrize("bad", ["uuid", "primary", "ordinal", "capture"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_warp_stream_rejects_wrong_context_before_binding(monkeypatch, bad):
    torch, wp, device = _providers()
    previous = wp.get_stream(device)
    fake = SimpleNamespace(
        is_cuda=True,
        is_primary=bad != "primary",
        ordinal=device.ordinal + int(bad == "ordinal"),
        uuid="GPU-00000000-0000-0000-0000-000000000000" if bad == "uuid" else device.uuid,
        is_capturing=bad == "capture",
    )
    with monkeypatch.context() as patch:
        patch.setattr(wp, "device_from_torch", lambda _: fake)
        with pytest.raises(RuntimeError, match="primary|capture"), ti.interop.torch_cuda_warp_stream():
            pytest.fail("unsupported execution context")
    with ti.interop.torch_cuda_warp_stream() as actual:
        assert (actual.cuda_stream or 0) == torch.cuda.current_stream().cuda_stream
    assert wp.get_stream(device) is previous


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_implicit_warp_launch_inside_late_reader():
    torch, wp, device = _providers()

    @wp.kernel
    def sample(x: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float32)):
        i = wp.tid()
        out[i] = x[i] * 2.0

    native = ti.ndarray(ti.f32, 512)
    x = ti.interop.torch_cuda_view(native)
    x.fill_(3)
    owner, unrelated = wp.Stream(device=device), wp.Stream(device=device)
    worker = torch.cuda.Stream()
    read = wp.stream_to_torch(owner)
    marks = []

    def process(v):
        with ti.interop.torch_cuda_warp_stream() as active:
            assert active.cuda_stream == owner.cuda_stream
            y = torch.empty_like(v)
            torch.cuda._sleep(500000)
            wp.launch(sample, dim=v.numel(), inputs=[wp.from_torch(v), wp.from_torch(y)])
            marks.append(read.record_event())
            return y

    def close():
        assert marks[0].query()
        x.fill_(9)

    with wp.ScopedStream(unrelated, sync_enter=False):
        with ti.interop.torch_cuda_retirements(limit=1) as q:
            key = q.final_borrow(worker, lambda v: v[1::2], native, cleanup=close)
            with q.readers(key) as readers:
                output = readers.call(read, process)
                assert wp.get_stream(device) is unrelated
                with pytest.raises(RuntimeError, match="reserved"):
                    ti.interop.torch_cuda_zero(x)
        assert output.join().eq(6).all()
        assert x.eq(9).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_stream_bound_warp_plan_rejects_another_reader_before_submit():
    torch, wp, device = _providers()
    reader, wrong, worker = [torch.cuda.Stream() for _ in range(3)]
    planned = wp.stream_from_torch(reader)
    previous = wp.get_stream(device)
    x = torch.ones(128, device="cuda")
    calls = []

    def run(v):
        with ti.interop.torch_cuda_warp_stream(expected=planned) as actual:
            calls.append(actual)
            return v.sum()

    with ti.interop.torch_cuda_retirements() as q:
        t = q.final_borrow(worker, lambda v: v, x, cleanup=x.zero_)
        with q.readers(t) as readers:
            with pytest.raises(RuntimeError, match="original device"):
                readers.call(wrong, run)
            assert not calls and wp.get_stream(device) is previous
            result = readers.call(reader, run)
    assert result.join().item() == 128 and calls == [planned]
    with pytest.raises(TypeError, match="live Warp stream"), ti.interop.torch_cuda_warp_stream(expected=reader):
        pytest.fail("unchecked stream")
    assert wp.get_stream(device) is previous


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_stream_binding_rolls_back_after_partial_external_entry(monkeypatch):
    torch, wp, device = _providers()
    previous = wp.get_stream(device)
    other = torch.cuda.Stream()
    original = wp.set_stream

    def fail(stream, device, sync):
        original(stream, device=device, sync=sync)
        if stream is not previous:
            raise LookupError("partial bind")

    with monkeypatch.context() as patch, torch.cuda.stream(other):
        patch.setattr(wp, "set_stream", fail)
        with pytest.raises(LookupError, match="partial bind"), ti.interop.torch_cuda_warp_stream():
            pytest.fail("entry failed")
    assert wp.get_stream(device) is previous


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_warp_plan_lookup_follows_innermost_scope_only():
    torch, wp, device = _providers()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["warp_stream_query"]
    bound = ti.interop.torch_cuda_device()
    lookup = ti.interop.current_torch_cuda_warp_stream
    enter = ti.interop.torch_cuda_warp_stream
    owner, nested = torch.cuda.Stream(), torch.cuda.default_stream()
    external = wp.Stream(device=device)
    with wp.ScopedStream(external, sync_enter=False, sync_exit=False), torch.cuda.stream(owner):
        with pytest.raises(RuntimeError, match="active"):
            lookup()
        with pytest.raises(ValueError, match="received"), enter("cpu"):
            pytest.fail("wrong device")
        assert wp.get_stream(device) is external
        with enter(bound) as first:
            snapshot = copy_context()
            with ThreadPoolExecutor(max_workers=1) as pool:
                with pytest.raises(RuntimeError, match="active"):
                    pool.submit(snapshot.run, lookup).result()
            assert lookup("cuda") is first
            with pytest.raises(ValueError, match="received"):
                lookup(f"cuda:{bound.index + 1}")
            with torch.cuda.stream(nested):
                with pytest.raises(RuntimeError, match="changed"):
                    lookup()
                with pytest.raises(LookupError), enter() as second:
                    assert lookup() is second and (second.cuda_stream or 0) == 0
                    raise LookupError("plan creation failed")
                with pytest.raises(RuntimeError, match="changed"):
                    lookup()
            assert lookup(bound) is first
        with pytest.raises(RuntimeError, match="active"):
            snapshot.run(lookup)
        assert wp.get_stream(device) is external


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_warp_lookup_rejects_drift_without_rebinding(monkeypatch):
    from taichi_forge.lang import impl

    torch, wp, device = _providers()
    lookup = ti.interop.current_torch_cuda_warp_stream
    other = wp.Stream(device=device)
    with torch.cuda.stream(torch.cuda.Stream()), ti.interop.torch_cuda_warp_stream() as active:
        with wp.ScopedStream(other, sync_enter=False, sync_exit=False):
            with pytest.raises(RuntimeError, match="changed"):
                lookup()
            assert wp.get_stream(device) is other
        with wp.ScopedDevice("cpu"):
            with pytest.raises(RuntimeError, match="changed"):
                lookup()
            assert wp.get_device().is_cpu
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            with pytest.raises(RuntimeError, match="capture"):
                lookup()
        with monkeypatch.context() as patch:
            generation = impl.runtime_generation()
            patch.setattr(impl, "runtime_generation", lambda: generation + 1)
            with pytest.raises(RuntimeError, match="earlier"):
                lookup()
        assert lookup() is active


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_warp_lookup_in_delayed_reader_and_partial_failure():
    torch, wp, device = _providers()
    lookup = ti.interop.current_torch_cuda_warp_stream
    previous = wp.get_stream(device)
    stream, worker = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.ones(64, device="cuda")
    events = []

    def dispatch(pair):
        with ti.interop.torch_cuda_warp_stream(pair.device):
            assert lookup().cuda_stream == stream.cuda_stream
            torch.cuda._sleep(500000)
            events.append(stream.record_event())
            raise ArithmeticError("partial")

    with ti.interop.torch_cuda_retirements() as queue:
        result = queue.final_call(worker, torch.square, x, cleanup=x.zero_)
        ticket = queue.adopt_result(result)
        (extra,) = queue.fork(ticket)
        with queue.readers(ticket) as readers:
            token = readers.defer_call(dispatch)
        with pytest.raises(ArithmeticError, match="partial"):
            queue.submit(token, stream=stream)
        with pytest.raises(RuntimeError, match="active"):
            lookup()
        assert wp.get_stream(device) is previous
        with pytest.raises(ValueError, match="outstanding"):
            queue.discard(token)
        total = queue.submit_read(worker, torch.sum, extra)
    assert events[0].query() and total.join().item() == 64 and not x.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_warp_plan_lookup_across_independent_saved_forwards():
    torch, wp, device = _providers()
    streams = [torch.cuda.Stream() for _ in range(2)]
    ambient = wp.Stream(device=device)
    calls = []

    def select_plan(x):
        stream = ti.interop.current_torch_cuda_warp_stream(x.device)
        calls.append(stream.cuda_stream)
        return stream

    class Square(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            with ti.interop.torch_cuda_warp_stream(x.device):
                plan = select_plan(x)
                ctx.state = ti.interop.torch_cuda_save_workspace(ctx, plan, x)
                return x.square().sum()

        @staticmethod
        def backward(ctx, grad):
            plan, (x,) = ctx.state.unpack(ctx)
            with ti.interop.torch_cuda_warp_stream(x.device, expected=plan):
                assert select_plan(x).cuda_stream == plan.cuda_stream
                return 2 * x * grad

    with wp.ScopedStream(ambient, sync_enter=False, sync_exit=False), torch.cuda.stream(torch.cuda.Stream()):
        src = torch.full((64,), 3.0, device="cuda", requires_grad=True)
        with ti.interop.torch_cuda_saved_group(protect=True) as render:
            shared = src.square()
        with ti.interop.torch_cuda_saved_values() as scores:
            with ti.interop.torch_cuda_workers() as workers:
                left, right = (workers.apply(s, Square.apply, shared) for s in streams)
        assert scores.saved_count == 2 and scores.snapshot_bytes == 0
        loss = left + 2 * right
        for retain in (True, False):
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(shared.detach())
            with render.consume(also=(scores,)):
                (gradient,) = torch.autograd.grad(loss, src, retain_graph=retain)
            assert gradient.eq(324).all() and wp.get_stream(device) is ambient
        assert all(calls.count(s.cuda_stream) == 3 for s in streams)
        ti.interop.torch_cuda_zero(shared.detach())
        assert not shared.count_nonzero()
