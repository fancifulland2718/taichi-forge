"""Preflight mixed CUDA zero targets with the consuming kernels."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_zero_before_pack_and_accumulate_with_one_handoff(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["batch_zero"]

    @ti.kernel
    def accumulate(x: ti.types.ndarray(ti.i32, 1), dst: ti.types.ndarray(ti.i32, 1)):
        for i in dst:
            dst[i] += x[i] + 3

    caller = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    dst = ti.ndarray(ti.i32, 32)
    dst.fill(9)
    edges = []
    wait = torch.cuda.Stream.wait_stream

    def edge(stream, source):
        edges.append((stream, source))
        wait(stream, source)

    with torch.cuda.stream(caller):
        data = torch.full((64,), 7, device="cuda", dtype=torch.int32)
        sliced = data[1::2]
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_stream", edge)
            packed = ti.interop.launch_torch_batch(
                [(ti.interop.torch_cuda_zero, (dst, sliced))] + [(accumulate, (sliced, dst))] * 2, pack_inputs=True
            )
        assert edges == [(default, caller), (caller, default)]
        assert packed == 2 * sliced.nbytes
        assert ti.interop.torch_cuda_view(dst).eq(6).all()
        assert data[::2].eq(7).all() and not sliced.count_nonzero()


@pytest.mark.parametrize("bad", ["reserved", "expand", "cpu", "foreign", "grad", "scalar", "packing", "active"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_zero_preflight_leaves_earlier_targets_and_deferred_reads_untouched(bad):
    torch = _torch()

    @ti.kernel
    def add(x: ti.types.ndarray(ti.i32, 1), y: ti.types.ndarray(ti.i32, 1), amount: ti.i32):
        for i in y:
            y[i] = x[i] + amount

    x = torch.full((64,), 4, device="cuda", dtype=torch.int32)
    first = torch.full_like(x, 3)
    native = ti.ndarray(ti.i32, 64)
    native.fill(5)
    loan = ti.interop.defer_torch_cuda_read(x)
    bad_target = {
        "reserved": x[1:],
        "expand": first[:1].expand(4),
        "cpu": torch.ones(2),
        "foreign": torch.from_dlpack(first),
        "grad": torch.ones(1, device="cuda", requires_grad=True),
    }.get(bad, first)
    commands = [(add, (loan, first, 1))]
    if bad == "scalar":
        commands.append((add, (x, native, None)))
    if bad == "packing":
        commands.append((add, (x[::2], native, 1)))
    with pytest.raises((TypeError, ValueError, RuntimeError, BufferError)):
        if bad == "active":
            with ti.interop.torch_cuda_access(writes=(first,)):
                ti.interop.torch_cuda_zero(native, first)
        else:
            ti.interop.launch_torch_batch([(ti.interop.torch_cuda_zero, (native, first, bad_target)), *commands])
    assert not loan.closed and x.eq(4).all() and first.eq(3).all()
    assert ti.interop.torch_cuda_view(native).eq(5).all()
    ti.interop.launch_torch_batch([(ti.interop.torch_cuda_zero, (native, first)), (add, (loan, first, 2))])
    assert loan.closed and first.eq(6).all() and not ti.interop.torch_cuda_view(native).count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_zero_saved_native_export_and_torch_version():
    torch = _torch()
    native = ti.ndarray(ti.f32, 64)
    v = ti.interop.torch_cuda_view(native)
    v.fill_(4)
    x = torch.ones_like(v, requires_grad=True)
    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        score = (v * x).sum()
    with pytest.raises(RuntimeError, match="reserved"):
        ti.interop.torch_cuda_zero(native)
    with group.consume():
        (grad,) = torch.autograd.grad(score, x)
    assert grad.eq(4).all()
    y = (v * x).sum()
    assert ti.interop.torch_cuda_zero(native) is None
    with pytest.raises(RuntimeError, match="modified"):
        torch.autograd.grad(y, x)
    assert not v.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_zero_conflicts_only_and_publishes_native_target(monkeypatch):
    torch = _torch()
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    default = torch.cuda.default_stream()
    src = torch.full((128,), 5, device="cuda")
    native = ti.ndarray(ti.f32, 64)
    native.fill(9)
    waits = []
    wait = torch.cuda.Stream.wait_event

    def edge(stream, event):
        waits.append(stream)
        wait(stream, event)

    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(a), pipe.access(reads=(src[:64],)):
            torch.cuda._sleep(2000000)
            snapshot = src[:64].clone()
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", edge)
            assert pipe.launch_batch([(ti.interop.torch_cuda_zero, (src[64:],))], pack_inputs=True) == 0
            assert not waits
            pipe.launch_batch([(ti.interop.torch_cuda_zero, (src, native))])
            assert waits == [default]
            with torch.cuda.stream(b), pipe.access(reads=(native,)) as (v,):
                output = v.clone()
            assert waits[-1] == b
    assert snapshot.eq(5).all() and not output.count_nonzero() and not src.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_zero_partial_submission_orders_return_and_supports_retry(monkeypatch):
    torch = _torch()
    caller = torch.cuda.Stream()
    native = ti.ndarray(ti.math.vec3, 16)
    native.fill(7)
    x = torch.full((8,), 3, device="cuda")

    def fail(_):
        raise LookupError("zero failure")

    with torch.cuda.stream(caller):
        with monkeypatch.context() as patch, pytest.raises(LookupError, match="zero failure"):
            patch.setattr(torch.Tensor, "zero_", fail)
            ti.interop.torch_cuda_zero(native, x)
        assert not ti.interop.torch_cuda_view(native).count_nonzero()
        ti.interop.torch_cuda_zero(native, x)
        assert not x.count_nonzero()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_zero_between_views_preserves_accumulation_and_rechecks_protection():
    torch = _torch()

    @ti.kernel
    def visit(temp: ti.types.ndarray(ti.f32, 1), total: ti.types.ndarray(ti.f32, 1), value: ti.f32):
        for i in total:
            temp[i] += value
            total[i] += temp[i]

    total = torch.full((16,), 9.0, device="cuda")
    temp = ti.ndarray(ti.f32, 16)
    zero = ti.interop.torch_cuda_zero
    commands = [(zero, (total, temp)), (visit, (temp, total, 2.0)), (zero, (temp,)), (visit, (temp, total, 3.0))]
    ti.interop.launch_torch_batch(iter(commands))
    assert total.eq(5).all()
    view = ti.interop.torch_cuda_view(temp)
    read = ti.interop.defer_torch_cuda_read(view)
    with pytest.raises(RuntimeError, match="reserved"):
        ti.interop.launch_torch_batch([(zero, (total,)), (zero, (temp,))])
    assert total.eq(5).all() and view.eq(3).all()
    read.close()
    ti.interop.launch_torch_batch(commands)
    assert total.eq(5).all() and view.eq(3).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_zero_rechecks_after_handoff_and_rejects_bare_array(monkeypatch):
    torch = _torch()
    x = torch.ones(32, device="cuda")
    native = ti.ndarray(ti.f32, 32)
    native.fill(5)
    worker = torch.cuda.Stream()
    worker.wait_stream(torch.cuda.default_stream())
    wait = torch.cuda.Stream.wait_stream
    loans = []

    def reserve(stream, other):
        wait(stream, other)
        if other == worker:
            loans.append(ti.interop.defer_torch_cuda_read(x))

    with pytest.raises(TypeError, match="tuple or list"):
        ti.interop.launch_torch_batch([(ti.interop.torch_cuda_zero, native)])
    with torch.cuda.stream(worker), monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Stream, "wait_stream", reserve)
        with pytest.raises(RuntimeError, match="reserved"):
            ti.interop.torch_cuda_zero(native, x)
    assert len(loans) == 1
    loans[0].close()
    assert x.eq(1).all() and ti.interop.torch_cuda_view(native).eq(5).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_zero_odd_byte_native_and_shared_worker_result():
    torch = _torch()
    worker = torch.cuda.Stream()
    odd = ti.ndarray(ti.u8, 7)
    odd.fill(6)
    ti.interop.torch_cuda_zero(odd)
    assert not ti.interop.torch_cuda_view(odd).count_nonzero()
    x = torch.full((8,), 4, device="cuda")
    with ti.interop.torch_cuda_retirements() as q:
        t = q.final_borrow(worker, lambda v: (v, v + 1), x, cleanup=lambda: None)
        (u,) = q.fork(t)
        with q.consume(t) as ((v, fresh),):
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(fresh)
            with pytest.raises(RuntimeError, match="reserved"):
                ti.interop.torch_cuda_zero(v)
        with q.consume(u) as ((v, fresh),):
            result = (v + fresh).sum()
    assert result.item() == 72


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_zero_and_kernels_share_registration_only_within_one_batch(monkeypatch):
    torch = _torch()

    @ti.kernel
    def add(x: ti.types.ndarray(ti.i32, 1), y: ti.types.ndarray(ti.i32, 1)):
        for i in x:
            y[i] += x[i]

    x = torch.ones(32, device="cuda", dtype=torch.int32)
    y = torch.empty_like(x)
    z = x.detach()
    calls = []
    record = torch.Tensor.record_stream

    def track(tensor, stream):
        calls.append(id(tensor))
        record(tensor, stream)

    batch = [(ti.interop.torch_cuda_zero, (y,)), (add, (x, y)), (add, (z, y)), (add, (x, y))]
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "record_stream", track)
        ti.interop.launch_torch_batch(batch)
        x.add_(1)
        ti.interop.launch_torch_batch(batch)
    assert calls == [id(y), id(x), id(z)] * 2 and y.eq(6).all()
    read = ti.interop.defer_torch_cuda_read(x)
    with pytest.raises(RuntimeError, match="reserved"):
        ti.interop.launch_torch_batch([(add, (x, y)), (add, (z, x))])
    read.close()
    assert y.eq(6).all()
