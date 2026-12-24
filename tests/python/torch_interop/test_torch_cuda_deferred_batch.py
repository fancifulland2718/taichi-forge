"""Reservations follow the original storage through the final CUDA read stage."""

import pytest

import taichi_forge as ti
from taichi_forge.lang import impl
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


@ti.kernel
def _combine(a: ti.types.ndarray(ti.f32, 1), b: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
    for i in out:
        out[i] = a[i] + b[i]


@ti.kernel
def _fill(a: ti.types.ndarray(ti.f32, 1), value: ti.f32):
    for i in a:
        a[i] = value


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_batch_preflight_whole_batch_and_repeated_bindings():
    torch = _torch()
    caps = ti.interop.capabilities()["providers"]["torch_cuda"]
    assert caps["deferred_batch_read"] and caps["strided_deferred_read"]
    batch = ti.interop.launch_torch_batch
    source = torch.full((64,), 2.0, device="cuda")
    out = torch.zeros_like(source)
    other = torch.empty_like(out)
    pending = ti.interop.defer_torch_cuda_read(source)
    first = (_combine, (pending, pending, out))
    with pytest.raises(BufferError, match="read-only"):
        batch([first, (_fill, (pending, -1.0))])
    with pytest.raises(RuntimeError, match="deferred"):
        batch([first, (_fill, (torch.from_dlpack(source[-1:]), -1.0))])
    assert not pending.closed and not out.count_nonzero()
    assert batch([first, (_combine, (out, pending, other))]) is None
    assert pending.closed
    with pytest.raises(RuntimeError, match="closed"):
        batch([first])
    batch([(_fill, (source, -1.0))])
    torch.testing.assert_close(other, torch.full_like(out, 6))
    # A zero-length argument still needs proof even on a layout cache hit.
    empty = ti.interop.defer_torch_cuda_read(source[:0])
    with pytest.raises(BufferError, match="read-only"):
        batch([(_fill, (empty, 7.0))])
    empty.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_strided_publication_two_last_readers_and_reuse():
    torch = _torch()
    worker = torch.cuda.Stream()
    storage = torch.zeros(128, device="cuda")
    view = storage[1::2]
    out = torch.empty_like(view)
    with pytest.raises(TypeError, match="bool"):
        ti.interop.defer_torch_cuda_read(view, allow_strided=1)
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with torch.cuda.stream(worker), pipe.access(writes=(view,)):
            torch.cuda._sleep(2000000)
            view.fill_(3)
        first = ti.interop.defer_torch_cuda_read(view, allow_strided=True)
        last = ti.interop.defer_torch_cuda_read(view, allow_strided=True)
        cmd = (_combine, (first, first, out))
        with pytest.raises(BufferError, match="compact"):
            pipe.launch_batch([cmd])
        with pytest.raises(BufferError, match="read-only"):
            pipe.launch_batch([(_fill, (first, 7.0))], pack_inputs=True)
        assert not first.closed
        for alias in (storage[-1:], storage[2:3]):
            with pytest.raises(RuntimeError, match="deferred"):
                pipe.launch_batch([(_fill, (alias, -1.0))])
        assert pipe.launch_batch([cmd], pack_inputs=True) == view.nbytes
        assert first.closed and not last.closed
        with pytest.raises(RuntimeError, match="deferred"):
            pipe.launch_batch([(_fill, (storage, -1.0))])
        with torch.cuda.stream(worker):
            square = pipe.apply(torch.square, last)
        assert last.closed
        pipe.launch_batch([(_fill, (storage, -1.0))])
    torch.testing.assert_close(out, torch.full_like(out, 6))
    torch.testing.assert_close(square, torch.full_like(out, 9))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_broadcast_version_and_import_replacement():
    torch = _torch()
    x = torch.full((8,), 5.0, device="cuda")
    old = x.detach()
    out = torch.empty_like(x)
    with ti.interop.from_dlpack(x) as imported:
        x.set_(torch.zeros_like(x))
        pending = ti.interop.defer_torch_cuda_read(imported)
    unit = torch.ones(1, device="cuda")
    broadcast = unit.expand_as(x)
    stale = ti.interop.defer_torch_cuda_read(broadcast, allow_strided=True)
    unit.add_(1)
    with pytest.raises(RuntimeError, match="version"):
        ti.interop.launch_torch_batch([(_combine, (pending, stale, out))], pack_inputs=True)
    assert not pending.closed and not stale.closed
    stale.close()
    late = ti.interop.defer_torch_cuda_read(broadcast, allow_strided=True)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(BufferError, match="compact"):
            pipe.apply(torch.square, late)
        assert pipe.launch_batch([(_combine, (pending, late, out))], pack_inputs=True) == out.nbytes
    assert late.closed and pending.closed
    torch.testing.assert_close(out, old + 2)
    torch.testing.assert_close(x, torch.zeros_like(x))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_batch_partial_failure_orders_read_before_reuse(monkeypatch):
    torch = _torch()
    batch = ti.interop.launch_torch_batch
    source = torch.full((64,), 4.0, device="cuda")
    out = torch.empty_like(source)
    pending = ti.interop.defer_torch_cuda_read(source)
    late = ti.interop.defer_torch_cuda_read(source)
    prog_type = type(impl.get_runtime().prog)
    launch = prog_type.compile_and_launch_kernel
    calls = 0

    def fail_second(*args):
        nonlocal calls
        calls += 1
        with pytest.raises(RuntimeError, match="active"):
            late.close()
        if calls == 2:
            raise LookupError("second submission")
        with torch.cuda.stream(torch.cuda.default_stream()):
            torch.cuda._sleep(2000000)
        return launch(*args)

    monkeypatch.setattr(prog_type, "compile_and_launch_kernel", fail_second)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.default_stream())
    with torch.cuda.stream(stream):
        with pytest.raises(LookupError, match="second submission"):
            batch([(_combine, (pending, pending, out)), (_combine, (late, late, out))])
        assert pending.closed and late.closed
        source.zero_()
        torch.testing.assert_close(out, torch.full_like(out, 8))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_backward_strided_input_keeps_saved_protection():
    torch = _torch()
    source = torch.full((32,), 3.0, device="cuda")
    w = torch.ones_like(source, requires_grad=True)
    with ti.interop.torch_cuda_saved_values() as saves:
        result = source * w
    future = ti.interop.defer_torch_cuda_read(source)
    out = torch.empty_like(source)
    ti.interop.launch_torch_batch([(_combine, (future, source, out))])
    assert future.closed and not saves.snapshot_bytes
    with pytest.raises(RuntimeError, match="saved for backward"):
        ti.interop.launch_torch_batch([(_fill, (source, -1.0))])
    late = ti.interop.defer_torch_cuda_read(out[1:2].expand_as(source), allow_strided=True)
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with saves.consume(pipeline=pipe, reads=(late,)):
            (grad,) = torch.autograd.grad(result, w, grad_outputs=late.tensor)
        assert late.closed
        pipe.launch_batch([(_fill, (source, -1.0))])
    torch.testing.assert_close(grad, torch.full_like(w, 18))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_rechecks_all_inputs_after_compilation(monkeypatch):
    torch = _torch()
    a = torch.ones(64, device="cuda")
    b = torch.ones_like(a)
    out = torch.zeros_like(a)
    first = ti.interop.defer_torch_cuda_read(a)
    second = ti.interop.defer_torch_cuda_read(b)
    compile_kernel = _combine._primal.ensure_compiled

    def mutate_during_compile(*args):
        compiled = compile_kernel(*args)
        b.add_(1)
        return compiled

    monkeypatch.setattr(_combine._primal, "ensure_compiled", mutate_during_compile)
    with pytest.raises(RuntimeError, match="version"):
        ti.interop.launch_torch_batch([(_combine, (first, second, out))])
    assert not first.closed and not second.closed and not out.count_nonzero()
    second.close()
    ti.interop.launch_torch_batch([(_combine, (first, b, out))])
    assert first.closed
    torch.testing.assert_close(out, torch.full_like(out, 3))
