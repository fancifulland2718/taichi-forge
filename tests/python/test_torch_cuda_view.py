"""Torch aliases of ordinary Forge CUDA arrays, including after owner retirement."""

import gc
from threading import Thread
import weakref

import pytest

import taichi_forge as ti
from taichi_forge._lib import core
from taichi_forge.lang import impl
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


def _view(array):
    try:
        return ti.interop.torch_cuda_view(array)
    except ValueError as exc:
        if "stream-ordered runtime storage" in str(exc):
            pytest.skip("requires CUDA stream-ordered allocations")
        raise


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_view_reuses_native_storage_and_tracks_element_shape():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["forge_ndarray_export"]
    for dtype, expected in (
        (ti.f16, torch.float16), (ti.f32, torch.float32), (ti.f64, torch.float64),
        (ti.i8, torch.int8), (ti.i16, torch.int16), (ti.i32, torch.int32),
        (ti.i64, torch.int64), (ti.u8, torch.uint8),
    ):
        a = ti.ndarray(dtype, (2, 3))
        t = _view(a)
        assert t.dtype == expected and t.shape == (2, 3)
        assert t.data_ptr() == impl.get_runtime().prog.get_ndarray_data_ptr_as_int(a.arr)
        assert not t.untyped_storage().resizable()
        t.fill_(7)
        assert (a.to_numpy() == 7).all()
    for dtype, shape in ((ti.math.vec3, (5, 3)), (ti.types.matrix(2, 3, ti.f32), (5, 2, 3))):
        a = ti.ndarray(dtype, 5)
        t = _view(a)
        assert t.is_contiguous() and tuple(t.shape) == shape
        t.copy_(torch.arange(t.numel(), device="cuda", dtype=t.dtype).view(shape))
        torch.testing.assert_close(torch.from_numpy(a.to_numpy()), t.cpu())


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_view_alias_outlives_owner_reset_and_replacement():
    torch = _torch()
    a = ti.ndarray(ti.i32, 64)
    x = _view(a)
    other = _view(a)
    x.copy_(torch.arange(64, device="cuda", dtype=x.dtype))
    assert x.data_ptr() == other.data_ptr()
    alias = other[8:32].detach()
    address = x.data_ptr()
    ref = weakref.ref(a)
    del a, x, other
    gc.collect()
    assert ref() is None
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    replacement = ti.ndarray(ti.i32, 64)
    y = _view(replacement)
    assert y.data_ptr() != address
    y.fill_(-1)
    torch.testing.assert_close(alias, torch.arange(8, 32, device="cuda", dtype=y.dtype))
    alias.add_(9)
    torch.testing.assert_close(y, torch.full_like(y, -1))
    last = [alias]
    del alias
    thread = Thread(target=last.clear)
    thread.start()
    thread.join()
    assert not last


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_view_pipeline_joins_native_and_torch_aliases_on_failure(monkeypatch):
    torch = _torch()

    @ti.kernel
    def fill(x: ti.types.ndarray(ti.f32, 1), val: ti.f32):
        for i in x:
            x[i] = val + i

    @ti.kernel
    def copy(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            y[i] = x[i]

    a = ti.ndarray(ti.f32, 32)
    first, second = _view(a), _view(a)
    b = ti.ndarray(ti.f32, 32)
    result = _view(b)
    worker = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    waits = []
    wait = torch.cuda.Stream.wait_event

    def trace(stream, event):
        waits.append(stream.cuda_stream)
        return wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace)
    with ti.interop.torch_cuda_pipeline() as pipe:
        pipe.launch_batch([(fill, (a, 2.0))])
        with pytest.raises(LookupError, match="partial"):
            with torch.cuda.stream(worker), pipe.access(reads=(first[:16],), writes=(second[16:],)):
                torch.cuda._sleep(1000000)
                second[16:].copy_(first[:16].softmax(dim=0))
                raise LookupError("partial")
        waits.clear()
        pipe.launch_batch([(copy, (a, b)), (fill, (a, -10.0))])
        assert waits == [default.cuda_stream]
    left = torch.arange(2, 18, device="cuda", dtype=torch.float32)
    torch.testing.assert_close(result, torch.cat((left, left.softmax(0))))
    torch.testing.assert_close(first, torch.arange(-10, 22, device="cuda", dtype=torch.float32))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_last_foreign_alias_cannot_free_before_pipeline_return():
    torch = _torch()
    worker = torch.cuda.Stream()
    a = ti.ndarray(ti.i32, 8192)
    alias = _view(a)[4:].detach()
    alias.fill_(71)
    out = torch.empty_like(alias)
    ti.sync()
    del a
    gc.collect()
    ref = weakref.ref(alias)
    before = core.query_int64("cuda_async_free_calls")
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(worker), pipe.access(reads=(alias,), writes=(out,)):
            torch.cuda._sleep(3000000)
            out.copy_(alias)
        del alias
        assert ref() is None
        assert core.query_int64("cuda_async_free_calls") == before
    assert core.query_int64("cuda_async_free_calls") == before + 1
    torch.testing.assert_close(out, torch.full_like(out, 71))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_view_refuses_grad_stale_capture_and_unqualified_storage():
    torch = _torch()
    with pytest.raises(TypeError, match="dense Forge"):
        ti.interop.torch_cuda_view(torch.empty(8, device="cuda"))
    with pytest.raises(TypeError, match="gradients"):
        ti.interop.torch_cuda_view(ti.ndarray(ti.f32, 8, needs_grad=True))
    with pytest.raises(TypeError, match="scalar type"):
        ti.interop.torch_cuda_view(ti.ndarray(ti.u32, 8))
    stale = ti.ndarray(ti.f32, 8)
    with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=torch.cuda.Stream()):
        with pytest.raises(RuntimeError, match="capture"):
            ti.interop.torch_cuda_view(stale)
        torch.empty(8, device="cuda").fill_(1)
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset"):
        ti.interop.torch_cuda_view(stale)


@test_utils.test(arch=ti.cpu)
def test_cuda_view_refuses_cpu_program():
    pytest.importorskip("torch")
    with pytest.raises(RuntimeError, match="CUDA"):
        ti.interop.torch_cuda_view(ti.ndarray(ti.f32, 8))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_scoped_conversion_follows_the_current_owner_and_keeps_old_aliases():
    torch = _torch()
    worker = torch.cuda.Stream()

    @ti.kernel
    def fill(x: ti.types.ndarray(ti.f32, 1), val: ti.f32):
        for i in x:
            x[i] = val

    original = ti.ndarray(ti.f32, 128)
    saved = _view(original)
    scratch = torch.empty_like(saved)
    fill(original, 3.0)
    with torch.cuda.stream(worker), ti.interop.torch_cuda_access(original, scratch) as (src, dst):
        assert src.data_ptr() == saved.data_ptr() and dst is scratch
        dst.copy_(src)
    del original, src
    for val in (5.0, 9.0):
        source = ti.ndarray(ti.f32, 128)
        result = ti.ndarray(ti.f32, 128)
        with ti.interop.torch_cuda_pipeline() as pipe:
            pipe.launch_batch([(fill, (source, val))])
            with torch.cuda.stream(worker):
                squared = pipe.apply(torch.square, source)
                with pipe.access(reads=(squared, scratch), writes=(result,)) as (a, b, out):
                    torch.add(a, b, out=out)
            pipe.launch_batch([(fill, (source, -1.0))])
        torch.testing.assert_close(_view(result), torch.full_like(saved, val * val + 3))
        torch.testing.assert_close(saved, torch.full_like(saved, 3))
    with ti.interop.torch_cuda_access(scratch) as unchanged:
        assert unchanged is None
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pipe.access(reads=(scratch,)) as unchanged:
            assert unchanged is None
        for kwargs in ({"reads": source}, {"writes": result}):
            with pytest.raises(TypeError, match="sequence"), pipe.access(**kwargs):
                pytest.fail("a single ndarray must not be iterated as a sequence")
        assert source.host_accessor is None and result.host_accessor is None
        with pytest.raises(TypeError, match="gradients"), pipe.access(
            reads=(source,), writes=(ti.ndarray(ti.f32, 16, needs_grad=True),)
        ):
            pytest.fail("invalid second argument must prevent entry")


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_forge_spectral_update_between_two_external_transforms():
    torch = _torch()

    @ti.kernel
    def attenuate(z: ti.types.ndarray(ti.math.vec2, 2)):
        for i, j in z:
            if j > 0:
                z[i, j] *= 0.25

    # The zero-frequency column is the row mean. A real FFT represents
    # the other frequencies with pairs of contiguous floats.
    shape = (16, 32)
    source = ti.ndarray(ti.f32, shape)
    spectrum = ti.ndarray(ti.math.vec2, (16, 17))
    output = ti.ndarray(ti.f32, shape)
    alias = _view(source)
    signal = torch.arange(512, dtype=alias.dtype, device=alias.device).view(shape)
    alias.copy_(signal)
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(first), pipe.access(reads=(source,), writes=(spectrum,)) as (x, packed):
            torch.fft.rfft2(x, out=torch.view_as_complex(packed))
        pipe.launch_batch([(attenuate, (spectrum,))])
        with torch.cuda.stream(second), pipe.access(reads=(spectrum,), writes=(output,)) as (packed, y):
            torch.fft.irfft2(torch.view_as_complex(packed), s=shape, out=y)
    expected = signal * 0.25 + signal.mean(dim=1, keepdim=True) * 0.75
    torch.testing.assert_close(_view(output), expected, atol=1e-4, rtol=1e-5)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_repeated_exports_share_torch_versions_but_not_tensor_metadata():
    torch = _torch()
    a = ti.ndarray(ti.f32, 8)
    with torch.inference_mode():
        first = _view(a)
        first.fill_(2)
    saved = _view(a)
    first.set_(torch.zeros(3, device="cuda"))
    assert _view(a).shape == (8,)
    assert saved.data_ptr() == _view(a).data_ptr() != first.data_ptr()
    assert not saved.is_inference()

    u = torch.ones_like(saved, requires_grad=True)
    loss = (u * saved).sum()
    with torch.cuda.stream(torch.cuda.Stream()), ti.interop.torch_cuda_access(a) as (other,):
        other[4:].fill_(7)
    with pytest.raises(RuntimeError, match="version"):
        torch.autograd.grad(loss, u)
    torch.testing.assert_close(saved, torch.tensor([2.0] * 4 + [7.0] * 4, device="cuda"))

    # A new owner has its own counter. A live alias still keeps the old bytes.
    replacement = ti.ndarray(ti.f32, 8)
    loss = (u * saved).sum()
    _view(replacement).fill_(42)
    grad, = torch.autograd.grad(loss, u)
    torch.testing.assert_close(grad, saved)
