"""Public Torch CUDA borrowing: ordinary submission, never capture or autograd."""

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


def _wait_counts():
    stats = impl.get_runtime().prog._runtime_statistics_snapshot()["synchronization"]
    return stats["program_syncs"], stats["completion_waits"]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_torch_batch_rebinds_dense_arguments_and_releases_first_storage(monkeypatch):
    torch = _torch()

    @ti.kernel
    def add(x: ti.types.ndarray(ti.math.vec2, 1), scale: ti.template(), y: ti.types.ndarray(ti.f32, 1), b: ti.f32):
        for i in x:
            y[i] = scale * x[i][0] + b

    @ti.kernel
    def copy(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
        for i in y:
            y[i] = x[i]

    stream = torch.cuda.Stream()
    scratch = ti.ndarray(ti.f32, 64)
    waits = []
    wait_stream = torch.cuda.Stream.wait_stream

    def trace(dst, src):
        waits.append((dst.cuda_stream, src.cuda_stream))
        return wait_stream(dst, src)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", trace)
    with torch.cuda.stream(stream):
        for n, scale in [(64, 2), (31, 2), (31, 3)]:
            x = torch.arange(2 * n + 2, device="cuda", dtype=torch.float32)[2:].view(n, 2)
            y = torch.empty(n, device="cuda")
            for b in (1.0, 3.0):
                def commands():
                    x.add_(1)
                    yield add, (x, scale, scratch, b)
                    yield copy, (scratch, y)

                waits.clear()
                ti.interop.launch_torch_batch(commands())
                assert waits == [(0, stream.cuda_stream), (stream.cuda_stream, 0)]
                torch.testing.assert_close(y, scale * x[:, 0] + b)
            ref = weakref.ref(x)
            del x
            gc.collect()
            assert ref() is None


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_torch_shape_cache_rebinds_all_slots_and_guards_hits():
    torch = _torch()
    if not ti.interop.capabilities()["providers"]["torch_cuda"]["cached_array_shapes"]:
        pytest.skip("requires native Torch CUDA layout support")

    @ti.kernel
    def assign(
        src: ti.types.ndarray(ti.math.vec2, 1),
        axis: ti.template(),
        factor: ti.f32,
        dst: ti.types.ndarray(ti.f32, 2),
        bias: ti.i32,
    ):
        for i, j in dst:
            dst[i, j] = factor * src[i * dst.shape[1] + j][axis] + bias + src.shape[0]

    launch = ti.interop.launch_torch_batch
    with torch.cuda.stream(torch.cuda.Stream()):
        def call(rows, cols, n, axis, scale):
            src = torch.arange(n * 2 + 2, device="cuda", dtype=torch.float32)[2:].view(n, 2)
            out = torch.empty((rows, cols), device="cuda")
            launch([(assign, (src, axis, scale, out, scale + 1))])
            expected = scale * src[: rows * cols, axis] + (scale + 1) + n
            torch.testing.assert_close(out, expected.view_as(out))
            return src, out

        src, out = call(4, 8, 32, 0, 2)
        cached = assign._primal._torch_batch_layout.borrowed
        assert cached.hits == 0
        ref = weakref.ref(src)
        del src, out
        gc.collect()
        assert ref() is None
        call(4, 8, 32, 0, 3)
        assert cached.hits == 1
        call(8, 4, 32, 0, 2)
        call(8, 4, 36, 0, 2)
        src, out = call(8, 4, 36, 1, 4)
        assert cached.hits == 1
        old = out.clone()
        with pytest.raises(TypeError, match="scalar"):
            launch([(assign, (src, 1, 2.0, out, "bad"))])
        torch.testing.assert_close(out, old)
        w = torch.ones_like(out, requires_grad=True)
        with ti.interop.torch_cuda_saved_values() as saved:
            loss = (out * w).sum()
        with pytest.raises(RuntimeError, match="saved for backward"):
            launch([(assign, (src, 1, 3.0, torch.from_dlpack(out), 7))])
        with saved.consume():
            (grad,) = torch.autograd.grad(loss, w)
        torch.testing.assert_close(grad, old)
        launch([(assign, (src, 1, 3.0, out, 7))])
        torch.testing.assert_close(out, 3 * src[:32, 1].view_as(out) + 43)
        assert cached.hits == 3
        # The older specialization is still usable with new pointers.
        call(8, 4, 36, 0, 3)
        call(8, 4, 36, 1, 5)
        assert cached.hits == 5
        # A third extent evicts the least recently used signature.
        call(4, 8, 36, 1, 6)
        call(8, 4, 36, 0, 7)
        assert cached.hits == 5
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    call(4, 8, 32, 0, 5)
    current = assign._primal._torch_batch_layout.borrowed
    assert current is not cached and current.hits == 0


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_torch_batch_strict_validation_precedes_submission():
    torch = _torch()

    @ti.kernel
    def fill(x: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            x[i] = 5

    @ti.kernel
    def result() -> ti.i32:
        return 7

    out = torch.zeros(8, device="cuda")
    for bad, error in (
        (out[::2], BufferError),
        (out.double(), ValueError),
        (out.view(2, 4), ValueError),
        (out.cpu(), ValueError),
        (out.detach().requires_grad_(), ValueError),
    ):
        with pytest.raises(error):
            ti.interop.launch_torch_batch([(fill, (out,)), (fill, (bad,))])
    with pytest.raises(TypeError, match="void"):
        ti.interop.launch_torch_batch([(result, ())])
    torch.testing.assert_close(out, torch.zeros_like(out))
    with torch.no_grad():
        ti.interop.launch_torch_batch([(fill, (out.requires_grad_(),))])
    torch.testing.assert_close(out, torch.full_like(out, 5))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_torch_batch_allocator_reuse_and_stream_switch():
    torch = _torch()

    @ti.kernel
    def take(x: ti.types.ndarray(ti.i32, 1), y: ti.types.ndarray(ti.i32, 1), j: ti.i32):
        y[j] = x[0]

    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    out = torch.zeros(512, dtype=torch.int32, device="cuda")
    ti.interop.launch_torch_batch([(take, (out, out, 0))])
    ti.sync()
    before = _wait_counts()
    baseline = torch.cuda.memory_allocated()
    for i in range(len(out)):
        with torch.cuda.stream(streams[i % 2]):
            x = torch.full((8192,), i, dtype=out.dtype, device="cuda")
            ti.interop.launch_torch_batch([(take, (x, out, i))])
            del x
            torch.empty(8192, dtype=out.dtype, device="cuda").fill_(-1)
    assert _wait_counts() == before
    torch.testing.assert_close(out, torch.arange(len(out), device="cuda", dtype=out.dtype))
    assert torch.cuda.memory_allocated() == baseline


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_forge_torch_forge_delayed_partial_write_and_failure():
    torch = _torch()

    @ti.kernel
    def publish(x: ti.types.ndarray(ti.f32, 1), base: ti.f32):
        for i in x:
            x[i] = base + i

    @ti.kernel
    def consume(x: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            out[i] = 2 * x[i]

    storage = torch.empty(32, device="cuda")
    left, right = storage[:16], storage[16:]
    view = ti.interop.from_dlpack(storage)
    result = torch.empty_like(storage)
    destination = ti.interop.from_dlpack(result)
    publish(view, 0.0)
    consume(view, destination)
    stream = torch.cuda.Stream()
    before = _wait_counts()
    for fail in (False, True):
        publish(view, 1.0)
        try:
            with torch.cuda.stream(stream), ti.interop.torch_cuda_access(left, right):
                torch.cuda._sleep(500000)
                right.copy_(torch.softmax(left, dim=0))
                if fail:
                    raise LookupError("after external enqueue")
        except LookupError:
            assert fail
        consume(view, destination)
        publish(view, -100.0)
        assert _wait_counts() == before
        values = torch.arange(1, 17, dtype=storage.dtype, device="cuda")
        torch.testing.assert_close(result, 2 * torch.cat((values, values.softmax(dim=0))))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_torch_batch_rejects_stale_ndarray_after_reset():
    torch = _torch()

    @ti.kernel
    def store(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
        y[0] = x[0]

    a = torch.ones(1, device="cuda")
    old = ti.ndarray(ti.f32, 1)
    ti.interop.launch_torch_batch([(store, (a, old))])
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset"):
        ti.interop.launch_torch_batch([(store, (a, old))])
    out = torch.zeros_like(a)
    ti.interop.launch_torch_batch([(store, (a, out))])
    torch.testing.assert_close(a, out)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_torch_batch_rejects_capture_and_returns_stream_after_partial_failure(monkeypatch):
    torch = _torch()

    @ti.kernel
    def increment(x: ti.types.ndarray(ti.i32, 1)):
        for i in x:
            x[i] += 1

    x = torch.zeros(32, device="cuda", dtype=torch.int32)
    command = (increment, (x,))
    ti.interop.launch_torch_batch([command])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.default_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
            with pytest.raises(RuntimeError, match="capture"):
                ti.interop.launch_torch_batch([command])
            x.add_(10)

        prog_type = type(impl.get_runtime().prog)
        original = prog_type.compile_and_launch_kernel
        count = 0

        def fail_second(*args):
            nonlocal count
            count += 1
            if count == 2:
                raise LookupError("second submission")
            return original(*args)

        monkeypatch.setattr(prog_type, "compile_and_launch_kernel", fail_second)
        with pytest.raises(LookupError, match="second submission"):
            ti.interop.launch_torch_batch([command, command])
        torch.testing.assert_close(x, torch.full_like(x, 2))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_torch_batch_saved_values_survive_reverse_consumption():
    torch = _torch()

    @ti.kernel
    def square(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = src[i] * src[i]

    @ti.kernel
    def adjoint(src: ti.types.ndarray(ti.f32, 1), grad: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
        for i in out:
            out[i] = 2 * src[i] * grad[i]

    class Square(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            packed = x.contiguous()
            out = torch.empty_like(packed)
            ti.interop.launch_torch_batch([(square, (packed, out))])
            ctx.save_for_backward(packed)
            return out

        @staticmethod
        def backward(ctx, grad):
            (saved,) = ctx.saved_tensors
            out = torch.empty_like(saved)
            ti.interop.launch_torch_batch([(adjoint, (saved, grad.contiguous(), out))])
            return out

    with torch.cuda.stream(torch.cuda.Stream()):
        losses = []
        for offset in (0, 7):
            x = (torch.arange(512, device="cuda", dtype=torch.float32) + offset)[::2].requires_grad_()
            losses.append((Square.apply(x).sum(), x))
        for loss, x in reversed(losses):
            (actual,) = torch.autograd.grad(loss, x)
            torch.testing.assert_close(loss, x.square().sum())
            torch.testing.assert_close(actual, 2 * x)


@test_utils.test(arch=ti.cpu)
def test_torch_cuda_borrow_requires_cuda_backend():
    pytest.importorskip("torch")
    caps = ti.interop.capabilities()["providers"]["torch_cuda"]
    assert not caps["cuda_backend"]
    assert not caps["copy_fallback"]
    assert not caps["cuda_graph_capture"]
    with pytest.raises(RuntimeError, match="arch=ti.cuda"):
        with ti.interop.torch_cuda_access():
            pytest.fail("entered the borrowed scope on CPU")


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_torch_cuda_access_reenters_forge_before_delayed_read(monkeypatch):
    torch = _torch()

    @ti.kernel
    def bump(data: ti.types.ndarray(ti.i32, 1)):
        for i in data:
            data[i] += 1

    data = torch.zeros(64, dtype=torch.int32, device="cuda")
    command = (bump, (data,))
    ti.interop.launch_torch_batch([command])
    stream = torch.cuda.Stream()
    waits = []
    original = torch.cuda.Stream.wait_stream

    def trace(dst, src):
        waits.append((dst.cuda_stream, src.cuda_stream))
        return original(dst, src)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", trace)
    before = _wait_counts()
    with torch.cuda.stream(stream), ti.interop.torch_cuda_access(data):
        data.mul_(2)
        ti.interop.launch_torch_batch([command])
        torch.cuda._sleep(500000)
        snapshot = data.clone()
        snapshot.record_stream(torch.cuda.default_stream())
    ti.interop.launch_torch_batch([command])
    assert _wait_counts() == before
    assert waits == [(stream.cuda_stream, 0), (0, stream.cuda_stream)] * 2
    torch.testing.assert_close(snapshot, torch.full_like(data, 3))
    torch.testing.assert_close(data, torch.full_like(data, 4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_torch_batch_reads_saved_constant_and_writes_disjoint_sibling():
    torch = _torch()

    @ti.kernel
    def add_one(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in src:
            dst[i] = src[i] + 1

    with torch.cuda.stream(torch.cuda.Stream()):
        storage = torch.arange(24, device="cuda", dtype=torch.float32)
        saved, output = storage[4:12], storage[12:20]
        expected = saved.clone()
        x = torch.ones_like(saved, requires_grad=True)
        # Multiplication needs the constant even though only x needs gradients.
        loss = (x * saved).sum()
        for retain in (True, False):
            ti.interop.launch_torch_batch([(add_one, (saved.detach(), output))])
            grad, = torch.autograd.grad(loss, x, retain_graph=retain)
            torch.testing.assert_close(output, expected + 1)
            torch.testing.assert_close(grad, expected)
        # The last backward read is now ordered before this write.
        ti.interop.launch_torch_batch([(add_one, (output, saved))])
        torch.testing.assert_close(saved, expected + 2)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_torch_batch_protects_storage_on_a_different_allocation_stream():
    torch = _torch()

    @ti.kernel
    def copy_edges(src: ti.types.ndarray(ti.i32, 1), dst: ti.types.ndarray(ti.i32, 1)):
        dst[0] = src[0]
        dst[1] = src[8191]

    owner, caller = torch.cuda.Stream(), torch.cuda.Stream()
    default = torch.cuda.default_stream()
    with torch.cuda.stream(owner):
        src = torch.full((8192,), 42, device="cuda", dtype=torch.int32)
        spare = torch.empty_like(src)
    out = torch.empty(2, device="cuda", dtype=src.dtype)
    default.wait_stream(owner)
    ti.interop.launch_torch_batch([(copy_edges, (src, out))])
    default.synchronize()  # Exclude first compilation and setup from the probe.
    del spare
    with torch.cuda.stream(owner):
        src.fill_(73)
    ptr, ref = src.data_ptr(), weakref.ref(src)
    caller.wait_stream(owner)
    with torch.cuda.stream(default):
        torch.cuda._sleep(10000000)
        before_read = default.record_event()
    with torch.cuda.stream(caller):
        ti.interop.launch_torch_batch([(copy_edges, (src, out))])
    del src
    assert ref() is None
    # Only caller has the return dependency. The allocation stream can
    # immediately request the same size. Avoid depending on scheduler timing.
    with torch.cuda.stream(owner):
        replacement = torch.full((8192,), -1, device="cuda", dtype=out.dtype)
    owner.synchronize()  # Check actual reuse only after the replacement write has run.
    if not before_read.query():
        assert replacement.data_ptr() != ptr
    caller.synchronize()
    torch.testing.assert_close(out, torch.full_like(out, 73))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_string_template_dispatch_rebinds_and_keeps_strict_checks():
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["string_templates"]

    @ti.kernel
    def project(x: ti.types.ndarray(ti.f32, 1), mode: ti.template(), out: ti.types.ndarray(ti.f32, 1), bias: ti.f32):
        for i in x:
            if ti.static(mode == "square"):
                out[i] = x[i] * x[i] + bias
            else:
                out[i] = x[i] + bias

    class Label(str):
        pass

    launch = ti.interop.launch_torch_batch
    with torch.cuda.stream(torch.cuda.Stream()):
        for n, label in ((31, "square"), (64, "linear"), (64, "square"), (31, "linear")):
            data = torch.arange(n * 2, device="cuda", dtype=torch.float32)
            x = data[::2]
            out = torch.full_like(x, -1)
            cmd = (project, (x, label, out, 2.0))
            with pytest.raises(BufferError, match="compact"):
                launch([cmd])
            assert out.eq(-1).all()
            with ti.interop.torch_cuda_pipeline() as pipe:
                assert pipe.launch_batch([cmd], pack_inputs=True) == x.nbytes
            expected = (x.square() if label == "square" else x) + 2
            torch.testing.assert_close(out, expected)
        compact = x.contiguous()
        token = ti.interop.defer_torch_cuda_read(compact)
        valid = (project, (token, "square", out, 1.0))
        for bad in (Label("square"), ["square"], ("linear",), compact, object()):
            with pytest.raises(TypeError, match="template"):
                launch([valid, (project, (compact, bad, out, 0.0))])
            assert not token.closed
            torch.testing.assert_close(out, expected)
        with pytest.raises(TypeError, match="scalar"):
            launch([(project, (compact, "linear", out, "1"))])
        w = torch.ones_like(out, requires_grad=True)
        with ti.interop.torch_cuda_saved_values() as saves:
            loss = (w * out).sum()
        with pytest.raises(RuntimeError, match="saved for backward"):
            launch([valid])
        with saves.consume():
            (dw,) = torch.autograd.grad(loss, w)
        torch.testing.assert_close(dw, expected)
        launch([valid])
        assert token.closed
        torch.testing.assert_close(out, compact.square() + 1)
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    launch([(project, (compact, "linear", out, 5.0))])
    torch.testing.assert_close(out, compact + 5)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_mixed_shapes_follow_current_storage_and_protections(monkeypatch):
    torch = _torch()
    if not ti.interop.capabilities()["providers"]["torch_cuda"]["cached_mixed_shapes"]:
        pytest.skip("requires mixed CUDA layout support")

    @ti.kernel
    def project(
        src: ti.types.ndarray(ti.math.vec2, 1), axis: ti.template(), dst: ti.types.ndarray(ti.f32, 1), bias: ti.f32
    ):
        for i in dst:
            dst[i] = src[i][axis] + bias + src.shape[0]

    launch = ti.interop.launch_torch_batch
    with torch.cuda.stream(torch.cuda.Stream()):
        def invoke(n, axis, bias):
            x = torch.arange(2 * n + 2, device="cuda", dtype=torch.float32)[2:].view(n, 2)
            out = ti.ndarray(ti.f32, n)
            launch([(project, (x, axis, out, bias))])
            view = ti.interop.torch_cuda_view(out)
            torch.testing.assert_close(view, x[:, axis] + bias + n)
            return x, out, view

        old_x, old_out, old_view = invoke(32, 0, 2.0)
        old = old_view.clone()
        layout = project._primal._torch_batch_layout
        assert layout.borrowed.hits == 0
        invoke(64, 1, 3.0)
        x, out, view = invoke(32, 0, 4.0)
        assert layout.borrowed.hits == 1
        torch.testing.assert_close(old_view, old)
        w = torch.ones_like(view, requires_grad=True)
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            with group.workspace(view):
                loss = w.square().sum()
        with pytest.raises(RuntimeError, match="saved for backward"):
            launch([(project, (x, 0, old_out, -1.0)), (project, (x, 0, out, -2.0))])
        torch.testing.assert_close(old_view, old)
        with group.consume():
            torch.autograd.grad(loss, w)
        launch([(project, (old_x, 0, out, 7.0))])
        torch.testing.assert_close(view, old + 5)
        # Compatibility with an extension that only batches Torch slots.
        monkeypatch.setattr(layout, "bind_mixed", None)
        launch([(project, (old_x, 0, out, 8.0))])
        torch.testing.assert_close(view, old + 6)
        ref = weakref.ref(x)
        del x
        gc.collect()
        assert ref() is None
    ti.reset()
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset"):
        launch([(project, (old_x, 0, out, 9.0))])
    invoke(32, 0, 9.0)
    assert project._primal._torch_batch_layout is not layout


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_mixed_shape_hit_still_requires_native_generation():
    torch = _torch()
    if not ti.interop.capabilities()["providers"]["torch_cuda"]["cached_mixed_shapes"]:
        pytest.skip("requires mixed CUDA layout support")

    @ti.kernel
    def add(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] += src[i]

    src = torch.ones(16, device="cuda")
    dst = ti.ndarray(ti.f32, 16)
    dst.fill(3)
    launch = ti.interop.launch_torch_batch
    launch([(add, (src, dst))])
    primal = add._primal
    compiled = primal.compiled_kernels[primal.ensure_compiled(src, dst)]
    prog = impl.get_runtime().prog
    layout = primal._torch_batch_layout.borrowed
    context = layout.bind_mixed(compiled, [(src.data_ptr(), src.nbytes, src.shape), dst.arr])
    assert layout.hits == 1
    identity = prog._debug_ndarray_resource_identity(dst.arr)
    context._debug_set_ndarray_resource_handle(
        [1], identity["domain"], identity["kind"], identity["index"], identity["generation"] + 1
    )
    with pytest.raises(RuntimeError, match="stale or retired Ndarray"):
        prog.compile_and_launch_kernel(prog.config(), prog.get_device_caps(), compiled, context)
    launch([(add, (src, dst))])
    torch.testing.assert_close(ti.interop.torch_cuda_view(dst), torch.full_like(src, 5))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_mixed_shape_cache_preserves_pipeline_ranges_and_pack_policy():
    torch = _torch()
    if not ti.interop.capabilities()["providers"]["torch_cuda"]["cached_mixed_shapes"]:
        pytest.skip("requires mixed CUDA layout support")

    @ti.kernel
    def copy(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = src[i]

    slot = ti.ndarray(ti.f32, 128)
    other = ti.ndarray(ti.f32, 128)
    x = torch.zeros(256, device="cuda")
    y = torch.empty(128, device="cuda")
    worker = torch.cuda.Stream()
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        for value in (2.0, 7.0, -3.0):
            with torch.cuda.stream(worker), pipe.access(writes=(x,)):
                torch.cuda._sleep(200000)
                x.fill_(value)
            src = x[1::2]
            read = ti.interop.defer_torch_cuda_read(src, allow_strided=True)
            with pytest.raises(BufferError, match="compact"):
                pipe.launch_batch([(copy, (read, slot))])
            assert not read.closed
            assert pipe.launch_batch([(copy, (read, slot))], pack_inputs=True) == src.nbytes
            assert read.closed
            pipe.launch_batch([(copy, (slot, other)), (copy, (other, y))])
            with torch.cuda.stream(worker), pipe.access(reads=(y,)):
                torch.testing.assert_close(y, torch.full_like(y, value))
        assert copy._primal._torch_batch_layout.borrowed.hits >= 6


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("phase", ["prepare", "handoff"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_batch_rechecks_new_reservations_before_first_command(monkeypatch, native, phase):
    torch = _torch()

    @ti.kernel
    def copy(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = src[i]

    launch = ti.interop.launch_torch_batch
    worker = torch.cuda.Stream()
    x = torch.ones(16, device="cuda")
    y = ti.ndarray(ti.f32, 16) if native else torch.empty_like(x)
    prefix, tail = torch.full_like(x, 4), torch.empty_like(x)
    launch([(copy, (x, y))])
    visible = ti.interop.torch_cuda_view(y) if native else y
    x.fill_(3)
    worker.wait_stream(torch.cuda.default_stream())
    loans = []
    record = torch.Tensor.record_stream
    wait = torch.cuda.Stream.wait_stream

    def register(value, stream):
        record(value, stream)
        if value is tail:
            loans.append(ti.interop.defer_torch_cuda_read(visible))

    def handoff(stream, source):
        wait(stream, source)
        if source == worker:
            loans.append(ti.interop.defer_torch_cuda_read(visible))

    with torch.cuda.stream(worker):
        src = ti.interop.defer_torch_cuda_read(x)
        commands = [(ti.interop.torch_cuda_zero, (prefix,)), (copy, (src, y)), (copy, (x, tail))]
        with monkeypatch.context() as patch:
            if phase == "prepare":
                patch.setattr(torch.Tensor, "record_stream", register)
            else:
                patch.setattr(torch.cuda.Stream, "wait_stream", handoff)
            with pytest.raises(RuntimeError, match="reserved"):
                launch(commands)
        assert not src.closed and len(loans) == 1 and prefix.eq(4).all() and visible.eq(1).all()
        loans.pop().close()
        launch(commands)
        assert src.closed and not prefix.count_nonzero() and visible.eq(3).all() and tail.eq(3).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_handoff_new_save_replaces_unrelated_loan_without_growing_count(monkeypatch):
    torch = _torch()

    @ti.kernel
    def add(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] += src[i]

    worker = torch.cuda.Stream()
    x = torch.ones(16, device="cuda")
    y = torch.full_like(x, 3)
    w = torch.ones_like(x, requires_grad=True)
    earlier = ti.interop.defer_torch_cuda_read(x)
    wait = torch.cuda.Stream.wait_stream
    retained = []
    worker.wait_stream(torch.cuda.default_stream())

    def save(stream, source):
        if source == worker:
            earlier.close()
            retained.append((w * y).sum())
        wait(stream, source)

    with torch.cuda.stream(worker):
        launch = ti.interop.launch_torch_batch
        with ti.interop.torch_cuda_saved_group(protect=True) as group, monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_stream", save)
            with pytest.raises(RuntimeError, match="reserved"):
                launch([(add, (x, y))])
        assert earlier.closed and group.saved_count == 1
        with group.consume():
            (grad,) = torch.autograd.grad(retained.pop(), w)
        assert grad.eq(3).all()
        launch([(add, (x, y))])
        assert y.eq(4).all()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_native_specialization_rechecks_rank_dtype_and_live_storage():
    torch = _torch()

    @ti.kernel
    def shift(src: ti.types.ndarray(), dst: ti.types.ndarray()):
        for i in ti.grouped(src):
            dst[i] = src[i] + 1

    launch = ti.interop.launch_torch_batch
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for i, (dtype, shape) in enumerate(
        [(ti.f32, (16,)), (ti.f32, (32,)), (ti.f32, (4, 4)), (ti.i32, (4, 4)), (ti.f32, (16,))]
    ):
        with torch.cuda.stream(streams[i % 2]):
            src = ti.ndarray(dtype, shape)
            dst = ti.ndarray(dtype, shape)
            src.fill(i)
            launch([(shift, (src, dst))])
            view = ti.interop.torch_cuda_view(dst)
            assert view.eq(i + 1).all()
            with ti.interop.torch_cuda_access(reads=(view,)):
                with pytest.raises(RuntimeError, match="reserved"):
                    launch([(shift, (src, dst))])
            out = torch.empty_like(view)
            launch([(shift, (dst, out))])
            assert out.eq(i + 2).all()
            src._graph_runtime_affine_exemplar = True
            with pytest.raises(TypeError, match="dense Forge"):
                launch([(shift, (src, dst))])
            src._graph_runtime_affine_exemplar = False
            old = weakref.ref(src)
            del src
            gc.collect()
            assert old() is None


@pytest.mark.parametrize("block_output", [False, True])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_pipeline_rechecks_original_slots_before_explicit_pack(monkeypatch, block_output):
    torch = _torch()

    @ti.kernel
    def copy(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = src[i]

    worker = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    x = torch.arange(32, device="cuda", dtype=torch.float32)[::2]
    y = torch.empty_like(x)
    wait = torch.cuda.Stream.wait_event
    loans = []

    def reserve(stream, event):
        wait(stream, event)
        if stream == default:
            loans.append(ti.interop.defer_torch_cuda_read(y if block_output else x, allow_strided=True))

    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        with torch.cuda.stream(worker), pipe.access(writes=(y,)):
            y.fill_(-1)
        src = ti.interop.defer_torch_cuda_read(x, allow_strided=True)
        commands = [(copy, (src, y))]
        with pytest.raises(BufferError, match="compact"):
            pipe.launch_batch(commands)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.Stream, "wait_event", reserve)
            if block_output:
                with pytest.raises(RuntimeError, match="reserved"):
                    pipe.launch_batch(commands, pack_inputs=True)
            else:
                assert pipe.launch_batch(commands, pack_inputs=True) == x.nbytes
        assert len(loans) == 1
        loans.pop().close()
        if block_output:
            assert not src.closed
            with pipe.access(reads=(y,)):
                assert y.eq(-1).all()
            assert pipe.launch_batch(commands, pack_inputs=True) == x.nbytes
        assert src.closed
    torch.testing.assert_close(y, x)
