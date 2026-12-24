"""Values needed by a future backward, independent of stream completion."""

import gc

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.lang import impl
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


def _view(a):
    try:
        return ti.interop.torch_cuda_view(a)
    except ValueError as exc:
        if "stream-ordered runtime storage" in str(exc):
            pytest.skip("requires CUDA stream-ordered allocations")
        raise


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_alias_preflight_retain_and_disjoint_reads():
    torch = _torch()

    @ti.kernel
    def add(x: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            out[i] = x[i] + 1

    with torch.cuda.stream(torch.cuda.Stream()):
        buf = torch.full((20,), 2.0, device="cuda")
        x = torch.ones(8, device="cuda", requires_grad=True)
        src, dst = buf[2:10], buf[10:18]
        alias = buf.detach()[9:17]
        with ti.interop.torch_cuda_saved_values() as saves:
            loss = (x * src).sum()
        assert (saves.saved_count, saves.snapshot_bytes) == (1, 0)
        torch.cuda.current_stream().synchronize()
        with pytest.raises(RuntimeError, match="saved for backward"):
            ti.interop.launch_torch_batch([(add, (src, dst)), (add, (dst, alias))])
        torch.testing.assert_close(dst, torch.full_like(dst, 2))
        with ti.interop.torch_cuda_pipeline() as pipe:
            pipe.launch_batch([(add, (src.detach(), dst))])
            with pytest.raises(RuntimeError, match="saved for backward"):
                with pipe.access(writes=(alias.view(torch.uint8),)):
                    pytest.fail("entered conflicting stage")
        torch.testing.assert_close(dst, torch.full_like(dst, 3))
        for keep in (True, False):
            with pytest.raises(RuntimeError, match="saved for backward"):
                ti.interop.launch_torch_batch([(add, (dst, alias))])
            with saves.consume():
                (grad,) = torch.autograd.grad(loss, x, retain_graph=keep)
            torch.testing.assert_close(grad, torch.full_like(x, 2))
        ti.interop.launch_torch_batch([(add, (dst, src))])
        torch.testing.assert_close(src, torch.full_like(src, 4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_native_ordinary_launch_repeated_and_host_writes():
    torch = _torch()

    @ti.kernel
    def copy(src: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
        for i in src:
            out[i] = src[i]

    a, b = ti.ndarray(ti.f32, 16), ti.ndarray(ti.f32, 16)
    t = _view(a)
    b.fill(2)
    for _ in range(3):
        copy(b, a)
    x = torch.ones_like(t, requires_grad=True)
    with ti.interop.torch_cuda_saved_values():
        loss = (x * t).sum()
    copy(a, b)
    for write in (
        lambda: copy(b, a),
        lambda: copy(b, _view(a)),
        lambda: ti.interop.launch_torch_batch([(copy, (b, a))]),
        lambda: a.fill(7),
        lambda: a.copy_from(b),
        lambda: a.from_numpy(np.zeros(16, dtype=np.float32)),
        lambda: a.__setitem__(3, 0),
    ):
        with pytest.raises(RuntimeError, match="saved for backward"):
            write()
    with ti.interop.from_dlpack(t) as managed:
        with pytest.raises(RuntimeError, match="saved for backward"):
            copy(b, managed)
    (grad,) = torch.autograd.grad(loss, x)
    torch.testing.assert_close(grad, torch.full_like(x, 2))
    a.fill(7)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_collective_keeps_graph_opaque_and_rejects_atomic():
    torch = _torch()

    @ti.kernel
    def shared(x: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
        ti.loop_config(block_dim=64)
        for i in range(64):
            v = x[i]
            ti.simt.block.sync()
            ti.atomic_add(out[i], v)

    target = torch.ones(64, device="cuda")
    out = torch.zeros_like(target)
    x = torch.ones_like(target, requires_grad=True)
    with ti.interop.torch_cuda_saved_values():
        loss = (x * target).sum()
    ti.interop.launch_torch_batch([(shared, (target, out))])
    torch.testing.assert_close(target, out)
    with pytest.raises(RuntimeError, match="saved for backward"):
        ti.interop.launch_torch_batch([(shared, (out, target))])
    compiled = next(iter(shared._primal.compiled_kernels.values()))
    assert impl.get_runtime().prog._kernel_resource_effects(compiled)["opaque"]
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], target)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_warp_vote_can_read_reserved_input_but_still_guards_conditional_write():
    torch = _torch()

    @ti.kernel
    def vote(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        ti.loop_config(block_dim=64)
        for i in range(64):
            hits = ti.simt.warp.any_nonzero(ti.u32(0xFFFFFFFF), ti.cast(src[i] > 0, ti.i32))
            if hits:
                ti.atomic_add(dst[i], 2.0)

    src = torch.zeros(64, device="cuda")
    src[0] = 1
    result = torch.zeros_like(src)
    read = ti.interop.defer_torch_cuda_read(src)
    try:
        ti.interop.launch_torch_batch([(vote, (src, result))])
        with pytest.raises(RuntimeError, match="deferred read"):
            ti.interop.launch_torch_batch([(vote, (result, src))])
        compiled = next(iter(vote._primal.compiled_kernels.values()))
        assert impl.get_runtime().prog._kernel_resource_effects(compiled)["opaque"]
        torch.testing.assert_close(result[:32], torch.full_like(result[:32], 2))
        torch.testing.assert_close(result[32:], torch.zeros_like(result[32:]))
        torch.testing.assert_close(src.sum(), src.new_tensor(1.0))
    finally:
        read.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_strided_save_explicit_snapshot_reverse_and_version():
    torch = _torch()

    @ti.kernel
    def fill(x: ti.types.ndarray(ti.f32, 1), v: ti.f32):
        for i in x:
            x[i] = v

    a = ti.ndarray(ti.f32, 16)
    t = _view(a)
    x = torch.ones_like(t[::2], requires_grad=True)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        pending = []
        for i in (2, 7):
            ti.interop.launch_torch_batch([(fill, (a, float(i)))])
            with ti.interop.torch_cuda_saved_values(snapshot=(a,)) as saves:
                loss = (x * t[::2]).sum()
            assert (saves.snapshot_count, saves.snapshot_bytes) == (1, 32)
            pending.append((loss, i))
        for loss, i in reversed(pending):
            torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.full_like(x, i))
        with ti.interop.torch_cuda_saved_values():
            last = (x * t[::2]).sum()
        with pytest.raises(RuntimeError, match="saved for backward"):
            ti.interop.launch_torch_batch([(fill, (t[14:], -1.0))])
        t.add_(2)
        with pytest.raises(RuntimeError, match="version"):
            torch.autograd.grad(last, x)
        del last
        gc.collect()
        ti.interop.launch_torch_batch([(fill, (a, 1.0))])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_multiple_graphs_discard_failure_and_fresh_output():
    torch = _torch()
    a = ti.ndarray(ti.f32, 16)
    t = _view(a)
    t.fill_(3)
    x = torch.ones_like(t, requires_grad=True)
    with pytest.raises(BufferError, match="compact"):
        with ti.interop.torch_cuda_saved_values(snapshot=(t[::2],)):
            pytest.fail("invalid selector")
    with pytest.raises(ValueError, match="later"):
        with ti.interop.torch_cuda_saved_values(snapshot=(t[8:],)) as saves:
            first = (x[:8] * t[:8]).sum()
            second = (x * t).sum()
            third = (x[:8] * t[:8]).sum()
            raise ValueError("later forward failed")
    assert (saves.saved_count, saves.snapshot_count, saves.snapshot_bytes) == (3, 1, 64)
    torch.autograd.grad(first, x)
    with pytest.raises(RuntimeError, match="saved for backward"):
        a.fill(4)
    del third
    gc.collect()
    a.fill(4)
    torch.testing.assert_close(torch.autograd.grad(second, x)[0], torch.full_like(x, 3))
    with ti.interop.torch_cuda_saved_values(), ti.interop.torch_cuda_pipeline() as pipe:
        y = pipe.apply(torch.sigmoid, x)
        with pytest.raises(RuntimeError, match="saved for backward"):
            with pipe.access(writes=(y.detach(),)):
                pytest.fail("sigmoid saved its output")
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], y * (1 - y))


def test_saved_interval_index_matches_open_ranges_during_out_of_order_release():
    from taichi_forge.lang._torch_saved import _Intervals

    class Owner:
        pass

    index = _Intervals()
    ranges = [(i % 17, i % 17 + i % 13 + 1) for i in range(256)]
    owners = [Owner() for _ in ranges]
    for i, (lo, hi) in enumerate(ranges):
        index.add(owners[i], lo, hi)
    for i in range(256):
        owners[(37 * i) % 256] = None
        assert len(index) == 255 - i
        for start in range(31):
            end = start + i % 4
            assert index.overlaps(start, end) == any(
                obj is not None and max(lo, start) < min(hi, end)
                for obj, (lo, hi) in zip(owners, ranges)
            )


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_staged_backward_waits_only_for_overwrite_even_on_late_error(monkeypatch):
    torch = _torch()

    @ti.kernel
    def shift(x: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            out[i] = x[i] + 1

    worker = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    a = ti.ndarray(ti.f32, 1024)
    t = _view(a)
    t.fill_(2)
    out = torch.empty_like(t)
    x = torch.ones_like(t, requires_grad=True)
    with torch.cuda.stream(worker), ti.interop.torch_cuda_access(a):
        with ti.interop.torch_cuda_saved_values() as saves:
            loss = (x * t).sum()
    waits = []
    wait = torch.cuda.Stream.wait_event

    def trace(stream, event):
        if stream.cuda_stream == default.cuda_stream:
            waits.append(event)
        return wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(RuntimeError, match="saved for backward"):
            pipe.launch_batch([(shift, (out, a))])
        with pytest.raises(ValueError, match="after backward"):
            with torch.cuda.stream(worker), saves.consume(pipeline=pipe):
                torch.cuda._sleep(2000000)
                (grad,) = torch.autograd.grad(loss, x)
                raise ValueError("after backward")
        waits.clear()
        pipe.launch_batch([(shift, (a, out))])
        assert not waits
        pipe.launch_batch([(shift, (out, a))])
        assert len(waits) == 1
    torch.testing.assert_close(grad, torch.full_like(t, 2))
    torch.testing.assert_close(out, torch.full_like(t, 3))
    torch.testing.assert_close(t, torch.full_like(t, 4))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_delayed_backward_outlives_all_python_owners():
    from taichi_forge._lib import core

    torch = _torch()
    worker = torch.cuda.Stream()
    a = ti.ndarray(ti.f32, 8192)
    t = _view(a)
    t.fill_(3)
    with torch.cuda.stream(worker), ti.interop.torch_cuda_access(a):
        x = torch.ones_like(t, requires_grad=True)
        with ti.interop.torch_cuda_saved_values() as saves:
            loss = (x * t).sum()
    del a, t
    gc.collect()
    before = core.query_int64("cuda_async_free_calls")
    with torch.cuda.stream(worker), saves.consume():
        torch.cuda._sleep(2000000)
        (grad,) = torch.autograd.grad(loss, x)
        assert core.query_int64("cuda_async_free_calls") == before
    assert core.query_int64("cuda_async_free_calls") == before + 1
    replacement = ti.ndarray(ti.f32, 8192)
    replacement.fill(-1)
    torch.testing.assert_close(grad, torch.full_like(grad, 3))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_unknown_effects_and_template_slots():
    torch = _torch()

    @ti.kernel
    def update(enabled: ti.template(), a: ti.types.ndarray(ti.f32, 1), b: ti.types.ndarray(ti.f32, 1)):
        for i in a:
            if ti.static(enabled):
                b[i] = a[i]

    @ti.kernel
    def opaque(a: ti.types.ndarray(ti.f32, 1), b: ti.types.ndarray(ti.f32, 1)):
        for i in a:
            ti.simt.block.sync()
            b[i] = a[i] + ti.random()

    t = torch.ones(256, device="cuda")
    x = torch.ones_like(t, requires_grad=True)
    out = torch.empty_like(t)
    with ti.interop.torch_cuda_saved_values():
        loss = (x * t).sum()
    with ti.interop.torch_cuda_pipeline() as pipe:
        pipe.launch_batch([(update, (True, t, out))])
        with pytest.raises(RuntimeError, match="saved for backward"):
            pipe.launch_batch([(update, (True, out, t))])
        with pytest.raises(RuntimeError, match="saved for backward"):
            pipe.launch_batch([(opaque, (t, out))])
    torch.testing.assert_close(out, t)
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], t)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_declared_graph_write_or_snapshot():
    torch = _torch()

    @ti.kernel
    def overwrite(a: ti.types.ndarray(ti.f32, 1)):
        for i in a:
            a[i] = 7

    builder = ti.graph.GraphBuilder()
    builder.dispatch(overwrite, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "a", ti.f32, ndim=1))
    graph = builder.compile()
    a = ti.ndarray(ti.f32, 64)
    t = _view(a)
    x = torch.ones_like(t, requires_grad=True)
    # A declared write guards entry even before Graph's own preflight.
    for copy in (False, True):
        t.fill_(2)
        with ti.interop.torch_cuda_saved_values(snapshot=(a,) if copy else ()) as saves:
            loss = (x * t).sum()
        with ti.interop.torch_cuda_pipeline() as pipe:
            if copy:
                with pipe.access(writes=(a,)):
                    graph.run({"a": a})
            else:
                with pytest.raises(RuntimeError, match="saved for backward"):
                    with pipe.access(writes=(a,)):
                        pytest.fail("conflicting graph write admitted")
        torch.testing.assert_close(t, torch.full_like(t, 7 if copy else 2))
        assert saves.snapshot_bytes == (t.nbytes if copy else 0)
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.full_like(x, 2))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_backward_adds_late_cotangent_to_one_handoff(monkeypatch):
    torch = _torch()
    worker = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    saved = torch.full((512,), 2.0, device="cuda")
    x = torch.ones_like(saved, requires_grad=True)
    with torch.cuda.stream(worker), ti.interop.torch_cuda_access(saved, x):
        with ti.interop.torch_cuda_saved_values() as saves:
            out = x * saved
    late = ti.ndarray(ti.f32, 512)
    cotangent = _view(late)
    late.fill(4)
    with pytest.raises(TypeError, match="sequence"):
        with saves.consume(reads=late):
            pytest.fail("bare ndarray must not be iterated")
    with pytest.raises(TypeError, match="sequence"):
        with saves.consume(reads=cotangent):
            pytest.fail("bare tensor must not be iterated")
    with pytest.raises(TypeError, match="Torch tensors"):
        with saves.consume(reads=(torch.ones(1),)):
            pytest.fail("CPU read must not be staged")

    waits = []
    wait = torch.cuda.Stream.wait_stream

    def trace(stream, source):
        waits.append((stream.cuda_stream, source.cuda_stream))
        return wait(stream, source)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", trace)
    with pytest.raises(ValueError, match="after grad"):
        with torch.cuda.stream(worker), saves.consume(reads=(late,)) as result:
            assert result is None
            torch.cuda._sleep(2000000)
            (grad,) = torch.autograd.grad(out, x, grad_outputs=cotangent)
            with pytest.raises(RuntimeError, match="saved for backward"):
                late.fill(0)
            raise ValueError("after grad")
    assert waits == [
        (worker.cuda_stream, default.cuda_stream),
        (default.cuda_stream, worker.cuda_stream),
    ]
    late.fill(0)
    torch.testing.assert_close(grad, torch.full_like(x, 8))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_pipeline_orders_late_reads_on_both_sides():
    torch = _torch()
    worker, producer = torch.cuda.Stream(), torch.cuda.Stream()
    weight = torch.ones(1024, device="cuda", requires_grad=True)
    features = torch.full_like(weight, 3)
    late = torch.zeros_like(weight)
    with torch.cuda.stream(worker), ti.interop.torch_cuda_access(features, weight):
        with ti.interop.torch_cuda_saved_values() as saves:
            prediction = features * weight
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(producer), pipe.access(writes=(late,)):
            torch.cuda._sleep(2000000)
            late.fill_(4)
        with torch.cuda.stream(worker), saves.consume(reads=(late,), pipeline=pipe):
            torch.cuda._sleep(2000000)
            (grad,) = torch.autograd.grad(prediction, weight, grad_outputs=late)
        with torch.cuda.stream(producer), pipe.access(writes=(late,)):
            late.zero_()
    torch.testing.assert_close(grad, torch.full_like(weight, 12))
    torch.testing.assert_close(late, torch.zeros_like(late))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_joint_backward_keeps_each_save_until_one_return_edge(monkeypatch):
    torch = _torch()

    @ti.kernel
    def clear(dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = 0

    worker = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    left = torch.full((1024,), 2.0, device="cuda")
    right = torch.full_like(left, 5)
    w = torch.ones_like(left, requires_grad=True)
    with ti.interop.from_dlpack(right) as imported:
        with torch.cuda.stream(worker), ti.interop.torch_cuda_access(left, imported, w) as (_, values, _):
            with ti.interop.torch_cuda_saved_values() as first:
                a = w * left
            with ti.interop.torch_cuda_saved_values() as second:
                b = w * values
            result = a + b

    late = torch.full_like(left, 3)
    for invalid in (second, (left,), [first, None]):
        with pytest.raises(TypeError, match="also"), first.consume(also=invalid):
            pytest.fail("invalid save group entered")
    waits = []
    wait = torch.cuda.Stream.wait_stream

    def trace(stream, other):
        waits.append((stream.cuda_stream, other.cuda_stream))
        return wait(stream, other)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", trace)
    for keep in (True, False):
        waits.clear()
        with pytest.raises(LookupError, match="after grad"):
            with torch.cuda.stream(worker), first.consume(also=(second, first, second), reads=(late,)) as value:
                assert value is None
                torch.cuda._sleep(1000000)
                (grad,) = torch.autograd.grad(result, w, grad_outputs=late, retain_graph=keep)
                # After the last unpack, both packs and the late input still
                # need protection until the worker has returned its dependency.
                for target in (left, right, late):
                    with pytest.raises(RuntimeError, match="saved for backward"):
                        ti.interop.launch_torch_batch([(clear, (target,))])
                raise LookupError("after grad")
        assert waits == [(worker.cuda_stream, default.cuda_stream), (default.cuda_stream, worker.cuda_stream)]
        if keep:
            for target in (left, right):
                with pytest.raises(RuntimeError, match="saved for backward"):
                    ti.interop.launch_torch_batch([(clear, (target,))])
    ti.interop.launch_torch_batch([(clear, (v,)) for v in (left, right, late)])
    torch.testing.assert_close(grad, torch.full_like(w, 21))
    assert first.snapshot_bytes == second.snapshot_bytes == 0


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_joint_stage_waits_for_other_branch_and_preserves_snapshot_policy(monkeypatch):
    torch = _torch()

    @ti.kernel
    def erase(dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = -9

    default = torch.cuda.default_stream()
    worker = torch.cuda.Stream()
    saved = ti.ndarray(ti.f32, 2048)
    other = _view(saved)
    other.fill_(5)
    left = torch.full_like(other, 2)
    w = torch.ones_like(other, requires_grad=True)
    with torch.cuda.stream(worker), ti.interop.torch_cuda_access(left, saved, w):
        with ti.interop.torch_cuda_saved_values(snapshot=(left,)) as first:
            a = w * left
        with ti.interop.torch_cuda_saved_values() as second:
            b = w * other
        loss = (a + b).sum()
    assert first.snapshot_bytes == left.nbytes and second.snapshot_bytes == 0
    waits = []
    wait = torch.cuda.Stream.wait_event

    def trace(stream, event):
        if stream.cuda_stream == default.cuda_stream:
            waits.append(event)
        return wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace)
    with ti.interop.torch_cuda_pipeline() as pipe:
        pipe.launch_batch([(erase, (left,))])
        with pytest.raises(ValueError, match="late error"):
            with torch.cuda.stream(worker), first.consume(also=[second], pipeline=pipe):
                torch.cuda._sleep(2000000)
                (grad,) = torch.autograd.grad(loss, w)
                raise ValueError("late error")
        waits.clear()
        pipe.launch_batch([(erase, (left,))])
        assert not waits
        pipe.launch_batch([(erase, (saved,))])
        assert len(waits) == 1
    torch.testing.assert_close(grad, torch.full_like(other, 7))
    torch.testing.assert_close(other, torch.full_like(other, -9))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_joint_consume_does_not_release_or_extend_unrelated_tapes():
    torch = _torch()
    w = torch.ones(32, device="cuda", requires_grad=True)
    storage = torch.full_like(w, 2)

    def forward(value):
        with ti.interop.torch_cuda_saved_values() as saves:
            return (value * w).sum(), saves

    loss, one = forward(storage)
    aux, two = forward(storage)
    later, third = forward(storage)
    with one.consume(also=(two,)):
        (grad,) = torch.autograd.grad(loss + aux, w)
    torch.testing.assert_close(grad, torch.full_like(w, 4))
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(RuntimeError, match="saved for backward"), pipe.access(writes=(storage,)):
            pytest.fail("unconsumed branch lost its guard")
    with third.consume(also=(one, two)):
        torch.testing.assert_close(torch.autograd.grad(later, w)[0], storage)
    with ti.interop.torch_cuda_pipeline() as pipe, pipe.access(writes=(storage,)):
        storage.zero_()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_group_collects_optional_protected_branches_without_outer_hooks(monkeypatch):
    torch = _torch()
    assert ti.interop.capabilities()["providers"]["torch_cuda"]["saved_group"]

    @ti.kernel
    def overwrite(dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = -9

    default = torch.cuda.default_stream()
    worker = torch.cuda.Stream()
    w = torch.ones(2048, device="cuda", requires_grad=True)
    a, b, c, late = [torch.full_like(w, v) for v in (2, 5, 3, 4)]

    def branch(buf, early=False):
        with ti.interop.torch_cuda_saved_values(snapshot=(buf,) if early else ()):
            return w * buf

    with torch.cuda.stream(worker), ti.interop.torch_cuda_access(a, b, c, w):
        with ti.interop.torch_cuda_saved_group() as group:
            unrelated = w.square()
            result = branch(a, early=True) + branch(b) + branch(c)
    assert (group.saved_count, group.snapshot_count, group.snapshot_bytes) == (3, 1, a.nbytes)
    waits = []
    wait = torch.cuda.Stream.wait_event

    def trace(stream, event):
        if stream.cuda_stream == default.cuda_stream:
            waits.append(event)
        return wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", trace)
    with ti.interop.torch_cuda_pipeline() as pipe:
        pipe.launch_batch([(overwrite, (a,))])
        for keep in (True, False):
            with pytest.raises(LookupError, match="after grad"):
                with torch.cuda.stream(worker), group.consume(pipeline=pipe, reads=(late,)):
                    torch.cuda._sleep(2000000)
                    (grad,) = torch.autograd.grad(result, w, grad_outputs=late, retain_graph=keep)
                    raise LookupError("after grad")
            if keep:
                with pytest.raises(RuntimeError, match="saved for backward"):
                    pipe.launch_batch([(overwrite, (c,))])
        waits.clear()
        pipe.launch_batch([(overwrite, (a,))])
        assert not waits
        pipe.launch_batch([(overwrite, (c,))])
        assert len(waits) == 1
    torch.testing.assert_close(grad, torch.full_like(w, 40))
    torch.testing.assert_close(unrelated, torch.ones_like(w))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_groups_track_pack_lifetime_and_unwind_after_partial_forward():
    torch = _torch()
    w = torch.ones(32, device="cuda", requires_grad=True)
    a, b, c = [torch.full_like(w, v) for v in (2, 5, 3)]
    with ti.interop.torch_cuda_saved_values() as local:
        before = w * a
        with ti.interop.torch_cuda_saved_group() as outer:
            with pytest.raises(ValueError, match="partial"):
                with ti.interop.torch_cuda_saved_group() as inner:
                    partial = w * b
                    raise ValueError("partial")
            after = w * c
    assert (local.saved_count, outer.saved_count, inner.saved_count) == (3, 2, 1)
    with outer.consume(also=(inner,)):
        (grad,) = torch.autograd.grad(partial + after, w, grad_outputs=torch.ones_like(w))
        with pytest.raises(RuntimeError, match="saved for backward"):
            with ti.interop.torch_cuda_pipeline() as pipe, pipe.access(writes=(b,)):
                pytest.fail("unguarded final unpack")
    torch.testing.assert_close(grad, torch.full_like(w, 8))
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pipe.access(writes=(b, c)):
            b.zero_()
            c.zero_()
        with pytest.raises(RuntimeError, match="saved for backward"), pipe.access(writes=(a,)):
            pytest.fail("unrelated earlier save lost")
    with local.consume():
        (earlier,) = torch.autograd.grad(before.sum(), w)
    torch.testing.assert_close(earlier, a)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_group_rejects_empty_wrong_stream_and_noncompact_stage():
    torch = _torch()
    w = torch.ones(8, device="cuda", requires_grad=True)
    storage = torch.full((16,), 2.0, device="cuda")
    with ti.interop.torch_cuda_saved_group() as empty:
        unguarded = w * storage[::2]
    with pytest.raises(RuntimeError, match="No CUDA saves"), empty.consume():
        pytest.fail("group cannot discover unprotected values")
    worker = torch.cuda.Stream()
    worker.wait_stream(torch.cuda.default_stream())
    with ti.interop.torch_cuda_saved_group() as group:
        with ti.interop.torch_cuda_saved_values() as local:
            with torch.cuda.stream(worker), pytest.raises(RuntimeError, match="same device and CUDA stream"):
                w * storage[::2]
            y = w * storage[::2]
    assert group.saved_count == 1 and group.snapshot_bytes == 0
    with torch.cuda.stream(worker), pytest.raises(RuntimeError, match="collecting thread"), local.consume(also=(group,)):
        pytest.fail("cross-stream consume")
    with ti.interop.torch_cuda_pipeline() as pipe:
        with pytest.raises(BufferError, match="compact"), group.consume(pipeline=pipe):
            pytest.fail("noncompact stage")
    with group.consume():
        torch.testing.assert_close(torch.autograd.grad(y.sum(), w)[0], unguarded)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_hook_cannot_redirect_a_custom_workspace_alias():
    torch = _torch()

    class Product(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            ctx.workspace = x.detach()
            return x * x

        @staticmethod
        def backward(ctx, dy):
            (saved,) = ctx.saved_tensors
            return dy * (saved + ctx.workspace)

    @ti.kernel
    def overwrite(dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = 9

    with torch.cuda.stream(torch.cuda.Stream()):
        for mode in ("borrow", "clone", "hook_only"):
            x = torch.full((8,), 2.0, device="cuda", requires_grad=True)
            snapshot = (x,) if mode == "hook_only" else ()
            with ti.interop.torch_cuda_saved_group(protect=True, snapshot=snapshot) as saves:
                operand = x.clone() if mode == "clone" else x
                loss = Product.apply(operand).sum()
            assert saves.saved_count == 1
            assert saves.snapshot_bytes == (x.nbytes if snapshot else 0)
            write = [(overwrite, (x.detach(),))]
            if mode != "borrow":
                ti.interop.launch_torch_batch(write)
            for retain in (True, False):
                if mode != "hook_only":
                    with pytest.raises(RuntimeError, match="saved for backward"):
                        ti.interop.launch_torch_batch([(overwrite, (operand.detach(),))])
                with saves.consume():
                    (grad,) = torch.autograd.grad(loss, x, retain_graph=retain)
                # Deliberate misuse: the hook restores 2, the workspace still reads 9.
                expected = 11 if mode == "hook_only" else 4
                torch.testing.assert_close(grad, torch.full_like(x, expected))
            ti.interop.launch_torch_batch(write)
            torch.testing.assert_close(x, torch.full_like(x, 9))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_deferred_owner_version_survives_foreign_save_and_repeated_backward():
    torch = _torch()
    bank = torch.arange(96, device="cuda", dtype=torch.float32).reshape(6, 16)
    w = torch.ones(3, 3, device="cuda", requires_grad=True)
    worker = torch.cuda.Stream()
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe, torch.cuda.stream(worker):
        (pending,) = pipe.defer_call(lambda x: torch.from_dlpack(x[1:, 2::2]), bank, rebind_aliases=True)
        with pipe.access(reads=(pending, w)) as (source, weight):
            with ti.interop.torch_cuda_saved_group(protect=True) as saves:
                foreign = torch.from_dlpack(source[1:4, 1::2])
                loss = (weight * foreign).sum()
        assert pending.closed and saves.snapshot_bytes == 0
        with saves.consume(pipeline=pipe):
            (actual,) = torch.autograd.grad(loss, w, retain_graph=True)
        torch.testing.assert_close(actual, bank[2:5, 4::4])
        version = foreign._version
        bank.add_(7)
        assert version == foreign._version
        with pytest.raises(RuntimeError, match="version"), saves.consume(pipeline=pipe):
            torch.autograd.grad(loss, w)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_foreign_save_releases_unused_rows_and_snapshot_severs_both_versions():
    torch = _torch()

    @ti.kernel
    def fill(x: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            x[i] = 13.0

    for copy in (False, True):
        src = torch.full((64,), 3.0, device="cuda")
        w = torch.ones(32, device="cuda", requires_grad=True)
        read = ti.interop.defer_torch_cuda_read(src)
        with ti.interop.torch_cuda_saved_values(snapshot=(src,) if copy else ()) as saves:
            with ti.interop.torch_cuda_access(reads=(read,)) as (x,):
                alias = torch.from_dlpack(x[32:])
                loss = (w * alias).sum()
        assert read.closed and saves.snapshot_bytes == (128 if copy else 0)
        ti.interop.launch_torch_batch([(fill, (src[:32],))])
        if copy:
            src.fill_(5)
            alias.fill_(9)
        else:
            with pytest.raises(RuntimeError, match="saved for backward"):
                ti.interop.launch_torch_batch([(fill, (src[32:],))])
        with saves.consume():
            (grad,) = torch.autograd.grad(loss, w)
        torch.testing.assert_close(grad, torch.full_like(grad, 3))
        ti.interop.launch_torch_batch([(fill, (src,))])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_nested_foreign_saves_watch_each_owner_and_unwind_after_failure():
    torch = _torch()
    for which in range(3):
        src = torch.full((64,), 2.0, device="cuda")
        inner = torch.from_dlpack(src[16:])
        final = torch.from_dlpack(inner[16:])
        w = torch.ones_like(final, requires_grad=True)
        with ti.interop.torch_cuda_saved_group(protect=True) as saves:
            with pytest.raises(LookupError), ti.interop.torch_cuda_access(reads=(src,)):
                with ti.interop.torch_cuda_access(reads=(inner,)):
                    loss = (w * final).sum()
                    raise LookupError("after save")
        (src, inner, final)[which].add_(1)
        with pytest.raises(RuntimeError, match="version"), saves.consume():
            torch.autograd.grad(loss, w)
        # A subsequent unrelated scope must not inherit either input.
        with ti.interop.torch_cuda_saved_values() as fresh:
            ok = (w * final).sum()
        src.add_(1)
        with fresh.consume():
            (grad,) = torch.autograd.grad(ok, w)
        torch.testing.assert_close(grad, final)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_worker_read_owner_is_watched_only_by_its_own_saves():
    torch = _torch()
    stream = torch.cuda.Stream()
    src = torch.full((64,), 2.0, device="cuda")
    w = torch.ones_like(src, requires_grad=True)
    groups = []

    def module(x, scale):
        with ti.interop.torch_cuda_saved_group(protect=True) as group:
            groups.append(group)
            return (torch.from_dlpack(x) * scale).sum()

    with ti.interop.torch_cuda_workers() as workers:
        loss = workers.apply(stream, module, src, w)
    src.add_(1)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), pytest.raises(RuntimeError, match="version"), groups[0].consume():
        torch.autograd.grad(loss, w)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_many_declared_reads_keep_enclosing_and_duplicate_owners():
    torch = _torch()
    x = torch.arange(256, device="cuda", dtype=torch.float32)
    rows = x.split(8)
    weight = torch.ones_like(rows[0], requires_grad=True)
    for index in (0, 1, 2):
        broad = torch.from_dlpack(x)
        small = torch.from_dlpack(rows[-2])
        same = torch.from_dlpack(rows[-2])
        detached = torch.from_dlpack(rows[-2])
        separate = torch.ones_like(weight)
        inputs = (small, *reversed(rows), broad, same, separate)
        with ti.interop.torch_cuda_access(reads=inputs), ti.interop.torch_cuda_saved_values() as saves:
            first = (weight * separate).sum()
            last = (weight * detached).sum()
        (broad, small, same)[index].add_(1)
        with saves.consume():
            (ok,) = torch.autograd.grad(first, weight)
        torch.testing.assert_close(ok, separate)
        with pytest.raises(RuntimeError, match="version"), saves.consume():
            torch.autograd.grad(last, weight)
