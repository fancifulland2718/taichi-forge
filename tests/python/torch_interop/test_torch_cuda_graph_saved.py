"""Graph replay and Torch saved-state lifetime use different clocks."""

import pytest

import taichi_forge as ti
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


def _arg(name):
    return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.f32, ndim=1)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_dlpack_write_uses_imported_alias_range_and_live_saves(monkeypatch):
    from taichi_forge._lib import core

    torch = _torch()

    @ti.kernel
    def copy(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in src:
            dst[i] = src[i] + 1

    data = torch.full((24,), 2.0, device="cuda")
    x = torch.ones_like(data[:8], requires_grad=True)
    producer = data[7:15]
    with (
        ti.interop.from_dlpack(data[:8]) as src,
        ti.interop.from_dlpack(data[8:16]) as dst,
        ti.interop.from_dlpack(producer) as overlap,
        ti.interop.from_dlpack(data[16:]) as independent,
    ):
        # Moving the producer wrapper cannot move its exported allocation.
        producer.set_(torch.empty_like(producer))
        with ti.interop.torch_cuda_saved_values():
            loss = (x * data[:8]).sum()
        with monkeypatch.context() as patch:
            patch.delattr(core._ExternalDenseStorage, "_cuda_dlpack_base")
            with pytest.raises(RuntimeError, match="Rebuild the Forge extension"):
                copy(src, dst)
        copy(src, dst)
        with pytest.raises(RuntimeError, match="saved for backward"):
            copy(independent, overlap)
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.full_like(x, 2))
        copy(independent, overlap)
        torch.testing.assert_close(data[7:15], torch.full_like(x, 3))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_graph_checks_each_replay_even_if_bound_before_save():
    torch = _torch()

    @ti.kernel
    def shift(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in src:
            dst[i] = src[i] + 5

    b = ti.graph.GraphBuilder()
    b.dispatch(shift, _arg("src"), _arg("dst"))
    g = b.compile()
    a, other = (ti.ndarray(ti.f32, 32) for _ in range(2))
    target = _view(a)
    other.fill(2)
    frame = {"src": other, "dst": a}
    bound = g.bind(frame)
    assert bound.fast_path_qualified
    g.submit(bound).wait()
    with ti.interop.torch_cuda_saved_values() as saves:
        x = torch.ones_like(target, requires_grad=True)
        loss = (x * target).sum()
    # Completion of the producer cannot retire the future read.
    for submit in (
        lambda: g.run(frame),
        lambda: g.run(bound),
        lambda: g.submit(bound),
        lambda: g.run(frame, trace=True),
        lambda: g.submit(frame, telemetry="summary"),
    ):
        with pytest.raises(RuntimeError, match="saved for backward"):
            submit()
    bound.update(src=a, dst=other)
    g.submit(bound).wait()
    torch.testing.assert_close(_view(other), torch.full_like(target, 12))
    bound.update(dst=a)
    with pytest.raises(RuntimeError, match="saved for backward"):
        g.run(bound)
    bound.update(src=other)
    for keep in (True, False):
        with saves.consume():
            (grad,) = torch.autograd.grad(loss, x, retain_graph=keep)
        torch.testing.assert_close(grad, torch.full_like(target, 7))
        if keep:
            with pytest.raises(RuntimeError, match="saved for backward"):
                g.submit(bound)
    g.submit(bound).wait()
    torch.testing.assert_close(target, torch.full_like(target, 17))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_graph_view_offsets_replacement_and_explicit_snapshot():
    torch = _torch()

    @ti.kernel
    def set_value(dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = 7

    builder = ti.graph.GraphBuilder()
    builder.dispatch(set_value, _arg("dst"))
    g = builder.compile()
    for managed in (False, True):
        a = ti.ndarray(ti.f32, 32)
        data = torch.empty(32, device="cuda") if managed else _view(a)
        data.fill_(2)
        x = torch.ones(8, device="cuda", requires_grad=True)

        def project(start):
            if managed:
                return ti.interop.from_dlpack(data[start : start + 8])
            return ti.experimental.ndarray_view(a, slices=slice(start, start + 8))

        overlap, adjacent = project(9), project(12)
        bound = g.bind({"dst": overlap})
        with ti.interop.torch_cuda_saved_values():
            loss = (x * data[4:12]).sum()
        with pytest.raises(RuntimeError, match="saved for backward"):
            g.submit(bound)
        bound.update(dst=adjacent)
        g.run(bound)
        torch.testing.assert_close(data[12:20], torch.full_like(x, 7))
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.full_like(x, 2))
        bound.update(dst=overlap)
        with ti.interop.torch_cuda_saved_values(snapshot=(data[4:12],)) as saves:
            loss = (x * data[4:12]).sum()
        assert saves.snapshot_bytes == 32
        g.submit(bound).wait()
        torch.testing.assert_close(data[9:17], torch.full_like(x, 7))
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.full_like(x, 2))
        if managed:
            overlap.close()
            adjacent.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_graph_pair_preflight_rejects_before_first_frame():
    torch = _torch()

    @ti.kernel
    def shift(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in src:
            dst[i] = src[i] + 1

    builder = ti.graph.GraphBuilder()
    tmp = builder.private_ndarray("scratch", ti.f32, 64)
    builder.dispatch(shift, _arg("src"), tmp)
    builder.dispatch(shift, tmp, _arg("dst"))
    g = builder.compile()
    frames = [{"src": ti.ndarray(ti.f32, 64), "dst": ti.ndarray(ti.f32, 64)} for _ in range(2)]
    for frame in frames:
        frame["src"].fill(3)
        frame["dst"].fill(1)
    with ti.interop.from_dlpack(torch.ones(64, device="cuda")) as imported:
        with pytest.raises(RuntimeError, match="volatile_dense_storage"):
            g.bind_batch((dict(frames[0], src=imported), frames[1]))
    batch = g.bind_batch(frames)
    first, second = (_view(frame["dst"]) for frame in frames)
    x = torch.ones_like(second, requires_grad=True)
    with ti.interop.torch_cuda_saved_values():
        loss = (x * second).sum()
    with pytest.raises(RuntimeError, match="saved for backward"):
        g.submit_batch(batch)
    torch.testing.assert_close(first, torch.ones_like(first))
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.ones_like(x))
    g.submit_batch(batch).wait()
    for result in (first, second):
        torch.testing.assert_close(result, torch.full_like(result, 5))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_graph_observation_and_atomic_write_have_distinct_lifetimes():
    torch = _torch()

    @ti.kernel
    def bump(dst: ti.types.ndarray(ti.f32, 0)):
        ti.atomic_add(dst[None], 1.0)

    arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=0)
    b = ti.graph.GraphBuilder()
    b.dispatch(bump, arg)
    b.observe(arg, name="after")
    g = b.compile()
    a = ti.ndarray(ti.f32, shape=())
    t = _view(a)
    a.fill(2)
    bound = g.bind({"dst": a})
    ticket = g.submit(bound)
    ticket.wait()
    x = torch.ones_like(t, requires_grad=True)
    with ti.interop.torch_cuda_saved_values():
        loss = x * t
    with pytest.raises(RuntimeError, match="saved for backward"):
        g.submit(bound)
    assert ticket.observations() == {"after": {"dst": 3.0}}
    with pytest.raises(RuntimeError, match="saved for backward"):
        g.run(bound)
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.full_like(t, 3))
    assert g.submit(bound).observations() == {"after": {"dst": 4.0}}


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_graph_nested_pack_write():
    torch = _torch()
    member = ti.types.argpack(values=ti.types.ndarray(ti.f32, 1))
    pack_type = ti.types.argpack(left=member)

    @ti.kernel
    def update(p: pack_type):
        for i in p.left.values:
            p.left.values[i] = 9

    builder = ti.graph.GraphBuilder()
    builder.dispatch(update, ti.graph.Arg(ti.graph.ArgKind.ARGPACK, "pack", pack_type))
    g = builder.compile()
    a = ti.ndarray(ti.f32, 32)
    a.fill(2)
    t = _view(a)
    x = torch.ones_like(t, requires_grad=True)
    frame = {"pack": pack_type(left=member(values=a))}
    with ti.interop.torch_cuda_saved_values():
        loss = (t * x).sum()
    with pytest.raises(RuntimeError, match="saved for backward"):
        g.run(frame)
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.full_like(x, 2))
    g.run(frame)
    torch.testing.assert_close(t, torch.full_like(t, 9))


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_saved_graph_waits_for_consume_return_edge_after_last_unpack():
    torch = _torch()

    @ti.kernel
    def publish(dst: ti.types.ndarray(ti.f32, 1)):
        for i in dst:
            dst[i] = 7

    builder = ti.graph.GraphBuilder()
    builder.dispatch(publish, _arg("dst"))
    graph = builder.compile()
    a = ti.ndarray(ti.f32, 8192)
    bound = graph.bind({"dst": a})
    graph.submit(bound).wait()
    a.fill(2)
    worker = torch.cuda.Stream()
    with torch.cuda.stream(worker), ti.interop.torch_cuda_access(a) as (target,):
        x = torch.ones_like(target, requires_grad=True)
        with ti.interop.torch_cuda_saved_values() as saves:
            loss = (x * target).sum()
    with pytest.raises(ValueError, match="after backward") as error:
        with torch.cuda.stream(worker), saves.consume():
            torch.cuda._sleep(2000000)
            (grad,) = torch.autograd.grad(loss, x)
            # Autograd released the pack, but the worker has yet to publish
            # the return edge. A reentrant submission could race its reads.
            with pytest.raises(RuntimeError, match="saved for backward"):
                graph.submit(bound)
            raise ValueError("after backward")
    graph.submit(bound).wait()
    torch.testing.assert_close(grad, torch.full_like(grad, 2))
    torch.testing.assert_close(target, torch.full_like(target, 7))
    assert error.value.args == ("after backward",)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_dlpack_replay_checks_close_rebind_and_saved_aliases():
    torch = _torch()

    @ti.kernel
    def shift(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in src:
            dst[i] = src[i] + 3

    builder = ti.graph.GraphBuilder()
    builder.dispatch(shift, _arg("src"), _arg("dst"))
    graph = builder.compile()
    data = torch.arange(24, dtype=torch.float32, device="cuda")
    original = data[:8].clone()
    with (
        ti.interop.from_dlpack(data[:8]) as src,
        ti.interop.from_dlpack(data[8:16]) as dst,
        ti.interop.from_dlpack(data[7:15]) as overlap,
        ti.interop.from_dlpack(data[8:16]) as replacement,
        ti.interop.from_dlpack(data[16:]) as independent,
    ):
        bound = graph.bind({"src": src, "dst": dst})
        assert bound.fast_path_qualified
        before = graph.binding_statistics()
        graph.submit(bound).wait()
        data[:8].add_(1)
        graph.run(bound)
        torch.testing.assert_close(data[8:16], original + 4)
        after = graph.binding_statistics()
        assert after["flattened_frame_builds"] == before["flattened_frame_builds"]
        assert after["version_fast_replays"] == before["version_fast_replays"] + 2

        x = torch.ones_like(original, requires_grad=True)
        with ti.interop.torch_cuda_saved_values():
            loss = (x * data[:8]).sum()
        ticket = graph.submit(bound)  # Read a live save, write the adjacent range.
        dst.close()
        with pytest.raises(RuntimeError, match="stale or retired"):
            graph.submit(bound)
        # Same physical address, different import. The old ticket still owns
        # its work and retiring one import cannot invalidate the other.
        bound.update(dst=replacement)
        assert bound.fast_path_qualified
        graph.submit(bound).wait()
        ticket.wait()
        bound.update(src=independent, dst=overlap)
        for keep in (True, False):
            with pytest.raises(RuntimeError, match="saved for backward"):
                graph.submit(bound)
            (grad,) = torch.autograd.grad(loss, x, retain_graph=keep)
            torch.testing.assert_close(grad, original + 1)
        graph.submit(bound).wait()
        torch.testing.assert_close(data[7:15], original + 19)
    graph.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_raw_dlpack_graph_releases_last_import_without_another_submission():
    import gc
    import weakref

    torch = _torch()

    @ti.kernel
    def increment(values: ti.types.ndarray(ti.f32, 1)):
        for i in values:
            values[i] += 1

    builder = ti.graph.GraphBuilder()
    builder.dispatch(increment, _arg("values"))
    graph = builder.compile()
    data = torch.zeros(64, device="cuda")
    view = ti.interop.from_dlpack(data)
    ref = weakref.ref(view)
    graph.submit({"values": view}).wait()
    del view
    gc.collect()
    assert ref() is None
    torch.testing.assert_close(data, torch.ones_like(data))
    graph.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_graph_collective_reader_proof_is_only_for_saved_values(monkeypatch):
    from weakref import WeakKeyDictionary

    from taichi_forge._lib import core
    from taichi_forge.lang import _torch_saved, impl

    torch = _torch()
    if not hasattr(core, "_torch_cuda_collective_write_slots"):
        pytest.skip("requires CUDA collective write analysis")

    @ti.kernel
    def add(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        ti.loop_config(block_dim=64)
        for i in range(64):
            value = src[i]
            ti.simt.block.sync()
            ti.atomic_add(dst[i], value)

    data = torch.full((64,), 2.0, device="cuda")
    other = torch.zeros_like(data)
    x = torch.ones_like(data, requires_grad=True)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(add, _arg("src"), _arg("dst"))
    graph = builder.compile()
    compiled = next(iter(add._primal.compiled_kernels.values()))
    prog = impl.get_runtime().prog
    assert prog._kernel_resource_effects(compiled)["opaque"]
    assert not _torch_saved.read_only(prog, compiled, 1)
    assert not _torch_saved.read_only(prog, compiled, ())
    with ti.interop.from_dlpack(data) as src, ti.interop.from_dlpack(other) as dst:
        bound = graph.bind({"src": src, "dst": dst})
        with ti.interop.torch_cuda_saved_values():
            loss = (x * data).sum()
        with monkeypatch.context() as patch:
            patch.setattr(core, "_torch_cuda_collective_write_slots", lambda *_: None)
            patch.setattr(_torch_saved, "_writes", WeakKeyDictionary())
            with pytest.raises(RuntimeError, match="saved for backward"):
                graph.run(bound)
        graph.run(bound)
        graph.submit(bound).wait()
        torch.testing.assert_close(other, torch.full_like(data, 4))
        # Neither a cached name nor a read-only argument proves disjointness.
        bound.update(dst=src)
        with pytest.raises(RuntimeError, match="saved for backward"):
            graph.run(bound)
        bound.update(src=dst)
        with pytest.raises(RuntimeError, match="saved for backward"):
            graph.run(bound)
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.full_like(data, 2))
        graph.run(bound)
        torch.testing.assert_close(data, torch.full_like(data, 6))
        bound.update(src=src, dst=dst)
        with ti.interop.torch_cuda_access(writes=(data,)), pytest.raises(RuntimeError, match="active external write"):
            graph.run(bound)
        assert prog._kernel_resource_effects(compiled)["opaque"]
        graph.close()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_graph_collective_reader_rejects_write_in_another_dispatch_or_slot():
    torch = _torch()

    @ti.kernel
    def add(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        ti.loop_config(block_dim=64)
        for i in range(64):
            value = src[i]
            ti.simt.block.sync()
            dst[i] += value

    data = torch.full((64,), 2.0, device="cuda")
    other = torch.zeros_like(data)
    x = torch.ones_like(data, requires_grad=True)
    with ti.interop.from_dlpack(data) as src, ti.interop.from_dlpack(other) as dst:
        with ti.interop.torch_cuda_saved_values():
            loss = (x * data).sum()
        for name in ("dst", "src"):
            builder = ti.graph.GraphBuilder()
            builder.dispatch(add, _arg("src"), _arg("dst"))
            builder.dispatch(add, _arg(name), _arg("src"))
            graph = builder.compile()
            with pytest.raises(RuntimeError, match="saved for backward"):
                graph.run({"src": src, "dst": dst})
            torch.testing.assert_close(other, torch.zeros_like(data))
            graph.close()
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0], data)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_strided_cuda_binding_rechecks_live_saves_and_replaces_pitch():
    torch = _torch()

    @ti.kernel
    def adjust(dst: ti.types.ndarray(ti.f32, 2)):
        for i, j in dst:
            dst[i, j] += 10 + i + j

    builder = ti.graph.GraphBuilder()
    builder.dispatch(adjust, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=2))
    graph = builder.compile()
    first, other = (ti.ndarray(ti.f32, (4, width)) for width in (5, 9))
    a, b = _view(first), _view(other)
    a.fill_(1)
    b.fill_(3)
    x = torch.ones_like(a, requires_grad=True)
    binding = graph.bind({"dst": ti.experimental.ndarray_view(first, slices=(slice(None), slice(1, 3)))})
    assert binding.fast_path_qualified, binding.statistics()
    with ti.interop.torch_cuda_saved_values():
        loss = (x * a).sum()
    with pytest.raises(RuntimeError, match="saved for backward"):
        graph.run(binding)
    binding.update(dst=ti.experimental.ndarray_view(other, slices=(slice(None), slice(2, 7, 2))))
    assert binding.fast_path_qualified, binding.statistics()
    graph.run(binding)
    graph.submit(binding).wait()
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.ones_like(x))
    torch.testing.assert_close(a, torch.ones_like(a))
    expected = torch.full_like(b, 3)
    for i in range(4):
        for j in range(3):
            expected[i, 2 + j * 2] += 2 * (10 + i + j)
    torch.testing.assert_close(b, expected)
    graph.close()
