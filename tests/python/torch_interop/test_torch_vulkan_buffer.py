import gc
import json
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_torch_vulkan_candidate_uses_enabled_features(monkeypatch):
    from taichi_forge.interop import _torch_vulkan

    # Hardware identity is diagnostic. No Torch or CUDA context is needed
    # until a buffer is opened and its physical UUID can be matched.
    facts = {"external_memory": True, "external_semaphore": True}
    monkeypatch.setattr(_torch_vulkan.core, "_torch_vulkan_device_caps", lambda _: facts, raising=False)
    assert _torch_vulkan.capabilities()["candidate"]
    for feature in ("external_memory", "external_semaphore"):
        facts[feature] = False
        assert not _torch_vulkan.capabilities()["candidate"]
        facts[feature] = True


def matching_torch():
    torch = pytest.importorskip("torch")
    caps = ti.interop.capabilities()["providers"]["torch_vulkan"]
    if not torch.cuda.is_available() or not caps["candidate"]:
        pytest.skip("requires Torch CUDA and a Vulkan/CUDA Forge build")
    prog = ti.lang.impl.get_runtime().prog
    vk_uuid = json.loads(prog._vulkan_runtime_diagnostics()["device_json"])["device_uuid"]
    torch_uuid = torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
    if uuid.UUID(str(torch_uuid)).hex != vk_uuid:
        pytest.skip("Torch CUDA and Vulkan must select the same physical GPU")
    return torch


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_prepared_torch_views_are_copy_free_and_preserve_aliases():
    torch = matching_torch()

    @ti.kernel
    def update(a: ti.types.ndarray(ti.math.vec3, 1), b: ti.types.ndarray(ti.math.vec3, 1)):
        for i in a:
            b[i] = a[i] * 2 + 1

    stream = torch.cuda.Stream()
    with ExitStack() as stack:
        owners = tuple(stack.enter_context(ti.interop.TorchVulkanBuffer(ti.math.vec3, 65)) for _ in range(2))
        with ti.interop.torch_access_session(owners, stream) as session:
            x, y = session.tensors
            with torch.cuda.stream(stream):
                x.fill_(3)
                y.fill_(-1)
                # Offset and positive-stride aliases share the original storage.
                a, b = x[1:64:2].detach(), y[1:64:2]
                views = session.prepare(a, b)
                assert views[0] is session.prepare(a)[0]
                assert views[0].provider == 'torch_vulkan'
                assert ti.interop.from_external(a, element_shape=(3,)) is views[0]
                with pytest.raises(RuntimeError, match='vulkan_access'):
                    update(*views)
                before = ti.lang.impl.get_runtime().prog._runtime_statistics_snapshot()['synchronization']
                for i in range(4):
                    x.add_(1)
                    with ti.interop.vulkan_access(views):
                        update(*views)
                after = ti.lang.impl.get_runtime().prog._runtime_statistics_snapshot()['synchronization']
                assert after['program_syncs'] == before['program_syncs']
                assert after['completion_waits'] == before['completion_waits']
                torch.testing.assert_close(b, torch.full_like(b, 15))
                torch.testing.assert_close(y[::2], torch.full_like(y[::2], -1))
                # Legacy Torch arguments now recognize proven shared storage too.
                with session.vulkan_access():
                    update(x, y)
                torch.testing.assert_close(y, x * 2 + 1)
                with pytest.raises(BufferError, match='not backed'):
                    ti.interop.from_external(torch.empty_like(x), element_shape=(3,))
                with pytest.raises(BufferError):
                    session.prepare(x[:1].expand(65, 3))
                with pytest.raises(BufferError):
                    session.prepare(x.view(torch.int32))
                with pytest.raises(BufferError):
                    session.prepare(x.T)
                # A prepared binding is a storage snapshot, not a tensor lookup.
                original = x.detach()
                stable = session.prepare(original)[0]
                original.set_(torch.zeros_like(x))
                with ti.interop.vulkan_access((stable, views[1])):
                    update(stable, session.prepare(y)[0])
                torch.testing.assert_close(y, x * 2 + 1)
                expected = x * 2 + 1
                x.set_(torch.zeros_like(x))
                with pytest.raises(BufferError, match='not backed'):
                    ti.interop.from_external(x, element_shape=(3,))
                with ti.interop.vulkan_access((stable,)):
                    update(stable, session.prepare(y)[0])
                torch.testing.assert_close(y, expected)
            with torch.cuda.stream(torch.cuda.default_stream()):
                with pytest.raises(ValueError, match='CUDA stream'):
                    with ti.interop.vulkan_access(views):
                        pass
        with pytest.raises(RuntimeError, match='closed'):
            with ti.interop.vulkan_access(views):
                pass


@test_utils.test(arch=ti.vulkan)
def test_prepared_torch_views_group_sessions_and_reset():
    torch = matching_torch()

    @ti.kernel
    def add(a: ti.types.ndarray(ti.i32, 1), b: ti.types.ndarray(ti.i32, 1)):
        for i in b:
            b[i] += a[i]

    with ExitStack() as stack:
        owners = [stack.enter_context(ti.interop.TorchVulkanBuffer(ti.i32, 9)) for _ in range(2)]
        sessions = [stack.enter_context(ti.interop.torch_access_session([owner])) for owner in owners]
        x, y = [s.tensors[0] for s in sessions]
        x.fill_(2)
        y.fill_(1)
        views = [s.prepare(s.tensors[0])[0] for s in sessions]
        with pytest.raises(ValueError, match='consumer'):
            with ti.interop.vulkan_access((*views, views[0])):
                add(*views)
                raise ValueError('consumer')
        torch.testing.assert_close(y, torch.full_like(y, 3))
        # Autograd's worker thread may borrow the same prepared storage.
        def work():
            with ti.interop.vulkan_access(views):
                add(*views)
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(work).result()
        torch.testing.assert_close(y, torch.full_like(y, 5))
        ti.reset()
        with pytest.raises(RuntimeError, match='closed'):
            with ti.interop.vulkan_access(views):
                pass
        torch.testing.assert_close(y, torch.full_like(y, 5))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_prepared_torch_views_reject_unordered_graph_domains():
    matching_torch()

    @ti.kernel
    def update(x: ti.types.ndarray(ti.i32, 1)):
        for i in x:
            x[i] += 1

    builder = ti.graph.GraphBuilder()
    builder.dispatch(update, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'x', ti.i32, ndim=1))
    graph = builder.compile()
    with ti.interop.TorchVulkanBuffer(ti.i32, 9) as owner:
        with ti.interop.torch_access_session([owner]) as session:
            view, = session.prepare(*session.tensors)
            graph.bind(dict(x=view))  # Preparation does not borrow the compute queue.
            try:
                domain = ti.graph.execution_domain()
            except RuntimeError as error:
                if 'No independent Vulkan compute queue' in str(error) or 'timeline support' in str(error):
                    pytest.skip(str(error))
                raise
            try:
                with pytest.raises(ValueError, match='independent execution domain'):
                    graph.prepare(dict(x=view), execution_domain=domain)
            finally:
                domain.close()
    graph.close()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_prepared_torch_graph_rechecks_cached_access_without_host_waits():
    torch = matching_torch()

    @ti.kernel
    def update(x: ti.types.ndarray(ti.i32, 1)):
        for i in x:
            x[i] += 1

    builder = ti.graph.GraphBuilder()
    arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'x', ti.i32, ndim=1)
    builder.dispatch(update, arg)
    builder.dispatch(update, arg)
    graph = builder.compile()
    stream = torch.cuda.Stream()
    with ti.interop.TorchVulkanBuffer(ti.i32, 18) as owner:
        with ti.interop.torch_access_session([owner], stream) as session:
            tensor, = session.tensors
            with torch.cuda.stream(stream):
                tensor.zero_()
                compact, strided = session.prepare(tensor, tensor[1::2])
                bound = graph.bind(dict(x=compact))
                assert bound.fast_path_qualified
                program = ti.lang.impl.get_runtime().prog
                before = program._runtime_statistics_snapshot()['synchronization']
                for arguments in (dict(x=compact), bound, dict(x=strided), graph.bind(dict(x=strided))):
                    for _ in range(2):
                        with ti.interop.vulkan_access((compact,)):
                            graph.run(arguments)
                        # Both flattened-frame caches and immutable binding
                        # snapshots must recheck access rights after each borrow.
                        with pytest.raises(RuntimeError, match='vulkan_access'):
                            graph.run(arguments)
                        with pytest.raises(RuntimeError, match='vulkan_access'):
                            graph.submit(arguments)
                with ti.interop.vulkan_access((compact,)):
                    ticket = graph.submit(bound)
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        future = executor.submit(graph.run, bound)
                        with pytest.raises(RuntimeError, match='vulkan_access'):
                            future.result()
                after = program._runtime_statistics_snapshot()['synchronization']
                assert after['program_syncs'] == before['program_syncs']
                assert after['completion_waits'] == before['completion_waits']
                expected = torch.full_like(tensor, 10)
                expected[1::2] += 8
                torch.testing.assert_close(tensor, expected)
                ticket.wait()
                temporary, = session.prepare(tensor[2:7])
                weak = weakref.ref(temporary)
                with ti.interop.vulkan_access((temporary,)):
                    graph.run(dict(x=temporary))
                del temporary
                gc.collect()
                assert weak() is None, 'a raw Graph invocation must not pin a shared alias'
                # A new binding still refers to its prepared storage snapshot.
                tensor.set_(torch.zeros_like(tensor))
                with ti.interop.vulkan_access((compact,)):
                    graph.run(bound)
                assert torch.count_nonzero(tensor) == 0
        with pytest.raises(RuntimeError, match='closed'):
            graph.run(bound)
        with pytest.raises(RuntimeError, match='closed'):
            graph.submit(bound)
    graph.close()


@test_utils.test(arch=ti.vulkan)
def test_shared_session_reports_live_native_views():
    torch = matching_torch()
    with ti.interop.TorchVulkanBuffer(ti.math.vec3, 17) as owner:
        with ti.interop.torch_access_session([owner]) as session:
            alias = torch.from_dlpack(session.tensors[0][:9])
            assert not session.has_live_views
            view, = session.prepare(alias)
            assert session.has_live_views
            del alias
            gc.collect()
            assert session.has_live_views
            del view
            gc.collect()
            assert not session.has_live_views
        with pytest.raises(RuntimeError, match='closed'):
            _ = session.has_live_views


@test_utils.test(arch=ti.vulkan)
def test_prepared_torch_views_do_not_pin_retired_sessions():
    matching_torch()

    @ti.kernel
    def update(x: ti.types.ndarray(ti.i32, 1)):
        for i in x:
            x[i] = i

    retired = []
    for _ in range(8):
        with ti.interop.TorchVulkanBuffer(ti.i32, 65536) as owner:
            with ti.interop.torch_access_session([owner]) as session:
                view, = session.prepare(*session.tensors)
                with ti.interop.vulkan_access((view,)):
                    update(view)
                retired.extend((weakref.ref(owner), weakref.ref(session), weakref.ref(view)))
        del owner, session, view
    gc.collect()
    assert all(reference() is None for reference in retired)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_torch_direct_graphics_buffers_and_device_draw_count():
    from tests.python.aot.graphics.test_aot_graphics_sync import _storage_write_pipeline

    torch = matching_torch()
    gfx = ti.hardware.graphics
    if not gfx.is_indirect_available(count_buffer=True):
        pytest.skip("graphics indirect count is unavailable")
    with ExitStack() as owners:
        pipeline = owners.enter_context(_storage_write_pipeline())
        buffers = [owners.enter_context(ti.interop.TorchVulkanBuffer(dtype, n, graphics=True))
                   for dtype, n in ((ti.f32, 6), (ti.u32, 4), (ti.u32, 4), (ti.u32, 1), (ti.f32, 64))]
        vertices, params, commands, count, state = buffers
        target = ti.Texture(ti.Format.rgba8, (8, 8))
        draw = pipeline.pass_draw(gfx.IndirectDraw(1, vertex_record_limit=3, count_offset=0),
                                  vertex_buffers={0: "vertices"}, indirect_buffer="commands", count_buffer="count",
                                  shader_buffers={(0, 0): "params", (0, 1): "state"})
        recording = pipeline.record_pass((draw,), color="target")
        args = dict(target=target, vertices=vertices.ndarray, params=params.ndarray,
                    commands=commands.ndarray, count=count.ndarray, state=state.ndarray)
        with ti.interop.TorchVulkanBuffer(ti.f32, 64) as compute_only:
            with pytest.raises(RuntimeError, match="graphics=True"):
                recording.execute(dict(args, state=compute_only.ndarray))
        builder = ti.graph.GraphBuilder()
        builder.append_native(recording, admission="auto")
        graph = builder.compile()
        owners.callback(graph.close)
        bound = graph.bind(args)
        stream = torch.cuda.Stream()
        for i, draws in enumerate((1, 0, 1, 0, 1, 1)):
            with ti.interop.torch_access(buffers, stream) as (v, p, cmd, length, result):
                v.copy_(v.new_tensor([-1, -1, 3, -1, -1, 3]))
                p.fill_(11 + i)
                cmd.copy_(cmd.new_tensor([3, 1, 0, 0]))
                length.fill_(draws)
                result.fill_(-1)
            if i % 2:
                graph.run(bound)
            else:
                recording.execute(args)
            with state.torch_access(stream) as result:
                actual = result.cpu().numpy()
            expected = np.arange(64, dtype=np.float32) + 11 + i if draws else np.full(64, -1, np.float32)
            np.testing.assert_array_equal(actual, expected)


@test_utils.test(arch=ti.vulkan)
def test_torch_vulkan_streams_aliases_and_retirement():
    torch = matching_torch()

    @ti.kernel
    def update(a: ti.types.ndarray(dtype=ti.i32, ndim=1), seed: ti.i32):
        for i in a:
            a[i] += seed + i

    buf = ti.interop.TorchVulkanBuffer(ti.i32, 257)
    buf.ndarray.fill(0)
    custom = torch.cuda.Stream()
    ref = np.zeros(257, dtype=np.int32)
    indices = np.arange(257, dtype=np.int32)
    address = None
    for seed in range(8):
        update(buf.ndarray, seed)
        ref += indices + seed
        with buf.torch_access(custom if seed % 2 else None) as tensor:
            assert tensor.is_cuda and tensor.dtype == torch.int32
            assert tensor.shape == (257,)
            if address is None:
                address = tensor.data_ptr()
            assert tensor.data_ptr() == address
            tensor.mul_(2)
            alias = tensor[1::3]
            alias.add_(3)
            with pytest.raises(RuntimeError):
                _ = buf.ndarray
        ref *= 2
        ref[1::3] += 3
    np.testing.assert_array_equal(ti.interop.readback_batch([buf.ndarray]).wait()[0], ref)
    with pytest.raises(ValueError, match="user exception"):
        with buf.torch_access(custom) as tensor:
            tensor.add_(1)
            raise ValueError("user exception")
    ref += 1
    np.testing.assert_array_equal(ti.interop.readback_batch([buf.ndarray]).wait()[0], ref)
    cached_array = buf.ndarray
    update(cached_array, 9)
    ref += indices + 9
    buf.close()
    assert cached_array.arr is None
    buf.close()
    del buf, tensor
    ti.reset()
    gc.collect()
    np.testing.assert_array_equal(alias.cpu().numpy(), ref[1::3])


@test_utils.test(arch=ti.vulkan)
def test_compact_tensor_elements_and_reset_with_live_alias():
    torch = matching_torch()
    matrix = ti.interop.TorchVulkanBuffer(ti.types.matrix(2, 3, ti.f32), 7)
    vector = ti.interop.TorchVulkanBuffer(ti.math.vec3, 7)
    with matrix.torch_access() as tensor:
        tensor.copy_(torch.arange(42, device="cuda").reshape(7, 2, 3))
        alias = tensor[:, 1]

    @ti.kernel
    def select(src: ti.types.ndarray(dtype=ti.types.matrix(2, 3, ti.f32), ndim=1),
               dst: ti.types.ndarray(dtype=ti.math.vec3, ndim=1)):
        for i in dst:
            for j in ti.static(range(3)):
                dst[i][j] = src[i][1, j]

    select(matrix.ndarray, vector.ndarray)
    expected = np.arange(42, dtype=np.float32).reshape(7, 2, 3)[:, 1]
    with vector.torch_access() as result:
        torch.testing.assert_close(result, alias)
    ti.reset()
    np.testing.assert_array_equal(alias.cpu().numpy(), expected)
    with pytest.raises(RuntimeError):
        _ = matrix.ndarray


@test_utils.test(arch=ti.vulkan)
def test_buffer_outlives_creating_thread():
    matching_torch()
    with ThreadPoolExecutor(max_workers=1) as executor:
        shared = executor.submit(ti.interop.TorchVulkanBuffer, ti.i32, 9).result()
    with shared.torch_access() as tensor:
        tensor.fill_(19)
    np.testing.assert_array_equal(shared.ndarray.to_numpy(), np.full(9, 19))
    shared.close()


@test_utils.test(arch=ti.vulkan)
def test_grouped_access_reorders_reuses_and_releases_members():
    torch = matching_torch()
    assert ti.interop.capabilities()["providers"]["torch_vulkan"]["grouped_access"]
    a, b, c = (ti.interop.TorchVulkanBuffer(ti.i32, 17) for _ in range(3))
    streams = [torch.cuda.Stream(), torch.cuda.current_stream()]
    a.ndarray.fill(3)
    b.ndarray.fill(0)
    c.ndarray.fill(0)

    def overlap():
        with ti.interop.torch_access([c, a], streams[0]):
            pass

    with ThreadPoolExecutor(max_workers=1) as pool:
        with ti.interop.torch_access([a, b], streams[1]):
            with pytest.raises(RuntimeError, match="busy"):
                pool.submit(overlap).result(timeout=10)

    for step in range(4):
        with ti.interop.torch_access((a, b, c), streams[step % 2]) as (x, y, z):
            y.copy_(x).add_(1)
            z.copy_(y).add_(1)
            with pytest.raises(RuntimeError):
                with b.torch_access():
                    pass
        with ti.interop.torch_access([c, a], streams[(step + 1) % 2]) as (z, x):
            x.copy_(z)
    with pytest.raises(ValueError, match="only once"):
        with ti.interop.torch_access([a, a]):
            pass
    with pytest.raises(KeyError):
        with ti.interop.torch_access([a, b]) as (_, y):
            y.add_(10)
            raise KeyError("inside")
    out = ti.interop.readback_batch([a.ndarray, b.ndarray, c.ndarray]).wait()
    for array, expected in zip(out, (11, 20, 11)):
        np.testing.assert_equal(array, expected)
    # b was created after a; reset invalidates the follower a before leader b.
    with ti.interop.torch_access([b, a], streams[0]) as (y, x):
        alias = x[1:]
        x.copy_(y)
        ti.reset()
    np.testing.assert_equal(alias.cpu().numpy(), 20)
    with pytest.raises(RuntimeError, match="closed"):
        with ti.interop.torch_access([c]):
            pass


@test_utils.test(arch=ti.vulkan)
def test_torch_session_borrows_from_backward_thread():
    torch = matching_torch()

    @ti.kernel
    def copy_scaled(src: ti.types.ndarray(ti.i32, ndim=1), dst: ti.types.ndarray(ti.i32, ndim=1)):
        for i in dst:
            dst[i] = src[i] * 3

    stream = torch.cuda.Stream()
    with ExitStack() as stack:
        buffers = tuple(stack.enter_context(ti.interop.TorchVulkanBuffer(ti.i32, 15)) for _ in range(2))
        with ti.interop.torch_access_session(buffers, stream) as session:
            a, b = session.tensors

            def work():
                with session.vulkan_access() as arrays:
                    copy_scaled(*arrays)
                    with pytest.raises(RuntimeError, match="borrower"):
                        with session.vulkan_access():
                            pass
                    raise ValueError("consumer error")

            with ThreadPoolExecutor(max_workers=1) as pool:
                for value in (7, 9):
                    a.fill_(value)
                    with pytest.raises(ValueError, match="consumer error"):
                        pool.submit(work).result()
                    torch.testing.assert_close(b, torch.full_like(b, value * 3))
        with pytest.raises(RuntimeError, match="closed"):
            with session.vulkan_access():
                pass
