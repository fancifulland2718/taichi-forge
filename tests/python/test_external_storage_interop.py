import gc
import sys

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge.lang import impl


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_eager_dlpack_retires_completed_batches_without_forge_sync():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")

    @ti.kernel
    def copy_first(source: ti.types.ndarray(ti.i32, 1), result: ti.types.ndarray(ti.i32, 1), i: ti.i32):
        result[i] = source[0]

    stream = torch.cuda.Stream()
    result = ti.ndarray(ti.i32, 256)
    program = impl.get_runtime().prog
    with torch.cuda.stream(stream):
        copy_first(torch.zeros(16384, device="cuda", dtype=torch.int32), result, 0)
        ti.sync()
        baseline = torch.cuda.memory_allocated()
        before = program._runtime_statistics_snapshot()["synchronization"]
        for i in range(256):
            copy_first(torch.full((16384,), i, device="cuda", dtype=torch.int32), result, i)
            if (i + 1) % 32 == 0:
                # Finish device work for the measurement without draining Forge's owners.
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() - baseline < 32 * 65536
        after = program._runtime_statistics_snapshot()["synchronization"]
        assert after["program_syncs"] == before["program_syncs"]
        assert after["completion_waits"] == before["completion_waits"]
    np.testing.assert_array_equal(result.to_numpy(), np.arange(256))
    ti.sync()
    assert torch.cuda.memory_allocated() == baseline


@test_utils.test(arch=ti.cuda)
def test_cuda_dlpack_requires_a_stream_handoff():
    class StreamlessProducer:
        def __dlpack_device__(self):
            return (2, 0)

        def __dlpack__(self):
            pytest.fail("exported CUDA storage without a consumer stream")

    with pytest.raises(BufferError, match="consumer stream"):
        ti.interop.from_dlpack(StreamlessProducer())


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_dlpack_view_binds_numpy_storage_without_copy():
    @ti.kernel
    def add_bias(values: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in values:
            values[i] += 2.5

    values = np.arange(16, dtype=np.float32)
    program = impl.get_runtime().prog
    resources_before = program._debug_external_dense_storage_stats()
    bindings_before = program._debug_dense_storage_binding_stats()

    view = ti.interop.from_dlpack(values)
    assert view.provider == "dlpack"
    assert view.device == (1, 0)
    assert view.descriptor.owner_kind == "kExternalManaged"
    assert view.description.properties["compact_contiguous"]
    assert view.allocation_bytes == values.nbytes
    assert not view.closed

    resources_imported = program._debug_external_dense_storage_stats()
    assert resources_imported["live"] == resources_before["live"] + 1
    assert resources_imported["created_total"] == (
        resources_before["created_total"] + 1
    )

    add_bias(view)
    np.testing.assert_allclose(
        values, np.arange(16, dtype=np.float32) + 2.5
    )
    bindings_after = program._debug_dense_storage_binding_stats()
    assert bindings_after["external_bindings"] == (
        bindings_before["external_bindings"] + 1
    )
    assert bindings_after["temporary_allocations"] == 0
    assert bindings_after["temporary_bytes"] == 0

    view.close()
    assert view.closed
    with pytest.raises(RuntimeError, match="stale or retired"):
        add_bias(view)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_graph_retains_external_storage_without_global_gpu_pinning():
    @ti.kernel
    def increment(values: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in values:
            values[i] += 1

    values = np.zeros(32, dtype=np.int32)
    program = impl.get_runtime().prog
    before = program._debug_external_dense_storage_stats()
    view = ti.interop.from_dlpack(values)
    builder = ti.graph.GraphBuilder()
    argument = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "values", ti.i32, ndim=1)
    builder.dispatch(increment, argument)
    builder.dispatch(increment, argument)
    graph = builder.compile()
    bound = graph.bind(dict(values=view))
    try:
        graph.run(bound)
        graph.run(bound)
        np.testing.assert_array_equal(values, np.full(32, 4, dtype=np.int32))
        assert program._debug_external_dense_storage_stats()["inflight"] == 0
        view.close()
        with pytest.raises(RuntimeError, match="stale|retired|closed"):
            graph.run(bound)
    finally:
        graph.close()
        view.close()
    after = program._debug_external_dense_storage_stats()
    for key in ("live", "retiring", "leases"):
        assert after[key] == before[key]


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_historical_numpy_kernel_argument_keeps_direct_cpu_binding():
    @ti.kernel
    def increment(values: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in values:
            values[i] += i + 1

    values = np.zeros(32, dtype=np.int32)
    program = impl.get_runtime().prog
    resources_before = program._debug_external_dense_storage_stats()
    bindings_before = program._debug_dense_storage_binding_stats()

    increment(values)
    gc.collect()

    np.testing.assert_array_equal(
        values, np.arange(32, dtype=np.int32) + 1
    )
    resources_after = program._debug_external_dense_storage_stats()
    bindings_after = program._debug_dense_storage_binding_stats()
    assert resources_after == resources_before
    assert (
        bindings_after["external_bindings"]
        == bindings_before["external_bindings"]
    )
    assert bindings_after["temporary_allocations"] == 0
    assert bindings_after["temporary_bytes"] == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_historical_fortran_numpy_argument_keeps_copy_fallback():
    @ti.kernel
    def increment(values: ti.types.ndarray(dtype=ti.i32, ndim=2)):
        for i, j in values:
            values[i, j] += i * 10 + j

    values = np.asfortranarray(np.zeros((4, 3), dtype=np.int32))
    program = impl.get_runtime().prog
    resources_before = program._debug_external_dense_storage_stats()

    increment(values)

    expected = np.fromfunction(
        lambda i, j: i * 10 + j, (4, 3), dtype=np.int32
    ).astype(np.int32)
    np.testing.assert_array_equal(values, expected)
    resources_after = program._debug_external_dense_storage_stats()
    assert resources_after == resources_before


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_dlpack_view_close_is_safe_after_runtime_reset():
    values = np.arange(4, dtype=np.float32)
    view = ti.interop.from_dlpack(values)

    ti.reset()
    view.close()
    assert view.closed


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_external_typed_descriptor_rejects_retired_program():
    # Exercise the shared native typed-view guard without requiring a vendor
    # Vulkan producer. A retained Program wrapper outlives its finalized owner.
    old_program = impl.get_runtime().prog
    view = ti.interop.from_dlpack(np.arange(8, dtype=np.int32))
    native = view._source
    assert native._describe_typed_view(ti.i32, [4], [], 0).ok
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    assert impl.get_runtime().prog is not old_program
    with pytest.raises(BufferError, match="closed or retired"):
        native._describe_typed_view(ti.i32, [4], [], 0)
    view.close()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_dlpack_view_rejects_pointer_only_vulkan_import():
    values = np.zeros(4, dtype=np.float32)
    with pytest.raises(
        BufferError, match="cannot import DLPack storage without copying"
    ):
        ti.interop.from_dlpack(values)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_dlpack_capabilities_require_initialized_runtime():
    # This test documents the public query shape without depending on a
    # particular optional GPU backend.
    capabilities = ti.interop.capabilities()
    assert capabilities["schema_version"] == 1
    assert capabilities["interop_schema_version"] == 2
    assert capabilities["provider"] == "dlpack"
    assert capabilities["zero_copy"]
    assert capabilities["copy_fallback"] is False
    assert capabilities["devices"] == ("cpu", "cuda_host")
    assert capabilities["providers"]["dlpack"]["schema_version"] == 1
    vulkan_cuda = capabilities["providers"]["vulkan_cuda"]
    assert vulkan_cuda["provider"] == "vulkan_cuda"
    assert vulkan_cuda["available"] is False
    assert vulkan_cuda["copy_fallback"] is False
    vulkan = capabilities["providers"]["vulkan"]
    assert vulkan["available"] is False
    assert vulkan["copy_fallback"] is False


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_from_external_uses_unified_managed_view():
    values = np.arange(8, dtype=np.float32)
    view = ti.interop.from_external(values, provider="dlpack")
    assert isinstance(view, ti.interop.ExternalDenseView)
    assert view.provider == "dlpack"
    view.close()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_vulkan_cuda_import_fails_closed_on_cpu():
    with pytest.raises(
        BufferError, match="requires arch=ti.cuda"
    ):
        ti.interop.import_vulkan_cuda_allocation(
            1,
            allocation_bytes=256,
            device_uuid=bytes(range(16)),
            allow_unsynchronized=True,
        )
    with pytest.raises(BufferError, match="requires arch=ti.cuda"):
        ti.interop.current_cuda_device_uuid()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_generic_external_allocation_import_routes_to_provider():
    with pytest.raises(BufferError, match="requires arch=ti.cuda"):
        ti.interop.import_external_allocation(
            "vulkan_cuda",
            1,
            allocation_bytes=np.int64(256),
            device_uuid=bytes(range(16)),
            allow_unsynchronized=True,
        )
    with pytest.raises(ValueError, match="unsupported external allocation"):
        ti.interop.import_external_allocation(
            "unknown",
            1,
            allocation_bytes=256,
            device_uuid=bytes(range(16)),
            allow_unsynchronized=True,
        )


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_vulkan_cuda_import_rejects_unsafe_handle_sets_before_handoff():
    with pytest.raises(ValueError, match="distinct OS handles"):
        ti.interop.import_external_allocation(
            "vulkan_cuda",
            7,
            allocation_bytes=256,
            device_uuid=bytes(range(16)),
            ready_for_cuda_handle=7,
            ready_for_vulkan_handle=9,
        )
    unavailable = "opaque_fd" if sys.platform == "win32" else "opaque_win32"
    with pytest.raises(ValueError, match="unavailable on this platform"):
        ti.interop.import_external_allocation(
            "vulkan_cuda",
            7,
            allocation_bytes=256,
            device_uuid=bytes(range(16)),
            handle_type=unavailable,
            allow_unsynchronized=True,
        )
