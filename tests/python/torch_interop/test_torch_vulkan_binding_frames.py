"""Scoped zero-copy views in Program compute immutable binding frames."""

import gc
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import weakref

import pytest
import taichi_forge as ti
from taichi_forge.graph._recipes.binding_frames import GraphBindingFrameRecipeProvider
from taichi_forge.graph._recipes.families import GraphRuntimeAssemblyProvider
from taichi_forge.graph._recipes.vulkan_binding_frames import (
    VulkanBindingFrameExecutor,
    VulkanGraphicsQueueBindingExecutor,
    VulkanIndependentGraphicsBindingExecutor,
)
from tests import test_utils
from tests.python.torch_interop.test_torch_vulkan_buffer import matching_torch


def test_program_view_capability_gate_does_not_restrict_legacy_owners():
    class NativeNdarray:
        pass

    executor = object.__new__(VulkanBindingFrameExecutor)
    executor._supports_program_ndarray_views = False
    executor._native_ndarray_type = NativeNdarray
    program = SimpleNamespace(descriptor=SimpleNamespace(owner_kind="kProgramNdarray"))
    snode = SimpleNamespace(descriptor=SimpleNamespace(owner_kind="kSNodePayload"))
    native = NativeNdarray()
    executor._check_binding_capabilities(dict(scalar=3, direct=native,
        native_descriptor=(native, program), field_view=(object(), snode)))
    with pytest.raises(ValueError, match="supports_program_ndarray_views.*shared"):
        executor._check_binding_capabilities(dict(shared=(object(), program)))
    executor._supports_program_ndarray_views = True
    executor._check_binding_capabilities(dict(shared=(object(), program)))


@pytest.mark.parametrize("executor_type", [VulkanBindingFrameExecutor,
    VulkanGraphicsQueueBindingExecutor, VulkanIndependentGraphicsBindingExecutor])
def test_scoped_frame_guard_rejects_other_queues_before_native_prepare(executor_type):
    executor = object.__new__(executor_type)
    executor._segmented = True
    # No Program, native executor, context or GPU is needed to reject this.
    view = SimpleNamespace(_graph_submission_guard=lambda: None)
    with pytest.raises(ValueError, match="pure Program compute binding frame"):
        executor._frame(dict(shared=view))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_program_compute_binding_frames_preserve_scoped_zero_copy_contract():
    torch = matching_torch()

    @ti.kernel
    def increment(x: ti.types.ndarray(ti.i32, 1)):
        for i in x:
            x[i] += 1

    builder = ti.graph.GraphBuilder()
    x_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
    builder.dispatch(increment, x_arg)
    builder.dispatch(increment, x_arg)
    definition = builder.freeze()
    providers = (GraphRuntimeAssemblyProvider(), GraphBindingFrameRecipeProvider())
    catalog = definition.recipe_catalog(providers=providers)
    recipe = next(entry.recipe for entry in catalog.entries()
                  if any(fragment.fragment_key ==
                         "binding_frames:whole-graph-bindings:immutable-argument-images"
                         for fragment in entry.recipe.fragments))
    with definition.materialization_context(provider_set=catalog.provider_set) as context:
        with context.materialize(recipe) as materialized:
            graph = materialized.executor
            stream = torch.cuda.Stream()
            with ti.interop.TorchVulkanBuffer(ti.i32, 18) as owner:
                with ti.interop.torch_access_session([owner], stream) as session:
                    tensor, = session.tensors
                    with torch.cuda.stream(stream):
                        tensor.zero_()
                        compact, offset = session.prepare(tensor, tensor[1:17])
                        # Publication is a Prepare operation and does not borrow
                        # the compute queue or execute either increment.
                        bound = graph.bind(dict(x=compact))
                        offset_bound = graph.bind(dict(x=offset))
                        assert bound.fast_path_qualified and offset_bound.fast_path_qualified
                        assert bound._version.execution_frame.uses_secondary_commands()
                        assert offset_bound._version.execution_frame.uses_secondary_commands()
                        program = ti.lang.impl.get_runtime().prog
                        before = program._runtime_statistics_snapshot()["synchronization"]
                        for arguments in (dict(x=compact), bound, dict(x=offset), offset_bound):
                            for _ in range(2):
                                with ti.interop.vulkan_access((compact,)):
                                    graph.run(arguments)
                                with pytest.raises(RuntimeError, match="vulkan_access"):
                                    graph.run(arguments)
                                with pytest.raises(RuntimeError, match="vulkan_access"):
                                    graph.submit(arguments)
                        with ti.interop.vulkan_access((compact,)):
                            ticket = graph.submit(bound)
                            with ThreadPoolExecutor(max_workers=1) as executor:
                                future = executor.submit(graph.run, bound)
                                with pytest.raises(RuntimeError, match="vulkan_access"):
                                    future.result()
                        after = program._runtime_statistics_snapshot()["synchronization"]
                        assert after["program_syncs"] == before["program_syncs"]
                        assert after["completion_waits"] == before["completion_waits"]
                        expected = torch.full_like(tensor, 10)
                        expected[1:17] += 8
                        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
                        ticket.wait()
                        # Raw mapping must not pin a recycled gradient/view.
                        temporary, = session.prepare(tensor[2:7])
                        weak = weakref.ref(temporary)
                        with ti.interop.vulkan_access((temporary,)):
                            graph.run(dict(x=temporary))
                        del temporary
                        gc.collect()
                        assert weak() is None
                        expected[2:7] += 2
                        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
                        # Explicit bindings intentionally retain the originally
                        # prepared allocation even if a Torch wrapper rebinds.
                        tensor.set_(torch.zeros_like(tensor))
                        with ti.interop.vulkan_access((compact,)):
                            graph.run(bound)
                        assert torch.count_nonzero(tensor) == 0
                with pytest.raises(RuntimeError, match="closed"):
                    graph.run(bound)
                with pytest.raises(RuntimeError, match="closed"):
                    graph.submit(bound)
