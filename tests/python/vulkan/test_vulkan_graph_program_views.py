"""Program-owned Vulkan graph views retain independent native resource leases."""

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.graph._recipes.binding_frames import GraphBindingFrameRecipeProvider
from taichi_forge.graph._recipes.families import GraphRuntimeAssemblyProvider


@pytest.fixture(autouse=True)
def vulkan_runtime():
    ti.init(arch=ti.vulkan, offline_cache=False)
    yield
    ti.reset()


def definition():
    @ti.kernel
    def copy(source: ti.types.ndarray(ti.i32, 1), output: ti.types.ndarray(ti.i32, 1)):
        for i in source:
            output[i] = source[i] * 3

    @ti.kernel
    def finish(output: ti.types.ndarray(ti.i32, 1)):
        for i in output:
            output[i] += 7

    source = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'source', ti.i32, ndim=1)
    output = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, 'output', ti.i32, ndim=1)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(copy, source, output)
    builder.dispatch(finish, output)
    return builder.freeze()


def test_prepared_program_views_preserve_range_and_retire_after_commands():
    selection = slice(3, 17)
    frozen = definition()
    catalog = frozen.recipe_catalog(providers=(
        GraphRuntimeAssemblyProvider(), GraphBindingFrameRecipeProvider()))
    recipe = next(entry.recipe for entry in catalog.entries() if entry.recipe.fragments)
    source = ti.ndarray(ti.i32, 32)
    output_owner = ti.ndarray(ti.i32, 32)
    host = np.arange(32, dtype=np.int32) + 11
    source.from_numpy(host)
    output_owner.fill(-99)
    source_view = ti.experimental.ndarray_view(source, slices=selection)
    output_view = ti.experimental.ndarray_view(output_owner, slices=slice(5, 19))
    expected = np.full(32, -99, np.int32)
    expected[5:19] = host[selection] * 3 + 7
    program = ti.lang.impl.get_runtime().prog
    with frozen.materialization_context(provider_set=catalog.provider_set) as context:
        with context.materialize(recipe) as materialized:
            graph = materialized.executor
            bindings = graph.bind(dict(source=source_view, output=output_view))
            assert bindings.fast_path_qualified
            assert bindings._version.execution_frame.uses_secondary_commands()
            # Preparation must not run either mathematical dispatch.
            np.testing.assert_array_equal(output_owner.to_numpy(), np.full(32, -99, np.int32))
            before = program._debug_ndarray_resource_stats()
            # Logical retirement must not revoke the immutable frame's owned
            # native storage. Completing the preparation epoch above must not
            # release this independent lease either.
            source._delete_runtime_ndarray()
            retired = program._debug_ndarray_resource_stats()
            assert retired['released_total'] == before['released_total']
            assert retired['retiring'] == before['retiring'] + 1
            sync_before = program._runtime_statistics_snapshot()['synchronization']
            graph.run(bindings)
            sync_after = program._runtime_statistics_snapshot()['synchronization']
            assert sync_after['program_syncs'] == sync_before['program_syncs']
            assert sync_after['completion_waits'] == sync_before['completion_waits']
            # Closing immediately after append must leave ownership with the
            # submitted parent command until its completion, without a wait.
        np.testing.assert_array_equal(output_owner.to_numpy(), expected)
        completed = program._debug_ndarray_resource_stats()
        assert completed['released_total'] == before['released_total'] + 1
        assert completed['retiring'] == before['retiring']


def test_strided_program_view_uses_raw_mapping_without_publication():
    """Affine replay qualification does not imply immutable publication."""
    frozen = definition()
    catalog = frozen.recipe_catalog(providers=(
        GraphRuntimeAssemblyProvider(), GraphBindingFrameRecipeProvider()))
    recipe = next(entry.recipe for entry in catalog.entries() if entry.recipe.fragments)
    source = ti.ndarray(ti.i32, 32)
    output_owner = ti.ndarray(ti.i32, 32)
    host = np.arange(32, dtype=np.int32) + 11
    source.from_numpy(host)
    output_owner.fill(-99)
    source_view = ti.experimental.ndarray_view(source, slices=slice(1, 29, 2))
    output_view = ti.experimental.ndarray_view(output_owner, slices=slice(5, 19))
    arguments = dict(source=source_view, output=output_view)
    expected = np.full(32, -99, np.int32)
    expected[5:19] = host[1:29:2] * 3 + 7
    program = ti.lang.impl.get_runtime().prog
    with frozen.materialization_context(provider_set=catalog.provider_set) as context:
        with context.materialize(recipe) as materialized:
            graph = materialized.executor
            # Public BindingVersion admission requires compact_contiguous and
            # ndarray_abi_compatible storage. Do not relax that contract merely
            # because raw Graph calls may qualify this exact affine descriptor.
            with pytest.raises(ValueError, match='publication-qualified'):
                graph.bind(arguments)
            before = program._runtime_statistics_snapshot()['synchronization']
            graph.run(arguments)
            after = program._runtime_statistics_snapshot()['synchronization']
            assert after['program_syncs'] == before['program_syncs']
            assert after['completion_waits'] == before['completion_waits']
        np.testing.assert_array_equal(output_owner.to_numpy(), expected)


def test_existing_inflight_ndarray_needs_an_independent_fixed_recording_lease():
    """A plain ndarray must survive after its older submission epoch drains."""
    @ti.kernel
    def seed(source: ti.types.ndarray(ti.i32, 1)):
        for i in source:
            source[i] = i + 11

    frozen = definition()
    catalog = frozen.recipe_catalog(providers=(
        GraphRuntimeAssemblyProvider(), GraphBindingFrameRecipeProvider()))
    recipe = next(entry.recipe for entry in catalog.entries() if entry.recipe.fragments)
    source = ti.ndarray(ti.i32, 32)
    output = ti.ndarray(ti.i32, 32)
    program = ti.lang.impl.get_runtime().prog
    with frozen.materialization_context(provider_set=catalog.provider_set) as context:
        with context.materialize(recipe) as materialized:
            graph = materialized.executor
            # No DenseNdarrayView or Torch wrapper participates. This ordinary
            # launch pins source in the current pending submission epoch.
            seed(source)
            bindings = graph.bind(dict(source=source, output=output))
            assert bindings.fast_path_qualified
            assert bindings._version.execution_frame.uses_secondary_commands()
            # Prove the immutable recording owns more than the seed epoch's
            # launch lease. Native retirement below is explicit even though the
            # fixed binding still has a now-invalid Python ndarray wrapper.
            ti.sync()
            before = program._debug_ndarray_resource_stats()
            source._delete_runtime_ndarray()
            retired = program._debug_ndarray_resource_stats()
            assert retired['released_total'] == before['released_total']
            assert retired['retiring'] == before['retiring'] + 1
            sync_before = program._runtime_statistics_snapshot()['synchronization']
            graph.run(bindings)
            sync_after = program._runtime_statistics_snapshot()['synchronization']
            assert sync_after['program_syncs'] == sync_before['program_syncs']
            assert sync_after['completion_waits'] == sync_before['completion_waits']
        np.testing.assert_array_equal(output.to_numpy(),
                                      (np.arange(32, dtype=np.int32) + 11) * 3 + 7)
        completed = program._debug_ndarray_resource_stats()
        assert completed['released_total'] == before['released_total'] + 1
        assert completed['retiring'] == before['retiring']
