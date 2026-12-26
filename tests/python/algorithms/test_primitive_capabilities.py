import json
from dataclasses import FrozenInstanceError, asdict

import numpy as np
import pytest

import taichi_forge as ti
import taichi_forge.algorithms._algorithms as alg_impl
import taichi_forge.algorithms._autodiff as autodiff_impl
from tests import test_utils


_FAMILIES = (
    "sort",
    "scan",
    "compact",
    "run_length_encode",
    "unique",
    "unique_by_key",
    "segmented_reduce",
    "segmented_scan",
    "reduce",
    "histogram",
    "transform",
    "gather",
    "scatter",
    "scatter_add",
    "bucket_builder",
    "grouped_reduce",
    "check",
    "metric",
    "segmented_coalesce",
    "segmented_match",
)


def _method_names(capability):
    return frozenset(method.name for method in capability.methods)


def test_aot_routes_distinguish_public_entry_points_without_runtime_probes(monkeypatch):
    ti.reset()

    def forbidden(*args, **kwargs):
        raise AssertionError("Static AOT discovery must not consult a Program or provider")

    with monkeypatch.context() as cold:
        cold.setattr(ti.lang.impl, "get_runtime", forbidden)
        cold.setattr(alg_impl._ti_core, "native_operation_capabilities", forbidden)
        sort = ti.algorithms.primitive_capability("sort_by_key")
        scalar = next(r for r in sort.aot_routes if r.entry_point == "algorithms.PrimitiveSequence")
        assert "all_ndarrays_or_all_dense_scalar_fields" in scalar.constraints
        mixed = next(r for r in sort.aot_routes if "mixed_scalar_field_and_ndarray" in r.constraints)
        assert mixed.backends == ("cpu", "cuda", "vulkan")
        assert mixed.forms == ("sort", "sort_by_key")
        tensor = next(r for r in sort.aot_routes if "packed_vector_or_matrix_ndarray_payload" in r.constraints)
        assert tensor.entry_point == "algorithms.PrimitiveSequence"
        assert tensor.forms == ("sort", "sort_by_key") and tensor.backends == ("cpu", "cuda", "vulkan")
        assert {"scalar_ndarray_keys", "raw_payload_bits", "no_automatic_ad"} <= set(tensor.constraints)
        direct = next(r for r in sort.aot_routes if r.entry_point == "aot.Module.add_primitive")
        assert "scalar_or_tensor_payload" in direct.constraints
        prepared_sort = next(r for r in sort.aot_routes if r.forms == ("algorithms.prepare_sort",))
        assert prepared_sort.backends == ("cpu", "cuda", "vulkan")
        assert {"scalar_keys", "scalar_or_tensor_payload", "raw_payload_bits",
                "packed_dense_fields_and_ndarray_views", "fixed_extent", "no_automatic_ad"} <= set(
                    prepared_sort.constraints)
        multikey = next(r for r in sort.aot_routes if "multiple_lexicographic_key_parts" in r.constraints)
        assert multikey.entry_point == "algorithms.PrimitiveSequence"
        assert multikey.forms == ("sort_by_key",) and multikey.backends == ("cpu", "cuda", "vulkan")
        assert {"packed_ndarrays", "scalar_ndarray_keys", "scalar_or_tensor_payload", "raw_tensor_payload_bits",
                "cpu_explicit_cpu_native", "disjoint_keys_and_payload", "tensor_gather_copy_back",
                "preserved_scalar_sort_gather_affine_strategy", "no_automatic_ad"} <= set(multikey.constraints)
        unique = ti.algorithms.primitive_capability("experimental_unique")
        sequence = next(r for r in unique.aot_routes if r.entry_point == "algorithms.PrimitiveSequence")
        assert sequence.forms == ("unique",)
        assert sequence.backends == ("cpu", "cuda", "vulkan")
        assert "consecutive_integer_keys" in sequence.constraints
        prepared = next(r for r in unique.aot_routes if r.entry_point == "aot.Module.add_execution_plan")
        assert prepared.backends == ("cuda", "vulkan")  # CPU uses the sequence route.
        assert prepared.forms == ("algorithms.prepare_unique",)
        scan = ti.algorithms.primitive_capability("scan")
        assert scan.aot_routes
        scan_sequence = next(r for r in scan.aot_routes if r.entry_point == "algorithms.PrimitiveSequence")
        assert scan_sequence.forms == ("scan",)
        assert scan_sequence.backends == ("cpu", "cuda", "vulkan")
        retained = next(r for r in scan.aot_routes if r.forms == ("cuda_driver/retained_scan",))
        assert retained.backends == ("cuda",)
        expansion = next(r for r in scan.aot_routes if r.forms == ("graph.GraphBuilder.expand_counts",))
        assert expansion.entry_point == "aot.Module.add_execution_plan"
        assert expansion.backends == ("cpu", "cuda", "vulkan")
        assert {"independent_output_extent", "checked_total_capacity", "optional_sources_and_ordinals"} <= set(
            expansion.constraints
        )
        reduction = ti.algorithms.primitive_capability("reduce")
        reduce_sequence = next(r for r in reduction.aot_routes if r.entry_point == "algorithms.PrimitiveSequence")
        assert reduce_sequence.forms == ("reduce",)
        assert reduce_sequence.backends == ("cpu", "cuda", "vulkan")
        assert "frozen_cpu_partition_strategy" in reduce_sequence.constraints
        assert any(r.forms == ("builtin/reduce",) for r in reduction.aot_routes)
        for marker in ("scalar_leaf_or_tensor_component", "one_dimensional_scalar_affine_dense_field",
                       "scalar_field_or_strided_scalar_strategy"):
            route = next(r for r in reduction.aot_routes if marker in r.constraints)
            assert route.backends == ("cpu", "cuda", "vulkan")
            assert "packed_storage" not in route.constraints
            assert "no_automatic_ad" in route.constraints
        tensor_reduce = next(r for r in reduction.aot_routes
                             if "one_dimensional_packed_tensor_fields" in r.constraints)
        assert tensor_reduce.backends == ("cpu", "cuda", "vulkan")
        assert {"preserved_lane_order", "shared_lane_workspace", "no_automatic_ad"} <= set(tensor_reduce.constraints)
        assert any("exact_tensor_element_shape" in r.constraints for r in reduction.aot_routes)
        rle = ti.algorithms.primitive_capability("run_length_encode").aot_routes
        assert len(rle) == 1 and rle[0].entry_point == "algorithms.PrimitiveSequence"
        assert rle[0].backends == ("cpu", "cuda", "vulkan")
        assert "shared_multi_column_prefix" in rle[0].constraints
        transform = ti.algorithms.primitive_capability("transform").aot_routes
        assert any(r.forms == ("transform",) and r.backends == ("cpu", "cuda", "vulkan") for r in transform)
        assert any(r.forms == ("builtin/transform",) and "f64_coefficient_bits" in r.constraints for r in transform)
        tensor_transform = next(r for r in transform if "one_dimensional_packed_tensor_ndarrays" in r.constraints)
        assert tensor_transform.backends == ("cpu", "cuda", "vulkan")
        assert "preserved_cpu_partition_policy_cuda_lane_launches_vulkan_packed_dispatch" in tensor_transform.constraints
        field_transform = next(r for r in transform if "one_dimensional_packed_tensor_fields" in r.constraints)
        assert field_transform.backends == ("cpu", "cuda", "vulkan")
        assert "preserved_scalar_cpu_policy_flat_cuda_launch_packed_vulkan_dispatch" in field_transform.constraints
        for marker in ("scalar_leaf_or_tensor_component", "scalar_affine_dense_fields", "strided_scalar_strategy"):
            route = next(r for r in transform if marker in r.constraints)
            assert route.backends == ("cpu", "cuda", "vulkan")
            assert "packed_storage" not in route.constraints
            assert "no_automatic_ad" in route.constraints
        fused = next(r for r in transform if r.forms == ("transform_gather_scatter",))
        assert fused.backends == ("vulkan",)
        assert {"selected_fused_strategy", "all_intermediate_outputs", "single_dispatch"} <= set(fused.constraints)
        assert any(r.forms == ("builtin/indexed_transform",) and r.backends == ("vulkan",) for r in transform)
        for mode in ("gather", "scatter"):
            routes = ti.algorithms.primitive_capability(mode).aot_routes
            assert any(r.forms == (mode,) and r.backends == ("cpu", "cuda", "vulkan") for r in routes)
            assert any(r.forms == ("builtin/indexed_copy",) and "mutable_i32_indices" in r.constraints for r in routes)
        gather = ti.algorithms.primitive_capability("gather").aot_routes
        device = next(r for r in gather if r.forms == ("graph.GraphBuilder.device_gather",))
        assert device.backends == ("cpu", "cuda", "vulkan")
        assert {"source_and_index_extents", "independent_output_extent", "multiple_columns",
                "device_status", "repeated_indices_supported", "disjoint_bindings"} <= set(device.constraints)
        accumulation = ti.algorithms.primitive_capability("scatter_add").aot_routes
        assert any(r.forms == ("scatter_add",) and r.backends == ("cpu", "cuda", "vulkan") for r in accumulation)
        assert any(r.forms == ("builtin/scatter_add",) and "device_atomic_capabilities" in r.constraints for r in accumulation)
        sums = next(r for r in accumulation if r.forms == ("graph.GraphBuilder.device_scatter_sum",))
        assert sums.backends == ("cpu", "cuda", "vulkan")
        assert {"contribution_and_target_extents", "independent_output_extent", "multiple_columns",
                "overwrite_targets", "input_order", "device_status", "duplicate_target_accumulation",
                "disjoint_bindings", "no_automatic_ad"} <= set(sums.constraints)
        ordered_add = next(r for r in accumulation if "method_ordered" in r.constraints)
        assert all("explicit_adjoint_only" in r.constraints for r in accumulation if r not in (sums, ordered_add))
        assert any("one_dimensional_packed_tensor_fields" in r.constraints for r in accumulation)
        assert any("packed_field_strategy" in r.constraints for r in accumulation)
        grouped = ti.algorithms.primitive_capability("grouped_reduce").aot_routes
        assert any(r.forms == ("grouped_reduce",) and r.backends == ("cpu", "cuda", "vulkan") for r in grouped)
        assert any(r.forms == ("builtin/grouped_reduce",) and "empty_input_supported" in r.constraints for r in grouped)
        keyed = next(r for r in grouped if r.forms == ("graph.GraphBuilder.keyed_reduce",))
        assert {"min_max", "optional_first_i32_index", "optional_device_extent"} <= set(keyed.constraints)
        assert all("gpu_direct_atomic_strategy" in r.constraints and "explicit_adjoint_only" in r.constraints
                   for r in grouped if r != keyed and "method_ordered" not in r.constraints)
        ordered_group = next(r for r in grouped if "method_ordered" in r.constraints)
        for route, effect in ((ordered_add, "add_to_destination"), (ordered_group, "overwrite_groups")):
            assert route.entry_point == "algorithms.PrimitiveSequence"
            assert route.backends == ("cpu", "cuda", "vulkan")
            assert {effect, "f64", "input_order", "disjoint_output", "no_automatic_ad"} <= set(route.constraints)
            assert "device_atomic_capabilities" not in route.constraints
        tensor_grouped = next(r for r in grouped if "one_dimensional_packed_tensor_fields" in r.constraints)
        assert tensor_grouped.entry_point == "algorithms.PrimitiveSequence"
        assert {"preserved_zero_fill_and_packed_scatter", "overwrite_groups"} <= set(tensor_grouped.constraints)
        tensor_sort = next(
            r for r in ti.algorithms.primitive_capability("sort").aot_routes
            if "packed_vector_or_matrix_field_payload" in r.constraints
        )
        assert tensor_sort.backends == ("cpu", "cuda", "vulkan")
        assert {"preserved_prepared_record_sort", "raw_payload_bits", "no_automatic_ad"} <= set(tensor_sort.constraints)
        segmented = ti.algorithms.primitive_capability("segmented_reduce").aot_routes
        coalesce = ti.algorithms.primitive_capability("device_segmented_coalesce")
        assert coalesce.name == "segmented_coalesce" and coalesce.dtypes == ("i32", "f32")
        route, = coalesce.aot_routes
        assert route.entry_point == "aot.Module.add_execution_plan"
        assert route.forms == ("graph.GraphBuilder.device_segmented_coalesce",)
        assert route.backends == ("cpu", "cuda", "vulkan")
        assert {"first_occurrence", "sparse_i32_ids", "inverse_indices"} <= set(route.constraints)
        match = ti.algorithms.primitive_capability("device_segmented_match")
        assert match.name == "segmented_match" and match.dtypes == ("i32",)
        route, = match.aot_routes
        assert route.entry_point == "aot.Module.add_execution_plan"
        assert route.forms == ("graph.GraphBuilder.device_segmented_match",)
        assert route.backends == ("cpu", "cuda", "vulkan")
        assert {"independent_input_extents", "unique_within_group", "bidirectional_indices"} <= set(route.constraints)
        topk = next(r for r in segmented if r.forms == ("graph.GraphBuilder.device_segmented_topk",))
        assert topk.entry_point == "aot.Module.add_execution_plan"
        assert topk.backends == ("cpu", "cuda", "vulkan")
        assert {"mutable_i32_offsets", "fixed_k", "skip_nan", "stable_input_indices"} <= set(topk.constraints)
        dynamic = next(r for r in segmented if r.forms == ("graph.GraphBuilder.device_segmented_reduce",))
        assert dynamic.backends == ("cpu", "cuda", "vulkan")
        assert {"mutable_i32_offsets", "device_extent", "device_status", "sum", "min_max",
                "optional_first_i32_index", "disjoint_bindings"} <= set(dynamic.constraints)
        assert len(segmented) == 5
        for name, routes in (("reduce", reduction.aot_routes), ("segmented_reduce", segmented)):
            extrema = next(r for r in routes if "optional_first_i32_index" in r.constraints)
            assert extrema.forms == (f"graph.GraphBuilder.{name}",)
            assert extrema.backends == ("cpu", "cuda", "vulkan")
            assert {"min_max", "disjoint_arrays", "device_dtype_capabilities"} <= set(extrema.constraints)
        sequence = next(r for r in segmented if r.entry_point == "algorithms.PrimitiveSequence")
        assert sequence.backends == ("cpu", "cuda", "vulkan")
        assert {"preserved_grouped_or_serial_strategy", "serial_field_snapshot", "explicit_adjoint_only"} <= set(sequence.constraints)
        assert {"host_or_device_published_immutable_layout", "selected_topology_snapshot"} <= set(sequence.constraints)
        selected = next(r for r in segmented if "i32_u32_sum" in r.constraints)
        assert selected.backends == ("cuda",)
        assert {"selected_strategy_scratch", "no_automatic_ad"} <= set(selected.constraints)
        scans = ti.algorithms.primitive_capability("segmented_scan").aot_routes
        device = next(r for r in scans if r.forms == ("graph.GraphBuilder.device_segmented_scan",))
        assert device.backends == ("cpu", "cuda", "vulkan")
        assert {"mutable_i32_offsets", "segment_totals", "device_status", "optional_segment_capacity"} <= set(device.constraints)
        sequence_scan = next(r for r in scans if r.forms == ("segmented_scan",))
        assert sequence_scan.backends == ("cpu", "cuda", "vulkan")
        assert {"preserved_serial_or_integer_global_scan_strategy", "preserved_strategy_padding",
                "exact_inplace_or_disjoint", "explicit_adjoint_only"} <= set(sequence_scan.constraints)
        histogram = ti.algorithms.primitive_capability("histogram").aot_routes
        assert any(r.forms == ("histogram",) and r.backends == ("cpu", "cuda", "vulkan") for r in histogram)
        assert any(r.forms == ("builtin/histogram",) and "empty_input_supported" in r.constraints for r in histogram)
        assert all("discrete_no_automatic_ad" in r.constraints for r in histogram)
        bucket = ti.algorithms.primitive_capability("bucket_builder").aot_routes
        assert len(bucket) == 3
        stable = next(r for r in bucket if r.forms == ("graph.GraphBuilder.stable_bucket_indices",))
        assert {"stable_input_indices", "optional_input_extent", "independent_output_extent"} <= set(stable.constraints)
        assert all(r.backends == ("cpu", "cuda", "vulkan") and "no_automatic_ad" in r.constraints for r in bucket)
        explicit = next(r for r in bucket if r.forms == ("builtin/bucket_builder",))
        assert {"scalar_or_tensor", "prepared_owner_scratch"} <= set(explicit.constraints)
        sequence = next(r for r in bucket if r.entry_point == "algorithms.PrimitiveSequence")
        assert {"scalar_or_tensor_ndarray", "scalar_dense_field", "preserved_native_strategy",
                "export_time_algorithm_preferences"} <= set(sequence.constraints)
        for family, operation in (("check", "check_count"), ("metric", "metric_reduce")):
            routes = ti.algorithms.primitive_capability(family).aot_routes
            assert len(routes) == 3
            assert any(r.forms == ("builtin/" + operation,) and "empty_input_supported" in r.constraints for r in routes)
            assert all(r.backends == ("cpu", "cuda", "vulkan") and "no_automatic_ad" in r.constraints for r in routes)
        saved = json.loads(json.dumps(asdict(unique)))
        assert saved["aot"] == "selected_execution_plan_routes"
        assert saved["aot_routes"][1]["backends"] == ["cpu", "cuda", "vulkan"]
        with pytest.raises(FrozenInstanceError):
            prepared.backends = ("cpu",)
    assert ti.lang.impl.get_runtime().prog is None


@pytest.mark.parametrize("method", ["cuda_cub", "cuda_cub_native"])
def test_cuda_toolkit_reference_methods_are_deprecated(method):
    with pytest.warns(
        DeprecationWarning, match="deprecated CUDA Toolkit reference path"
    ):
        alg_impl._warn_cuda_toolkit_reference_method(method)


def test_static_primitive_capability_catalog_is_complete_and_immutable():
    ti.reset()
    capabilities = ti.algorithms.primitive_capabilities()

    assert tuple(capability.name for capability in capabilities) == _FAMILIES
    assert all(
        capability.schema_version == ti.algorithms.PRIMITIVE_CAPABILITY_SCHEMA_VERSION == 3
        for capability in capabilities
    )
    assert all(capability.dtypes for capability in capabilities)
    assert all(capability.ranks == (1,) for capability in capabilities)
    assert all(capability.layouts for capability in capabilities)
    assert all(capability.storages for capability in capabilities)
    assert all(capability.operands for capability in capabilities)
    assert all(capability.methods for capability in capabilities)
    assert ti.algorithms.PRIMITIVE_DEPENDENCY_CLASSES == (
        "none",
        "selected_provider",
        "cuda_driver",
        "cuda_driver_or_toolkit_runtime",
        "cuda_toolkit_runtime",
    )
    methods_by_family = {
        capability.name: {method.name: method for method in capability.methods} for capability in capabilities
    }
    assert methods_by_family["scan"]["cuda_cub"].dependency_class == "cuda_toolkit_runtime"
    for family in ("scan", "reduce", "histogram"):
        assert methods_by_family[family]["cuda_device"].dependency_class == "cuda_driver"
        assert methods_by_family[family]["cuda_cub"].dependency_class == "cuda_toolkit_runtime"
    assert methods_by_family["transform"]["cuda_device"].dependency_class == "cuda_driver"
    for family in ("gather", "scatter"):
        assert methods_by_family[family]["cuda_device"].dependency_class == "cuda_driver"
    for family in ("check", "metric"):
        assert methods_by_family[family]["cuda_device"].dependency_class == "cuda_driver"
        assert methods_by_family[family]["cuda_cub"].dependency_class == "cuda_toolkit_runtime"
    assert methods_by_family["bucket_builder"]["cuda_device"].dependency_class == "cuda_driver"
    assert methods_by_family["reduce"]["cpu_native"].dependency_class == "none"
    assert methods_by_family["reduce"]["auto"].dependency_class == ("selected_provider")
    assert all(capability.ad.primal == "supported" for capability in capabilities)
    assert all(
        capability.aot == ("selected_execution_plan_routes" if capability.aot_routes else "no_native_export_route")
        for capability in capabilities
    )

    reduce_capability = ti.algorithms.primitive_capability("ti.algorithms.experimental_reduce()")
    assert reduce_capability.name == "reduce"
    assert reduce_capability.ad.differentiable_ops == ("sum",)
    assert tuple(operand.name for operand in reduce_capability.operands) == (
        "values",
        "output",
    )
    assert reduce_capability.operands[0].ranks == (1,)
    assert reduce_capability.operands[1].ranks == (0, 1)
    histogram = ti.algorithms.primitive_capability("histogram")
    assert histogram.operands[0].dtypes == ("i32", "u32")
    assert histogram.operands[1].dtypes == ("i32", "i64")
    scatter = ti.algorithms.primitive_capability("scatter")
    assert "unique" in scatter.operands[1].constraints
    assert ti.algorithms.primitive_capability("scan").ad.forward_ad == "unsupported"
    assert ti.algorithms.primitive_capability("grouped_reduce").ad.forward_ad == "unsupported"
    assert ti.algorithms.primitive_capability("sort_by_key") is ti.algorithms.primitive_capability("sort")
    rle = ti.algorithms.primitive_capability("experimental_run_length_encode")
    assert rle.stability == "stable_consecutive_run_order"
    assert "host_read_synchronizes" in rle.operands[-1].constraints
    assert ti.algorithms.primitive_capability("experimental_unique").ad.forward_ad == "not_differentiable"
    unique_by_key = ti.algorithms.primitive_capability("unique_by_key")
    assert "matrix_field_payload_i32_only" in unique_by_key.operands[1].constraints
    segmented_reduce = ti.algorithms.primitive_capability("experimental_segmented_reduce")
    assert segmented_reduce.graph_replay == "primitive_sequence_native_node"
    assert "host_validated_at_construction" in segmented_reduce.operands[1].constraints
    assert segmented_reduce.ad.forward_ad == "unsupported"
    assert segmented_reduce.ad.reverse_ad == "grouped_ndarray_only"
    assert segmented_reduce.ad.fallback_method is None
    assert ti.algorithms.primitive_capability("experimental_segmented_scan").ad.reverse_ad == "not_differentiable"
    sort_methods = {method.name: method for method in ti.algorithms.primitive_capability("sort").methods}
    assert sort_methods["cuda_device"].provider_probes == (
        "cuda_device_radix_sort_available",
    )
    assert sort_methods["radix_u32"].backends == ("cuda", "vulkan")
    assert sort_methods["vulkan_graph_radix_u32"].provider_probes == ()
    assert sort_methods["vulkan_graph_radix_u32"].implementation == "composite"
    assert sort_methods["vulkan_radix_u32"].provider_probes == ()
    assert sort_methods["vulkan_radix_u32"].implementation == "composite"
    serialized = json.loads(json.dumps(asdict(reduce_capability)))
    assert serialized["schema_version"] == 3
    assert serialized["operands"][0]["name"] == "values"
    with pytest.raises(FrozenInstanceError):
        reduce_capability.name = "changed"
    with pytest.raises(ValueError, match="Unknown Forge primitive"):
        ti.algorithms.primitive_capability("missing")
    with pytest.raises(TypeError, match="must be a string"):
        ti.algorithms.primitive_capability(None)


def test_capability_catalog_is_the_method_validation_source_of_truth():
    assert alg_impl._SUPPORTED_SORT_METHODS == _method_names(
        ti.algorithms.primitive_capability("sort")
    )
    assert alg_impl._SUPPORTED_COMPACT_METHODS == _method_names(
        ti.algorithms.primitive_capability("compact")
    )
    assert alg_impl._SUPPORTED_RLE_METHODS == _method_names(
        ti.algorithms.primitive_capability("run_length_encode")
    )
    assert alg_impl._SUPPORTED_RLE_METHODS == _method_names(
        ti.algorithms.primitive_capability("unique")
    )
    assert alg_impl._SUPPORTED_RLE_METHODS == _method_names(
        ti.algorithms.primitive_capability("unique_by_key")
    )
    assert alg_impl._SUPPORTED_SEGMENTED_REDUCE_METHODS == _method_names(
        ti.algorithms.primitive_capability("segmented_reduce")
    )
    assert alg_impl._SUPPORTED_SEGMENTED_SCAN_METHODS == _method_names(
        ti.algorithms.primitive_capability("segmented_scan")
    )
    assert alg_impl._SUPPORTED_REDUCE_METHODS == _method_names(
        ti.algorithms.primitive_capability("reduce")
    )
    assert alg_impl._SUPPORTED_HISTOGRAM_METHODS == _method_names(
        ti.algorithms.primitive_capability("histogram")
    )
    assert alg_impl._SUPPORTED_TRANSFORM_METHODS == _method_names(
        ti.algorithms.primitive_capability("transform")
    )
    indexed_copy_methods = _method_names(
        ti.algorithms.primitive_capability("gather")
    )
    assert alg_impl._SUPPORTED_INDEXED_COPY_METHODS == indexed_copy_methods
    assert (
        _method_names(ti.algorithms.primitive_capability("scatter"))
        == indexed_copy_methods
    )
    assert alg_impl._SUPPORTED_SCATTER_ADD_METHODS == _method_names(
        ti.algorithms.primitive_capability("scatter_add")
    )
    assert alg_impl._SUPPORTED_BUCKET_BUILDER_METHODS == _method_names(
        ti.algorithms.primitive_capability("bucket_builder")
    )
    assert alg_impl._SUPPORTED_GROUPED_REDUCE_METHODS == _method_names(
        ti.algorithms.primitive_capability("grouped_reduce")
    )
    assert alg_impl._SUPPORTED_CHECK_METHODS == _method_names(
        ti.algorithms.primitive_capability("check")
    )
    assert alg_impl._SUPPORTED_METRIC_METHODS == _method_names(
        ti.algorithms.primitive_capability("metric")
    )


def test_resolved_primitive_capability_requires_an_initialized_program():
    ti.reset()
    with pytest.raises(
        ti.TaichiRuntimeError,
        match=r"resolve_primitive_capability\(\) requires ti\.init",
    ):
        ti.algorithms.resolve_primitive_capability("reduce")


def test_fwd_mode_policy_falls_back_or_rejects_explicit_native(monkeypatch):
    monkeypatch.setattr(autodiff_impl, "is_tape_active", lambda: False)
    monkeypatch.setattr(autodiff_impl, "is_fwd_mode_active", lambda: True)

    assert autodiff_impl.native_autodiff_method("transform", "auto") == "kernel"
    assert (
        autodiff_impl.native_autodiff_method("reduce", "auto", op="sum")
        == "field_atomic"
    )
    with pytest.raises(RuntimeError, match=r"cuda_device.*FwdMode"):
        autodiff_impl.native_autodiff_method("transform", "cuda_device")
    with pytest.raises(RuntimeError, match=r"vulkan_native.*FwdMode"):
        autodiff_impl.native_autodiff_method("gather", "vulkan_native")
    with pytest.raises(RuntimeError, match=r"cpu_native.*FwdMode"):
        autodiff_impl.native_autodiff_method("scatter", "cpu_native")
    with pytest.raises(RuntimeError, match=r"grouped_reduce.*FwdMode"):
        autodiff_impl.native_autodiff_method(
            "grouped_reduce",
            "auto",
            op="sum",
        )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_resolved_primitive_capability_matches_active_program_probes():
    expected_backend = {
        ti.cpu: "cpu",
        ti.cuda: "cuda",
        ti.vulkan: "vulkan",
    }[ti.lang.impl.current_cfg().arch]
    prog = ti.lang.impl.get_runtime().prog

    for contract in ti.algorithms.primitive_capabilities():
        resolved = ti.algorithms.resolve_primitive_capability(contract.name)
        assert resolved.schema_version == contract.schema_version
        assert resolved.backend == expected_backend
        assert resolved.contract is contract
        expected_methods = tuple(
            method
            for method in contract.methods
            if expected_backend in method.backends
        )
        assert tuple(method.method for method in resolved.methods) == tuple(
            method.name for method in expected_methods
        )
        for method, expected in zip(resolved.methods, expected_methods):
            assert method.input_dependent is True
            assert method.provider_probes == expected.provider_probes
            assert method.dependency_class == expected.dependency_class
            if method.method == "auto":
                assert method.program_available is any(
                    candidate.program_available
                    for candidate in resolved.methods
                    if candidate.method != "auto"
                )
            elif method.provider_probes:
                assert method.program_available is all(
                    bool(getattr(prog, probe)())
                    if getattr(prog, probe, None) is not None
                    else False
                    for probe in method.provider_probes
                )
            else:
                assert method.program_available is True

        with pytest.raises(FrozenInstanceError):
            resolved.backend = "changed"


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_fwd_mode_auto_uses_kernel_fallback_and_propagates_duals():
    n = 8
    src = ti.field(ti.f32, shape=n, needs_grad=True, needs_dual=True)
    dst = ti.field(ti.f32, shape=n, needs_grad=True, needs_dual=True)
    src.from_numpy(np.arange(n, dtype=np.float32))

    with ti.ad.FwdMode(loss=dst, param=src, seed=[1.0] * n):
        ti.algorithms.experimental_transform(
            src,
            dst,
            scale=3.0,
            bias=-2.0,
            method="auto",
        )

    np.testing.assert_allclose(dst.to_numpy(), np.arange(n) * 3.0 - 2.0)
    np.testing.assert_allclose(dst.dual.to_numpy(), np.full(n, 3.0))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_fwd_mode_kernel_fallback_jvp_for_reduce_and_indexed_ops():
    n = 8
    reverse = np.arange(n - 1, -1, -1, dtype=np.int32)
    duplicate = np.array([0, 0, 1, 1, 1, 3, 3, 7], dtype=np.int32)

    reduce_src = ti.field(ti.f32, shape=n, needs_dual=True)
    reduce_out = ti.field(ti.f32, shape=(), needs_dual=True)
    reduce_src.from_numpy(np.arange(n, dtype=np.float32))
    with ti.ad.FwdMode(loss=reduce_out, param=reduce_src, seed=[1.0] * n):
        ti.algorithms.experimental_reduce(
            reduce_src,
            reduce_out,
            op="sum",
            method="auto",
        )
    np.testing.assert_allclose(reduce_out.dual[None], float(n))

    gather_src = ti.field(ti.f32, shape=n, needs_dual=True)
    gather_dst = ti.field(ti.f32, shape=n, needs_dual=True)
    gather_indices = ti.field(ti.i32, shape=n)
    gather_src.from_numpy(np.arange(n, dtype=np.float32))
    gather_indices.from_numpy(reverse)
    with ti.ad.FwdMode(loss=gather_dst, param=gather_src, seed=[1.0] * n):
        ti.algorithms.experimental_gather(
            gather_src,
            gather_indices,
            gather_dst,
            method="auto",
        )
    np.testing.assert_allclose(gather_dst.dual.to_numpy(), np.ones(n))

    scatter_src = ti.field(ti.f32, shape=n, needs_dual=True)
    scatter_dst = ti.field(ti.f32, shape=n, needs_dual=True)
    scatter_indices = ti.field(ti.i32, shape=n)
    scatter_src.from_numpy(np.arange(n, dtype=np.float32))
    scatter_indices.from_numpy(reverse)
    with ti.ad.FwdMode(loss=scatter_dst, param=scatter_src, seed=[1.0] * n):
        ti.algorithms.experimental_scatter(
            scatter_src,
            scatter_indices,
            scatter_dst,
            method="auto",
        )
    np.testing.assert_allclose(scatter_dst.dual.to_numpy(), np.ones(n))

    add_src = ti.field(ti.f32, shape=n, needs_dual=True)
    add_dst = ti.field(ti.f32, shape=n, needs_dual=True)
    add_indices = ti.field(ti.i32, shape=n)
    add_src.from_numpy(np.arange(n, dtype=np.float32))
    add_dst.fill(0)
    add_indices.from_numpy(duplicate)
    with ti.ad.FwdMode(loss=add_dst, param=add_src, seed=[1.0] * n):
        ti.algorithms.experimental_scatter_add(
            add_src,
            add_indices,
            add_dst,
            method="auto",
        )
    expected = np.bincount(duplicate, minlength=n).astype(np.float32)
    np.testing.assert_allclose(add_dst.dual.to_numpy(), expected)


@test_utils.test(arch=ti.cpu)
def test_fwd_mode_rejects_native_or_discrete_primitive_before_writing():
    n = 4
    param = ti.field(ti.f32, shape=1, needs_dual=True)
    loss = ti.field(ti.f32, shape=1, needs_dual=True)
    src = ti.field(ti.f32, shape=n, needs_dual=True)
    dst = ti.field(ti.f32, shape=n, needs_dual=True)
    keys = ti.field(ti.i32, shape=n)
    src.from_numpy(np.arange(n, dtype=np.float32))
    dst.fill(17)
    keys.from_numpy(np.array([3, 1, 2, 0], dtype=np.int32))

    with pytest.raises(RuntimeError, match=r"method='cpu_native'.*FwdMode"):
        with ti.ad.FwdMode(loss=loss, param=param):
            ti.algorithms.experimental_transform(
                src,
                dst,
                method="cpu_native",
            )
    np.testing.assert_array_equal(dst.to_numpy(), np.full(n, 17))

    with pytest.raises(RuntimeError, match=r"sort\(\).*not differentiable.*FwdMode"):
        with ti.ad.FwdMode(loss=loss, param=param):
            ti.algorithms.sort(keys)
    np.testing.assert_array_equal(
        keys.to_numpy(),
        np.array([3, 1, 2, 0], dtype=np.int32),
    )

    scanner = ti.algorithms.PrefixSumExecutor(n)
    with pytest.raises(RuntimeError, match=r"PrefixSumExecutor\.run.*FwdMode"):
        with ti.ad.FwdMode(loss=loss, param=param):
            scanner.run(keys)
    np.testing.assert_array_equal(
        keys.to_numpy(),
        np.array([3, 1, 2, 0], dtype=np.int32),
    )


@test_utils.test(arch=ti.cpu)
def test_tape_rejects_discrete_primitive_before_writing():
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    keys = ti.field(ti.i32, shape=4)
    keys.from_numpy(np.array([3, 1, 2, 0], dtype=np.int32))

    with pytest.raises(RuntimeError, match=r"sort\(\).*not differentiable.*Tape"):
        with ti.ad.Tape(loss):
            ti.algorithms.sort(keys)
    np.testing.assert_array_equal(
        keys.to_numpy(),
        np.array([3, 1, 2, 0], dtype=np.int32),
    )
