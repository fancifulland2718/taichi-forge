"""Static export routes, independent of devices, providers and compiler state."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Tuple


@dataclass(frozen=True)
class PrimitiveAOTRoute:
    """One qualified export form, not a promise for every family method/input.

    `forms` names the accepted operation or constructor at `entry_point`.
    Export still validates the selected strategy, input layout and dependencies.
    This static catalog neither probes vendor libraries nor initializes a device.
    """

    entry_point: str
    forms: Tuple[str, ...]
    backends: Tuple[str, ...]
    constraints: Tuple[str, ...]


_ALL = ("cpu", "cuda", "vulkan")
_GPU = ("cuda", "vulkan")
_STORAGE = ("packed_storage", "named_source_bindings_or_module_snapshot")
_SORT = ("stable_ascending", "nan_last", "scalar_keys_and_payload")
_UNIQUE = ("consecutive_integer_keys", "first_item_per_run", "valid_count_prefix")


def _module(form, *constraints):
    return PrimitiveAOTRoute("aot.Module.add_primitive", (form,), _ALL, tuple(constraints))


def _sequence(forms, *constraints):
    return PrimitiveAOTRoute(
        "algorithms.PrimitiveSequence", forms, _ALL,
        _STORAGE + ("unfused_sequence", "selected_native_method") + tuple(constraints),
    )


def _ordered_sum(name, effect):
    return PrimitiveAOTRoute(
        "algorithms.PrimitiveSequence", (name,), _ALL,
        ("method_ordered", "fixed_scalar_ndarrays", "f64", "mutable_i32_keys", "invalid_ids_ignored",
         "input_order", effect, "disjoint_output", "device_dtype_capabilities", "no_automatic_ad"),
    )


def _prepared(forms, *constraints):
    return PrimitiveAOTRoute(
        "aot.Module.add_execution_plan", forms, _GPU,
        _STORAGE + ("concrete_prepared_recording",) + tuple(constraints),
    )


# Only dedicated, implemented export routes belong here. Ordinary compiled DSL
# kernels use the generic AOT contract and do not qualify a host native method.
def _indexed_copy_routes(mode):
    constraints = (
        "nonempty_fixed_prefix", "one_dimensional_packed_payload", "scalar_or_tensor",
        "i32_u32_f32_i64_u64_f64", "mutable_i32_indices", "disjoint_output",
        "explicit_adjoint_only",
    ) + (("unique_targets", "cpu_replay_validation") if mode == "scatter"
         else ("repeated_indices_supported",))
    return (
        _sequence((mode,), *constraints),
        PrimitiveAOTRoute("aot.ExecutionPlan", ("builtin/indexed_copy",), _ALL,
                          (mode,) + constraints),
    )


_ROUTES = MappingProxyType({
    "sort": (
        _module("sort", "stable_ascending", "nan_last", "scalar_keys",
                "scalar_or_tensor_payload", "raw_payload_bits"),
        _sequence(("sort", "sort_by_key"), *_SORT, "single_lexicographic_key_part",
                  "all_ndarrays_or_all_dense_scalar_fields"),
        _sequence(("sort", "sort_by_key"), "stable_ascending", "nan_last",
                  "single_lexicographic_key_part", "scalar_field_keys",
                  "packed_vector_or_matrix_field_payload", "module_root_snapshot",
                  "preserved_prepared_record_sort", "raw_payload_bits",
                  "i32_u32_f32_i64_u64_f64", "disjoint_keys_and_payload", "no_automatic_ad"),
        PrimitiveAOTRoute(
            "algorithms.PrimitiveSequence", ("sort", "sort_by_key"), _ALL,
            _STORAGE + _SORT + ("mixed_scalar_field_and_ndarray", "single_lexicographic_key_part",
                               "unfused_sequence", "selected_native_method", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "algorithms.PrimitiveSequence", ("sort", "sort_by_key"), _ALL,
            ("single_lexicographic_key_part", "scalar_ndarray_keys",
             "packed_vector_or_matrix_ndarray_payload", "named_source_bindings",
             "stable_ascending", "nan_last", "raw_payload_bits",
             "i32_u32_f32_i64_u64_f64", "unfused_sequence",
             "selected_native_method", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "algorithms.PrimitiveSequence", ("sort_by_key",), _ALL,
            ("stable_ascending", "nan_last", "scalar_ndarray_keys", "scalar_or_tensor_payload",
                     "raw_tensor_payload_bits", "multiple_lexicographic_key_parts", "packed_ndarrays",
                     "named_source_bindings", "matching_one_dimensional_extent",
                     "i32_u32_f32_i64_u64_f64", "disjoint_keys_and_payload",
                     "unfused_sequence", "selected_native_method", "cpu_explicit_cpu_native",
                     "preserved_scalar_sort_gather_affine_strategy", "tensor_gather_copy_back", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("algorithms.prepare_sort",), _ALL,
            _STORAGE + ("concrete_prepared_recording", "stable_ascending", "nan_last", "scalar_keys",
                        "scalar_or_tensor_payload", "raw_payload_bits", "packed_dense_fields_and_ndarray_views",
                        "fixed_extent", "no_automatic_ad"),
        ),
    ),
    "compact": (
        _module("compact", "stable_selection", "valid_count_prefix"),
        _sequence(("compact",), "stable_selection", "valid_count_prefix"),
        _prepared(("algorithms.prepare_compact",), "stable_selection", "shared_prefix_columns"),
    ),
    "unique": (
        _module("unique", *_UNIQUE),
        _sequence(("unique",), *_UNIQUE),
        _prepared(("algorithms.prepare_unique",), *_UNIQUE),
    ),
    "unique_by_key": (
        _module("unique", *_UNIQUE, "values_and_unique_values_bindings"),
        _sequence(("unique_by_key",), *_UNIQUE),
        _prepared(("algorithms.prepare_unique_by_key",), *_UNIQUE),
    ),
    "run_length_encode": (
        _sequence(("run_length_encode",), *_UNIQUE, "i32_run_lengths_and_count",
                  "fixed_prefix_extent", "shared_multi_column_prefix",
                  "exported_helper_closure", "discrete_keys_no_automatic_ad"),
    ),
    "scan": (
        _sequence(("scan",), "one_dimensional_scalar", "i32_u32_f32_i64_u64_f64",
                  "inplace_inclusive_sum", "device_dtype_capabilities", "explicit_adjoint_only"),
        PrimitiveAOTRoute(
            "aot.ExecutionPlan", ("builtin/scan",), _ALL,
            ("packed_scalar", "i32_u32_f32_i64_u64_f64", "inplace_inclusive_sum",
             "fixed_prefix_extent", "prepared_owner_scratch", "device_dtype_capabilities"),
        ),
        PrimitiveAOTRoute(
            "aot.ExecutionPlan", ("cuda_driver/retained_scan",), ("cuda",),
            ("i32_u32", "inplace_inclusive_sum", "explicit_exact_scratch", "fixed_prefix_extent"),
        ),
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.expand_counts",), _ALL,
            ("fixed_scalar_i32_ndarrays", "exclusive_offsets_with_endpoint", "nonnegative_counts",
             "independent_output_extent", "checked_total_capacity", "optional_sources_and_ordinals",
             "device_status", "disjoint_bindings", "no_automatic_ad"),
        ),
    ),
    "reduce": (
        _sequence(("reduce",), "sum_min_max", "i32_u32_f32_i64_u64_f64",
                  "disjoint_input_output", "frozen_cpu_partition_strategy",
                  "device_dtype_capabilities", "explicit_adjoint_only"),
        _sequence(("reduce",), "nonempty", "one_dimensional_packed_tensor_fields",
                  "vector_or_matrix", "zero_dimensional_field_output", "matching_element_shape", "module_root_snapshot",
                  "sum_min_max", "i32_u32_f32_i64_u64_f64", "disjoint_input_output",
                  "preserved_lane_order", "frozen_cpu_partition_strategy",
                  "shared_lane_workspace", "device_dtype_capabilities", "no_automatic_ad"),
        PrimitiveAOTRoute(
            "algorithms.PrimitiveSequence", ("reduce",), _ALL,
            ("unfused_sequence", "selected_native_method", "one_dimensional_scalar_struct_members",
             "scalar_leaf_or_tensor_component", "named_or_snapshot_typed_parent",
             "positive_uniform_record_stride", "sum_min_max", "i32_u32_f32_i64_u64_f64",
             "first_output_element", "disjoint_input_output", "frozen_cpu_partition_strategy",
             "device_dtype_capabilities", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "algorithms.PrimitiveSequence", ("reduce",), _ALL,
            ("unfused_sequence", "selected_native_method", "one_dimensional_scalar_affine_dense_field",
             "scalar_field_output", "flat_dense_node", "positive_uniform_record_stride",
             "module_root_snapshot", "sum_min_max", "i32_u32_f32_i64_u64_f64",
             "preserved_native_field_strategy", "disjoint_input_output",
             "frozen_cpu_partition_strategy", "device_dtype_capabilities", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "aot.ExecutionPlan", ("builtin/reduce",), _ALL,
            ("packed_scalar", "nonempty_fixed_prefix", "sum_min_max",
             "i32_u32_f32_i64_u64_f64", "disjoint_input_output",
             "first_output_element", "prepared_owner_scratch",
             "device_dtype_capabilities"),
        ),
        PrimitiveAOTRoute(
            "aot.ExecutionPlan", ("builtin/reduce",), _ALL,
            ("scalar_field_or_strided_scalar_strategy", "scalar_member_or_affine_module_root",
             "positive_uniform_record_stride", "nonempty_fixed_prefix", "sum_min_max",
             "i32_u32_f32_i64_u64_f64", "first_output_element", "disjoint_input_output",
             "prepared_owner_scratch", "device_dtype_capabilities", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "aot.ExecutionPlan", ("builtin/reduce",), _ALL,
            ("packed_field_strategy", "exact_tensor_element_shape", "nonempty_fixed_prefix",
             "sum_min_max", "i32_u32_f32_i64_u64_f64", "first_output_record",
             "disjoint_input_output", "preserved_lane_order", "shared_lane_workspace",
             "device_dtype_capabilities", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.reduce",), ("cuda",),
            ("selected_materialized_graph", "i32_f32_sum", "exported_helper_closure",
             "preserved_numeric_contract", "explicit_adjoint_only"),
        ),
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.reduce",), _ALL,
            ("min_max", "i32_u32_f32_i64_u64_f64", "device_dtype_capabilities", "positive_fixed_count",
             "optional_first_i32_index", "disjoint_arrays", "no_automatic_ad"),
        ),
    ),
    "transform": (
        _sequence(("transform",), "nonempty", "one_dimensional_scalar", "i32_u32_f32_i64_u64_f64",
                  "affine", "exact_inplace_or_disjoint", "immutable_coefficients",
                  "device_dtype_capabilities", "explicit_adjoint_only"),
        _sequence(("transform",), "nonempty", "one_dimensional_packed_tensor_ndarrays",
                  "vector_or_matrix", "i32_u32_f32_i64_u64_f64", "affine",
                  "exact_inplace_or_disjoint", "immutable_coefficients",
                  "preserved_cpu_partition_policy_cuda_lane_launches_vulkan_packed_dispatch",
                  "device_dtype_capabilities", "explicit_adjoint_only"),
        _sequence(("transform",), "nonempty", "one_dimensional_packed_tensor_fields",
                  "vector_or_matrix", "i32_u32_f32_i64_u64_f64", "affine",
                  "exact_inplace_or_disjoint", "immutable_coefficients", "module_root_identity",
                  "preserved_scalar_cpu_policy_flat_cuda_launch_packed_vulkan_dispatch",
                  "device_dtype_capabilities", "explicit_adjoint_only"),
        PrimitiveAOTRoute(
            "algorithms.PrimitiveSequence", ("transform",), _ALL,
            ("unfused_sequence", "selected_native_method", "one_dimensional_scalar_struct_members",
             "scalar_leaf_or_tensor_component", "named_or_snapshot_typed_parent",
             "frozen_parent_layout", "positive_uniform_record_stride",
             "i32_u32_f32_i64_u64_f64", "exact_inplace_or_disjoint",
             "immutable_coefficients", "device_dtype_capabilities", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "algorithms.PrimitiveSequence", ("transform",), _ALL,
            ("unfused_sequence", "selected_native_method", "scalar_affine_dense_fields",
             "flat_dense_node", "positive_uniform_record_stride", "module_root_snapshot",
             "preserved_native_strided_strategy", "i32_u32_f32_i64_u64_f64",
             "exact_inplace_or_disjoint", "immutable_coefficients",
             "device_dtype_capabilities", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "aot.ExecutionPlan", ("builtin/transform",), _ALL,
            ("packed_scalar_or_tensor", "nonempty_fixed_prefix", "affine", "element_shape",
             "i32_u32_f32_i64_u64_f64", "exact_inplace_or_disjoint",
             "f64_coefficient_bits", "device_dtype_capabilities"),
        ),
        PrimitiveAOTRoute(
            "aot.ExecutionPlan", ("builtin/transform",), _ALL,
            ("strided_scalar_strategy", "scalar_member_or_affine_module_root",
             "positive_uniform_record_stride", "fixed_prefix_extent",
             "i32_u32_f32_i64_u64_f64", "exact_inplace_or_disjoint",
             "f64_coefficient_bits", "device_dtype_capabilities", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "algorithms.PrimitiveSequence", ("transform_gather_scatter",), ("vulkan",),
            _STORAGE + ("selected_fused_strategy", "packed_scalar_ndarrays", "i32_u32_f32",
                        "nonempty_fixed_extents", "immutable_coefficients", "mutable_i32_indices",
                        "disjoint_writes", "all_intermediate_outputs", "single_dispatch", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "aot.ExecutionPlan", ("builtin/indexed_transform",), ("vulkan",),
            ("packed_scalar", "i32_u32_f32", "nonempty_fixed_extents", "f64_coefficient_bits",
             "mutable_i32_indices", "disjoint_writes", "all_intermediate_outputs", "single_dispatch",
             "no_automatic_ad"),
        ),
    ),
    "gather": _indexed_copy_routes("gather") + (
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.device_gather",), _ALL,
            ("fixed_scalar_ndarrays", "i32_u32_f32_i64_u64_f64", "device_dtype_capabilities",
             "mutable_i32_indices", "repeated_indices_supported", "source_and_index_extents",
             "independent_output_extent", "multiple_columns", "device_status", "disjoint_bindings",
             "no_automatic_ad"),
        ),
    ),
    "scatter": _indexed_copy_routes("scatter"),
    "scatter_add": (
        _sequence(("scatter_add",), "nonempty_fixed_prefix", "packed_scalar", "i32_u32_f32_i64_u64_f64",
                  "mutable_i32_indices", "duplicate_target_accumulation", "disjoint_output",
                  "frozen_cpu_partition_strategy", "device_atomic_capabilities", "explicit_adjoint_only"),
        _sequence(("scatter_add",), "nonempty", "one_dimensional_packed_tensor_fields",
                  "matching_vector_or_matrix", "scalar_i32_field_or_ndarray_indices",
                  "module_root_snapshot", "duplicate_target_accumulation", "invalid_indices_ignored",
                  "i32_u32_f32_i64_u64_f64", "disjoint_output", "frozen_cpu_record_partitions",
                  "preserved_cuda_lane_launches_vulkan_packed_dispatch",
                  "device_atomic_capabilities", "explicit_adjoint_only"),
        PrimitiveAOTRoute("aot.ExecutionPlan", ("builtin/scatter_add",), _ALL,
                          ("packed_field_strategy", "exact_tensor_element_shape", "nonempty_fixed_prefix",
                           "mutable_i32_indices", "duplicate_target_accumulation", "invalid_indices_ignored",
                           "disjoint_output", "prepared_cpu_partial", "device_atomic_capabilities",
                           "explicit_adjoint_only")),
        PrimitiveAOTRoute("aot.ExecutionPlan", ("builtin/scatter_add",), _ALL,
                          ("nonempty_fixed_prefix", "packed_scalar", "i32_u32_f32_i64_u64_f64",
                           "mutable_i32_indices", "duplicate_target_accumulation", "disjoint_output",
                           "prepared_cpu_partial", "device_atomic_capabilities", "explicit_adjoint_only")),
        _ordered_sum("scatter_add", "add_to_destination"),
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.device_scatter_sum",), _ALL,
            ("fixed_scalar_ndarrays", "i32_u32_f32_i64_u64_f64", "device_dtype_capabilities",
             "mutable_i32_indices", "duplicate_target_accumulation", "contribution_and_target_extents",
             "independent_output_extent", "multiple_columns", "overwrite_targets", "input_order",
             "device_status", "disjoint_bindings", "no_automatic_ad"),
        ),
    ),
    "grouped_reduce": (
        _sequence(("grouped_reduce",), "nonempty", "one_dimensional_packed_tensor_fields",
                  "matching_vector_or_matrix", "scalar_i32_field_or_ndarray_keys",
                  "module_root_snapshot", "sum", "overwrite_groups", "invalid_keys_ignored",
                  "preserved_zero_fill_and_packed_scatter", "i32_u32_f32_i64_u64_f64",
                  "disjoint_output", "frozen_cpu_record_partitions", "gpu_direct_atomic_strategy",
                  "device_atomic_capabilities", "explicit_adjoint_only"),
        _sequence(("grouped_reduce",), "packed_scalar", "sum", "i32_u32_f32_i64_u64_f64",
                  "mutable_i32_keys", "overwrite_groups", "invalid_ids_ignored", "disjoint_output",
                  "frozen_cpu_partition_strategy", "gpu_direct_atomic_strategy",
                  "device_atomic_capabilities", "explicit_adjoint_only"),
        PrimitiveAOTRoute("aot.ExecutionPlan", ("builtin/grouped_reduce",), _ALL,
                          ("packed_scalar", "fixed_prefix_extent", "empty_input_supported", "sum",
                           "i32_u32_f32_i64_u64_f64", "mutable_i32_keys", "overwrite_groups",
                           "invalid_ids_ignored", "disjoint_output", "prepared_cpu_partial",
                           "gpu_direct_atomic_strategy", "device_atomic_capabilities", "explicit_adjoint_only")),
        _ordered_sum("grouped_reduce", "overwrite_groups"),
        PrimitiveAOTRoute("aot.Module.add_execution_plan", ("graph.GraphBuilder.keyed_reduce",), _ALL,
                          ("fixed_scalar_ndarrays", "min_max", "mutable_i32_keys", "invalid_ids_ignored",
                           "optional_first_i32_index", "optional_device_extent", "disjoint_outputs",
                           "device_dtype_capabilities", "forward_only")),
    ),
    "segmented_reduce": (
        _sequence(("segmented_reduce",), "packed_scalar", "sum", "i32_u32_f32_i64_u64_f64",
                  "host_or_device_published_immutable_layout", "selected_topology_snapshot",
                  "preserved_grouped_or_serial_strategy",
                  "disjoint_input_output", "frozen_cpu_partition_strategy",
                  "serial_field_snapshot", "device_dtype_capabilities", "explicit_adjoint_only"),
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.segmented_reduce",), ("cuda",),
            ("selected_materialized_graph", "i32_u32_sum", "frozen_segment_layout",
             "exported_helper_closure", "selected_strategy_scratch", "disjoint_input_output",
             "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.segmented_reduce",), _ALL,
            ("min_max", "i32_u32_f32_i64_u64_f64", "device_dtype_capabilities", "frozen_segment_layout",
             "optional_first_i32_index", "disjoint_arrays", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.device_segmented_reduce",), _ALL,
            ("fixed_scalar_ndarrays", "i32_u32_f32_i64_u64_f64", "device_dtype_capabilities",
             "device_extent", "mutable_i32_offsets", "sum", "min_max", "optional_first_i32_index",
             "device_status", "disjoint_bindings", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.device_segmented_topk",), _ALL,
            ("fixed_scalar_ndarrays", "i32_u32_f32", "mutable_i32_offsets", "fixed_k", "smallest_or_largest",
             "skip_nan", "stable_input_indices", "independent_output_extent", "device_status",
             "disjoint_bindings", "no_automatic_ad"),
        ),
    ),
    "segmented_scan": (
        _sequence(("segmented_scan",), "packed_scalar", "sum", "i32_u32_f32_i64_u64_f64",
                  "host_or_device_published_immutable_layout", "selected_topology_snapshot",
                  "preserved_serial_or_integer_global_scan_strategy", "inclusive_or_exclusive",
                  "exact_inplace_or_disjoint", "preserved_strategy_padding", "field_snapshot",
                  "device_dtype_capabilities", "explicit_adjoint_only"),
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.segmented_scan",), ("cuda",),
            ("selected_materialized_graph", "i32_u32_sum", "frozen_segment_layout",
             "selected_provider_dependencies", "disjoint_input_output"),
        ),
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.device_segmented_scan",), _ALL,
            ("fixed_scalar_ndarrays", "i32_u32_sum", "mutable_i32_offsets", "device_extent",
             "inclusive_or_exclusive", "segment_totals", "checked_arithmetic", "device_status",
             "optional_segment_capacity", "disjoint_bindings", "no_automatic_ad"),
        ),
    ),
    "bucket_builder": (
        _sequence(("bucket_builder",), "one_dimensional_packed_payload",
                  "scalar_or_tensor_ndarray", "scalar_dense_field",
                  "i32_u32_f32_i64_u64_f64", "i32_keys_and_offsets",
                  "preserved_native_strategy", "invalid_ids_ignored", "preserved_output_tail",
                  "cpu_stable_gpu_unspecified_order", "prepared_owner_scratch",
                  "export_time_algorithm_preferences", "no_automatic_ad"),
        PrimitiveAOTRoute(
            "aot.ExecutionPlan", ("builtin/bucket_builder",), _ALL,
            ("one_dimensional_packed_payload", "scalar_or_tensor", "i32_u32_f32_i64_u64_f64",
             "mutable_i32_keys", "i32_offsets", "fixed_prefix_extent", "empty_input_supported",
             "invalid_ids_ignored", "preserved_output_tail", "disjoint_writes",
             "cpu_stable_gpu_unspecified_order", "prepared_owner_scratch",
             "frozen_algorithm_preferences", "no_automatic_ad"),
        ),
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.stable_bucket_indices",), _ALL,
            ("fixed_scalar_i32_ndarrays", "stable_input_indices", "optional_input_extent",
             "independent_output_extent", "invalid_ids_ignored", "preserved_output_tail",
             "disjoint_bindings", "no_automatic_ad"),
        ),
    ),
    "histogram": (
        _sequence(("histogram",), "packed_scalar", "i32_u32_ids", "i32_i64_counters",
                  "overwrite_bins", "invalid_ids_ignored", "disjoint_output",
                  "export_time_algorithm_preferences", "device_integer_capabilities",
                  "discrete_no_automatic_ad"),
        PrimitiveAOTRoute("aot.ExecutionPlan", ("builtin/histogram",), _ALL,
                          ("packed_scalar", "fixed_prefix_extent", "empty_input_supported",
                           "i32_u32_ids", "i32_i64_counters", "overwrite_bins", "invalid_ids_ignored",
                           "disjoint_output", "prepared_owner_scratch", "frozen_algorithm_preferences",
                           "device_integer_capabilities", "discrete_no_automatic_ad")),
    ),
    "check": (
        _sequence(("count_if", "any_if", "all_if", "nan_count", "inf_count", "all_finite", "index_bounds_check"),
                  "packed_scalar", "i32_u32_f32_i64_u64_f64", "device_count_not_boolean",
                  "i32_count_overflow_marker", "signed_i32_bounds", "disjoint_output",
                  "device_dtype_capabilities", "no_automatic_ad"),
        PrimitiveAOTRoute("aot.Module.add_execution_plan", ("algorithms.DeviceCheckResult",), _ALL,
                          _STORAGE + ("selected_native_result_node", "device_count_not_boolean",
                                      "i32_count_overflow_marker", "signed_i32_bounds", "no_automatic_ad")),
        PrimitiveAOTRoute("aot.ExecutionPlan", ("builtin/check_count",), _ALL,
                          ("packed_scalar", "fixed_prefix_extent", "empty_input_supported",
                           "i32_u32_f32_i64_u64_f64", "i32_count_overflow_marker",
                           "signed_i32_bounds", "disjoint_output", "first_output_element",
                           "prepared_owner_scratch", "device_dtype_capabilities", "no_automatic_ad")),
    ),
    "metric": (
        _sequence(("max_abs", "max_abs_delta"), "packed_scalar", "cpu_cuda_f32_f64_vulkan_f32",
                  "nan_maps_to_infinity", "disjoint_output", "no_automatic_ad"),
        PrimitiveAOTRoute("aot.Module.add_execution_plan", ("algorithms.DeviceMetricResult",), _ALL,
                          _STORAGE + ("selected_native_result_node", "cpu_cuda_f32_f64_vulkan_f32",
                                      "nan_maps_to_infinity", "no_automatic_ad")),
        PrimitiveAOTRoute("aot.ExecutionPlan", ("builtin/metric_reduce",), _ALL,
                          ("packed_scalar", "fixed_prefix_extent", "empty_input_supported",
                           "cpu_cuda_f32_f64_vulkan_f32", "nan_maps_to_infinity", "disjoint_output",
                           "first_output_element", "prepared_owner_scratch", "no_automatic_ad")),
    ),
    "segmented_coalesce": (
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.device_segmented_coalesce",), _ALL,
            ("sparse_i32_ids", "mutable_i32_offsets", "input_output_extents", "first_occurrence",
             "i32_wrap_f32_ordered_finite", "inverse_indices", "device_status", "disjoint_bindings",
             "no_automatic_ad"),
        ),
    ),
    "segmented_match": (
        PrimitiveAOTRoute(
            "aot.Module.add_execution_plan", ("graph.GraphBuilder.device_segmented_match",), _ALL,
            ("fixed_scalar_i32_ndarrays", "mutable_i32_offsets", "independent_input_extents",
             "unique_within_group", "bidirectional_indices", "device_status", "disjoint_bindings",
             "no_automatic_ad"),
        ),
    ),
})


def primitive_aot_routes(name):
    return _ROUTES.get(name, ())
