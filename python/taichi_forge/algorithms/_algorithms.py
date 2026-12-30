"""Primitive sequence planning, fusion and public algorithm exports."""

import os
import threading
import warnings
from collections import OrderedDict

import numpy as np

from taichi_forge.algorithms._operations._consecutive_definition import head_kernel as _consecutive_head_kernel
from taichi_forge._lib import core as _ti_core
from taichi_forge.algorithms._autodiff import (
    is_fwd_mode_active,
    is_tape_active,
    native_autodiff_method,
    native_primitive_ad,
    reject_unsupported_automatic_ad,
)
from taichi_forge.algorithms._planning._primitive_capabilities import (
    PRIMITIVE_CAPABILITY_SCHEMA_VERSION,
    PRIMITIVE_DEPENDENCY_CLASSES,
    PrimitiveADCapability,
    PrimitiveAOTRoute,
    PrimitiveCapability,
    PrimitiveMethodCapability,
    PrimitiveOperandCapability,
    ResolvedPrimitiveCapability,
    ResolvedPrimitiveMethod,
    primitive_capabilities,
    primitive_capability,
    supported_primitive_methods,
)
from taichi_forge.algorithms._planning._primitive_definitions import (
    NATIVE_VALUE_TYPE as _SCAN_VALUE_TYPE,
    NATIVE_VALUE_TYPE as _GROUPED_REDUCE_VALUE_TYPE,
    NATIVE_VALUE_TYPE as _REDUCE_VALUE_TYPE,
    REDUCE_OPS as _SUPPORTED_REDUCE_OPS,
    ScanDefinition,
    HistogramDefinition,
    BucketBuilderDefinition,
    NATIVE_VALUE_TYPE as _BUCKET_BUILDER_VALUE_TYPE,
    CheckDefinition,
    MetricDefinition,
    NATIVE_VALUE_TYPE as _CHECK_VALUE_TYPE,
    METRIC_VALUE_TYPE as _METRIC_VALUE_TYPE,
    CHECK_OPS as _CHECK_OPS,
    METRIC_OPS as _METRIC_OPS,
    GroupedReduceDefinition,
    GROUPED_REDUCE_OPS as _SUPPORTED_GROUPED_REDUCE_OPS,
    HISTOGRAM_VALUE_TYPE as _HISTOGRAM_VALUE_TYPE,
    HISTOGRAM_BIN_TYPE as _HISTOGRAM_BIN_TYPE,
    IndexedCopyDefinition,
    ScatterAddDefinition,
    NATIVE_VALUE_TYPE as _SCATTER_ADD_VALUE_TYPE,
    ReduceDefinition,
    TransformDefinition,
    IndexedTransformDefinition,
    normalize_transform_args as _normalize_transform_args,
)
from taichi_forge._kernels import (
    add_ndarray_to_ndarray,
    add_scalar_field_to_dense_field,
    bucket_copy_offsets_to_cursor_field,
    bucket_copy_offsets_to_cursor_ndarray,
    bucket_count_i32_field,
    bucket_count_i32_ndarray,
    bucket_prefix_offsets_i32_field_serial,
    bucket_scatter_i32_field,
    bucket_scatter_i32_ndarray,
    compact_flags_to_prefix_field,
    compact_flags_to_prefix_ndarray_from_field,
    compact_scatter_field_from_prefix_ndarray,
    compact_scatter_field,
    compact_stable_serial_field_static_n,
    compact_single_item_field,
    complement_sort_keys,
    copy_i32_field_indices,
    ext_arr_to_tensor,
    fill_i32_arange_ndarray,
    gather_f32_field,
    gather_f32_ndarray,
    gather_i32_field,
    gather_i32_ndarray,
    grouped_reduce_sum_i32_field,
    grouped_reduce_sum_i32_ndarray,
    histogram_i32_field_direct,
    histogram_i32_field_private_count,
    histogram_i32_field_private_reduce,
    indexed_f32_field_ndarray_indices,
    reduce_f32_field,
    reduce_f32_field_private_count,
    reduce_f32_field_private_reduce,
    reduce_i32_field,
    reduce_i32_field_private_count,
    reduce_i32_field_private_reduce,
    rle_finalize_lengths_field,
    rle_finalize_lengths_ndarray,
    rle_mark_boundaries_and_starts_field,
    rle_mark_boundaries_and_starts_ndarray,
    rle_mark_boundaries_field,
    rle_mark_boundaries_ndarray,
    rle_reset_count_field,
    rle_reset_count_ndarray,
    segmented_layout_finalize_device_counts,
    segmented_layout_prepare_device_counts,
    segmented_reduce_sum_field,
    segmented_reduce_sum_ndarray,
    segmented_scan_apply_bases_field,
    segmented_scan_apply_bases_ndarray,
    segmented_scan_gather_bases_field,
    segmented_scan_gather_bases_ndarray,
    segmented_scan_sum_serial_field,
    segmented_scan_sum_serial_ndarray,
    sort_copy_key_buffer_to_field_u32,
    sort_copy_key_buffer_to_ndarray_u32,
    sort_copy_value_buffer_to_field,
    sort_copy_value_buffer_to_i32_ndarray,
    sort_init_key_buffer_u32,
    sort_init_key_buffer_u32_ndarray,
    sort_init_value_buffer,
    sort_init_value_buffer_i32_ndarray,
    sort_radix_count_zero_bits_u32,
    sort_radix_count_zero_bits_u32_ndarray,
    sort_radix_scatter_keys_u32_ndarray,
    sort_radix_scatter_u32,
    sort_radix_scatter_u32_i32_ndarray,
    sort_radix_store_zero_count,
    sort_radix_store_zero_count_ndarray,
    scatter_f32_field,
    scatter_f32_ndarray,
    scatter_add_f32_field,
    scatter_add_f32_ndarray,
    scatter_add_i32_field,
    scatter_add_i32_ndarray,
    scatter_i32_field,
    scatter_i32_ndarray,
    tensor_to_ext_arr,
    transform_affine_f32_field,
    transform_affine_f32_ndarray,
    transform_affine_i32_field,
    transform_affine_i32_ndarray,
    uniform_add_ndarray,
)
from taichi_forge.lang.impl import (
    current_cfg,
    field,
    get_runtime,
    ndarray as ti_ndarray,
)
from taichi_forge.lang._ndarray import (
    Ndarray,
    ScalarNdarray,
    StructNdarray,
    StructNdarrayScalarMemberView,
    StructNdarrayTensorMemberView,
)
from taichi_forge.lang.field import ScalarField, _dense_native_field_layout_supported
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang._storage_view import describe_storage
from taichi_forge.algorithms._operations._scan_executor import PrefixSumExecutor, _scan_layout, scan_add_inclusive_ndarray
from taichi_forge.algorithms._operations._sort_network import _parallel_sort_legacy
from taichi_forge.lang.matrix import Matrix, MatrixField, MatrixNdarray, VectorNdarray
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.lang.runtime_ops import sync
from taichi_forge.graph._native import NativeGraphExecutable, NativeGraphNode
from taichi_forge.types.primitive_types import f32, f64, i32, i64, u32, u64
from taichi_forge.algorithms._operations._bucket import (
    BucketBuilderWorkspace,
    _SUPPORTED_BUCKET_BUILDER_METHODS,
    _bucket_builder_value_type,
    _check_bucket_builder_request,
    bucket_builder,
)
from taichi_forge.algorithms._operations._checks import (
    CheckWorkspace,
    DeviceCheckResult,
    DeviceMetricResult,
    MetricWorkspace,
    _SUPPORTED_CHECK_METHODS,
    _SUPPORTED_METRIC_METHODS,
    _check_numeric_view,
    _check_value_type,
    _metric_numeric_view,
    _metric_value_type,
    all_finite,
    all_if,
    any_if,
    check,
    count_if,
    index_bounds_check,
    inf_count,
    max_abs,
    max_abs_delta,
    nan_count,
)
from taichi_forge.algorithms._operations._compact import (
    CompactWorkspace,
    _COMPACT_VALUE_TYPE,
    _SUPPORTED_COMPACT_METHODS,
    _check_compact_request,
    compact,
)
from taichi_forge.algorithms._planning import _diagnostics
from taichi_forge.algorithms._planning._diagnostics import (
    _primitive_backend_name,
    _primitive_diagnostic_counts,
    _primitive_diagnostics_lock,
    _primitive_provider_dependency_class,
    _primitive_provider_fallback_counts,
    _record_legacy_helper_fallback,
    _record_primitive_diagnostic,
    _warn_cuda_toolkit_reference_method,
    clear_legacy_helper_fallback_counts,
    clear_primitive_diagnostics,
    get_legacy_helper_fallback_counts,
    get_primitive_diagnostics,
    legacy_helper_auto_fallback_enabled,
    legacy_helper_fallback_counting_enabled,
    reset_legacy_helper_auto_fallback_policy,
    set_legacy_helper_auto_fallback_enabled,
    set_legacy_helper_fallback_counting_enabled,
    set_primitive_diagnostics_enabled,
)
from taichi_forge.algorithms._operations._differentiable import (
    _can_native_ad_copy,
    _can_native_dense_field_packed_copy_ad,
    _record_native_copy_ad,
    _record_native_dense_field_packed_copy_ad,
    gather,
    grouped_reduce,
    scatter,
    scatter_add,
    transform,
)
from taichi_forge.algorithms._operations._grouped_reduce import (
    GroupedReduceWorkspace,
    ScatterAddWorkspace,
    _SUPPORTED_GROUPED_REDUCE_METHODS,
    _SUPPORTED_SCATTER_ADD_METHODS,
    _check_grouped_reduce_request,
    _check_scatter_add_request,
    _grouped_reduce_value_type,
    _scatter_add_kernel,
    _scatter_add_value_type,
)
from taichi_forge.algorithms._operations._histogram import (
    HistogramWorkspace,
    _SUPPORTED_HISTOGRAM_METHODS,
    _check_histogram_request,
    _histogram_bin_type,
    _histogram_value_type,
    histogram,
)
from taichi_forge.algorithms._operations._indexed import (
    IndexedCopyWorkspace,
    _SUPPORTED_INDEXED_COPY_METHODS,
    _check_indexed_copy_request,
    _indexed_copy_definition,
    _indexed_copy_item_count,
)
from taichi_forge.algorithms._planning._plans import (
    _NativePrimitivePlan,
    _NativePrimitivePlanGroup,
    _PrimitiveExecutionPlan,
    _component_group_semantic_key,
    _native_plan_cache_key,
    _native_plan_cache_lookup,
    _native_plan_matches_request_cached,
    _native_plan_request_matches,
    _primitive_stage_signature,
    _record_native_component_plan_group,
    _record_native_plan_group,
    _record_native_primitive_plan,
    _try_native_component_plan_group,
    _try_native_plan_from_cache,
    _try_native_plan_group_from_cache,
)
from taichi_forge.algorithms._planning._providers import (
    _current_program,
    _invoke_prog_method,
    _prog_available,
    _prog_has,
    _prog_method,
    _prog_method_descriptor,
    _prog_value_available,
    resolve_primitive_capability,
)
from taichi_forge.algorithms._operations._reduce import (
    ReduceWorkspace,
    _REDUCE_FIELD_PRIVATE_MIN_N,
    _SUPPORTED_REDUCE_METHODS,
    _check_reduce_request,
    reduce,
)
from taichi_forge.algorithms._operations._scan_ad import _ensure_native_scan_ad_supported, _record_native_scan_ad
from taichi_forge.algorithms._operations._segmented import (
    SegmentedLayout,
    SegmentedWorkspace,
    _SEGMENTED_SCAN_CUDA_GLOBAL_MIN_ITEMS,
    _SEGMENTED_SCAN_CUDA_GLOBAL_MIN_SEGMENT_LENGTH,
    _SUPPORTED_SEGMENTED_REDUCE_METHODS,
    _SUPPORTED_SEGMENTED_SCAN_METHODS,
    _check_segmented_request,
    _segment_ids_from_offsets,
    _segmented_host_integer_array,
    segmented_reduce,
    segmented_scan,
)
from taichi_forge.algorithms._operations._sort import (
    SortWorkspace,
    _SUPPORTED_SORT_METHODS,
    _check_sort_request,
    _device_descending_sort_supported,
    _host_stable_sort,
    _native_prepared_sort_supported,
    _stable_sort_order,
    parallel_sort,
    sort,
    sort_by_key,
)
from taichi_forge.algorithms._operations._transform import (
    TransformWorkspace,
    _SUPPORTED_TRANSFORM_METHODS,
    _check_transform_request,
    _transform_value_type,
)
from taichi_forge.algorithms._operations._unique import (
    RunLengthWorkspace,
    _SUPPORTED_RLE_METHODS,
    _check_rle_key_output_count,
    _check_rle_payload,
    _check_rle_storage_aliases,
    _check_run_length_encode_request,
    run_length_encode,
    unique,
    unique_by_key,
)
from taichi_forge.algorithms._planning._views import (
    _SCAN_VALUE_DTYPES,
    _check_matching_matrix_fields,
    _dtype_nbytes,
    _is_1d,
    _is_matrix_field,
    _matrix_field_components,
    _matrix_field_element_shape,
    _primitive_plan_object_key,
    _primitive_plan_object_keys,
    _primitive_view,
    _primitive_view_legacy,
    _raw_payload_value_type,
    _reject_struct_numeric_primitive,
    _same_ndarray_storage,
    _shape_numel,
    _shape_tuple,
    _struct_tensor_member_components,
)
from taichi_forge.algorithms._planning._workspaces import (
    _clear_workspace_safely,
    _default_workspace_caches,
    _get_default_workspace,
    clear_default_workspaces,
    get_primitive_workspace_statistics,
)


def get_primitive_runtime_diagnostics(reset=False):
    """Return an opt-in, synchronization-free primitive runtime snapshot.

    Provider invocation counts are exact for the interval in which primitive
    diagnostics were enabled. A caller that needs to explain one automatic
    choice should clear diagnostics, execute that call, and then read this
    snapshot. Reading the snapshot does not wait for submitted device work.
    """

    with _primitive_diagnostics_lock:
        counters = dict(_primitive_diagnostic_counts)
        fallback_counts = dict(_primitive_provider_fallback_counts)
        enabled = _diagnostics._primitive_diagnostics_enabled
        if reset:
            _primitive_diagnostic_counts.clear()
            _primitive_provider_fallback_counts.clear()

    provider_counts = {}
    prefixes = ("program_method.invoke.", "native_plan.invoke.")
    ignored_names = {"calls", "missing"}
    ignored_suffixes = (
        "_available",
        "_clear_workspace",
        "_workspace_bytes",
    )
    for key, count in counters.items():
        for prefix in prefixes:
            if not key.startswith(prefix):
                continue
            name = key[len(prefix) :]
            if name in ignored_names or name.endswith(ignored_suffixes):
                break
            provider_counts[name] = provider_counts.get(name, 0) + int(count)
            break

    providers = tuple(
        {
            "provider": name,
            "dependency_class": _primitive_provider_dependency_class(name),
            "count": provider_counts[name],
        }
        for name in sorted(provider_counts)
    )
    fallbacks = tuple(
        {
            "operation": key[0],
            "requested_method": key[1],
            "selected_fallback": key[2],
            "count": fallback_counts[key],
        }
        for key in sorted(fallback_counts)
    )
    return {
        "schema_version": 1,
        "enabled": enabled,
        "backend": _primitive_backend_name(current_cfg().arch),
        "providers": providers,
        "fallbacks": fallbacks,
        "counters": counters,
        "workspace": get_primitive_workspace_statistics(),
    }

_PRIMITIVE_SEQUENCE_PLAN_ATTRS = {
    "scan": ("_native_scan_plan_group", "_native_scan_plan"),
    "check": ("_native_check_plan",),
    "metric": ("_native_metric_plan",),
    "reduce": ("_native_reduce_plan_group", "_native_reduce_plan"),
    "histogram": ("_staged_histogram_plan_group", "_native_histogram_plan"),
    "transform": ("_native_transform_plan_group", "_native_transform_plan"),
    "indexed_copy": (
        "_native_indexed_copy_plan_group",
        "_native_indexed_copy_plan",
    ),
    "scatter_add": (
        "_two_level_scatter_add_plan_group",
        "_native_scatter_add_plan_group",
        "_native_scatter_add_plan",
    ),
    "compact": ("_native_compact_plan",),
    "bucket_builder": ("_native_bucket_builder_plan",),
    "grouped_reduce": (
        "_staged_grouped_reduce_plan_group",
        "_native_grouped_reduce_plan_group",
        "_native_grouped_reduce_plan",
    ),
}


def _first_sort_key(key_parts):
    return key_parts[0] if isinstance(key_parts, (list, tuple)) else key_parts


def _primitive_sequence_scan(input_arr, *, workspace=None):
    if workspace is None:
        workspace = PrefixSumExecutor(_shape_numel(input_arr))
    workspace.run(input_arr)
    return workspace


def _workspace_active_execution_plan(workspace, kind):
    if workspace is None:
        return None
    for attr in _PRIMITIVE_SEQUENCE_PLAN_ATTRS.get(kind, ()):
        plan = getattr(workspace, attr, None)
        if isinstance(plan, (_NativePrimitivePlan, _PrimitiveExecutionPlan)):
            return plan
    return None


class _PrimitiveSequenceCall:
    __slots__ = (
        "kind",
        "func",
        "args",
        "kwargs",
        "workspace",
        "plan",
        "last_temp_bytes",
    )

    def __init__(self, kind, func, args, kwargs, workspace):
        self.kind = kind
        self.func = func
        self.args = tuple(args)
        self.kwargs = dict(kwargs)
        self.workspace = workspace
        self.kwargs["workspace"] = workspace
        self.plan = None
        self.last_temp_bytes = 0
        if self.ordered_sum:
            # Reject a bad later stage before the sequence can write earlier outputs.
            from ._operations._ordered_sum import ordered_sum_stages

            ordered_sum_stages(kind, self.args, workspace, op=kwargs.get("op", "sum"))

    @property
    def ordered_sum(self):
        return self.kind in ("scatter_add", "grouped_reduce") and self.kwargs["method"] == "ordered"

    def invoke_public(self):
        result = self.func(*self.args, **self.kwargs)
        if self.workspace is None and result is not None:
            self.workspace = result
            self.kwargs["workspace"] = result
        self.capture_plan()
        return result

    def capture_plan(self):
        # A reused workspace can still hold another call's native atomic plan.
        self.plan = None if self.ordered_sum else _workspace_active_execution_plan(self.workspace, self.kind)
        return self.plan

    def invoke_direct(self, prog):
        plan = self.plan
        if plan is None or not plan.matches_program(prog):
            return False
        temp_bytes = plan.invoke(prog)
        if temp_bytes is None:
            return False
        self.last_temp_bytes = temp_bytes
        return True

_PRIMITIVE_SEQUENCE_FUSION_ENV = "TAICHI_FORGE_PRIMITIVE_SEQUENCE_FUSION"


def _primitive_sequence_fusion_enabled():
    value = os.environ.get(_PRIMITIVE_SEQUENCE_FUSION_ENV)
    if value is None:
        return True
    return value.strip().lower() not in ("0", "false", "off", "no")


def _resolve_vulkan_indexed_transform_definition(calls, prog, *, respect_preferences=True):
    if (respect_preferences and not _primitive_sequence_fusion_enabled()) or current_cfg().arch != vulkan:
        return None
    if len(calls) != 3:
        return None
    transform_call, gather_call, scatter_call = calls
    if (
        transform_call.kind != "transform"
        or gather_call.kind != "indexed_copy"
        or scatter_call.kind != "indexed_copy"
        or transform_call.func is not transform
        or gather_call.func is not gather
        or scatter_call.func is not scatter
    ):
        return None
    if transform_call.kwargs.get("method", "auto") not in ("auto", "vulkan_native"):
        return None
    if gather_call.kwargs.get("method", "auto") not in ("auto", "vulkan_native"):
        return None
    if scatter_call.kwargs.get("method", "auto") not in ("auto", "vulkan_native"):
        return None

    src, tmp = transform_call.args
    gather_src, indices, gathered = gather_call.args
    scatter_src, scatter_indices, dst = scatter_call.args
    if tmp is not gather_src or gathered is not scatter_src or indices is not scatter_indices:
        return None
    if not (
        isinstance(src, Ndarray)
        and isinstance(tmp, Ndarray)
        and isinstance(indices, Ndarray)
        and isinstance(gathered, Ndarray)
        and isinstance(dst, Ndarray)
    ):
        return None
    # All three outputs remain observable. Aliasing requires the original
    # ordered operations, since a single dispatch has no global read barrier.
    writes = (tmp, gathered, dst)
    if any(_same_ndarray_storage(read, write) for read in (src, indices) for write in writes):
        return None
    if any(_same_ndarray_storage(write, other) for i, write in enumerate(writes) for other in writes[i + 1:]):
        return None
    if src.dtype != tmp.dtype or src.dtype != gathered.dtype or src.dtype != dst.dtype:
        return None
    if src.dtype not in (i32, f32, u32) or indices.dtype != i32:
        return None
    if any(getattr(array, "element_shape", ()) for array in (src, tmp, indices, gathered, dst)):
        return None
    src_shape = _shape_tuple(src)
    tmp_shape = _shape_tuple(tmp)
    indices_shape = _shape_tuple(indices)
    gathered_shape = _shape_tuple(gathered)
    dst_shape = _shape_tuple(dst)
    if (
        src_shape is None
        or tmp_shape is None
        or indices_shape is None
        or gathered_shape is None
        or dst_shape is None
        or len(src_shape) != 1
        or len(tmp_shape) != 1
        or len(indices_shape) != 1
        or len(gathered_shape) != 1
        or len(dst_shape) != 1
        or min(src_shape[0], indices_shape[0], dst_shape[0]) <= 0
        or src_shape != tmp_shape
        or indices_shape != gathered_shape
    ):
        return None

    value_type = _transform_value_type(src.dtype)
    if not _prog_available(prog, "vulkan_transform_available"):
        return None
    if not _prog_value_available(
        prog, "vulkan_transform_value_type_available", value_type
    ):
        return None
    method_name = IndexedTransformDefinition.method_name
    if not _prog_has(prog, method_name):
        return None
    definition = IndexedTransformDefinition(
        TransformDefinition(
            int(src_shape[0]),
            src.dtype,
            transform_call.kwargs.get("scale", 1),
            transform_call.kwargs.get("bias", 0),
        ),
        int(indices_shape[0]),
        int(dst_shape[0]),
    )
    return definition, (src, tmp, indices, gathered, dst)


def _try_build_vulkan_indexed_transform_sequence_plan(calls, prog, *, invoke, respect_preferences=True):
    resolved = _resolve_vulkan_indexed_transform_definition(calls, prog, respect_preferences=respect_preferences)
    if resolved is None:
        return None
    definition, objects = resolved
    transform = definition.transform
    call_args = tuple(array.arr for array in objects) + (transform.value_type, transform.scale, transform.bias)
    plan = _NativePrimitivePlan(
        "vulkan_native",
        definition.method_name,
        objects,
        definition.semantic_key,
        call_args,
        prog,
        transform.value_type,
        definition.index_size,
        definition=definition,
    )
    if invoke and plan.invoke(prog) is None:
        return None
    return plan


class PrimitiveSequence:
    """Prewarmed sequence of primitive calls.

    The sequence owns explicit workspaces for calls added through the typed
    helpers below. After ``prewarm()``, calls with native plans replay those
    plans directly and skip public-entry routing, shape checks, default
    workspace lookup, and native-plan lookup. Calls that do not produce a native
    plan fall back to the normal public function.
    """

    def __init__(self):
        self._calls = []
        self._fused_plan = None

    @property
    def call_count(self):
        return len(self._calls)

    @property
    def direct_plan_count(self):
        return sum(1 for call in self._calls if call.plan is not None)

    @property
    def fused_plan_count(self):
        return 1 if self._fused_plan is not None else 0

    @property
    def fused_plan_method(self):
        if self._fused_plan is None:
            return None
        return self._fused_plan.method_name

    @property
    def workspace_bytes_peak(self):
        total = 0
        seen = set()
        for call in self._calls:
            workspace = call.workspace
            if workspace is None or id(workspace) in seen:
                continue
            seen.add(id(workspace))
            total += int(getattr(workspace, "workspace_bytes_peak", 0))
        return total

    @property
    def workspaces(self):
        workspaces = []
        seen = set()
        for call in self._calls:
            workspace = call.workspace
            if workspace is None or id(workspace) in seen:
                continue
            seen.add(id(workspace))
            workspaces.append(workspace)
        return tuple(workspaces)

    def _add_call(self, kind, func, args, kwargs, workspace):
        self._fused_plan = None
        self._calls.append(_PrimitiveSequenceCall(kind, func, args, kwargs, workspace))
        return self

    def _as_graph_native_node(self):
        return _PrimitiveSequenceGraphNode(self)

    def _capture_fused_plan(self, prog, *, invoke):
        self._fused_plan = _try_build_vulkan_indexed_transform_sequence_plan(
            self._calls, prog, invoke=invoke
        )
        return self._fused_plan is not None

    def _invoke_fused_plan(self, prog):
        plan = self._fused_plan
        if plan is None or not plan.matches_program(prog):
            if not self._capture_fused_plan(prog, invoke=False):
                return False
            plan = self._fused_plan
        temp_bytes = plan.invoke(prog)
        if temp_bytes is None:
            self._fused_plan = None
            return False
        return True

    def prewarm(self, repeat=1):
        repeat = max(1, int(repeat))
        for _ in range(repeat):
            for call in self._calls:
                call.invoke_public()
        self._capture_fused_plan(_current_program(), invoke=True)
        return self

    def run(self, repeat=1):
        repeat = max(1, int(repeat))

        for _ in range(repeat):
            prog = _current_program()
            if self._invoke_fused_plan(prog):
                continue
            for call in self._calls:
                if not call.invoke_direct(prog):
                    call.invoke_public()
        return self

    def clear(self):
        for workspace in self.workspaces:
            _clear_workspace_safely(workspace)
        for call in self._calls:
            call.plan = None
        self._fused_plan = None
        return self

    def scan(self, input_arr, *, executor=None):
        if executor is None:
            executor = PrefixSumExecutor(_shape_numel(input_arr))
        return self._add_call(
            "scan", _primitive_sequence_scan, (input_arr,), {}, executor
        )

    def count_if(self, flags, *, method="auto", workspace=None):
        if workspace is None:
            workspace = CheckWorkspace(max_items=_shape_numel(flags))
        return self._add_call(
            "check", count_if, (flags,), {"method": method}, workspace
        )

    def any_if(self, flags, *, method="auto", workspace=None):
        if workspace is None:
            workspace = CheckWorkspace(max_items=_shape_numel(flags))
        return self._add_call(
            "check", any_if, (flags,), {"method": method}, workspace
        )

    def all_if(self, flags, *, method="auto", workspace=None):
        if workspace is None:
            workspace = CheckWorkspace(max_items=_shape_numel(flags))
        return self._add_call(
            "check", all_if, (flags,), {"method": method}, workspace
        )

    def nan_count(self, values, *, method="auto", workspace=None):
        if workspace is None:
            workspace = CheckWorkspace(max_items=_shape_numel(values))
        return self._add_call(
            "check", nan_count, (values,), {"method": method}, workspace
        )

    def inf_count(self, values, *, method="auto", workspace=None):
        if workspace is None:
            workspace = CheckWorkspace(max_items=_shape_numel(values))
        return self._add_call(
            "check", inf_count, (values,), {"method": method}, workspace
        )

    def all_finite(self, values, *, method="auto", workspace=None):
        if workspace is None:
            workspace = CheckWorkspace(max_items=_shape_numel(values))
        return self._add_call(
            "check", all_finite, (values,), {"method": method}, workspace
        )

    def index_bounds_check(
        self, indices, upper, *, lower=0, method="auto", workspace=None
    ):
        # Record the exact integer interval for both replay and AOT export.
        from math import ceil

        if workspace is None:
            workspace = CheckWorkspace(max_items=_shape_numel(indices))
        return self._add_call(
            "check",
            index_bounds_check,
            (indices, ceil(upper)),
            {"lower": ceil(lower), "method": method},
            workspace,
        )

    def max_abs(self, values, *, method="auto", workspace=None):
        if workspace is None:
            workspace = MetricWorkspace(max_items=_shape_numel(values))
        return self._add_call(
            "metric", max_abs, (values,), {"method": method}, workspace
        )

    def max_abs_delta(self, values, reference, *, method="auto", workspace=None):
        if workspace is None:
            workspace = MetricWorkspace(max_items=_shape_numel(values))
        return self._add_call(
            "metric",
            max_abs_delta,
            (values, reference),
            {"method": method},
            workspace,
        )

    def sort(
        self,
        keys,
        values=None,
        *,
        stable=True,
        descending=False,
        method="auto",
        precision="exact",
        workspace=None,
        nan_policy="last",
    ):
        if workspace is None:
            workspace = SortWorkspace(max_items=_shape_numel(keys))
        return self._add_call(
            "sort",
            sort,
            (keys, values),
            {
                "stable": stable,
                "descending": descending,
                "method": method,
                "precision": precision,
                "nan_policy": nan_policy,
            },
            workspace,
        )

    def sort_by_key(
        self,
        key_parts,
        values=None,
        *,
        stable=True,
        order="lexicographic",
        method="auto",
        workspace=None,
    ):
        if workspace is None:
            workspace = SortWorkspace(
                max_items=_shape_numel(_first_sort_key(key_parts))
            )
        return self._add_call(
            "sort_by_key",
            sort_by_key,
            (key_parts, values),
            {"stable": stable, "order": order, "method": method},
            workspace,
        )

    def reduce(self, values, output, *, op="sum", method="auto", workspace=None):
        if workspace is None:
            workspace = ReduceWorkspace(max_items=_shape_numel(values))
        return self._add_call(
            "reduce",
            reduce,
            (values, output),
            {"op": op, "method": method},
            workspace,
        )

    def histogram(self, values, bins, *, method="auto", workspace=None):
        if workspace is None:
            workspace = HistogramWorkspace(
                max_items=_shape_numel(values), max_bins=_shape_numel(bins)
            )
        return self._add_call(
            "histogram",
            histogram,
            (values, bins),
            {"method": method},
            workspace,
        )

    def transform(
        self, src, dst, *, scale=1, bias=0, method="auto", workspace=None
    ):
        if workspace is None:
            workspace = TransformWorkspace(max_items=_shape_numel(src))
        return self._add_call(
            "transform",
            transform,
            (src, dst),
            {"scale": scale, "bias": bias, "method": method},
            workspace,
        )

    def gather(self, src, indices, dst, *, method="auto", workspace=None):
        if workspace is None:
            workspace = IndexedCopyWorkspace(max_items=_shape_numel(indices))
        return self._add_call(
            "indexed_copy",
            gather,
            (src, indices, dst),
            {"method": method},
            workspace,
        )

    def scatter(self, src, indices, dst, *, method="auto", workspace=None):
        if workspace is None:
            workspace = IndexedCopyWorkspace(max_items=_shape_numel(indices))
        return self._add_call(
            "indexed_copy",
            scatter,
            (src, indices, dst),
            {"method": method},
            workspace,
        )

    def scatter_add(self, src, indices, dst, *, method="auto", workspace=None):
        if workspace is None:
            workspace = ScatterAddWorkspace(max_items=_shape_numel(indices))
        return self._add_call(
            "scatter_add",
            scatter_add,
            (src, indices, dst),
            {"method": method},
            workspace,
        )

    def compact(
        self, values, flags, output, count, *, method="auto", workspace=None
    ):
        if workspace is None:
            workspace = CompactWorkspace(max_items=_shape_numel(values))
        return self._add_call(
            "compact",
            compact,
            (values, flags, output, count),
            {"method": method},
            workspace,
        )

    def run_length_encode(
        self,
        keys,
        unique_keys,
        run_lengths,
        run_count,
        *,
        size=None,
        method="auto",
        workspace=None,
    ):
        if workspace is None:
            workspace = RunLengthWorkspace(max_items=_shape_numel(keys))
        return self._add_call(
            "run_length_encode",
            run_length_encode,
            (keys, unique_keys, run_lengths, run_count),
            {"size": size, "method": method},
            workspace,
        )

    def unique(
        self,
        values,
        output,
        count,
        *,
        mode="consecutive",
        size=None,
        method="auto",
        workspace=None,
    ):
        if workspace is None:
            workspace = RunLengthWorkspace(max_items=_shape_numel(values))
        return self._add_call(
            "unique",
            unique,
            (values, output, count),
            {"mode": mode, "size": size, "method": method},
            workspace,
        )

    def unique_by_key(
        self,
        keys,
        values,
        unique_keys,
        unique_values,
        count,
        *,
        mode="consecutive",
        size=None,
        method="auto",
        workspace=None,
    ):
        if workspace is None:
            workspace = RunLengthWorkspace(max_items=_shape_numel(keys))
        return self._add_call(
            "unique_by_key",
            unique_by_key,
            (keys, values, unique_keys, unique_values, count),
            {"mode": mode, "size": size, "method": method},
            workspace,
        )

    def segmented_reduce(
        self,
        values,
        layout,
        output,
        *,
        op="sum",
        method="auto",
        workspace=None,
    ):
        if workspace is None:
            workspace = SegmentedWorkspace(
                max_items=layout.capacity,
                max_segments=layout.num_segments,
            )
        return self._add_call(
            "segmented_reduce",
            segmented_reduce,
            (values, layout, output),
            {"op": op, "method": method},
            workspace,
        )

    def segmented_scan(
        self,
        values,
        layout,
        output,
        *,
        inclusive=True,
        op="sum",
        method="auto",
        workspace=None,
    ):
        if workspace is None:
            workspace = SegmentedWorkspace(
                max_items=layout.capacity,
                max_segments=layout.num_segments,
            )
        return self._add_call(
            "segmented_scan",
            segmented_scan,
            (values, layout, output),
            {"inclusive": inclusive, "op": op, "method": method},
            workspace,
        )

    def bucket_builder(
        self, keys, values, offsets, output, *, method="auto", workspace=None
    ):
        if workspace is None:
            workspace = BucketBuilderWorkspace(
                max_items=_shape_numel(keys), max_bins=_shape_numel(offsets)
            )
        return self._add_call(
            "bucket_builder",
            bucket_builder,
            (keys, values, offsets, output),
            {"method": method},
            workspace,
        )

    def grouped_reduce(
        self, keys, values, output, *, op="sum", method="auto", workspace=None
    ):
        if workspace is None:
            workspace = GroupedReduceWorkspace(
                max_items=_shape_numel(keys), max_groups=_shape_numel(output)
            )
        return self._add_call(
            "grouped_reduce",
            grouped_reduce,
            (keys, values, output),
            {"op": op, "method": method},
            workspace,
        )


def primitive_sequence():
    return PrimitiveSequence()


class _PrimitiveSequenceGraphExecutable(NativeGraphExecutable):
    def __init__(self, sequence):
        self.sequence = sequence

    def prewarm(self):
        self.sequence.prewarm()
        return self

    def run(self):
        self.sequence.run()

    def _export_aot(self, context):
        from taichi_forge.algorithms._exports._sequence_export import export_sequence

        export_sequence(self.sequence, context)

    def _capture_component(self, capture):
        from taichi_forge.algorithms._prepared._component_sort import capture_sequence

        return capture_sequence(self.sequence, capture)

    def _record_component_graph(self, builder, capture, **options):
        from taichi_forge.algorithms._prepared._component_unique import record_sequence

        return record_sequence(self.sequence, builder, capture, **options)

    @property
    def debug_info(self):
        return {
            "kind": "primitive_sequence",
            "call_count": self.sequence.call_count,
            "direct_plan_count": self.sequence.direct_plan_count,
            "fused_plan_count": self.sequence.fused_plan_count,
            "fused_plan_method": self.sequence.fused_plan_method,
            "workspace_bytes_peak": self.sequence.workspace_bytes_peak,
        }


class _PrimitiveSequenceGraphNode(NativeGraphNode):
    def __init__(self, sequence):
        self.sequence = sequence

    def compile(self):
        return _PrimitiveSequenceGraphExecutable(self.sequence)

# Legacy spellings are aliases, so prepared calls, AD and instrumentation
# see the same callable through either public entry point.
experimental_compact = compact
experimental_run_length_encode = run_length_encode
experimental_unique = unique
experimental_unique_by_key = unique_by_key
experimental_segmented_reduce = segmented_reduce
experimental_segmented_scan = segmented_scan
experimental_reduce = reduce
experimental_histogram = histogram
experimental_transform = transform
experimental_gather = gather
experimental_scatter = scatter
experimental_scatter_add = scatter_add
experimental_bucket_builder = bucket_builder
experimental_grouped_reduce = grouped_reduce

__all__ = [
    "PRIMITIVE_DEPENDENCY_CLASSES",
    "PRIMITIVE_CAPABILITY_SCHEMA_VERSION",
    "PrimitiveMethodCapability",
    "PrimitiveADCapability",
    "PrimitiveAOTRoute",
    "PrimitiveOperandCapability",
    "PrimitiveCapability",
    "ResolvedPrimitiveMethod",
    "ResolvedPrimitiveCapability",
    "primitive_capability",
    "primitive_capabilities",
    "resolve_primitive_capability",
    "parallel_sort",
    "sort",
    "sort_by_key",
    "SortWorkspace",
    "PrefixSumExecutor",
    "CompactWorkspace",
    "RunLengthWorkspace",
    "SegmentedLayout",
    "SegmentedWorkspace",
    "ReduceWorkspace",
    "CheckWorkspace",
    "DeviceCheckResult",
    "MetricWorkspace",
    "DeviceMetricResult",
    "HistogramWorkspace",
    "TransformWorkspace",
    "IndexedCopyWorkspace",
    "ScatterAddWorkspace",
    "BucketBuilderWorkspace",
    "GroupedReduceWorkspace",
    "PrimitiveSequence",
    "primitive_sequence",
    "legacy_helper_auto_fallback_enabled",
    "set_legacy_helper_auto_fallback_enabled",
    "reset_legacy_helper_auto_fallback_policy",
    "legacy_helper_fallback_counting_enabled",
    "set_legacy_helper_fallback_counting_enabled",
    "clear_legacy_helper_fallback_counts",
    "get_legacy_helper_fallback_counts",
    "clear_primitive_diagnostics",
    "set_primitive_diagnostics_enabled",
    "get_primitive_diagnostics",
    "get_primitive_runtime_diagnostics",
    "get_primitive_workspace_statistics",
    "clear_default_workspaces",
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
    "experimental_compact",
    "experimental_run_length_encode",
    "experimental_unique",
    "experimental_unique_by_key",
    "experimental_segmented_reduce",
    "experimental_segmented_scan",
    "experimental_reduce",
    "experimental_histogram",
    "experimental_transform",
    "experimental_gather",
    "experimental_scatter",
    "experimental_scatter_add",
    "experimental_bucket_builder",
    "experimental_grouped_reduce",
    "count_if",
    "any_if",
    "all_if",
    "nan_count",
    "inf_count",
    "all_finite",
    "index_bounds_check",
    "max_abs",
    "max_abs_delta",
    "check",
]
