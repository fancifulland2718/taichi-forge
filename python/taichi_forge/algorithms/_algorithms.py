import os
import threading
import warnings
from collections import OrderedDict

import numpy as np

from taichi_forge.algorithms._consecutive_definition import head_kernel as _consecutive_head_kernel
from taichi_forge._lib import core as _ti_core
from taichi_forge.algorithms._autodiff import (
    is_fwd_mode_active,
    is_tape_active,
    native_autodiff_method,
    native_primitive_ad,
    reject_unsupported_automatic_ad,
)
from taichi_forge.algorithms._primitive_capabilities import (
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
from taichi_forge.algorithms._primitive_definitions import (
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
    blit_from_field_to_field,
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
    scan_add_inclusive,
    scan_add_inclusive_cuda,
    scan_add_inclusive_ndarray,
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
    sort_stage,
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
    uniform_add,
    uniform_add_cuda,
    uniform_add_ndarray,
    warp_shfl_up_i32,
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
from taichi_forge.lang.kernel_impl import data_oriented
from taichi_forge.lang.matrix import Matrix, MatrixField, MatrixNdarray, VectorNdarray
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.lang.runtime_ops import sync
from taichi_forge.lang.simt import subgroup
from taichi_forge.graph._native import NativeGraphExecutable, NativeGraphNode
from taichi_forge.types.primitive_types import f32, f64, i32, i64, u32, u64

_CUDA_CUB_SORT_METHODS = {"cuda_cub_native", "cuda_cub_split32", "cuda_cub_u32"}
_CUDA_TOOLKIT_REFERENCE_METHODS = _CUDA_CUB_SORT_METHODS | {"cuda_cub"}
_SUPPORTED_SORT_METHODS = supported_primitive_methods("sort")
_SUPPORTED_SORT_PRECISIONS = {"exact"}
_SUPPORTED_NAN_POLICIES = {"last", "bitwise"}
_SORT_KEY_DTYPES = (u32, i32, f32, u64, i64, f64)
_SORT_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)
_SORT_KEY_TYPE = {u32: 0, i32: 1, f32: 2, u64: 3, i64: 4, f64: 5}
_SORT_VALUE_TYPE = {i32: 0, f32: 1, u32: 2, u64: 3, i64: 4, f64: 5}
_SUPPORTED_COMPACT_METHODS = supported_primitive_methods("compact")
_SUPPORTED_RLE_METHODS = supported_primitive_methods("run_length_encode")
_SUPPORTED_SEGMENTED_REDUCE_METHODS = supported_primitive_methods(
    "segmented_reduce"
)
_SUPPORTED_SEGMENTED_SCAN_METHODS = supported_primitive_methods("segmented_scan")
_SEGMENTED_SCAN_CUDA_GLOBAL_MIN_ITEMS = 1 << 16
_SEGMENTED_SCAN_CUDA_GLOBAL_MIN_SEGMENT_LENGTH = 1 << 12
_SUPPORTED_REDUCE_METHODS = supported_primitive_methods("reduce")
_REDUCE_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)
_REDUCE_FIELD_DTYPES = (i32, f32)
_SUPPORTED_CHECK_METHODS = supported_primitive_methods("check")
_CHECK_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)
_CHECK_INTEGER_DTYPES = (u32, i32, u64, i64)
_SUPPORTED_METRIC_METHODS = supported_primitive_methods("metric")
_METRIC_VALUE_DTYPES = (f32, f64)
_SUPPORTED_TRANSFORM_METHODS = supported_primitive_methods("transform")
_SUPPORTED_INDEXED_COPY_METHODS = supported_primitive_methods("gather")
_INDEXED_COPY_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)
_INDEXED_COPY_KERNEL_DTYPES = (i32, f32)
_SUPPORTED_SCATTER_ADD_METHODS = supported_primitive_methods("scatter_add")
_SCATTER_ADD_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)
_SCATTER_ADD_FIELD_DTYPES = (i32, f32)
_SUPPORTED_BUCKET_BUILDER_METHODS = supported_primitive_methods("bucket_builder")
_BUCKET_BUILDER_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)
_BUCKET_BUILDER_FIELD_DTYPES = (i32,)
_SUPPORTED_GROUPED_REDUCE_METHODS = supported_primitive_methods("grouped_reduce")
_GROUPED_REDUCE_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)
_GROUPED_REDUCE_FIELD_DTYPES = (i32,)
_SCAN_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)
_HISTOGRAM_VALUE_DTYPES = (i32, u32)
_HISTOGRAM_BIN_DTYPES = (i32, i64)
_SUPPORTED_HISTOGRAM_METHODS = supported_primitive_methods("histogram")
_REDUCE_FIELD_PRIVATE_MIN_N = 65536
_REDUCE_FIELD_PRIVATE_CHUNK_SIZE = 2048
_HISTOGRAM_FIELD_PRIVATE_MIN_N = 65536
_HISTOGRAM_FIELD_PRIVATE_MAX_BINS = 512
_HISTOGRAM_FIELD_PRIVATE_CHUNK_SIZE = 2048
_LEGACY_HELPER_AUTO_FALLBACK_ENV = "TAICHI_FORGE_LEGACY_HELPER_AUTO_FALLBACK"
_legacy_helper_auto_fallback_enabled = None
_legacy_helper_fallback_counting_enabled = False
_legacy_helper_fallback_counts = {}
_primitive_diagnostics_enabled = bool(
    int(os.environ.get("TAICHI_FORGE_PRIMITIVE_DIAGNOSTICS", "0"))
)
_primitive_diagnostic_counts = {}
_primitive_provider_fallback_counts = {}
_primitive_diagnostics_lock = threading.RLock()


def _warn_cuda_toolkit_reference_method(method):
    if method not in _CUDA_TOOLKIT_REFERENCE_METHODS:
        return
    warnings.warn(
        f"method={method!r} is a deprecated CUDA Toolkit reference path. "
        "Application code should use method='auto' or method='cuda_device'; "
        "reference methods are absent from standard runtime wheels and may be "
        "removed in a future release.",
        DeprecationWarning,
        stacklevel=3,
    )
_NATIVE_PRIMITIVE_PROG_METHOD_PREFIXES = (
    "cpu_",
    "cuda_",
    "cuda_cub_",
    "cuda_device_",
    "vulkan_",
)
_NATIVE_PRIMITIVE_PROG_METHOD_TOKENS = (
    "add_merge",
    "bucket",
    "check_count",
    "compact",
    "copy",
    "fill",
    "gather",
    "grouped_reduce",
    "histogram",
    "indexed_copy",
    "radix_sort",
    "metric_reduce",
    "reduce",
    "scan",
    "scatter",
    "sort",
    "transform",
    "workspace",
    "zero_dense",
)
_NATIVE_PRIMITIVE_AVAILABLE_BY_ARCH = {
    cuda: (
        "cuda_device_histogram_available",
        "cuda_device_compact_available",
        "cuda_device_reduce_available",
        "cuda_device_radix_sort_available",
        "cuda_device_scan_available",
        "cuda_cub_histogram_available",
        "cuda_cub_radix_sort_available",
        "cuda_cub_check_count_available",
        "cuda_cub_metric_reduce_available",
        "cuda_cub_reduce_available",
        "cuda_cub_scan_available",
        "cuda_cub_select_available",
        "cuda_device_add_merge_available",
        "cuda_device_bucket_builder_available",
        "cuda_device_check_count_available",
        "cuda_device_grouped_reduce_available",
        "cuda_device_indexed_copy_available",
        "cuda_device_metric_reduce_available",
        "cuda_device_scatter_add_available",
        "cuda_device_transform_available",
        "cuda_toolkit_transform_available",
    ),
    vulkan: (
        "vulkan_add_merge_available",
        "vulkan_bucket_builder_available",
        "vulkan_check_count_available",
        "vulkan_compact_available",
        "vulkan_grouped_reduce_available",
        "vulkan_histogram_available",
        "vulkan_indexed_copy_available",
        "vulkan_metric_reduce_available",
        "vulkan_radix_sort_available",
        "vulkan_reduce_available",
        "vulkan_scan_available",
        "vulkan_scatter_add_available",
        "vulkan_transform_available",
    ),
    x64: (
        "cpu_add_merge_available",
        "cpu_bucket_builder_available",
        "cpu_check_count_available",
        "cpu_compact_available",
        "cpu_grouped_reduce_available",
        "cpu_histogram_available",
        "cpu_indexed_copy_available",
        "cpu_metric_reduce_available",
        "cpu_reduce_available",
        "cpu_scan_available",
        "cpu_scatter_add_available",
        "cpu_stable_sort_available",
        "cpu_transform_available",
    ),
    arm64: (
        "cpu_add_merge_available",
        "cpu_bucket_builder_available",
        "cpu_check_count_available",
        "cpu_compact_available",
        "cpu_grouped_reduce_available",
        "cpu_histogram_available",
        "cpu_indexed_copy_available",
        "cpu_reduce_available",
        "cpu_scan_available",
        "cpu_scatter_add_available",
        "cpu_stable_sort_available",
        "cpu_transform_available",
    ),
}
_NATIVE_PRIMITIVE_VALUE_AVAILABLE_BY_ARCH = {
    cuda: (
        ("cuda_device_indexed_copy_payload_available", (4,)),
        ("cuda_device_indexed_copy_payload_available", (8,)),
    ),
    vulkan: tuple(
        (name, args)
        for name in (
            "vulkan_add_merge_value_type_available",
            "vulkan_bucket_builder_value_type_available",
            "vulkan_check_count_value_type_available",
            "vulkan_grouped_reduce_atomic_value_type_available",
            "vulkan_grouped_reduce_value_type_available",
            "vulkan_metric_reduce_value_type_available",
            "vulkan_reduce_value_type_available",
            "vulkan_scan_value_type_available",
            "vulkan_scatter_add_value_type_available",
            "vulkan_transform_value_type_available",
        )
        for args in ((0,), (1,), (2,), (3,), (4,), (5,))
    )
    + tuple(
        ("vulkan_histogram_value_type_available", args)
        for args in ((0, 0), (2, 0), (0, 4), (2, 4))
    ),
}


def _aggregation_backend_for_method(
    method,
    *,
    cuda_native=(),
    cuda_two_level=(),
    vulkan_native=(),
    vulkan_two_level=(),
    cpu_native=(),
    cpu_two_level=(),
    generic_two_level=("two_level",),
    allow_auto=True,
):
    """Map an aggregation strategy method to the current backend family.

    This is a Python routing helper only. It does not lower IR or allocate
    device work, so it keeps the DSL strategy layer separate from backend
    implementation cost.
    """

    arch = current_cfg().arch
    if arch == cuda:
        if (allow_auto and method == "auto") or method in cuda_native:
            return "cuda_native"
        if method in generic_two_level or method in cuda_two_level:
            return "cuda_two_level"
    if arch == vulkan:
        if (allow_auto and method == "auto") or method in vulkan_native:
            return "vulkan_native"
        if method in generic_two_level or method in vulkan_two_level:
            return "vulkan_two_level"
    if arch in [x64, arm64]:
        if (allow_auto and method == "auto") or method in cpu_native:
            return "cpu_native"
        if method in generic_two_level or method in cpu_two_level:
            return "cpu_two_level"
    return None


def _env_legacy_helper_auto_fallback_enabled():
    value = os.environ.get(_LEGACY_HELPER_AUTO_FALLBACK_ENV)
    if value is None:
        return True
    normalized = value.strip().lower()
    if normalized in ("0", "false", "off", "no", "native", "native_only", "strict"):
        return False
    if normalized in ("1", "true", "on", "yes", "legacy", "fallback"):
        return True
    return True


def legacy_helper_auto_fallback_enabled():
    global _legacy_helper_auto_fallback_enabled
    if _legacy_helper_auto_fallback_enabled is not None:
        return _legacy_helper_auto_fallback_enabled
    _legacy_helper_auto_fallback_enabled = _env_legacy_helper_auto_fallback_enabled()
    return _legacy_helper_auto_fallback_enabled


def set_legacy_helper_auto_fallback_enabled(enabled):
    global _legacy_helper_auto_fallback_enabled
    _legacy_helper_auto_fallback_enabled = bool(enabled)


def reset_legacy_helper_auto_fallback_policy():
    global _legacy_helper_auto_fallback_enabled
    _legacy_helper_auto_fallback_enabled = None


def clear_legacy_helper_fallback_counts():
    with _primitive_diagnostics_lock:
        _legacy_helper_fallback_counts.clear()


def legacy_helper_fallback_counting_enabled():
    return _legacy_helper_fallback_counting_enabled


def set_legacy_helper_fallback_counting_enabled(enabled, clear=False):
    global _legacy_helper_fallback_counting_enabled
    _legacy_helper_fallback_counting_enabled = bool(enabled)
    if clear:
        clear_legacy_helper_fallback_counts()


def get_legacy_helper_fallback_counts(reset=False):
    with _primitive_diagnostics_lock:
        counts = dict(_legacy_helper_fallback_counts)
        if reset:
            _legacy_helper_fallback_counts.clear()
    return counts


def _record_legacy_helper_fallback(op_name, method, explicit_method):
    if method == "auto" and not legacy_helper_auto_fallback_enabled():
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic(
                "provider.rejection.legacy_helper_auto_disabled"
            )
        raise RuntimeError(
            f"{op_name} method='auto' reached legacy Taichi-kernel fallback, "
            "but auto fallback is disabled. Use an available native method, "
            f"pass method='{explicit_method}' explicitly, or re-enable "
            f"{_LEGACY_HELPER_AUTO_FALLBACK_ENV}."
        )
    key = (op_name, method)
    with _primitive_diagnostics_lock:
        if _primitive_diagnostics_enabled:
            fallback_key = (op_name, method, explicit_method)
            _primitive_provider_fallback_counts[fallback_key] = (
                _primitive_provider_fallback_counts.get(fallback_key, 0) + 1
            )
        if _legacy_helper_fallback_counting_enabled:
            _legacy_helper_fallback_counts[key] = (
                _legacy_helper_fallback_counts.get(key, 0) + 1
            )


def _should_record_legacy_helper_fallback(method):
    return method == "auto" or _legacy_helper_fallback_counting_enabled


def clear_primitive_diagnostics():
    with _primitive_diagnostics_lock:
        _primitive_diagnostic_counts.clear()
        _primitive_provider_fallback_counts.clear()


def set_primitive_diagnostics_enabled(enabled, clear=False):
    global _primitive_diagnostics_enabled
    with _primitive_diagnostics_lock:
        _primitive_diagnostics_enabled = bool(enabled)
        if clear:
            _primitive_diagnostic_counts.clear()
            _primitive_provider_fallback_counts.clear()


def get_primitive_diagnostics(reset=False):
    with _primitive_diagnostics_lock:
        counts = dict(_primitive_diagnostic_counts)
        if reset:
            _primitive_diagnostic_counts.clear()
            _primitive_provider_fallback_counts.clear()
    return counts


def _record_primitive_diagnostic(name, amount=1):
    with _primitive_diagnostics_lock:
        _primitive_diagnostic_counts[name] = (
            _primitive_diagnostic_counts.get(name, 0) + amount
        )


def _primitive_provider_dependency_class(name):
    if name.startswith(("cuda_cub_", "cuda_toolkit_")):
        return "toolkit_reference"
    if name.startswith("cuda_device_"):
        return "driver_only"
    return "none"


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
        enabled = _primitive_diagnostics_enabled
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


def _is_opaque_raw_payload(arr):
    return isinstance(arr, StructNdarray)


def _is_struct_scalar_member_view(arr):
    return isinstance(arr, StructNdarrayScalarMemberView)


def _is_struct_tensor_member_view(arr):
    return isinstance(arr, StructNdarrayTensorMemberView)


def _is_matrix_field(arr):
    return isinstance(arr, MatrixField)


_PROG_METHOD_MISSING = object()


def _is_native_primitive_prog_method_name(name):
    return name.startswith(_NATIVE_PRIMITIVE_PROG_METHOD_PREFIXES) and any(
        token in name for token in _NATIVE_PRIMITIVE_PROG_METHOD_TOKENS
    )


class _ProgramCapabilityCache:
    """Python-side pybind capability cache for one live Program.

    The cache only memoizes Python attribute lookup and side-effect-free
    availability predicates. It does not compile Taichi kernels, create backend
    resources, or keep a strong reference to the Program object.
    """

    __slots__ = (
        "_has",
        "_method_descriptor",
        "_available",
        "_value_available",
        "_descriptors_preloaded",
    )

    def __init__(self):
        self._has = {}
        self._method_descriptor = {}
        self._available = {}
        self._value_available = {}
        self._descriptors_preloaded = False

    def preload_method_descriptors(self, prog):
        if self._descriptors_preloaded:
            return
        prog_type = type(prog)
        for name in dir(prog_type):
            if not _is_native_primitive_prog_method_name(name):
                continue
            descriptor = getattr(prog_type, name, None)
            if descriptor is None:
                continue
            self._has[name] = True
            self._method_descriptor[name] = descriptor
        self._descriptors_preloaded = True

    def has(self, prog, name):
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("program_capability.has.calls")
        cached = self._has.get(name)
        if cached is None:
            if _primitive_diagnostics_enabled:
                _record_primitive_diagnostic("program_capability.has.probes")
            cached = hasattr(prog, name)
            self._has[name] = cached
        return cached

    def method_descriptor(self, prog, name):
        if not self.has(prog, name):
            return None
        cached = self._method_descriptor.get(name, _PROG_METHOD_MISSING)
        if cached is _PROG_METHOD_MISSING:
            if _primitive_diagnostics_enabled:
                _record_primitive_diagnostic("program_capability.descriptor.probes")
            cached = getattr(type(prog), name, None)
            self._method_descriptor[name] = cached
        return cached

    def method(self, prog, name):
        if not self.has(prog, name):
            return None
        return getattr(prog, name)

    def invoke_method_result(self, prog, name, *args):
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("program_method.invoke.calls")
            _record_primitive_diagnostic(f"program_method.invoke.{name}")
        descriptor = self.method_descriptor(prog, name)
        if descriptor is not None:
            return descriptor(prog, *args)
        method = self.method(prog, name)
        if method is None:
            if _primitive_diagnostics_enabled:
                _record_primitive_diagnostic("program_method.invoke.missing")
            return _PROG_METHOD_MISSING
        return method(*args)

    def invoke_method(self, prog, name, *args):
        result = self.invoke_method_result(prog, name, *args)
        if result is _PROG_METHOD_MISSING:
            return False, None
        return True, result

    def available(self, prog, name):
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("program_capability.available.calls")
        if not self.has(prog, name):
            return False
        cached = self._available.get(name)
        if cached is None:
            if _primitive_diagnostics_enabled:
                _record_primitive_diagnostic("program_capability.available.probes")
            cached = bool(getattr(prog, name)())
            self._available[name] = cached
        return cached

    def value_available(self, prog, name, *args, default_if_missing=True):
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("program_capability.value_available.calls")
        if not self.has(prog, name):
            return default_if_missing
        key = (name, tuple(args))
        cached = self._value_available.get(key)
        if cached is None:
            if _primitive_diagnostics_enabled:
                _record_primitive_diagnostic("program_capability.value_available.probes")
            cached = bool(getattr(prog, name)(*args))
            self._value_available[key] = cached
        return cached


_program_capability_caches = {}
_active_program_capability_key = None
_active_program_capability_cache = None


def _current_program():
    return get_runtime().prog


def _clear_program_capability_caches():
    global _active_program_capability_key, _active_program_capability_cache
    _program_capability_caches.clear()
    _active_program_capability_key = None
    _active_program_capability_cache = None


def _program_capabilities(prog=None):
    global _active_program_capability_key, _active_program_capability_cache

    runtime = get_runtime()
    if prog is None:
        prog = runtime.prog
    key = (id(runtime), id(prog), current_cfg().arch)
    if key == _active_program_capability_key:
        return _active_program_capability_cache
    cache = _program_capability_caches.get(key)
    if cache is None:
        if len(_program_capability_caches) > 16:
            _clear_program_capability_caches()
        cache = _ProgramCapabilityCache()
        _program_capability_caches[key] = cache
    _active_program_capability_key = key
    _active_program_capability_cache = cache
    return cache


def _prog_has(prog, name):
    return _program_capabilities(prog).has(prog, name)


def _prog_method_descriptor(prog, name):
    return _program_capabilities(prog).method_descriptor(prog, name)


def _prog_method(prog, name):
    method = _program_capabilities(prog).method(prog, name)
    if (
        method is None
        or not _primitive_diagnostics_enabled
        or not _is_native_primitive_prog_method_name(name)
    ):
        return method

    def invoke_with_diagnostics(*args, **kwargs):
        _record_primitive_diagnostic("program_method.invoke.calls")
        _record_primitive_diagnostic(f"program_method.invoke.{name}")
        return method(*args, **kwargs)

    return invoke_with_diagnostics


def _invoke_prog_method_result(prog, name, *args):
    return _program_capabilities(prog).invoke_method_result(prog, name, *args)


def _invoke_prog_method(prog, name, *args):
    return _program_capabilities(prog).invoke_method(prog, name, *args)


def _prog_available(prog, name):
    return _program_capabilities(prog).available(prog, name)


def _prog_value_available(prog, name, *args, default_if_missing=True):
    return _program_capabilities(prog).value_available(
        prog, name, *args, default_if_missing=default_if_missing
    )


def _call_optional_prog_method(prog, name, *args):
    result = _invoke_prog_method_result(prog, name, *args)
    if result is _PROG_METHOD_MISSING:
        return None
    return result


def initialize_native_primitive_dispatch(prog=None):
    """Pre-resolve native primitive pybind capabilities for the active Program.

    This is called from ``ti.init()`` when the algorithms module is loaded. It
    moves pybind descriptor lookup and side-effect-free availability probes to
    program initialization, so hot public primitive calls mostly reuse cached
    dispatch metadata instead of repeatedly probing the Program object.
    """

    if prog is None:
        prog = _current_program()
    if prog is None:
        return
    cache = _program_capabilities(prog)
    cache.preload_method_descriptors(prog)
    arch = current_cfg().arch
    for name in _NATIVE_PRIMITIVE_AVAILABLE_BY_ARCH.get(arch, ()):
        cache.available(prog, name)
    for name, args in _NATIVE_PRIMITIVE_VALUE_AVAILABLE_BY_ARCH.get(arch, ()):
        cache.value_available(prog, name, *args, default_if_missing=False)


def _primitive_backend_name(arch):
    if arch == cuda:
        return "cuda"
    if arch == vulkan:
        return "vulkan"
    if arch in (x64, arm64):
        return "cpu"
    return str(arch)


def resolve_primitive_capability(name):
    """Resolve Program-level providers for one static primitive contract.

    The result intentionally stops before request validation. A true
    program_available value means that the active Program exposes the provider,
    not that every dtype, rank, layout, or storage combination is accepted.
    Public primitive calls remain the source of truth for a concrete request.
    """

    capability = primitive_capability(name)
    prog = _current_program()
    if prog is None:
        raise TaichiRuntimeError(
            "resolve_primitive_capability() requires ti.init(); use "
            "primitive_capability() for the backend-independent contract"
        )
    backend = _primitive_backend_name(current_cfg().arch)
    resolved = []
    auto_index = None
    for method in capability.methods:
        if backend not in method.backends:
            continue
        if method.name == "auto":
            auto_index = len(resolved)
            program_available = False
        elif method.provider_probes:
            program_available = all(
                _prog_available(prog, probe) for probe in method.provider_probes
            )
        else:
            program_available = True
        resolved.append(
            ResolvedPrimitiveMethod(
                method=method.name,
                backend=backend,
                program_available=program_available,
                provider_probes=method.provider_probes,
                implementation=method.implementation,
                input_dependent=method.input_dependent,
                dependency_class=method.dependency_class,
            )
        )
    if auto_index is not None:
        auto_available = any(
            method.program_available
            for index, method in enumerate(resolved)
            if index != auto_index
        )
        auto_method = resolved[auto_index]
        resolved[auto_index] = ResolvedPrimitiveMethod(
            method=auto_method.method,
            backend=auto_method.backend,
            program_available=auto_available,
            provider_probes=auto_method.provider_probes,
            implementation=auto_method.implementation,
            input_dependent=auto_method.input_dependent,
            dependency_class=auto_method.dependency_class,
        )
    return ResolvedPrimitiveCapability(
        schema_version=capability.schema_version,
        backend=backend,
        contract=capability,
        methods=tuple(resolved),
    )


class _PrimitiveView:
    __slots__ = (
        "storage",
        "arr",
        "description",
        "dtype",
        "shape",
        "element_shape",
        "payload_arr",
        "offset",
        "stride",
        "snode",
    )

    def __init__(
        self,
        storage,
        arr,
        dtype,
        shape,
        element_shape=(),
        payload_arr=None,
        offset=0,
        stride=0,
        snode=None,
        description=None,
    ):
        self.storage = storage
        self.arr = arr
        self.description = description
        self.dtype = dtype
        self.shape = shape
        self.element_shape = element_shape
        self.payload_arr = payload_arr
        self.offset = offset
        self.stride = stride
        self.snode = snode

    @property
    def is_plain_ndarray(self):
        return self.storage == "ndarray"

    @property
    def is_struct_scalar_member(self):
        return self.storage == "struct_scalar_member"

    @property
    def is_struct_tensor_member(self):
        return self.storage == "struct_tensor_member"

    @property
    def is_dense_field(self):
        return self.storage == "dense_field"

    @property
    def is_scalar_field(self):
        return self.storage == "scalar_field"

    @property
    def is_native_numeric_dense(self):
        return self.is_plain_ndarray or self.is_struct_scalar_member

    @property
    def num_elements(self):
        if len(self.shape) == 0:
            return 1
        return int(np.prod(self.shape, dtype=np.int64))


class _NativePrimitivePlan:
    """Cached native call for a proven primitive view.

    This is intentionally a Python-side plan only. It does not generate Taichi
    IR, does not enter offline cache keys, and does not change the C++ ABI.
    """

    __slots__ = (
        "backend",
        "method_name",
        "objects",
        "object_keys",
        "semantic_key",
        "call_args",
        "prog_id",
        "method_descriptor",
        "definition",
        "value_type",
        "n",
    )

    def __init__(
        self,
        backend,
        method_name,
        objects,
        semantic_key,
        call_args,
        prog,
        value_type,
        n,
        definition=None,
    ):
        self.definition = definition
        self.backend = backend
        self.method_name = method_name
        self.objects = tuple(objects)
        self.semantic_key = tuple(semantic_key)
        self.call_args = tuple(call_args)
        self.prog_id = id(prog)
        self.method_descriptor = _prog_method_descriptor(prog, method_name)
        self.value_type = value_type
        self.n = int(n)
        self.object_keys = tuple(
            _primitive_plan_object_key(obj) for obj in self.objects
        )

    def matches_request(self, backend, objects, semantic_key):
        if self.backend != backend or self.semantic_key != tuple(semantic_key):
            return False
        objects = tuple(objects)
        if len(self.objects) != len(objects):
            return False
        if all(cached is current for cached, current in zip(self.objects, objects)):
            return True
        object_keys = tuple(_primitive_plan_object_key(obj) for obj in objects)
        return self._object_keys() == object_keys

    def matches_hot_request(self, backend, objects):
        """Fast exact-object match for steady-state replay.

        The full cache-key path below supports wrapper reconstruction and is
        still used on misses. This path intentionally mirrors a warmed JIT
        kernel launch: same objects, same prepared native plan, then launch.
        """

        if self.backend != backend:
            return False
        return _same_exact_objects(self.objects, objects)

    def cache_key(self):
        return (self.backend, self._object_keys(), self.semantic_key)

    def execution_key(self):
        return self.cache_key()

    def _object_keys(self):
        return self.object_keys

    def matches_program(self, prog):
        return id(prog) == self.prog_id

    def invoke(self, prog):
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.invoke.calls")
            _record_primitive_diagnostic(f"native_plan.invoke.{self.method_name}")
        if self.method_descriptor is not None:
            temp_bytes = self.method_descriptor(prog, *self.call_args)
        else:
            temp_bytes = _invoke_prog_method_result(
                prog, self.method_name, *self.call_args
            )
            if temp_bytes is _PROG_METHOD_MISSING:
                if _primitive_diagnostics_enabled:
                    _record_primitive_diagnostic("native_plan.invoke.missing")
                return None
        return 0 if temp_bytes is None else temp_bytes


class _NativePrimitivePlanGraphExecutable(NativeGraphExecutable):
    def __init__(self, plan, kind):
        self.plan = plan
        self.kind = kind

    def prewarm(self):
        self.run()
        return self

    def _export_aot(self, context):
        from taichi_forge.algorithms._diagnostic_export import export_result_plan

        export_result_plan(self, context)

    def run(self):
        prog = _current_program()
        if not self.plan.matches_program(prog) or self.plan.invoke(prog) is None:
            raise RuntimeError(
                f"{self.kind} native graph node is not valid for the current runtime."
            )

    @property
    def debug_info(self):
        return {
            "kind": self.kind,
            "backend": self.plan.backend,
            "method": self.plan.method_name,
            "value_type": self.plan.value_type,
            "n": self.plan.n,
        }


class _NativePrimitivePlanGraphNode(NativeGraphNode):
    def __init__(self, plan, kind):
        self.plan = plan
        self.kind = kind

    def compile(self):
        return _NativePrimitivePlanGraphExecutable(self.plan, self.kind)


def _primitive_stage_signature(plans):
    return tuple(
        (plan.backend, plan.method_name, plan.semantic_key, plan.value_type, plan.n)
        for plan in plans
    )


def _has_sequence_len(items):
    try:
        len(items)
    except TypeError:
        return False
    return True


def _same_exact_objects(cached_objects, current_objects):
    try:
        if len(cached_objects) != len(current_objects):
            return False
    except TypeError:
        current_objects = tuple(current_objects)
        if len(cached_objects) != len(current_objects):
            return False
    return all(
        cached is current for cached, current in zip(cached_objects, current_objects)
    )


def _same_tuple_items(cached_items, current_items):
    if cached_items is current_items:
        return True
    if isinstance(current_items, tuple):
        return cached_items == current_items
    try:
        if len(cached_items) != len(current_items):
            return False
    except TypeError:
        return cached_items == tuple(current_items)
    return all(cached == current for cached, current in zip(cached_items, current_items))


class _PrimitiveExecutionPlan:
    """Cached replay plan for a stable sequence of native primitive stages."""

    __slots__ = (
        "backend",
        "objects",
        "object_keys",
        "semantic_key",
        "plans",
        "stage_calls",
        "prog_id",
        "stage_signature",
    )

    def __init__(self, backend, objects, semantic_key, plans, prog):
        self.backend = backend
        self.objects = tuple(objects)
        self.object_keys = tuple(
            _primitive_plan_object_key(obj) for obj in self.objects
        )
        self.semantic_key = tuple(semantic_key)
        self.plans = tuple(plans)
        self.stage_calls = tuple(
            (plan.method_descriptor, plan.method_name, plan.call_args)
            for plan in self.plans
        )
        self.prog_id = id(prog)
        self.stage_signature = _primitive_stage_signature(self.plans)

    def matches_request(self, backend, objects, semantic_key):
        if self.backend != backend or self.semantic_key != tuple(semantic_key):
            return False
        objects = tuple(objects)
        if len(self.objects) != len(objects):
            return False
        if all(cached is current for cached, current in zip(self.objects, objects)):
            return True
        object_keys = tuple(_primitive_plan_object_key(obj) for obj in objects)
        return self._object_keys() == object_keys

    def matches_hot_request(self, backend, objects):
        if self.backend != backend:
            return False
        return _same_exact_objects(self.objects, objects)

    def cache_key(self):
        return (self.backend, self._object_keys(), self.semantic_key)

    def execution_key(self):
        return (self.cache_key(), self.stage_signature)

    def _object_keys(self):
        return self.object_keys

    def matches_program(self, prog):
        return id(prog) == self.prog_id

    def invoke(self, prog):
        temp_bytes_peak = 0
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.invoke.calls")
            _record_primitive_diagnostic(
                "native_plan_group.invoke.stages", len(self.stage_calls)
            )
        for descriptor, method_name, call_args in self.stage_calls:
            if _primitive_diagnostics_enabled:
                _record_primitive_diagnostic(f"native_plan.invoke.{method_name}")
            if descriptor is not None:
                temp_bytes = descriptor(prog, *call_args)
            else:
                temp_bytes = _invoke_prog_method_result(prog, method_name, *call_args)
                if temp_bytes is _PROG_METHOD_MISSING:
                    if _primitive_diagnostics_enabled:
                        _record_primitive_diagnostic("native_plan.invoke.missing")
                    return None
            temp_bytes = 0 if temp_bytes is None else temp_bytes
            temp_bytes_peak = max(temp_bytes_peak, temp_bytes)
        return temp_bytes_peak


class _NativePrimitivePlanGroup(_PrimitiveExecutionPlan):
    """Backward-compatible name for component execution plans."""


def _tuple_shape(value):
    if value is None:
        return ()
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return (value,)


def _dense_field_view(arr):
    if not (
        hasattr(arr, "_get_field_members")
        and hasattr(arr, "_snode")
        and hasattr(arr, "dtype")
        and hasattr(arr, "shape")
    ):
        return None
    members = arr._get_field_members()
    if len(members) != 1:
        return None
    snode = arr._snode
    if snode.ptr.type != _ti_core.SNodeType.place:
        return None
    if not _dense_native_field_layout_supported(arr):
        return None
    shape = _tuple_shape(arr.shape)
    from taichi_forge.lang import impl as ti_impl  # pylint: disable=import-outside-toplevel

    if len(shape) == 0:
        parent = snode.parent()
        if parent is ti_impl.root:
            return _PrimitiveView(
                "scalar_field",
                arr,
                arr.dtype,
                shape,
                snode=snode.ptr,
            )
        if (
            parent is None
            or parent.ptr.type != _ti_core.SNodeType.dense
            or snode.parent(2) is not ti_impl.root
        ):
            return None
        return _PrimitiveView(
            "scalar_field",
            arr,
            arr.dtype,
            shape,
            snode=snode.ptr,
            offset=snode._offset_bytes_in_parent_cell,
            stride=parent._cell_size_bytes,
        )
    if len(shape) != 1:
        return None
    parent = snode.parent()
    if parent is None or parent.ptr.type != _ti_core.SNodeType.dense:
        return None
    if snode.parent(2) is not ti_impl.root:
        return None
    return _PrimitiveView(
        "dense_field",
        arr,
        arr.dtype,
        shape,
        snode=snode.ptr,
        offset=snode._offset_bytes_in_parent_cell,
        stride=parent._cell_size_bytes,
    )


def _primitive_view_legacy(arr):
    if _is_struct_scalar_member_view(arr):
        return _PrimitiveView(
            "struct_scalar_member",
            arr,
            arr.dtype,
            _tuple_shape(arr.shape),
            payload_arr=arr.base.arr,
            offset=arr.offset,
            stride=arr.stride,
        )
    if _is_struct_tensor_member_view(arr):
        return _PrimitiveView(
            "struct_tensor_member",
            arr,
            arr.scalar_dtype,
            _tuple_shape(arr.shape),
            _tuple_shape(arr.element_shape),
            arr.base.arr,
            arr.offset,
            arr.stride,
        )
    if _is_opaque_raw_payload(arr):
        return _PrimitiveView(
            "struct_ndarray",
            arr,
            arr.dtype,
            _tuple_shape(arr.shape),
            _tuple_shape(getattr(arr, "element_shape", ())),
            arr.arr,
            0,
            arr._get_element_size(),
        )
    if isinstance(arr, Ndarray):
        return _PrimitiveView(
            "ndarray",
            arr,
            arr.dtype,
            _tuple_shape(arr.shape),
            _tuple_shape(getattr(arr, "element_shape", ())),
            arr.arr,
            0,
            arr._get_element_size(),
        )
    dense_field = _dense_field_view(arr)
    if dense_field is not None:
        return dense_field
    return None


def _primitive_view_from_description(
    storage, arr, description, *, payload_arr=None, snode=None
):
    descriptor = description.descriptor
    if descriptor is None:
        return None
    properties = description.properties
    return _PrimitiveView(
        storage,
        arr,
        descriptor.scalar_type,
        tuple(int(extent) for extent in descriptor.index_shape),
        tuple(int(extent) for extent in descriptor.element_shape),
        payload_arr=payload_arr,
        offset=int(descriptor.byte_offset),
        stride=int(properties["record_stride"]),
        snode=snode,
        description=description,
    )


def _primitive_view(arr, *, allow_dense_nd=False):
    """Build a provider-role view from authoritative storage metadata.

    Native algorithms still need the concrete ndarray/SNode handle selected by
    their provider. Dtype, shape, offset, stride, owner generation, and cache
    identity come from the shared descriptor instead of being parsed again.
    """

    if _is_opaque_raw_payload(arr):
        # Opaque StructNdarray payload is a provider-owned record, not one
        # logical dense member. It remains outside DenseStorageDescriptor.
        return _primitive_view_legacy(arr)

    if _is_struct_scalar_member_view(arr):
        description = describe_storage(arr)
        if not description.supported:
            return None
        return _primitive_view_from_description(
            "struct_scalar_member",
            arr,
            description,
            payload_arr=arr.base.arr,
        )

    if _is_struct_tensor_member_view(arr):
        description = describe_storage(arr)
        if not description.supported:
            return None
        return _primitive_view_from_description(
            "struct_tensor_member",
            arr,
            description,
            payload_arr=arr.base.arr,
        )

    if isinstance(arr, Ndarray):
        description = describe_storage(arr)
        if not description.supported:
            return None
        return _primitive_view_from_description(
            "ndarray", arr, description, payload_arr=arr.arr
        )

    if not (
        hasattr(arr, "_get_field_members")
        and hasattr(arr, "_snode")
        and hasattr(arr, "shape")
        and len(arr._get_field_members()) == 1
        and arr._snode.ptr.type == _ti_core.SNodeType.place
        and _dense_native_field_layout_supported(arr)
    ):
        return None
    shape = _tuple_shape(arr.shape)
    if len(shape) > 1 and not allow_dense_nd:
        return None
    description = describe_storage(arr)
    if not description.supported:
        return None
    if len(shape) > 1:
        properties = description.properties
        parent = arr._snode.ptr.parent
        if (
            not properties["single_record_stride_compatible"]
            or properties["has_negative_stride"]
            or properties["uniqueness"] != "kProvenUnique"
            or parent is None
            or parent.type != _ti_core.SNodeType.dense
            or parent.parent is None
            or parent.parent.type != _ti_core.SNodeType.root
        ):
            return None
    return _primitive_view_from_description(
        "scalar_field" if len(shape) == 0 else "dense_field",
        arr,
        description,
        snode=arr._snode.ptr,
    )


def _snode_descriptor_key(snode):
    return (int(snode.get_snode_tree_id()), int(snode.id))


def _primitive_view_descriptor_key(view):
    if view.description is not None:
        return (
            "storage_descriptor",
            view.storage,
            int(view.description.descriptor.fingerprint),
        )
    dtype_key = str(view.dtype)
    shape_key = tuple(view.shape)
    element_shape_key = tuple(view.element_shape)
    if view.is_plain_ndarray:
        return (
            "ndarray",
            id(view.payload_arr),
            dtype_key,
            shape_key,
            element_shape_key,
            view.stride,
        )
    if view.is_struct_scalar_member:
        return (
            "struct_scalar_member",
            id(view.payload_arr),
            dtype_key,
            shape_key,
            view.offset,
            view.stride,
        )
    if view.is_struct_tensor_member:
        return (
            "struct_tensor_member",
            id(view.payload_arr),
            dtype_key,
            shape_key,
            element_shape_key,
            view.offset,
            view.stride,
        )
    if view.storage == "struct_ndarray":
        return (
            "struct_ndarray",
            id(view.payload_arr),
            dtype_key,
            shape_key,
            element_shape_key,
            view.stride,
        )
    if view.is_dense_field or view.is_scalar_field:
        return (
            view.storage,
            _snode_descriptor_key(view.snode),
            dtype_key,
            shape_key,
            view.offset,
            view.stride,
        )
    return (view.storage, id(view.arr), dtype_key, shape_key)


def _primitive_plan_object_key(obj):
    # Cache identity describes storage even when an operation separately rejects
    # its rank. Multidimensional transform plans retain the same owner proof.
    view = _primitive_view(obj, allow_dense_nd=True)
    if view is None:
        return ("object", id(obj))
    return _primitive_view_descriptor_key(view)


def _primitive_plan_object_keys(objects):
    return tuple(_primitive_plan_object_key(obj) for obj in objects)


def _read_nonnegative_int_env(name, default):
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default
    return max(0, value)


_DEFAULT_WORKSPACE_CACHE_LIMIT = _read_nonnegative_int_env(
    "TAICHI_FORGE_DEFAULT_WORKSPACE_CACHE_LIMIT", 64
)
_DEFAULT_WORKSPACE_CONTEXT_LIMIT = _read_nonnegative_int_env(
    "TAICHI_FORGE_DEFAULT_WORKSPACE_CONTEXT_LIMIT", 16
)
_default_workspace_caches = OrderedDict()
_default_workspace_cache_lock = threading.RLock()


def _clear_workspace_safely(workspace):
    try:
        workspace.clear()
    except Exception:  # pylint: disable=broad-exception-caught
        pass


def clear_default_workspaces():
    """Release implicit workspaces cached for workspace=None public calls.

    The caller must first quiesce primitive submissions. Cache metadata is
    detached atomically, but clearing an explicitly in-use workspace is not a
    supported concurrent operation.
    """

    with _default_workspace_cache_lock:
        caches = list(_default_workspace_caches.values())
        _default_workspace_caches.clear()
    for cache in caches:
        for workspace in list(cache.values()):
            _clear_workspace_safely(workspace)
        cache.clear()
    _clear_program_capability_caches()


def _default_workspace_context_key():
    runtime = get_runtime()
    return (
        id(runtime),
        id(runtime.prog),
        current_cfg().arch,
        threading.get_ident(),
    )


def _default_workspace_cache_enabled_for_kind(kind):
    arch = current_cfg().arch
    if arch == cuda:
        return kind in (
            "scatter_add",
            "bucket_builder",
            "grouped_reduce",
            "segmented",
        )
    if arch == vulkan:
        return kind in (
            "indexed_copy",
            "bucket_builder",
            "grouped_reduce",
            "segmented",
        )
    return True


def _default_workspace_cache_for_current_program(kind):
    if (
        _DEFAULT_WORKSPACE_CACHE_LIMIT <= 0
        or _DEFAULT_WORKSPACE_CONTEXT_LIMIT <= 0
    ):
        return None
    if not _default_workspace_cache_enabled_for_kind(kind):
        return None
    context_key = _default_workspace_context_key()
    with _default_workspace_cache_lock:
        cache = _default_workspace_caches.get(context_key)
        if cache is not None:
            _default_workspace_caches.move_to_end(context_key)
            return cache
        if len(_default_workspace_caches) >= _DEFAULT_WORKSPACE_CONTEXT_LIMIT:
            # Do not evict or clear a foreign thread's cache. New threads use
            # an uncached workspace until the next quiescent clear/reset.
            return None
        cache = OrderedDict()
        _default_workspace_caches[context_key] = cache
        return cache


def _default_workspace_key(kind, objects, semantic_key):
    return (
        kind,
        _primitive_plan_object_keys(objects),
        tuple(semantic_key),
    )


def _get_default_workspace(kind, objects, semantic_key, factory):
    cache = _default_workspace_cache_for_current_program(kind)
    if cache is None:
        workspace = factory()
        workspace._default_workspace_cache_active = False
        return workspace
    cache_key = _default_workspace_key(kind, objects, semantic_key)
    with _default_workspace_cache_lock:
        workspace = cache.get(cache_key)
        if workspace is not None:
            cache.move_to_end(cache_key)
            workspace._default_workspace_cache_active = True
            return workspace

    workspace = factory()
    with _default_workspace_cache_lock:
        # A quiescent reset/explicit clear may have detached this context while
        # the workspace factory allocated its buffers.
        if not any(
            candidate is cache for candidate in _default_workspace_caches.values()
        ):
            workspace._default_workspace_cache_active = False
            return workspace
        existing = cache.get(cache_key)
        if existing is not None:
            cache.move_to_end(cache_key)
            existing._default_workspace_cache_active = True
            _clear_workspace_safely(workspace)
            return existing
        while len(cache) >= _DEFAULT_WORKSPACE_CACHE_LIMIT:
            # Do not call clear() here: the evicted workspace may still be
            # referenced by an asynchronous submission that just returned.
            cache.popitem(last=False)
        workspace._default_workspace_cache_active = True
        cache[cache_key] = workspace
        return workspace


def _workspace_uses_default_cache(workspace):
    return bool(getattr(workspace, "_default_workspace_cache_active", False))


def get_primitive_workspace_statistics():
    """Snapshot Program-retained and Python logical primitive workspace bytes.

    The two byte domains are intentionally separate and must not be added:
    multiple Python workspaces may share the same Program-owned provider arena.
    CUDA Toolkit-reference and driver-only providers also share one arena per
    primitive family, so reference provider names are reported as aliases of
    the canonical driver provider instead of being counted twice.
    This metadata query does not synchronize submitted backend work.
    """

    runtime = get_runtime()
    prog = runtime.prog
    backend = _primitive_backend_name(current_cfg().arch)
    provider_prefixes = {
        "cpu": ("cpu_",),
        "cuda": ("cuda_",),
        "vulkan": ("vulkan_",),
    }.get(backend, ())
    provider_aliases = {}
    if backend == "cuda":
        provider_aliases = {
            "cuda_cub_check_count": "cuda_device_check_count",
            "cuda_cub_histogram": "cuda_device_histogram",
            "cuda_cub_metric_reduce": "cuda_device_metric_reduce",
            "cuda_cub_radix_sort": "cuda_device_radix_sort",
            "cuda_cub_reduce": "cuda_device_reduce",
            "cuda_cub_scan": "cuda_device_scan",
            "cuda_cub_select": "cuda_device_compact",
        }
    provider_bytes = {}
    provider_errors = {}
    if prog is not None:
        workspace_methods = {
            name
            for name in dir(type(prog))
            if name.endswith("_workspace_bytes")
            and _is_native_primitive_prog_method_name(name)
            and name.startswith(provider_prefixes)
        }
        for name in sorted(workspace_methods):
            provider = name[: -len("_workspace_bytes")]
            canonical_provider = provider_aliases.get(provider, provider)
            canonical_method = f"{canonical_provider}_workspace_bytes"
            if provider != canonical_provider and canonical_method in workspace_methods:
                continue
            try:
                provider_bytes[canonical_provider] = int(getattr(prog, name)())
            except Exception as exc:  # pylint: disable=broad-exception-caught
                provider_errors[name] = type(exc).__name__

    logical_current = 0
    logical_peak = 0
    entry_count = 0
    with _default_workspace_cache_lock:
        context_count = len(_default_workspace_caches)
        for cache in _default_workspace_caches.values():
            entry_count += len(cache)
            for workspace in cache.values():
                logical_current += int(
                    getattr(workspace, "workspace_bytes_current", 0)
                )
                logical_peak += int(getattr(workspace, "workspace_bytes_peak", 0))

    return {
        "schema_version": 1,
        "initialized": prog is not None,
        "backend": backend,
        "program_provider_bytes": dict(sorted(provider_bytes.items())),
        "program_provider_bytes_total": sum(provider_bytes.values()),
        "program_provider_aliases": dict(sorted(provider_aliases.items())),
        "program_provider_errors": dict(sorted(provider_errors.items())),
        "default_cache": {
            "context_count": context_count,
            "entry_count": entry_count,
            "logical_workspace_bytes_current": logical_current,
            "logical_workspace_bytes_peak": logical_peak,
            "entry_limit_per_context": _DEFAULT_WORKSPACE_CACHE_LIMIT,
            "context_limit": _DEFAULT_WORKSPACE_CONTEXT_LIMIT,
            "ownership": "per_python_thread",
        },
    }


def _default_workspace_replay_enabled(workspace, kind):
    if not _workspace_uses_default_cache(workspace):
        return False
    arch = current_cfg().arch
    if kind == "reduce" and arch == vulkan:
        return False
    if kind == "transform" and arch in (cuda, vulkan):
        return False
    return True


def _native_plan_cache_key_from_object_keys(backend, object_keys, semantic_key):
    return (backend, tuple(object_keys), tuple(semantic_key))


def _native_plan_cache_key(backend, objects, semantic_key):
    return _native_plan_cache_key_from_object_keys(
        backend, _primitive_plan_object_keys(objects), semantic_key
    )


def _native_plan_matches_request_cached(
    plan, backend, objects, semantic_key, object_keys=None
):
    if (
        plan is None
        or plan.backend != backend
        or plan.semantic_key != tuple(semantic_key)
    ):
        return False, object_keys
    objects = tuple(objects)
    if len(plan.objects) != len(objects):
        return False, object_keys
    same_objects = True
    for cached, current in zip(plan.objects, objects):
        if cached is not current:
            same_objects = False
            break
    if same_objects:
        return True, object_keys
    if object_keys is None:
        object_keys = _primitive_plan_object_keys(objects)
    return plan._object_keys() == object_keys, object_keys


def _native_plan_request_matches(plan, backend, objects, semantic_key):
    matched, _ = _native_plan_matches_request_cached(
        plan, backend, objects, semantic_key
    )
    return matched


def _component_group_semantic_key(*items):
    return ("component_group", *items)


def _try_hot_native_plan(plan, backend, objects, on_success, semantic_key=None):
    if backend is None or plan is None:
        return False
    if semantic_key is not None and not _same_tuple_items(plan.semantic_key, semantic_key):
        return False
    if not plan.matches_hot_request(backend, objects):
        return False
    prog = _current_program()
    if not plan.matches_program(prog):
        return False
    temp_bytes = plan.invoke(prog)
    if temp_bytes is None:
        return False
    on_success(plan, temp_bytes)
    return True


def _try_hot_native_plan_group(group, backend, objects, on_success, semantic_key=None):
    if backend is None or group is None:
        return False
    if semantic_key is not None and not _same_tuple_items(group.semantic_key, semantic_key):
        return False
    if not group.matches_hot_request(backend, objects):
        return False
    prog = _current_program()
    if not group.matches_program(prog):
        return False
    temp_bytes = group.invoke(prog)
    if temp_bytes is None:
        return False
    on_success(group, temp_bytes)
    return True


def _native_plan_cache_lookup_by_object_keys(
    plan_cache, backend, object_keys, semantic_key
):
    if plan_cache is None:
        return None
    key = _native_plan_cache_key_from_object_keys(backend, object_keys, semantic_key)
    return plan_cache.get(key)


def _native_plan_cache_lookup(plan_cache, backend, objects, semantic_key):
    if plan_cache is None:
        return None
    return _native_plan_cache_lookup_by_object_keys(
        plan_cache, backend, _primitive_plan_object_keys(objects), semantic_key
    )


def _native_plan_cache_store(plan_cache, plan):
    if plan_cache is None:
        return
    plan_cache[plan.cache_key()] = plan


def _try_native_plan_from_cache(
    current_plan,
    plan_cache,
    backend,
    objects,
    on_success,
    semantic_key,
):
    if _primitive_diagnostics_enabled:
        _record_primitive_diagnostic("native_plan.lookup.calls")
    if backend is None:
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.miss.no_backend")
        return False
    hot_lookup_ready = _has_sequence_len(objects) and _has_sequence_len(semantic_key)
    if hot_lookup_ready and _try_hot_native_plan(
        current_plan, backend, objects, on_success, semantic_key=semantic_key
    ):
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.hot_hit")
        return True
    objects = tuple(objects)
    semantic_key = tuple(semantic_key)
    if not hot_lookup_ready and _try_hot_native_plan(
        current_plan, backend, objects, on_success, semantic_key=semantic_key
    ):
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.hot_hit")
        return True
    plan = current_plan
    matched, object_keys = _native_plan_matches_request_cached(
        plan, backend, objects, semantic_key
    )
    cache_lookup_used = False
    if not matched:
        if plan_cache is None:
            if _primitive_diagnostics_enabled:
                _record_primitive_diagnostic("native_plan.lookup.miss.no_cache")
            return False
        if object_keys is None:
            object_keys = _primitive_plan_object_keys(objects)
        cache_lookup_used = True
        plan = _native_plan_cache_lookup_by_object_keys(
            plan_cache, backend, object_keys, semantic_key
        )
        matched, object_keys = _native_plan_matches_request_cached(
            plan, backend, objects, semantic_key, object_keys
        )
    if not matched:
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.miss")
        return False
    prog = _current_program()
    if not plan.matches_program(prog):
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.miss.program")
        return False
    temp_bytes = plan.invoke(prog)
    if temp_bytes is None:
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.miss.invoke")
        return False
    on_success(plan, temp_bytes)
    if _primitive_diagnostics_enabled:
        _record_primitive_diagnostic(
            "native_plan.lookup.cache_hit"
            if cache_lookup_used
            else "native_plan.lookup.active_hit"
        )
    return True


def _record_native_primitive_plan(
    plan_cache,
    backend,
    method_name,
    objects,
    semantic_key,
    call_args,
    prog,
    value_type,
    n,
    definition=None,
):
    plan = _NativePrimitivePlan(
        backend=backend,
        method_name=method_name,
        objects=objects,
        semantic_key=semantic_key,
        call_args=call_args,
        prog=prog,
        value_type=value_type,
        n=n,
        definition=definition,
    )
    _native_plan_cache_store(plan_cache, plan)
    if _primitive_diagnostics_enabled:
        _record_primitive_diagnostic("native_plan.record.calls")
        _record_primitive_diagnostic(f"native_plan.record.{method_name}")
    return plan


def _record_native_plan_group(
    plan_groups,
    backend,
    objects,
    semantic_key,
    plans,
    prog=None,
):
    if backend is None or not plans:
        return None
    if prog is None:
        prog = _current_program()
    group = _NativePrimitivePlanGroup(backend, objects, semantic_key, plans, prog)
    if plan_groups is not None:
        plan_groups[group.cache_key()] = group
    if _primitive_diagnostics_enabled:
        _record_primitive_diagnostic("native_plan_group.record.calls")
        _record_primitive_diagnostic("native_plan_group.record.stages", len(plans))
    return group


def _try_native_plan_group_from_cache(
    current_group,
    plan_groups,
    backend,
    objects,
    semantic_key,
    on_success,
):
    if _primitive_diagnostics_enabled:
        _record_primitive_diagnostic("native_plan_group.lookup.calls")
    if backend is None:
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.lookup.miss.no_backend")
        return False
    hot_lookup_ready = _has_sequence_len(objects) and _has_sequence_len(semantic_key)
    if hot_lookup_ready and _try_hot_native_plan_group(
        current_group,
        backend,
        objects,
        on_success,
        semantic_key=semantic_key,
    ):
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.lookup.hot_hit")
        return True
    objects = tuple(objects)
    semantic_key = tuple(semantic_key)
    if not hot_lookup_ready and _try_hot_native_plan_group(
        current_group,
        backend,
        objects,
        on_success,
        semantic_key=semantic_key,
    ):
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.lookup.hot_hit")
        return True
    group = current_group
    matched, object_keys = _native_plan_matches_request_cached(
        group, backend, objects, semantic_key
    )
    cache_lookup_used = False
    if not matched:
        if plan_groups is None:
            if _primitive_diagnostics_enabled:
                _record_primitive_diagnostic("native_plan_group.lookup.miss.no_cache")
            return False
        if object_keys is None:
            object_keys = _primitive_plan_object_keys(objects)
        cache_lookup_used = True
        group = _native_plan_cache_lookup_by_object_keys(
            plan_groups, backend, object_keys, semantic_key
        )
        matched, object_keys = _native_plan_matches_request_cached(
            group, backend, objects, semantic_key, object_keys
        )
    if not matched:
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.lookup.miss")
        return False
    prog = _current_program()
    if not group.matches_program(prog):
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.lookup.miss.program")
        return False
    temp_bytes = group.invoke(prog)
    if temp_bytes is None:
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.lookup.miss.invoke")
        return False
    on_success(group, temp_bytes)
    if _primitive_diagnostics_enabled:
        _record_primitive_diagnostic(
            "native_plan_group.lookup.cache_hit"
            if cache_lookup_used
            else "native_plan_group.lookup.active_hit"
        )
    return True


def _record_native_component_plan_group(
    plan_groups, backend, objects, semantic_items, plans
):
    return _record_native_plan_group(
        plan_groups,
        backend,
        objects,
        _component_group_semantic_key(*semantic_items),
        plans,
    )


def _try_native_component_plan_group(
    plan_groups,
    backend,
    objects,
    semantic_items,
    on_success,
    current_group=None,
):
    semantic_key = _component_group_semantic_key(*semantic_items)
    return _try_native_plan_group_from_cache(
        current_group,
        plan_groups,
        backend,
        objects,
        semantic_key,
        on_success,
    )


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

    def invoke_public(self):
        result = self.func(*self.args, **self.kwargs)
        if self.workspace is None and result is not None:
            self.workspace = result
            self.kwargs["workspace"] = result
        self.capture_plan()
        return result

    def capture_plan(self):
        self.plan = _workspace_active_execution_plan(self.workspace, self.kind)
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


def _same_ndarray_storage(lhs, rhs):
    return lhs is rhs or getattr(lhs, "arr", None) is getattr(rhs, "arr", None)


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
        or transform_call.func is not experimental_transform
        or gather_call.func is not experimental_gather
        or scatter_call.func is not experimental_scatter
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
    """Prewarmed sequence of experimental primitive calls.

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
        if workspace is None:
            workspace = CheckWorkspace(max_items=_shape_numel(indices))
        return self._add_call(
            "check",
            index_bounds_check,
            (indices, upper),
            {"lower": lower, "method": method},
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
            experimental_reduce,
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
            experimental_histogram,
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
            experimental_transform,
            (src, dst),
            {"scale": scale, "bias": bias, "method": method},
            workspace,
        )

    def gather(self, src, indices, dst, *, method="auto", workspace=None):
        if workspace is None:
            workspace = IndexedCopyWorkspace(max_items=_shape_numel(indices))
        return self._add_call(
            "indexed_copy",
            experimental_gather,
            (src, indices, dst),
            {"method": method},
            workspace,
        )

    def scatter(self, src, indices, dst, *, method="auto", workspace=None):
        if workspace is None:
            workspace = IndexedCopyWorkspace(max_items=_shape_numel(indices))
        return self._add_call(
            "indexed_copy",
            experimental_scatter,
            (src, indices, dst),
            {"method": method},
            workspace,
        )

    def scatter_add(self, src, indices, dst, *, method="auto", workspace=None):
        if workspace is None:
            workspace = ScatterAddWorkspace(max_items=_shape_numel(indices))
        return self._add_call(
            "scatter_add",
            experimental_scatter_add,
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
            experimental_compact,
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
            experimental_run_length_encode,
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
            experimental_unique,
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
            experimental_unique_by_key,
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
            experimental_segmented_reduce,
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
            experimental_segmented_scan,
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
            experimental_bucket_builder,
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
            experimental_grouped_reduce,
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
        from taichi_forge.algorithms._sequence_export import export_sequence

        export_sequence(self.sequence, context)

    def _capture_component(self, capture):
        from taichi_forge.algorithms._component_sort import capture_sequence

        return capture_sequence(self.sequence, capture)

    def _record_component_graph(self, builder, capture, **options):
        from taichi_forge.algorithms._component_unique import record_sequence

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

def _struct_tensor_member_components(view):
    for component in np.ndindex(view.element_shape):
        yield view.base.field(view.path, component=component)


def _matrix_field_element_shape(view):
    if not _is_matrix_field(view):
        return ()
    if view.ndim == 1:
        return (view.n,)
    return (view.n, view.m)


def _matrix_field_components(view):
    if view.ndim == 1:
        for i in range(view.n):
            yield view.get_scalar_field(i)
    else:
        for i in range(view.n):
            for j in range(view.m):
                yield view.get_scalar_field(i, j)


def _check_matching_matrix_fields(op_name, src, dst, *, require_same_shape=True):
    if not (_is_matrix_field(src) and _is_matrix_field(dst)):
        raise TypeError(
            f"{op_name} whole vector/matrix field views must be used on both "
            "source and destination."
        )
    if src.dtype != dst.dtype or _matrix_field_element_shape(src) != _matrix_field_element_shape(dst):
        raise TypeError(
            f"{op_name} whole vector/matrix field source and destination "
            "dtype/element_shape must match."
        )
    if require_same_shape and _shape_tuple(src) != _shape_tuple(dst):
        raise ValueError(f"{op_name} source and destination shapes differ.")


def _packed_tensor_member_payload(view):
    if not _is_struct_tensor_member_view(view):
        return None
    components = list(_struct_tensor_member_components(view))
    if not components:
        return None
    first_arr, first_offset, first_stride = _scalar_ndarray_payload(components[0])
    scalar_dtype = components[0].dtype
    scalar_bytes = _dtype_nbytes(scalar_dtype)
    if scalar_bytes <= 0:
        return None
    for i, component in enumerate(components):
        arr, offset, stride = _scalar_ndarray_payload(component)
        if (
            arr is not first_arr
            or component.dtype != scalar_dtype
            or stride != first_stride
            or offset != first_offset + i * scalar_bytes
        ):
            return None
    item_bytes = scalar_bytes * len(components)
    if item_bytes % 4 != 0:
        return None
    return first_arr, first_offset, first_stride, item_bytes


def _check_matching_struct_tensor_member_views(op_name, src, dst):
    if not (_is_struct_tensor_member_view(src) and _is_struct_tensor_member_view(dst)):
        raise TypeError(
            f"{op_name} whole vector/matrix StructNdarray member views must be "
            "used on both source and destination."
        )
    if src.scalar_dtype != dst.scalar_dtype or src.element_shape != dst.element_shape:
        raise TypeError(
            f"{op_name} whole vector/matrix member source and destination "
            "dtype/element_shape must match."
        )


def _supports_opaque_raw_payload(arr, supported_dtypes):
    return _is_opaque_raw_payload(arr) or arr.dtype in supported_dtypes


def _raw_payload_value_type(arr, value_type_map, op_name):
    if _is_opaque_raw_payload(arr):
        # Native backends receive the real element byte size separately. Use
        # i32 as a valid scalar tag so 4-byte structs keep the scalar fast path
        # and wider structs fall through to raw-word copy paths.
        return 0
    if arr.dtype in value_type_map:
        return value_type_map[arr.dtype]
    raise TypeError(f"unsupported {op_name} value dtype.")


def _raw_payload_value_type_or_none(arr, value_type_map):
    if _is_opaque_raw_payload(arr):
        return 0
    return value_type_map.get(getattr(arr, "dtype", None))


def _shape0_or_none(arr):
    shape = getattr(arr, "shape", None)
    if shape is None or len(shape) == 0:
        return None
    n = shape[0]
    if isinstance(n, (int, np.integer)):
        return int(n)
    return None


def _reject_struct_numeric_primitive(op_name):
    raise TypeError(
        f"{op_name} does not support StructNdarray directly. Structured "
        "elements are opaque raw payloads here; use a scalar ndarray/member "
        "view or copy a scalar member into a numeric ndarray before calling "
        "numeric primitives."
    )


def _check_no_struct_numeric_payload(op_name, *arrays):
    for arr in arrays:
        if _is_opaque_raw_payload(arr):
            _reject_struct_numeric_primitive(op_name)


def _native_copy_method_for_current_arch(method):
    arch = current_cfg().arch
    if arch == cuda:
        return "cuda_device"
    if arch == vulkan:
        return "vulkan_native"
    if arch in (x64, arm64):
        return "cpu_native"
    if method == "auto":
        return "auto"
    raise RuntimeError(
        "StructNdarray tensor member staging requires a CPU, CUDA, or Vulkan "
        "native ndarray backend."
    )


def _native_add_merge_method_for_current_arch():
    arch = current_cfg().arch
    if arch == cuda:
        return "cuda_two_level"
    if arch == vulkan:
        return "vulkan_two_level"
    if arch in (x64, arm64):
        return "cpu_two_level"
    return "two_level"


def _native_ad_backend_label():
    arch = current_cfg().arch
    if arch == cuda:
        return "cuda_device"
    if arch == vulkan:
        return "vulkan_native"
    if arch in (x64, arm64):
        return "cpu_native"
    return "native"


def _ad_grad(arr):
    return getattr(arr, "grad", None)


def _ad_scalar_dtype(arr):
    dtype = getattr(arr, "dtype", None)
    if dtype in _SCATTER_ADD_VALUE_TYPE:
        return dtype
    if hasattr(dtype, "dtype"):
        scalar_dtype = getattr(dtype, "dtype")
        if scalar_dtype in _SCATTER_ADD_VALUE_TYPE:
            return scalar_dtype
    if hasattr(dtype, "element_type"):
        try:
            scalar_dtype = dtype.element_type()
        except TypeError:
            scalar_dtype = None
        if scalar_dtype in _SCATTER_ADD_VALUE_TYPE:
            return scalar_dtype
    element_type = getattr(arr, "element_type", None)
    if hasattr(element_type, "element_type"):
        try:
            scalar_dtype = element_type.element_type()
        except TypeError:
            scalar_dtype = None
        if scalar_dtype in _SCATTER_ADD_VALUE_TYPE:
            return scalar_dtype
    return dtype


def _ad_real_dtype(arr):
    return _ad_scalar_dtype(arr) in (f32, f64)


def _ad_value_type(arr):
    dtype = _ad_scalar_dtype(arr)
    if dtype in _SCATTER_ADD_VALUE_TYPE:
        return _SCATTER_ADD_VALUE_TYPE[dtype]
    raise TypeError("unsupported native autodiff dtype")


def _ad_payload_compatible(src, dst):
    if getattr(src, "element_shape", ()) != getattr(dst, "element_shape", ()):
        return False
    if hasattr(src, "layout") and hasattr(dst, "layout") and src.layout != dst.layout:
        return False
    if hasattr(src, "_get_element_size") and hasattr(dst, "_get_element_size"):
        if src._get_element_size() != dst._get_element_size():
            return False
        scalar_dtype = _ad_scalar_dtype(src)
        value_type = _SCATTER_ADD_VALUE_TYPE.get(scalar_dtype)
        if value_type is None:
            return False
        value_size = 8 if value_type in (3, 4, 5) else 4
        return src._get_element_size() % value_size == 0
    return True


def _ad_plain_ndarray(arr):
    view = _primitive_view(arr)
    return view is not None and view.is_plain_ndarray


def _ad_vulkan_ndarray_grad_unsupported(*grads):
    return False


def _ad_native_add_merge_supported(src, dst):
    src_view = _primitive_view(src)
    dst_view = _primitive_view(dst)
    if src_view is None or dst_view is None:
        return False
    if _ad_scalar_dtype(src) != _ad_scalar_dtype(dst):
        return False
    if not _ad_payload_compatible(src, dst):
        return False
    if not src_view.is_plain_ndarray:
        return False
    return (
        dst_view.is_plain_ndarray
        or dst_view.is_dense_field
        or dst_view.is_struct_scalar_member
    )


def _ad_native_scalar_to_dense_supported(src, dst, n):
    src_view = _primitive_view(src)
    dst_view = _primitive_view(dst)
    if src_view is None or dst_view is None or src_view.dtype != dst_view.dtype:
        return False
    if not (src_view.is_scalar_field and dst_view.is_dense_field):
        return False
    return (
        _shape_tuple(src) == ()
        and _is_1d(dst)
        and int(_shape_numel(dst)) == int(n)
    )


def _ad_native_identity_scatter_supported(src, dst):
    src_view = _primitive_view(src)
    dst_view = _primitive_view(dst)
    if src_view is None or dst_view is None or src_view.dtype != dst_view.dtype:
        return False
    if not (src_view.is_dense_field and dst_view.is_dense_field):
        return False
    return _shape_tuple(src) == _shape_tuple(dst) and _is_1d(src) and _is_1d(dst)


def _ad_native_accum_supported(src, dst, n):
    if not (_is_1d(src) and _is_1d(dst)):
        return False
    if _shape_tuple(src) != _shape_tuple(dst):
        return False
    if not _ad_payload_compatible(src, dst):
        return False
    if int(_shape_numel(src)) != int(n):
        return False
    return _ad_native_add_merge_supported(src, dst) or _ad_native_identity_scatter_supported(
        src, dst
    )


def _ad_temp_like(arr, n):
    if _is_matrix_field(arr):
        return Matrix.field(arr.n, arr.m, dtype=arr.dtype, shape=n, ndim=arr.ndim)
    view = _primitive_view(arr)
    if view is not None and view.is_dense_field:
        return field(view.dtype, shape=n)
    return ti_ndarray(arr.dtype, shape=n)


def _can_native_dense_matrix_field_add_merge(src, dst, n):
    if not (_is_matrix_field(src) and _is_matrix_field(dst)):
        return False
    if src.n != dst.n or src.m != dst.m or src.ndim != dst.ndim:
        return False
    if _shape_tuple(src) != _shape_tuple(dst) or int(_shape_numel(src)) != int(n):
        return False
    if not _ad_real_dtype(src) or _ad_scalar_dtype(src) != _ad_scalar_dtype(dst):
        return False
    src_plan_fn = getattr(src, "_native_dense_packed_plan", None)
    dst_plan_fn = getattr(dst, "_native_dense_packed_plan", None)
    if src_plan_fn is None or dst_plan_fn is None:
        return False
    src_plan = src_plan_fn()
    dst_plan = dst_plan_fn()
    if src_plan is None or dst_plan is None:
        return False
    if src_plan[1] != dst_plan[1] or src_plan[3] != dst_plan[3]:
        return False
    value_type = src_plan[1]
    if value_type not in (1, 5):
        return False
    prog = _current_program()
    if not _prog_has(prog, "add_merge_dense_field_packed"):
        return False
    arch = current_cfg().arch
    if arch == cuda:
        return _prog_available(prog, "cuda_device_add_merge_available")
    if arch == vulkan:
        return _prog_available(prog, "vulkan_add_merge_available") and _prog_value_available(
            prog, "vulkan_add_merge_value_type_available", value_type
        )
    if arch in (x64, arm64):
        return _prog_available(prog, "cpu_add_merge_available")
    return False


def _try_native_dense_matrix_field_add_merge(src, dst, n):
    if not _can_native_dense_matrix_field_add_merge(src, dst, n):
        return False
    src_plan = src._native_dense_packed_plan()
    dst_plan = dst._native_dense_packed_plan()
    method = _prog_method(_current_program(), "add_merge_dense_field_packed")
    if method is None:
        return False
    method(
        src_plan[0].snode.ptr,
        dst_plan[0].snode.ptr,
        src_plan[1],
        int(n),
        src_plan[3],
    )
    return True


def _ad_native_accum(src, dst, n):
    if _try_native_dense_matrix_field_add_merge(src, dst, n):
        return
    if _ad_native_add_scaled(src, dst, 1.0, n):
        return
    value_type = _ad_value_type(dst)
    workspace = ScatterAddWorkspace(max_items=n, max_groups=n)
    method = _native_add_merge_method_for_current_arch()
    if _try_native_add_merge(src, dst, method, workspace, value_type, n):
        return
    src_view = _primitive_view(src)
    dst_view = _primitive_view(dst)
    if (
        src_view is not None
        and dst_view is not None
        and src_view.is_plain_ndarray
        and dst_view.is_plain_ndarray
        and src_view.dtype == dst_view.dtype
        and _shape_tuple(src) == _shape_tuple(dst)
        and int(_shape_numel(src)) == int(n)
    ):
        add_ndarray_to_ndarray(src, dst, n)
        return
    if not _ad_native_identity_scatter_supported(src, dst):
        raise RuntimeError(
            "native autodiff accumulation requires a supported native "
            "add-merge path or matching dense field gradients."
        )
    identity = ti_ndarray(i32, shape=n)
    fill_i32_arange_ndarray(identity, n)
    experimental_scatter_add(src, identity, dst, method="auto", workspace=workspace)


def _ad_native_scalar_to_dense_accum(src, dst, n):
    launcher = _ad_native_scalar_to_dense_accum_launcher(src, dst, n)
    if launcher is None:
        return False
    method, call_args = launcher
    method(*call_args)
    return True


def _ad_native_scalar_to_dense_accum_launcher(src, dst, n):
    if not _ad_native_scalar_to_dense_supported(src, dst, n):
        return None
    src_view = _primitive_view(src)
    dst_view = _primitive_view(dst)
    value_type = _scatter_add_value_type(dst_view.dtype)

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    arch = current_cfg().arch
    if arch == cuda:
        if not _prog_available(prog, "cuda_device_add_merge_available"):
            return None
        method_name = "cuda_device_add_scalar_field_to_dense_field"
    elif arch == vulkan:
        if not _prog_available(prog, "vulkan_add_merge_available"):
            return None
        if not _prog_value_available(
            prog, "vulkan_add_merge_value_type_available", value_type
        ):
            return None
        method_name = "vulkan_add_scalar_field_to_dense_field"
    elif arch in (x64, arm64):
        if not _prog_available(prog, "cpu_add_merge_available"):
            return None
        method_name = "cpu_add_scalar_field_to_dense_field"
    else:
        return None
    method = _prog_method(prog, method_name)
    if method is None:
        return None
    return method, (src_view.snode, dst_view.snode, value_type, n)


def _ad_native_add_scaled_supported(src, dst, n):
    src_view = _primitive_view(src)
    dst_view = _primitive_view(dst)
    if src_view is None or dst_view is None:
        return False
    if _ad_scalar_dtype(src) != _ad_scalar_dtype(dst):
        return False
    if not (_is_1d(src) and _is_1d(dst)):
        return False
    if _shape_tuple(src) != _shape_tuple(dst):
        return False
    if int(_shape_numel(src)) != int(n):
        return False
    if not _ad_payload_compatible(src, dst):
        return False
    if not _ad_real_dtype(src):
        return False
    return (
        src_view.is_plain_ndarray
        and dst_view.is_plain_ndarray
        or src_view.is_dense_field
        and dst_view.is_dense_field
    )


def _ad_native_add_scaled(src, dst, scale, n):
    launcher = _ad_native_add_scaled_launcher(src, dst, scale, n)
    if launcher is None:
        return False
    method, call_args = launcher
    method(*call_args)
    return True


def _ad_native_add_scaled_launcher(src, dst, scale, n):
    if not _ad_native_add_scaled_supported(src, dst, n):
        return None
    src_view = _primitive_view(src)
    dst_view = _primitive_view(dst)
    value_type = _ad_value_type(dst)

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    arch = current_cfg().arch
    if arch == cuda:
        if not _prog_available(prog, "cuda_device_add_merge_available"):
            return None
        if src_view.is_plain_ndarray:
            method_name = "cuda_device_add_scaled_ndarray"
            call_args = (
                src_view.payload_arr,
                dst_view.payload_arr,
                value_type,
                scale,
            )
        else:
            impl.get_runtime().materialize()
            method_name = "cuda_device_add_scaled_dense_field"
            call_args = (src_view.snode, dst_view.snode, value_type, n, scale)
    elif arch in (x64, arm64):
        if not _prog_available(prog, "cpu_add_merge_available"):
            return None
        if src_view.is_plain_ndarray:
            method_name = "cpu_add_scaled_ndarray"
            call_args = (
                src_view.payload_arr,
                dst_view.payload_arr,
                value_type,
                scale,
            )
        else:
            impl.get_runtime().materialize()
            method_name = "cpu_add_scaled_dense_field"
            call_args = (src_view.snode, dst_view.snode, value_type, n, scale)
    else:
        return None
    method = _prog_method(prog, method_name)
    if method is None:
        return None
    return method, call_args


def _ad_native_scalar_to_ndarray_accum(src, dst, n):
    launcher = _ad_native_scalar_to_ndarray_accum_launcher(src, dst, n)
    if launcher is None:
        return False
    method, call_args = launcher
    method(*call_args)
    return True


def _ad_native_scalar_to_ndarray_accum_launcher(src, dst, n):
    src_view = _primitive_view(src)
    dst_view = _primitive_view(dst)
    if src_view is None or dst_view is None or src_view.dtype != dst_view.dtype:
        return None
    if not (src_view.is_plain_ndarray and dst_view.is_plain_ndarray):
        return None
    if not (_is_1d(src) and _is_1d(dst)):
        return None
    if int(_shape_numel(src)) < 1 or int(_shape_numel(dst)) != int(n):
        return None
    if not _ad_real_dtype(dst):
        return None
    value_type = _scatter_add_value_type(dst_view.dtype)

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    arch = current_cfg().arch
    if arch == cuda:
        if not _prog_available(prog, "cuda_device_add_merge_available"):
            return None
        method_name = "cuda_device_add_scalar_ndarray_to_ndarray"
    elif arch in (x64, arm64):
        if not _prog_available(prog, "cpu_add_merge_available"):
            return None
        method_name = "cpu_add_scalar_ndarray_to_ndarray"
    else:
        return None
    method = _prog_method(prog, method_name)
    if method is None:
        return None
    return method, (src_view.payload_arr, dst_view.payload_arr, value_type, 1.0)


def _ad_native_gather_add(src, indices, dst, n):
    launcher = _ad_native_gather_add_launcher(src, indices, dst, n)
    if launcher is None:
        return False
    method, call_args = launcher
    method(*call_args)
    return True


def _ad_native_gather_add_launcher(src, indices, dst, n):
    src_view = _primitive_view(src)
    indices_view = _primitive_view(indices)
    dst_view = _primitive_view(dst)
    if src_view is None or indices_view is None or dst_view is None:
        return None
    if src_view.dtype != dst_view.dtype or indices_view.dtype != i32:
        return None
    if not (_is_1d(src) and _is_1d(indices) and _is_1d(dst)):
        return None
    if int(_shape_numel(indices)) != int(n) or int(_shape_numel(dst)) != int(n):
        return None
    if not _ad_real_dtype(dst):
        return None
    value_type = _scatter_add_value_type(dst_view.dtype)

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    arch = current_cfg().arch
    if arch == cuda:
        if not _prog_available(prog, "cuda_device_add_merge_available"):
            return None
        if src_view.is_plain_ndarray and dst_view.is_plain_ndarray:
            if not isinstance(indices, Ndarray):
                return None
            method_name = "cuda_device_gather_add_ndarray"
            call_args = (
                src_view.payload_arr,
                indices_view.payload_arr,
                dst_view.payload_arr,
                value_type,
            )
        elif src_view.is_dense_field and dst_view.is_dense_field:
            impl.get_runtime().materialize()
            if isinstance(indices, Ndarray):
                method_name = "cuda_device_gather_add_dense_field"
                call_args = (
                    src_view.snode,
                    indices.arr,
                    dst_view.snode,
                    value_type,
                    src_view.num_elements,
                    dst_view.num_elements,
                )
            elif indices_view.is_dense_field:
                method_name = "cuda_device_gather_add_dense_field_indices_field"
                call_args = (
                    src_view.snode,
                    indices_view.snode,
                    dst_view.snode,
                    value_type,
                    src_view.num_elements,
                    indices_view.num_elements,
                    dst_view.num_elements,
                )
            else:
                return None
        else:
            return None
    elif arch in (x64, arm64):
        if not _prog_available(prog, "cpu_indexed_copy_available"):
            return None
        if src_view.is_plain_ndarray and dst_view.is_plain_ndarray:
            if not isinstance(indices, Ndarray):
                return None
            method_name = "cpu_gather_add_ndarray"
            call_args = (
                src_view.payload_arr,
                indices_view.payload_arr,
                dst_view.payload_arr,
                value_type,
            )
        elif src_view.is_dense_field and dst_view.is_dense_field:
            impl.get_runtime().materialize()
            if isinstance(indices, Ndarray):
                method_name = "cpu_gather_add_dense_field"
                call_args = (
                    src_view.snode,
                    indices.arr,
                    dst_view.snode,
                    value_type,
                    src_view.num_elements,
                    dst_view.num_elements,
                )
            elif indices_view.is_dense_field:
                method_name = "cpu_gather_add_dense_field_indices_field"
                call_args = (
                    src_view.snode,
                    indices_view.snode,
                    dst_view.snode,
                    value_type,
                    src_view.num_elements,
                    indices_view.num_elements,
                    dst_view.num_elements,
                )
            else:
                return None
        else:
            return None
    else:
        return None
    method = _prog_method(prog, method_name)
    if method is None:
        return None
    return method, call_args


def _ad_sync_before_native_grad_read():
    if current_cfg().arch == vulkan:
        sync()


def _ad_scaled_accum(src, dst, scale, n):
    if scale == 0:
        return
    if _ad_native_add_scaled(src, dst, scale, n):
        return
    if scale == 1:
        _ad_native_accum(src, dst, n)
        return
    temp = _ad_temp_like(src, n)
    experimental_transform(
        src,
        temp,
        scale=scale,
        bias=0,
        method=_native_copy_method_for_current_arch("auto"),
        workspace=TransformWorkspace(max_items=n),
    )
    _ad_native_accum(temp, dst, n)


def _can_native_ad_transform(src, dst):
    src_grad = _ad_grad(src)
    dst_grad = _ad_grad(dst)
    if src_grad is None or dst_grad is None:
        return False
    if _ad_vulkan_ndarray_grad_unsupported(src_grad, dst_grad):
        return False
    if not (_is_1d(src_grad) and _is_1d(dst_grad)):
        return False
    if _shape_tuple(src_grad) != _shape_tuple(dst_grad):
        return False
    if _is_matrix_field(src_grad) or _is_matrix_field(dst_grad):
        return _can_native_dense_matrix_field_add_merge(
            dst_grad, src_grad, _shape_numel(src_grad)
        )
    return _ad_real_dtype(src_grad) and _ad_native_accum_supported(
        dst_grad, src_grad, _shape_numel(src_grad)
    )


def _can_native_ad_copy(src, dst):
    src_grad = _ad_grad(src)
    dst_grad = _ad_grad(dst)
    if src_grad is None or dst_grad is None:
        return False
    if _ad_vulkan_ndarray_grad_unsupported(src_grad, dst_grad):
        return False
    if _shape_tuple(src_grad) != _shape_tuple(dst_grad):
        return False
    if not _ad_payload_compatible(src_grad, dst_grad):
        return False
    return _ad_real_dtype(src_grad) and _ad_native_accum_supported(
        dst_grad, src_grad, _shape_numel(src_grad)
    )


def _record_native_copy_ad(src, dst):
    if not is_tape_active():
        return False
    if not _can_native_ad_copy(src, dst):
        return False
    native_primitive_ad.record_callable(
        "copy",
        _native_ad_backend_label(),
        _native_ad_copy_backward,
        src,
        dst,
    )
    return True


def _native_ad_copy_backward(src, dst):
    _ad_sync_before_native_grad_read()
    src_grad = _ad_grad(src)
    dst_grad = _ad_grad(dst)
    if src_grad is None or dst_grad is None:
        return
    _ad_native_accum(dst_grad, src_grad, _shape_numel(src_grad))


def _can_native_dense_field_packed_copy_ad(
    src_grad_first, dst_grad_first, value_type, n, lane_count
):
    if value_type not in (1, 5):
        return False
    if src_grad_first is None or dst_grad_first is None:
        return False
    if n < 0 or lane_count <= 0:
        return False
    prog = _current_program()
    if not _prog_has(prog, "add_merge_dense_field_packed"):
        return False
    arch = current_cfg().arch
    if arch == cuda:
        return _prog_available(prog, "cuda_device_add_merge_available")
    if arch == vulkan:
        return _prog_available(prog, "vulkan_add_merge_available") and _prog_value_available(
            prog, "vulkan_add_merge_value_type_available", value_type
        )
    if arch in (x64, arm64):
        return _prog_available(prog, "cpu_add_merge_available")
    return False


def _record_native_dense_field_packed_copy_ad(
    src_grad_first, dst_grad_first, value_type, n, lane_count
):
    if not is_tape_active():
        return False
    if not _can_native_dense_field_packed_copy_ad(
        src_grad_first, dst_grad_first, value_type, n, lane_count
    ):
        return False
    native_primitive_ad.record_callable(
        "copy_packed_dense_field",
        _native_ad_backend_label(),
        _native_ad_dense_field_packed_copy_backward,
        src_grad_first,
        dst_grad_first,
        int(value_type),
        int(n),
        int(lane_count),
    )
    return True


def _native_ad_dense_field_packed_copy_backward(
    src_grad_first, dst_grad_first, value_type, n, lane_count
):
    _ad_sync_before_native_grad_read()
    prog = _current_program()
    method = _prog_method(prog, "add_merge_dense_field_packed")
    if method is None:
        raise RuntimeError(
            "native packed dense field autodiff requires "
            "add_merge_dense_field_packed."
        )
    method(
        dst_grad_first.snode.ptr,
        src_grad_first.snode.ptr,
        value_type,
        n,
        lane_count,
    )


def _record_native_transform_ad(src, dst, scale):
    if not is_tape_active():
        return
    if not _can_native_ad_transform(src, dst):
        return
    native_primitive_ad.record_callable(
        "transform",
        _native_ad_backend_label(),
        _native_ad_transform_backward,
        src,
        dst,
        scale,
    )


def _native_ad_transform_backward(src, dst, scale):
    _ad_sync_before_native_grad_read()
    src_grad = _ad_grad(src)
    dst_grad = _ad_grad(dst)
    if src_grad is None or dst_grad is None:
        return
    if src_grad is dst_grad:
        inplace = True
    elif isinstance(src_grad, Ndarray) and isinstance(dst_grad, Ndarray):
        inplace = _same_ndarray_storage(src_grad, dst_grad)
    elif isinstance(src_grad, ScalarField) and isinstance(dst_grad, ScalarField):
        inplace = src_grad.snode.ptr.id == dst_grad.snode.ptr.id
    else:
        inplace = _primitive_plan_object_key(src_grad) == _primitive_plan_object_key(dst_grad)
    if inplace:
        if scale != 1:
            experimental_transform(dst_grad, src_grad, scale=scale)
        return
    _ad_scaled_accum(dst_grad, src_grad, scale, _shape_numel(src_grad))
    # A full assignment consumes the output cotangent. Earlier writes to the
    # same destination must see only contributions to their own value.
    dst_grad.fill(0)


def _can_native_ad_gather(src, indices, dst):
    src_grad = _ad_grad(src)
    dst_grad = _ad_grad(dst)
    if src_grad is None or dst_grad is None:
        return False
    if _ad_vulkan_ndarray_grad_unsupported(src_grad, dst_grad):
        return False
    if not (_is_1d(src_grad) and _is_1d(indices) and _is_1d(dst_grad)):
        return False
    if indices.dtype != i32 or indices.shape[0] != dst_grad.shape[0]:
        return False
    if _is_matrix_field(src_grad) or _is_matrix_field(dst_grad):
        if not (_is_matrix_field(src_grad) and _is_matrix_field(dst_grad)):
            return False
        if src_grad.n != dst_grad.n or src_grad.m != dst_grad.m:
            return False
        return _ad_real_dtype(src_grad) and _can_native_dense_matrix_field_add_merge(
            src_grad, src_grad, src_grad.shape[0]
        )
    return _ad_real_dtype(src_grad)


def _record_native_gather_ad(src, indices, dst):
    if not is_tape_active():
        return
    if not _can_native_ad_gather(src, indices, dst):
        return
    # The caller can refill indices before Tape.grad(). Copy only the index
    # values, on the device, and keep the copy alive with this invocation.
    saved_indices = ScalarNdarray._private_scratch_storage(i32, indices.shape)
    prog = get_runtime().prog
    if isinstance(indices, Ndarray):
        # Both the gather and its snapshot run in the same Program. The
        # backward launches there too, so no host-visible completion is needed.
        prog.copy_ndarray(saved_indices.arr, indices.arr)
    else:
        # The native gather launcher already bound a contiguous i32 field.
        prog._copy_dense_field_to_ndarray(
            saved_indices.arr, indices.snode.ptr, _REDUCE_VALUE_TYPE[i32], indices.shape[0], 1
        )
    native_primitive_ad.record_callable(
        "gather",
        _native_ad_backend_label(),
        _native_ad_gather_backward,
        src,
        saved_indices,
        dst,
    )


def _native_ad_gather_backward(src, indices, dst):
    _ad_sync_before_native_grad_read()
    src_grad = _ad_grad(src)
    dst_grad = _ad_grad(dst)
    if src_grad is None or dst_grad is None:
        return
    experimental_scatter_add(
        dst_grad,
        indices,
        src_grad,
        method=_native_copy_method_for_current_arch("auto"),
        workspace=ScatterAddWorkspace(
            max_items=indices.shape[0], max_groups=src_grad.shape[0]
        ),
    )


def _can_native_ad_scatter_add(src, indices, dst):
    src_grad = _ad_grad(src)
    dst_grad = _ad_grad(dst)
    if src_grad is None or dst_grad is None:
        return False
    if _ad_vulkan_ndarray_grad_unsupported(src_grad, dst_grad):
        return False
    if not (_is_1d(src_grad) and _is_1d(indices) and _is_1d(dst_grad)):
        return False
    if indices.dtype != i32 or indices.shape[0] != src_grad.shape[0]:
        return False
    if not _ad_real_dtype(src_grad):
        return False
    if _is_matrix_field(src_grad) or _is_matrix_field(dst_grad):
        if not (_is_matrix_field(src_grad) and _is_matrix_field(dst_grad)):
            return False
        if src_grad.n != dst_grad.n or src_grad.m != dst_grad.m:
            return False
        return _can_native_dense_matrix_field_add_merge(
            src_grad, src_grad, src_grad.shape[0]
        )
    if isinstance(indices, Ndarray):
        pass
    else:
        indices_view = _primitive_view(indices)
        if not (indices_view is not None and indices_view.is_dense_field):
            return False
    src_view = _primitive_view(src_grad)
    dst_view = _primitive_view(dst_grad)
    if src_view is None or dst_view is None:
        return False
    if src_view.is_plain_ndarray and dst_view.is_plain_ndarray:
        return isinstance(indices, Ndarray)
    return src_view.is_dense_field and dst_view.is_dense_field


def _record_native_scatter_add_ad(src, indices, dst):
    if not is_tape_active():
        return
    if not _can_native_ad_scatter_add(src, indices, dst):
        return
    native_primitive_ad.record_callable(
        "scatter_add",
        _native_ad_backend_label(),
        _native_ad_scatter_add_backward,
        src,
        indices,
        dst,
    )


def _native_ad_scatter_add_backward(src, indices, dst):
    _ad_sync_before_native_grad_read()
    src_grad = _ad_grad(src)
    dst_grad = _ad_grad(dst)
    if src_grad is None or dst_grad is None:
        return
    n = indices.shape[0]
    if _ad_native_gather_add(dst_grad, indices, src_grad, n):
        return
    temp = _ad_temp_like(src_grad, n)
    experimental_gather(
        dst_grad,
        indices,
        temp,
        method=_native_copy_method_for_current_arch("auto"),
        workspace=IndexedCopyWorkspace(max_items=n),
    )
    _ad_native_accum(temp, src_grad, n)


def _can_native_ad_scatter(src, indices, dst):
    src_grad = _ad_grad(src)
    dst_grad = _ad_grad(dst)
    if src_grad is None or dst_grad is None:
        return False
    if _ad_vulkan_ndarray_grad_unsupported(src_grad, dst_grad):
        return False
    if not (_is_1d(src_grad) and _is_1d(indices) and _is_1d(dst_grad)):
        return False
    if indices.dtype != i32 or indices.shape[0] != src_grad.shape[0]:
        return False
    if not _ad_real_dtype(src_grad):
        return False
    if _is_matrix_field(src_grad) or _is_matrix_field(dst_grad):
        if not (_is_matrix_field(src_grad) and _is_matrix_field(dst_grad)):
            return False
        if src_grad.n != dst_grad.n or src_grad.m != dst_grad.m:
            return False
        return _can_native_dense_matrix_field_add_merge(
            src_grad, src_grad, src_grad.shape[0]
        )
    if isinstance(indices, Ndarray):
        pass
    else:
        indices_view = _primitive_view(indices)
        if not (indices_view is not None and indices_view.is_dense_field):
            return False
    src_view = _primitive_view(src_grad)
    dst_view = _primitive_view(dst_grad)
    if src_view is None or dst_view is None:
        return False
    if src_view.is_plain_ndarray and dst_view.is_plain_ndarray:
        return isinstance(indices, Ndarray)
    return src_view.is_dense_field and dst_view.is_dense_field


def _record_native_scatter_ad(src, indices, dst):
    if not is_tape_active():
        return
    if not _can_native_ad_scatter(src, indices, dst):
        return
    native_primitive_ad.record_callable(
        "scatter",
        _native_ad_backend_label(),
        _native_ad_scatter_backward,
        src,
        indices,
        dst,
    )


def _native_ad_scatter_backward(src, indices, dst):
    _ad_sync_before_native_grad_read()
    src_grad = _ad_grad(src)
    dst_grad = _ad_grad(dst)
    if src_grad is None or dst_grad is None:
        return
    n = indices.shape[0]
    if _ad_native_gather_add(dst_grad, indices, src_grad, n):
        return
    temp = _ad_temp_like(src_grad, n)
    experimental_gather(
        dst_grad,
        indices,
        temp,
        method=_native_copy_method_for_current_arch("auto"),
        workspace=IndexedCopyWorkspace(max_items=n),
    )
    _ad_native_accum(temp, src_grad, n)


def _native_scan_ad_backend_label():
    arch = current_cfg().arch
    if arch == cuda:
        return "cuda_device"
    if arch == vulkan:
        return "vulkan_native"
    if arch in (x64, arm64):
        return "cpu_native"
    return "native"


def _can_native_ad_scan(input_arr):
    grad = _ad_grad(input_arr)
    if grad is None:
        return False
    if current_cfg().arch not in (cuda, vulkan, x64, arm64):
        return False
    if not _is_1d(grad) or not _ad_real_dtype(grad):
        return False
    if _is_matrix_field(grad):
        plan_fn = getattr(grad, "_native_dense_packed_plan", None)
        if plan_fn is None:
            return False
        plan = plan_fn()
        return plan is not None and plan[1] in _SCAN_VALUE_TYPE.values()
    view = _primitive_view(grad)
    if view is None:
        return False
    return view.is_plain_ndarray or view.is_dense_field or view.is_struct_scalar_member


def _native_scan_ad_required(input_arr):
    return is_tape_active() and _ad_grad(input_arr) is not None


def _ensure_native_scan_ad_supported(input_arr):
    if not _native_scan_ad_required(input_arr):
        return False
    if _can_native_ad_scan(input_arr):
        return True
    raise RuntimeError(
        "PrefixSumExecutor.run() under ti.ad.Tape currently supports native "
        "autodiff only for 1D real ndarray/dense field/member values on "
        "CPU/CUDA/Vulkan."
    )


def _record_native_scan_ad(input_arr):
    if not _native_scan_ad_required(input_arr):
        return
    if not _can_native_ad_scan(input_arr):
        return
    native_primitive_ad.record_callable(
        "scan",
        _native_scan_ad_backend_label(),
        _native_ad_scan_backward,
        input_arr,
    )


def _native_ad_scan_backward(input_arr):
    grad = _ad_grad(input_arr)
    if grad is None:
        return
    if _is_matrix_field(grad):
        plan_fn = getattr(grad, "_native_dense_packed_plan", None)
        plan = plan_fn() if plan_fn is not None else None
        if plan is None:
            return
        first_component, value_type, n, lane_count = plan

        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        impl.get_runtime().materialize()
        prog = impl.get_runtime().prog
        arch = current_cfg().arch
        if arch == cuda:
            if not _prog_available(prog, "cuda_device_scan_available"):
                return
            method_name = "cuda_device_inclusive_reverse_scan_dense_field_packed"
        elif arch == vulkan:
            if not _prog_available(prog, "vulkan_scan_available"):
                return
            if not _prog_value_available(
                prog, "vulkan_scan_value_type_available", value_type
            ):
                return
            method_name = "vulkan_inclusive_reverse_scan_dense_field_packed"
        elif arch in (x64, arm64):
            if not _prog_available(prog, "cpu_scan_available"):
                return
            method_name = "cpu_inclusive_reverse_scan_dense_field_packed"
        else:
            return
        method = _prog_method(prog, method_name)
        if method is None:
            return
        method(first_component.snode.ptr, value_type, n, lane_count)
        return

    view = _primitive_view(grad)
    if view is None:
        return
    value_type = _SCAN_VALUE_TYPE.get(view.dtype)
    if value_type is None:
        return

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    if view.is_dense_field:
        impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    arch = current_cfg().arch
    if arch == cuda:
        if not _prog_available(prog, "cuda_device_scan_available"):
            return
        if view.is_dense_field:
            method_name = "cuda_device_inclusive_reverse_scan_dense_field"
            call_args = (view.snode, value_type, view.num_elements)
        elif view.is_struct_scalar_member:
            method_name = "cuda_device_inclusive_reverse_scan_member_ndarray"
            call_args = (view.payload_arr, value_type, view.offset, view.stride)
        else:
            method_name = "cuda_device_inclusive_reverse_scan_ndarray"
            call_args = (view.payload_arr, value_type)
    elif arch == vulkan:
        if not _prog_available(prog, "vulkan_scan_available"):
            return
        if not _prog_value_available(
            prog, "vulkan_scan_value_type_available", value_type
        ):
            return
        if view.is_dense_field:
            method_name = "vulkan_inclusive_reverse_scan_dense_field"
            call_args = (view.snode, value_type, view.num_elements)
        elif view.is_struct_scalar_member:
            method_name = "vulkan_inclusive_reverse_scan_member_ndarray"
            call_args = (view.payload_arr, value_type, view.offset, view.stride)
        else:
            method_name = "vulkan_inclusive_reverse_scan_ndarray"
            call_args = (view.payload_arr, value_type)
    elif arch in (x64, arm64):
        if not _prog_available(prog, "cpu_scan_available"):
            return
        if view.is_dense_field:
            method_name = "cpu_inclusive_reverse_scan_dense_field"
            call_args = (view.snode, value_type, view.num_elements)
        elif view.is_struct_scalar_member:
            method_name = "cpu_inclusive_reverse_scan_member_ndarray"
            call_args = (view.payload_arr, value_type, view.offset, view.stride)
        else:
            method_name = "cpu_inclusive_reverse_scan_ndarray"
            call_args = (view.payload_arr, value_type)
    else:
        return
    method = _prog_method(prog, method_name)
    if method is None:
        return
    method(*call_args)


def _can_native_ad_reduce(values, output, op):
    if op != "sum":
        return False
    values_grad = _ad_grad(values)
    output_grad = _ad_grad(output)
    if values_grad is None or output_grad is None:
        return False
    if _ad_vulkan_ndarray_grad_unsupported(values_grad, output_grad):
        return False
    if not _is_1d(values_grad):
        return False
    if not _ad_real_dtype(values_grad):
        return False
    if _ad_plain_ndarray(values_grad) and _ad_plain_ndarray(output_grad):
        return _is_1d(output_grad) and output_grad.shape[0] >= 1
    return _ad_native_scalar_to_dense_supported(
        output_grad, values_grad, _shape_numel(values_grad)
    )


def _record_native_reduce_ad(values, output, op):
    if not is_tape_active():
        return
    if not _can_native_ad_reduce(values, output, op):
        return
    native_primitive_ad.record_callable(
        "reduce",
        _native_ad_backend_label(),
        _native_ad_reduce_backward,
        values,
        output,
    )


def _native_ad_reduce_backward(values, output):
    _ad_sync_before_native_grad_read()
    values_grad = _ad_grad(values)
    output_grad = _ad_grad(output)
    if values_grad is None or output_grad is None:
        return
    n = values_grad.shape[0]
    if _ad_native_scalar_to_dense_accum(output_grad, values_grad, n):
        return
    if _ad_native_scalar_to_dense_supported(output_grad, values_grad, n):
        add_scalar_field_to_dense_field(output_grad, values_grad, n)
        return
    if _ad_native_scalar_to_ndarray_accum(output_grad, values_grad, n):
        return
    zeros = ti_ndarray(i32, shape=n)
    zeros.fill(0)
    temp = ti_ndarray(values_grad.dtype, shape=n)
    experimental_gather(
        output_grad,
        zeros,
        temp,
        method=_native_copy_method_for_current_arch("auto"),
        workspace=IndexedCopyWorkspace(max_items=n),
    )
    _ad_native_accum(temp, values_grad, n)


def _can_native_ad_grouped_reduce(keys, values, output, op):
    if op != "sum":
        return False
    values_grad = _ad_grad(values)
    output_grad = _ad_grad(output)
    if values_grad is None or output_grad is None:
        return False
    if _ad_vulkan_ndarray_grad_unsupported(values_grad, output_grad):
        return False
    if not (_is_1d(keys) and _is_1d(values_grad) and _is_1d(output_grad)):
        return False
    if keys.dtype != i32 or keys.shape[0] != values_grad.shape[0]:
        return False
    if not _ad_real_dtype(values_grad):
        return False
    if _is_matrix_field(values_grad) or _is_matrix_field(output_grad):
        if not (_is_matrix_field(values_grad) and _is_matrix_field(output_grad)):
            return False
        if values_grad.n != output_grad.n or values_grad.m != output_grad.m:
            return False
        keys_view = _primitive_view(keys)
        if not (isinstance(keys, Ndarray) or _is_contiguous_dense_field_view(keys_view)):
            return False
        return _can_native_dense_matrix_field_add_merge(
            values_grad, values_grad, values_grad.shape[0]
        )
    if isinstance(keys, Ndarray):
        pass
    else:
        keys_view = _primitive_view(keys)
        if not (keys_view is not None and keys_view.is_dense_field):
            return False
    values_view = _primitive_view(values_grad)
    output_view = _primitive_view(output_grad)
    if values_view is None or output_view is None:
        return False
    if values_view.is_plain_ndarray and output_view.is_plain_ndarray:
        return isinstance(keys, Ndarray)
    return values_view.is_dense_field and output_view.is_dense_field


def _record_native_grouped_reduce_ad(keys, values, output, op):
    if not is_tape_active():
        return
    if not _can_native_ad_grouped_reduce(keys, values, output, op):
        return
    native_primitive_ad.record_callable(
        "grouped_reduce",
        _native_ad_backend_label(),
        _native_ad_grouped_reduce_backward,
        keys,
        values,
        output,
    )


def _native_ad_grouped_reduce_backward(keys, values, output):
    _ad_sync_before_native_grad_read()
    values_grad = _ad_grad(values)
    output_grad = _ad_grad(output)
    if values_grad is None or output_grad is None:
        return
    n = keys.shape[0]
    if _ad_native_gather_add(output_grad, keys, values_grad, n):
        return
    temp = _ad_temp_like(values_grad, n)
    experimental_gather(
        output_grad,
        keys,
        temp,
        method=_native_copy_method_for_current_arch("auto"),
        workspace=IndexedCopyWorkspace(max_items=n),
    )
    _ad_native_accum(temp, values_grad, n)


class _OrderApplyWorkspaceMixin:
    def _init_order_apply_workspace(self, op_name):
        self._order_apply_op_name = op_name
        self._order_apply_buffers = {}
        self._order_apply_pairs = {}
        self._order_apply_pair = None
        self._order_apply_scalar_temp_buffers = {}
        self._order_apply_tensor_temp_buffers = {}
        self._order_apply_identity_buffers = {}
        self._order_apply_indexed_copy_workspace = None
        self._order_apply_transform_workspace = None
        self._order_apply_inplace_plan_group = None
        self._order_apply_inplace_plan_groups = {}

    def _clear_order_apply_workspace(self):
        if self._order_apply_indexed_copy_workspace is not None:
            self._order_apply_indexed_copy_workspace.clear()
        if self._order_apply_transform_workspace is not None:
            self._order_apply_transform_workspace.clear()
        self._order_apply_buffers.clear()
        self._order_apply_pairs.clear()
        self._order_apply_pair = None
        self._order_apply_scalar_temp_buffers.clear()
        self._order_apply_tensor_temp_buffers.clear()
        self._order_apply_identity_buffers.clear()
        self._order_apply_indexed_copy_workspace = None
        self._order_apply_transform_workspace = None
        self._order_apply_inplace_plan_group = None
        self._order_apply_inplace_plan_groups.clear()

    def _check_order_apply_items(self, n):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} {self._order_apply_op_name} items, "
                f"exceeding max_items={self.max_items}."
            )

    def _reserve_order_apply_bytes(self, bytes_used):
        if hasattr(self, "_reserve_bytes"):
            self._reserve_bytes(bytes_used)
            return
        self.workspace_bytes_current += bytes_used
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _get_order_apply_buffer(self, n):
        self._check_order_apply_items(n)
        key = int(n)
        if key not in self._order_apply_buffers:
            self._order_apply_buffers[key] = ti_ndarray(i32, shape=n)
            self._reserve_order_apply_bytes(n * 4)
        return self._order_apply_buffers[key]

    def _get_order_apply_pair(self, n):
        self._check_order_apply_items(n)
        key = int(n)
        pair = self._order_apply_pairs.get(key)
        if pair is None:
            pair = {
                "in": ti_ndarray(i32, shape=n),
                "out": ti_ndarray(i32, shape=n),
            }
            fill_i32_arange_ndarray(pair["in"], n)
            self._order_apply_pairs[key] = pair
            self._reserve_order_apply_bytes(2 * n * 4)
        self._order_apply_pair = pair
        return pair["in"], pair["out"]

    def _get_order_apply_scalar_temp_buffer(self, dtype, n):
        self._check_order_apply_items(n)
        key = (str(dtype), int(n))
        if key not in self._order_apply_scalar_temp_buffers:
            self._order_apply_scalar_temp_buffers[key] = ti_ndarray(dtype, shape=n)
            self._reserve_order_apply_bytes(n * _dtype_nbytes(dtype))
        return self._order_apply_scalar_temp_buffers[key]

    def _get_order_apply_indexed_copy_workspace(self, n):
        self._check_order_apply_items(n)
        if self._order_apply_indexed_copy_workspace is None:
            self._order_apply_indexed_copy_workspace = IndexedCopyWorkspace(
                max_items=self.max_items
            )
        return self._order_apply_indexed_copy_workspace

    def _get_order_apply_tensor_temp_buffer(self, values):
        n, shape = values.shape[0], tuple(values.element_shape)
        self._check_order_apply_items(n)
        key = (str(values.dtype), int(n), shape)
        temp = self._order_apply_tensor_temp_buffers.get(key)
        if temp is None:
            temp = (
                VectorNdarray(shape[0], values.dtype, (n,))
                if len(shape) == 1
                else MatrixNdarray(*shape, values.dtype, (n,))
            )
            self._order_apply_tensor_temp_buffers[key] = temp
            self._reserve_order_apply_bytes(n * temp._get_element_size())
        return temp

    def _get_order_apply_identity_buffer(self, n):
        self._check_order_apply_items(n)
        identity = self._order_apply_identity_buffers.get(n)
        if identity is None:
            identity = ti_ndarray(i32, shape=n)
            fill_i32_arange_ndarray(identity, n)
            self._order_apply_identity_buffers[n] = identity
            self._reserve_order_apply_bytes(n * 4)
        return identity

    def _get_order_apply_transform_workspace(self, n):
        self._check_order_apply_items(n)
        if self._order_apply_transform_workspace is None:
            self._order_apply_transform_workspace = TransformWorkspace(
                max_items=self.max_items
            )
        return self._order_apply_transform_workspace

    def _record_order_apply_child_workspace(self, child_workspace):
        if child_workspace is None:
            return
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self.workspace_bytes_current + child_workspace.workspace_bytes_peak,
        )

    def _order_apply_backend_for_method(self, method):
        arch = current_cfg().arch
        if arch == cuda and method in ("auto", "cuda_device"):
            return "cuda_device"
        if arch == vulkan and method in ("auto", "vulkan_native"):
            return "vulkan_native"
        if arch in [x64, arm64] and method in ("auto", "cpu_native"):
            return "cpu_native"
        return None

    def _order_apply_inplace_semantic_key(self, values, copy_method):
        return _component_group_semantic_key(
            "inplace_order_apply",
            copy_method,
            int(values.shape[0]),
            str(values.scalar_dtype),
            values.element_shape,
        )

    def _try_order_apply_inplace_plan_group(self, values, order, output, copy_method):
        backend = self._order_apply_backend_for_method(copy_method)
        semantic_key = self._order_apply_inplace_semantic_key(values, copy_method)
        return _try_native_plan_group_from_cache(
            self._order_apply_inplace_plan_group,
            self._order_apply_inplace_plan_groups,
            backend,
            (values, order, output),
            semantic_key,
            self._activate_order_apply_inplace_plan_group,
        )

    def _activate_order_apply_inplace_plan_group(self, group, temp_bytes):
        self._order_apply_inplace_plan_group = group
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self.workspace_bytes_current + temp_bytes,
        )

    def _record_order_apply_inplace_plan_group(
        self, values, order, output, copy_method, plans
    ):
        backend = self._order_apply_backend_for_method(copy_method)
        if backend is None or not plans:
            return
        semantic_key = self._order_apply_inplace_semantic_key(values, copy_method)
        self._order_apply_inplace_plan_group = _record_native_plan_group(
            self._order_apply_inplace_plan_groups,
            backend,
            (values, order, output),
            semantic_key,
            plans,
        )


class SortWorkspace(_OrderApplyWorkspaceMixin):
    """Workspace handle for native sort and order/apply paths."""

    def __init__(self, max_items=None, device=None):
        self.max_items = max_items
        self.device = device
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._radix_u32_buffers = {}
        self._vulkan_graph_u32_buffers = {}
        self._vulkan_graph_u32_execs = {}
        self._prepared_storage_sort_plan = None
        self._init_order_apply_workspace("sort")
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_native_active = False

    def reserve(self, dtype=None, value_dtype=None, n=None):
        if n is not None and n < 0:
            raise ValueError("SortWorkspace.reserve() expects n >= 0.")
        if self.max_items is not None and n is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} sort items, exceeding max_items={self.max_items}."
            )
        # Backend buffers are allocated lazily by their concrete descriptors.
        # Keeping a reservation history here retains unused metadata on every
        # replay without reserving any additional storage.
        return self

    def clear(self):
        if self._prepared_storage_sort_plan is not None:
            self._prepared_storage_sort_plan.close()
            self._prepared_storage_sort_plan = None
        if self._cuda_device_active:
            self._clear_cuda_device_backend_workspace()
        if self._cuda_cub_active:
            self._clear_cuda_cub_backend_workspace()
        if self._vulkan_native_active:
            self._clear_vulkan_native_backend_workspace()
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._radix_u32_buffers.clear()
        self._vulkan_graph_u32_buffers.clear()
        self._vulkan_graph_u32_execs.clear()
        self._clear_order_apply_workspace()
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_native_active = False

    def _clear_cuda_device_backend_workspace(self):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        _call_optional_prog_method(prog, "cuda_device_radix_sort_clear_workspace")

    def _clear_cuda_cub_backend_workspace(self):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        _call_optional_prog_method(prog, "cuda_cub_radix_sort_clear_workspace")

    def _clear_vulkan_native_backend_workspace(self):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        _call_optional_prog_method(prog, "vulkan_radix_sort_clear_workspace")

    def _get_radix_u32_buffers(self, n, value_dtype, use_values):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} sort items, exceeding max_items={self.max_items}."
            )
        key = (n, str(value_dtype), use_values)
        if key not in self._radix_u32_buffers:
            buffers = {
                "key_in": field(u32, shape=n),
                "key_out": field(u32, shape=n),
                "zero_prefix": field(i32, shape=n),
                "zero_count": field(i32, shape=()),
                "scanner": PrefixSumExecutor(n),
            }
            if use_values:
                buffers["value_in"] = field(value_dtype, shape=n)
                buffers["value_out"] = field(value_dtype, shape=n)
            self._radix_u32_buffers[key] = buffers
            bytes_used = 2 * n * 4 + n * 4 + 4
            if use_values:
                bytes_used += 2 * n * _dtype_nbytes(value_dtype)
            self.workspace_bytes_current += bytes_used
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
        return self._radix_u32_buffers[key]

    def _get_vulkan_graph_u32_buffers(self, n, use_values):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} sort items, exceeding max_items={self.max_items}."
            )
        key = (n, use_values)
        if key not in self._vulkan_graph_u32_buffers:
            scan_size = _scan_workspace_size(n)
            buffers = {
                "key_in": ti_ndarray(u32, shape=n),
                "key_out": ti_ndarray(u32, shape=n),
                "scan_arr": ti_ndarray(i32, shape=scan_size),
                "zero_count": ti_ndarray(i32, shape=1),
            }
            if use_values:
                buffers["value_in"] = ti_ndarray(i32, shape=n)
                buffers["value_out"] = ti_ndarray(i32, shape=n)
            self._vulkan_graph_u32_buffers[key] = buffers
            bytes_used = 2 * n * 4 + scan_size * 4 + 4
            if use_values:
                bytes_used += 2 * n * 4
            self.workspace_bytes_current += bytes_used
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
        return self._vulkan_graph_u32_buffers[key]

    def _get_order_buffer(self, n):
        return self._get_order_apply_buffer(n)

    def _get_scalar_temp_buffer(self, dtype, n):
        return self._get_order_apply_scalar_temp_buffer(dtype, n)


class CompactWorkspace(_OrderApplyWorkspaceMixin):
    """Workspace for experimental stable flag compaction.

    The field path keeps a Forge-kernel prefix buffer plus a PrefixSumExecutor.
    CUDA ndarray and dense-field fast paths use the Driver-only compact
    provider. CUB DeviceSelect remains an explicit reference method.
    """

    def __init__(self, max_items=None):
        self.max_items = max_items
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._field_buffers = {}
        self._cuda_field_buffers = {}
        self._cpu_field_scan_plans = {}
        self._native_compact_plan = None
        self._native_compact_plans = {}
        self._init_order_apply_workspace("compact")
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_native_active = False

    def clear(self):
        if self._cuda_cub_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "cuda_cub_select_clear_workspace")
        if self._cuda_device_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "cuda_device_compact_clear_workspace")
            _call_optional_prog_method(prog, "cuda_device_scan_clear_workspace")
        if self._vulkan_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "vulkan_compact_clear_workspace")
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._field_buffers.clear()
        self._cuda_field_buffers.clear()
        self._cpu_field_scan_plans.clear()
        self._native_compact_plan = None
        self._native_compact_plans.clear()
        self._clear_order_apply_workspace()
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_native_active = False

    def _get_field_buffers(self, n):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} compact items, exceeding max_items={self.max_items}."
            )
        key = n
        if key not in self._field_buffers:
            scanner = PrefixSumExecutor(n)
            buffers = {
                "scanner": scanner,
            }
            self._field_buffers[key] = buffers
            bytes_used = scanner.workspace_length * 4
            self.workspace_bytes_current += bytes_used
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
        return self._field_buffers[key]

    def _get_cuda_field_buffers(self, n):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} compact items, exceeding max_items={self.max_items}."
            )
        key = n
        if key not in self._cuda_field_buffers:
            buffers = {
                "prefix": ti_ndarray(i32, shape=n),
                "scanner": PrefixSumExecutor(n),
                "prefix_bytes": n * 4,
            }
            self._cuda_field_buffers[key] = buffers
            self.workspace_bytes_current += buffers["prefix_bytes"]
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
        return self._cuda_field_buffers[key]

    def _get_native_field_prefix_buffers(self, n):
        return self._get_cuda_field_buffers(n)

    def _get_order_buffers(self, n):
        return self._get_order_apply_pair(n)

    def _get_scalar_temp_buffer(self, dtype, n):
        return self._get_order_apply_scalar_temp_buffer(dtype, n)

    def _cpu_field_scan_plan_key(self, values, flags, output, count, n):
        return (
            tuple(
                _primitive_plan_object_key(obj)
                for obj in (values, flags, output, count)
            ),
            int(n),
        )

    def _is_dense_field_native_compact_request(self, values, flags, output, count):
        values_view = _primitive_view(values)
        flags_view = _primitive_view(flags)
        output_view = _primitive_view(output)
        count_view = _primitive_view(count)
        return (
            values_view is not None
            and flags_view is not None
            and output_view is not None
            and count_view is not None
            and values_view.is_dense_field
            and flags_view.is_dense_field
            and output_view.is_dense_field
            and count_view.is_scalar_field
            and values_view.dtype in _COMPACT_VALUE_DTYPES
            and flags_view.dtype == i32
            and output_view.dtype == values_view.dtype
            and count_view.dtype == i32
        )

    def _native_compact_backend_for_method(self, values, flags, output, count, method):
        arch = current_cfg().arch
        dense_field = self._is_dense_field_native_compact_request(
            values, flags, output, count
        )
        ndarray = (
            isinstance(values, Ndarray)
            and isinstance(flags, Ndarray)
            and isinstance(output, Ndarray)
            and isinstance(count, Ndarray)
        )
        if arch == cuda:
            if ndarray and method in ("auto", "cuda_device"):
                return "cuda_device"
            if ndarray and method == "cuda_cub":
                return "cuda_cub"
            if dense_field and method in ("auto", "field_scan", "cuda_device"):
                return "cuda_device"
        if arch == vulkan:
            if ndarray and method in ("auto", "vulkan_native"):
                return "vulkan_native"
            if dense_field and method in ("auto", "field_scan"):
                return "vulkan_native"
        if arch in (x64, arm64):
            if ndarray and method in ("auto", "cpu_native"):
                return "cpu_native"
            if dense_field and method in ("auto", "field_scan"):
                return "cpu_native"
        return None

    def _mark_native_compact_backend_active(self, backend, temp_bytes):
        temp_bytes = 0 if temp_bytes is None else temp_bytes
        if backend == "cuda_device":
            self._cuda_device_active = True
        elif backend == "cuda_cub":
            self._cuda_cub_active = True
        elif backend == "vulkan_native":
            self._vulkan_native_active = True
        self.workspace_bytes_current = max(self.workspace_bytes_current, temp_bytes)
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _compact_method_allows_plan(self, method, plan):
        if plan is None:
            return False
        dense_field_plan = "dense_field" in plan.method_name
        if method == "auto":
            return True
        if method == "field_scan":
            return dense_field_plan
        if method == "cuda_cub":
            return plan.backend == "cuda_cub" and not dense_field_plan
        if method == "cuda_device":
            return plan.backend == "cuda_device"
        if method == "vulkan_native":
            return plan.backend == "vulkan_native" and not dense_field_plan
        if method == "cpu_native":
            return plan.backend == "cpu_native" and not dense_field_plan
        return False

    def _try_hot_native_compact_plan(self, values, flags, output, count, method):
        plan = self._native_compact_plan
        if not self._compact_method_allows_plan(method, plan):
            return False
        objects = (values, flags, output, count)
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.calls")
        if _try_hot_native_plan(
            plan,
            plan.backend,
            objects,
            lambda matched_plan, temp_bytes: (
                setattr(self, "_native_compact_plan", matched_plan),
                self._mark_native_compact_backend_active(
                    matched_plan.backend, temp_bytes
                ),
            ),
            semantic_key=("compact",),
        ):
            if _primitive_diagnostics_enabled:
                _record_primitive_diagnostic("native_plan.lookup.hot_hit")
            return True
        return False

    def _try_native_compact_plan(self, values, flags, output, count, method):
        if self._try_hot_native_compact_plan(values, flags, output, count, method):
            return True
        backend = self._native_compact_backend_for_method(
            values, flags, output, count, method
        )
        return _try_native_plan_from_cache(
            self._native_compact_plan,
            self._native_compact_plans,
            backend,
            (values, flags, output, count),
            lambda plan, temp_bytes: (
                setattr(self, "_native_compact_plan", plan),
                self._mark_native_compact_backend_active(backend, temp_bytes),
            ),
            ("compact",),
        )

    def _record_native_compact_plan(
        self,
        backend,
        method_name,
        values,
        flags,
        output,
        count,
        value_type,
        call_args,
        n,
        prog,
    ):
        plan = _record_native_primitive_plan(
            self._native_compact_plans,
            backend,
            method_name,
            (values, flags, output, count),
            ("compact",),
            call_args,
            prog,
            value_type,
            n,
        )
        self._native_compact_plan = plan

    def _try_cpu_field_scan_plan(self, values, flags, output, count, method):
        if current_cfg().arch not in (x64, arm64):
            return False
        if method not in ("auto", "field_scan"):
            return False
        n = values.shape[0]
        plan = self._cpu_field_scan_plans.get(
            self._cpu_field_scan_plan_key(values, flags, output, count, n)
        )
        if plan is None:
            return False
        if _should_record_legacy_helper_fallback(method):
            _record_legacy_helper_fallback(
                "experimental_compact()", method, "field_scan"
            )
        compact_stable_serial_field_static_n(values, flags, output, count, n)
        return True

    def _record_cpu_field_scan_plan(self, values, flags, output, count, n):
        if current_cfg().arch not in (x64, arm64):
            return
        key = self._cpu_field_scan_plan_key(values, flags, output, count, n)
        self._cpu_field_scan_plans[key] = True


class RunLengthWorkspace:
    """Reusable flags/run-start storage for consecutive RLE and unique.

    The workspace delegates selection to one CompactWorkspace. Scratch storage
    follows the key storage kind so ndarray calls stay device-resident and
    dense-field calls preserve SNode offsets/layout.
    """

    def __init__(self, max_items=None):
        self.max_items = max_items
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._scratch_bytes = 0
        self._buffers = {}
        self._compact_workspace = CompactWorkspace(max_items=max_items)

    @property
    def compact_workspace(self):
        return self._compact_workspace

    def check_shape(self, n):
        n = int(n)
        if n < 0:
            raise ValueError("RunLengthWorkspace expects n >= 0.")
        if n > 0x7FFFFFFF:
            raise ValueError(
                "RunLengthWorkspace supports at most 2^31-1 items because "
                "run starts, lengths, and count use ti.i32."
            )
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} run-length items, exceeding "
                f"max_items={self.max_items}."
            )

    def _buffer_key(self, keys, n):
        return ("ndarray" if isinstance(keys, Ndarray) else "dense_field", int(n))

    def _get_buffers(self, keys, n, *, need_starts):
        self.check_shape(n)
        key = self._buffer_key(keys, n)
        buffers = self._buffers.get(key)
        if buffers is None:
            if key[0] == "ndarray":
                flags = ti_ndarray(i32, shape=n)
            else:
                flags = field(i32, shape=n)
            buffers = {"flags": flags}
            self._buffers[key] = buffers
            self._scratch_bytes += n * 4
        if need_starts and "starts" not in buffers:
            if key[0] == "ndarray":
                buffers["starts"] = ti_ndarray(i32, shape=n)
                buffers["run_starts"] = ti_ndarray(i32, shape=n)
            else:
                buffers["starts"] = field(i32, shape=n)
                buffers["run_starts"] = field(i32, shape=n)
            self._scratch_bytes += n * 8
        self._update_usage()
        return buffers

    def _update_usage(self):
        self.workspace_bytes_current = (
            self._scratch_bytes
            + int(self._compact_workspace.workspace_bytes_current)
        )
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self._scratch_bytes
            + int(self._compact_workspace.workspace_bytes_peak),
            self.workspace_bytes_current,
        )

    def clear(self):
        self._compact_workspace.clear()
        self._buffers.clear()
        self._scratch_bytes = 0
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0


def _segmented_host_integer_array(source, name):
    if isinstance(source, np.ndarray):
        host = np.asarray(source)
    elif hasattr(source, "to_numpy"):
        host = np.asarray(source.to_numpy())
    else:
        host = np.asarray(source)
    if host.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if host.dtype.kind not in ("i", "u"):
        raise TypeError(f"{name} must contain integer values.")
    if host.size > 0 and not np.can_cast(host.dtype, np.int32, casting="safe"):
        if host.dtype.kind == "u":
            if np.any(host > np.iinfo(np.int32).max):
                raise ValueError(f"{name} values must fit in ti.i32.")
        elif np.any(host < np.iinfo(np.int32).min) or np.any(
            host > np.iinfo(np.int32).max
        ):
            raise ValueError(f"{name} values must fit in ti.i32.")
    return np.asarray(host, dtype=np.int32)


def _segment_ids_from_offsets(offsets, capacity):
    # Include inactive capacity in the same expansion. Repeated offsets
    # contribute zero copies and the final run always has the padding ID.
    lengths = np.empty(len(offsets), dtype=np.intp)
    np.subtract(offsets[1:], offsets[:-1], out=lengths[:-1])
    lengths[-1] = capacity - int(offsets[-1])
    segments = np.arange(len(offsets), dtype=np.int32)
    segments[-1] = -1
    return np.repeat(segments, lengths)


class SegmentedLayout:
    """Immutable, host-validated segment topology normalized onto the device.

    Construction intentionally synchronizes when the source is a Taichi
    array/field. Reusing the resulting layout keeps segmented operations and
    Graph replay device-resident.
    """

    def __init__(
        self,
        *,
        encoding,
        offsets_host,
        segment_ids_host,
        num_items,
        capacity,
        _owned_offsets=None,
    ):
        self._encoding = str(encoding)
        self._num_items = int(num_items)
        self._capacity = int(capacity)
        self._num_segments = int(offsets_host.size - 1)
        self._max_segment_length = int(
            np.max(np.diff(offsets_host), initial=0)
        )
        # Graph fingerprints and AOT share this immutable snapshot. Keep its
        # packed representation even if the caller supplied a mutable array.
        self._offsets_host = np.frombuffer(np.asarray(offsets_host, dtype=np.int32).tobytes(), dtype=np.int32)
        self._offsets = _owned_offsets
        if self._offsets is None:
            self._offsets = ScalarNdarray._private_scratch_storage(i32, (self._num_segments + 1,))
            self._offsets.from_numpy(np.asarray(offsets_host, dtype=np.int32))
        self._segment_ids = ScalarNdarray._private_scratch_storage(i32, (self._capacity,))
        self._segment_ids.from_numpy(
            np.asarray(segment_ids_host, dtype=np.int32)
        )
        self._topology_bytes = (self._num_segments + 1 + self._capacity) * 4
        self._runtime_prog = get_runtime().prog
        self._device_generation_stats = None

    @classmethod
    def _from_device_counts(
        cls,
        counts,
        *,
        num_items,
        max_segment_length,
        capacity=None,
    ):
        """Build an exact layout from device-resident per-segment counts.

        This private construction path performs count validation, an inclusive
        device scan, and deterministic segment-ID fill. Only three i32 control
        values are copied to the host before publication; topology payloads
        remain device-resident.
        """

        role = "SegmentedLayout._from_device_counts counts"
        if not isinstance(counts, ScalarNdarray):
            raise TaichiRuntimeError(
                f"{role} must be a scalar Taichi ndarray on the current "
                "runtime; no NumPy or host fallback was performed."
            )
        runtime = get_runtime()
        prog = runtime.prog
        if counts.arr is None or counts._runtime_prog is not prog:
            raise TaichiRuntimeError(
                f"{role} cannot be used after its Taichi runtime has been "
                "reset."
            )
        if counts.dtype != i32 or len(counts.shape) != 1:
            raise TaichiRuntimeError(
                f"{role} must be a one-dimensional ti.i32 ndarray."
            )
        num_segments = int(counts.shape[0])
        if num_segments <= 0:
            raise ValueError("device counts must contain at least one segment.")

        def normalize_integer(value, name):
            if isinstance(value, bool) or not isinstance(
                value, (int, np.integer)
            ):
                raise TypeError(f"{name} must be a Python integer.")
            return int(value)

        num_items = normalize_integer(num_items, "num_items")
        max_segment_length = normalize_integer(
            max_segment_length, "max_segment_length"
        )
        if num_items < 0 or num_items > 0x7FFFFFFF:
            raise ValueError("num_items must satisfy 0 <= value <= 2^31-1.")
        if max_segment_length < 0 or max_segment_length > 0x7FFFFFFF:
            raise ValueError(
                "max_segment_length must satisfy 0 <= value <= 2^31-1."
            )
        if num_segments * max_segment_length > 0x7FFFFFFF:
            raise ValueError(
                "num_segments * max_segment_length must fit in ti.i32 so "
                "device prefix sums cannot overflow."
            )
        if capacity is None:
            capacity = max(1, num_items)
        capacity = normalize_integer(capacity, "capacity")
        if capacity <= 0 or capacity > 0x7FFFFFFF:
            raise ValueError("capacity must satisfy 1 <= capacity <= 2^31-1.")
        if num_items > capacity:
            raise ValueError("num_items must not exceed fixed layout capacity.")

        arch = current_cfg().arch
        if arch == cuda:
            scan_available = "cuda_device_scan_available"
        elif arch == vulkan:
            scan_available = "vulkan_scan_available"
        elif arch in (x64, arm64):
            scan_available = "cpu_scan_available"
        else:
            raise TaichiRuntimeError(
                "SegmentedLayout._from_device_counts supports only "
                "CPU/CUDA/Vulkan native scan providers."
            )
        if not _prog_available(prog, scan_available):
            raise TaichiRuntimeError(
                "SegmentedLayout._from_device_counts requires the current "
                "backend native scan provider."
            )

        offsets = ti_ndarray(i32, shape=num_segments + 1)
        segment_ids = ScalarNdarray._private_scratch_storage(i32, (capacity,))
        control = ti_ndarray(i32, shape=3)
        segment_ids.fill(-1)
        segmented_layout_prepare_device_counts(
            counts,
            offsets,
            control,
            num_segments,
            max_segment_length,
        )
        PrefixSumExecutor(num_segments + 1).run(offsets)
        segmented_layout_finalize_device_counts(
            offsets,
            segment_ids,
            control,
            num_segments,
            capacity,
            num_items,
        )
        control_host = control.to_numpy()
        status = int(control_host[0])
        observed_items = int(control_host[1])
        actual_max_segment_length = int(control_host[2])
        if status & 1:
            raise TaichiRuntimeError(
                "device counts must satisfy 0 <= count <= "
                f"max_segment_length ({max_segment_length}); no layout was "
                "published."
            )
        if status & 2:
            raise TaichiRuntimeError(
                "device counts summed to "
                f"{observed_items}, expected exact num_items={num_items}; "
                "no layout was published."
            )

        shared_scan_workspace_bytes = None
        detailed_stats = getattr(
            prog, "_primitive_workspace_detailed_stats", None
        )
        if detailed_stats is not None:
            workspace_snapshot = detailed_stats()
            shared_scan_workspace_bytes = sum(
                int(group["reserved_bytes"])
                for group in workspace_snapshot["groups"]
                if group["family"] == "scan"
            )

        self = cls.__new__(cls)
        self._encoding = "device_counts"
        self._num_items = num_items
        self._capacity = capacity
        self._num_segments = num_segments
        self._max_segment_length = actual_max_segment_length
        self._offsets_host = None
        self._offsets = offsets
        self._segment_ids = segment_ids
        self._topology_bytes = (num_segments + 1 + capacity) * 4
        self._runtime_prog = prog
        self._device_generation_stats = {
            "schema_version": 1,
            "generation": {
                "encoding": "device_counts",
                "num_segments": num_segments,
                "num_items": num_items,
                "capacity": capacity,
                "max_segment_length": actual_max_segment_length,
            },
            "resources": {
                "borrowed_counts_bytes": num_segments * 4,
                "owned_offsets_bytes": (num_segments + 1) * 4,
                "owned_segment_ids_bytes": capacity * 4,
                "owned_topology_bytes": self._topology_bytes,
                "construction_control_bytes": 12,
                "construction_explicit_array_peak_bytes_excluding_shared_workspace": (
                    self._topology_bytes + 12
                ),
                "device_to_host_control_bytes": 12,
                "device_to_host_payload_bytes": 0,
                "device_kernel_published_topology_bytes": self._topology_bytes,
                "shared_scan_workspace_bytes_at_publish": (
                    shared_scan_workspace_bytes
                ),
            },
            "contract": {
                "counts_ownership": "borrowed_during_build",
                "counts_retained_after_build": False,
                "topology_ownership": "layout_generation",
                "construction_sync_count": 1,
                "payload_device_to_host": False,
                "failure_publishes_partial_layout": False,
                "row_local_order": "caller_fill_order",
                "shared_scan_workspace_ownership_scope": (
                    "program_scan_arena"
                ),
                "shared_scan_workspace_in_explicit_capacity": False,
                "explicit_array_bytes_are_logical_payload": True,
                "runtime_allocator_overhead_reported": False,
                "total_owned_bytes_reported": False,
            },
        }
        return self

    def _require_current_runtime(self):
        if (
            self._runtime_prog is not get_runtime().prog
            or self._offsets.arr is None
            or self._segment_ids.arr is None
        ):
            raise TaichiRuntimeError(
                "SegmentedLayout cannot be used after its Taichi runtime has "
                "been reset."
            )

    def _debug_device_generation_stats(self):
        self._require_current_runtime()
        if self._device_generation_stats is None:
            return None
        return {
            key: dict(value) if isinstance(value, dict) else value
            for key, value in self._device_generation_stats.items()
        }

    @classmethod
    def from_offsets(cls, offsets, *, capacity=None):
        """Build a layout from CSR-style offsets.

        Offsets must start at zero, be nondecreasing, and contain at least two
        entries. The final offset is the active item count. Empty segments are
        represented by repeated offsets.
        """

        owned_offsets = None
        if (
            type(offsets) is ScalarNdarray
            and offsets.dtype == i32
            and len(offsets.shape) == 1
            and offsets.shape[0] >= 2
            and offsets._runtime_prog is get_runtime().prog
            and current_cfg().arch in (cuda, vulkan)
        ):
            # Validate the same immutable allocation the layout will use, even
            # when the caller immediately overwrites its source after publication.
            owned_offsets = ScalarNdarray._private_scratch_storage(i32, offsets.shape)
            owned_offsets.copy_from(offsets)
            offsets_host = owned_offsets.to_numpy()
        else:
            offsets_host = _segmented_host_integer_array(offsets, "offsets")
        if offsets_host.size < 2:
            raise ValueError("offsets must contain at least [0, end].")
        if int(offsets_host[0]) != 0:
            raise ValueError("offsets must start at zero.")
        if np.any(offsets_host[1:] < offsets_host[:-1]):
            raise ValueError("offsets must be nondecreasing.")
        num_items = int(offsets_host[-1])
        if capacity is None:
            capacity = max(1, num_items)
        if isinstance(capacity, bool) or not isinstance(
            capacity, (int, np.integer)
        ):
            raise TypeError("capacity must be a Python integer or None.")
        capacity = int(capacity)
        if capacity <= 0 or capacity > 0x7FFFFFFF:
            raise ValueError("capacity must satisfy 1 <= capacity <= 2^31-1.")
        if num_items > capacity:
            raise ValueError(
                "offsets final value must not exceed fixed layout capacity."
            )
        return cls(
            encoding="offsets",
            offsets_host=offsets_host,
            segment_ids_host=_segment_ids_from_offsets(offsets_host, capacity),
            num_items=num_items,
            capacity=capacity,
            _owned_offsets=owned_offsets,
        )

    @classmethod
    def from_segment_ids(
        cls,
        segment_ids,
        num_segments,
        *,
        size=None,
        capacity=None,
    ):
        """Build a layout from nondecreasing, zero-based segment IDs.

        Missing IDs represent empty segments. The optional `size` selects an
        active prefix; remaining fixed-capacity entries are normalized to -1.
        """

        if isinstance(num_segments, bool) or not isinstance(
            num_segments, (int, np.integer)
        ):
            raise TypeError("num_segments must be a Python integer.")
        num_segments = int(num_segments)
        if num_segments <= 0 or num_segments > 0x7FFFFFFF:
            raise ValueError("num_segments must satisfy 1 <= value <= 2^31-1.")
        source = _segmented_host_integer_array(segment_ids, "segment_ids")
        source_size = int(source.size)
        if size is None:
            size = source_size
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
            raise TypeError("size must be a Python integer or None.")
        size = int(size)
        if size < 0 or size > source_size:
            raise ValueError("size must satisfy 0 <= size <= segment_ids length.")
        active = source[:size]
        if active.size > 0:
            if np.any(active < 0) or np.any(active >= num_segments):
                raise ValueError(
                    "active segment_ids must be in [0, num_segments)."
                )
            if np.any(active[1:] < active[:-1]):
                raise ValueError("active segment_ids must be nondecreasing.")
        if capacity is None:
            capacity = max(1, source_size)
        if isinstance(capacity, bool) or not isinstance(
            capacity, (int, np.integer)
        ):
            raise TypeError("capacity must be a Python integer or None.")
        capacity = int(capacity)
        if capacity <= 0 or capacity > 0x7FFFFFFF:
            raise ValueError("capacity must satisfy 1 <= capacity <= 2^31-1.")
        if size > capacity:
            raise ValueError("active segment_ids size must not exceed capacity.")
        ids_host = np.full(capacity, -1, dtype=np.int32)
        ids_host[:size] = active
        counts = np.bincount(active, minlength=num_segments).astype(
            np.int64, copy=False
        )
        offsets_host = np.empty(num_segments + 1, dtype=np.int32)
        offsets_host[0] = 0
        offsets_host[1:] = np.cumsum(counts, dtype=np.int64).astype(np.int32)
        return cls(
            encoding="segment_ids",
            offsets_host=offsets_host,
            segment_ids_host=ids_host,
            num_items=size,
            capacity=capacity,
        )

    @property
    def encoding(self):
        return self._encoding

    @property
    def num_items(self):
        return self._num_items

    @property
    def capacity(self):
        return self._capacity

    @property
    def num_segments(self):
        return self._num_segments

    @property
    def max_segment_length(self):
        return self._max_segment_length

    @property
    def topology_bytes(self):
        return self._topology_bytes


class SegmentedWorkspace:
    """Reusable child workspaces for segmented scan and reduce."""

    def __init__(self, max_items=None, max_segments=None):
        self.max_items = max_items
        self.max_segments = max_segments
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._buffers = {}
        self._buffer_bytes = 0
        self._scan_executors = {}
        self._grouped_reduce_workspace = None
        self._transform_workspace = None
        self._last_scan_method = None
        self._definitions = {}

    @property
    def last_scan_method(self):
        """Return the concrete method selected by the latest scan call."""

        return self._last_scan_method

    def check_layout(self, layout):
        if not isinstance(layout, SegmentedLayout):
            raise TypeError("layout must be a SegmentedLayout instance.")
        layout._require_current_runtime()
        if self.max_items is not None and layout.capacity > self.max_items:
            raise ValueError(
                f"Layout capacity {layout.capacity} exceeds "
                f"max_items={self.max_items}."
            )
        if (
            self.max_segments is not None
            and layout.num_segments > self.max_segments
        ):
            raise ValueError(
                f"Layout segment count {layout.num_segments} exceeds "
                f"max_segments={self.max_segments}."
            )

    def _definition(self, kind, dtype, layout, method, ndarray_mode, *, inclusive=True, in_place=False):
        from ._segmented_definition import SegmentedDefinition

        # Selection remains request-specific; a shared workspace's latest call
        # does not determine another layout's route. Definitions hold no owner
        # or topology bytes and are reusable across equivalent layout facts.
        selected = (
            _select_segmented_scan_method(dtype, layout, method)
            if kind == "scan"
            else "grouped" if ndarray_mode and method in ("auto", "grouped") else "serial"
        )
        key = (kind, dtype, selected, ndarray_mode, layout.capacity, layout.num_segments, bool(inclusive), in_place)
        definition = self._definitions.get(key)
        if definition is None:
            definition = SegmentedDefinition(*key)
            self._definitions[key] = definition
        return definition

    def _get_grouped_reduce_workspace(self, layout):
        if self._grouped_reduce_workspace is None:
            self._grouped_reduce_workspace = GroupedReduceWorkspace(
                max_items=self.max_items,
                max_groups=self.max_segments,
            )
        self._grouped_reduce_workspace.check_shape(
            layout.capacity, layout.num_segments
        )
        return self._grouped_reduce_workspace

    def _get_transform_workspace(self, layout):
        if self._transform_workspace is None:
            self._transform_workspace = TransformWorkspace(
                max_items=self.max_items
            )
        self._transform_workspace.check_shape(layout.capacity)
        return self._transform_workspace

    def _get_scan_executor(self, layout):
        executor = self._scan_executors.get(layout.capacity)
        if executor is None:
            executor = PrefixSumExecutor(layout.capacity)
            self._scan_executors[layout.capacity] = executor
        return executor

    def _get_base_buffer(self, dtype, layout):
        return self._private_buffer("segment_bases", dtype, layout.num_segments)

    def _shifted_scan_storage(self, values, output, layout):
        if isinstance(values, ScalarField) and (values.snode.ptr.offset or output.snode.ptr.offset):
            # Native ndarray scans index from zero. Stage in logical Field order
            # and keep the same scratch resident across direct calls or replays.
            return self._private_buffer("global_scan", values.dtype, layout.capacity)
        return None

    def _private_buffer(self, role, dtype, count):
        key = (role, dtype, count)
        buffer = self._buffers.get(key)
        if buffer is None:
            buffer = ScalarNdarray._private_scratch_storage(dtype, (count,))
            self._buffers[key] = buffer
            self._buffer_bytes += count * _dtype_nbytes(dtype)
        return buffer

    def _scan_provider_workspace_bytes(self):
        prog = get_runtime().prog
        if prog is None:
            return 0
        arch = current_cfg().arch
        if arch == cuda:
            name = "cuda_device_scan_workspace_bytes"
        elif arch == vulkan:
            name = "vulkan_scan_workspace_bytes"
        elif arch in (x64, arm64):
            name = "cpu_scan_workspace_bytes"
        else:
            return 0
        if not _prog_has(prog, name):
            return 0
        return int(_prog_method(prog, name)())

    def _update_usage(self, *, include_scan_provider=False):
        grouped_current = (
            0
            if self._grouped_reduce_workspace is None
            else int(self._grouped_reduce_workspace.workspace_bytes_current)
        )
        grouped_peak = (
            0
            if self._grouped_reduce_workspace is None
            else int(self._grouped_reduce_workspace.workspace_bytes_peak)
        )
        transform_current = (
            0
            if self._transform_workspace is None
            else int(self._transform_workspace.workspace_bytes_current)
        )
        transform_peak = (
            0
            if self._transform_workspace is None
            else int(self._transform_workspace.workspace_bytes_peak)
        )
        field_scan_bytes = sum(
            executor.workspace_length * 4
            for executor in self._scan_executors.values()
            if executor.large_arr is not None
        )
        self.workspace_bytes_current = (
            self._buffer_bytes
            + grouped_current
            + transform_current
            + field_scan_bytes
        )
        provider_peak = (
            self._scan_provider_workspace_bytes()
            if include_scan_provider
            else 0
        )
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self._buffer_bytes
            + grouped_peak
            + transform_peak
            + field_scan_bytes
            + provider_peak,
            self.workspace_bytes_current,
        )

    def clear(self):
        if self._grouped_reduce_workspace is not None:
            self._grouped_reduce_workspace.clear()
        if self._transform_workspace is not None:
            self._transform_workspace.clear()
        prog = get_runtime().prog
        if prog is not None and current_cfg().arch == cuda:
            _call_optional_prog_method(prog, "cuda_device_scan_clear_workspace")
        self._buffers.clear()
        self._scan_executors.clear()
        self._grouped_reduce_workspace = None
        self._transform_workspace = None
        self._buffer_bytes = 0
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._last_scan_method = None
        self._definitions.clear()


class ReduceWorkspace:
    """Workspace for experimental reductions.

    CUDA production paths use the Driver-only Forge provider. Explicit
    ``cuda_cub`` remains a Toolkit reference path.
    """

    def __init__(self, max_items=None, cache_native_plans=True):
        self.max_items = max_items
        self._cache_native_plans = cache_native_plans
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._field_buffers = {}
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_native_active = False
        self._native_reduce_plan = None
        self._native_reduce_plans = {}
        self._native_reduce_plan_group = None
        self._native_reduce_plan_groups = {}

    def clear(self):
        if self._cuda_device_active:
            from taichi_forge.lang import (
                impl,
            )  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "cuda_device_reduce_clear_workspace")
        if self._cuda_cub_active:
            from taichi_forge.lang import (
                impl,
            )  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "cuda_cub_reduce_clear_workspace")
        if self._vulkan_native_active:
            from taichi_forge.lang import (
                impl,
            )  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "vulkan_reduce_clear_workspace")
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._field_buffers.clear()
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_native_active = False
        self._native_reduce_plan = None
        self._native_reduce_plans.clear()
        self._native_reduce_plan_group = None
        self._native_reduce_plan_groups.clear()

    def check_shape(self, n):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} reduce items, exceeding max_items={self.max_items}."
            )

    def _native_reduce_backend_for_method(self, method):
        arch = current_cfg().arch
        if arch == cuda and method in ("auto", "cuda_device"):
            return "cuda_device"
        if arch == cuda and method == "cuda_cub":
            return "cuda_cub"
        if arch == vulkan and method in ("auto", "vulkan_native"):
            return "vulkan_native"
        if arch in [x64, arm64] and method in ("auto", "cpu_native"):
            return "cpu_native"
        return None

    def _mark_native_reduce_backend_active(self, backend, temp_bytes):
        temp_bytes = 0 if temp_bytes is None else temp_bytes
        if backend == "cuda_device":
            self._cuda_device_active = True
        elif backend == "cuda_cub":
            self._cuda_cub_active = True
        elif backend == "vulkan_native":
            self._vulkan_native_active = True
        self.workspace_bytes_current = max(self.workspace_bytes_current, temp_bytes)
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _try_native_reduce_plan(self, values, output, op, method):
        backend = self._native_reduce_backend_for_method(method)
        return _try_native_plan_from_cache(
            self._native_reduce_plan,
            self._native_reduce_plans if self._cache_native_plans else None,
            backend,
            (values, output),
            lambda plan, temp_bytes: (
                setattr(self, "_native_reduce_plan", plan),
                self._mark_native_reduce_backend_active(backend, temp_bytes),
            ),
            (op,),
        )

    def _try_native_reduce_plan_group(self, values, output, op, method):
        backend = self._native_reduce_backend_for_method(method)
        return _try_native_component_plan_group(
            self._native_reduce_plan_groups,
            backend,
            (values, output),
            (op,),
            lambda group, temp_bytes: self._activate_native_reduce_plan_group(
                backend, group, temp_bytes
            ),
            current_group=self._native_reduce_plan_group,
        )

    def _activate_native_reduce_plan_group(self, backend, group, temp_bytes):
        self._native_reduce_plan_group = group
        if group.plans:
            self._native_reduce_plan = group.plans[-1]
        self._mark_native_reduce_backend_active(backend, temp_bytes)

    def _try_hot_reduce_replay(self, values, output, op, method):
        backend = self._native_reduce_backend_for_method(method)
        if _try_hot_native_plan(
            self._native_reduce_plan,
            backend,
            (values, output),
            lambda plan, temp_bytes: (
                setattr(self, "_native_reduce_plan", plan),
                self._mark_native_reduce_backend_active(backend, temp_bytes),
            ),
            semantic_key=(op,),
        ):
            return True
        return _try_hot_native_plan_group(
            self._native_reduce_plan_group,
            backend,
            (values, output),
            lambda group, temp_bytes: self._activate_native_reduce_plan_group(
                backend, group, temp_bytes
            ),
            semantic_key=(op,),
        )

    def _record_native_reduce_plan(
        self,
        backend,
        method_name,
        values,
        output,
        value_type,
        op,
        call_args,
        n,
        prog,
        *,
        definition=None,
    ):
        cache = self._native_reduce_plans if self._cache_native_plans else None
        plan = _record_native_primitive_plan(
            cache,
            backend,
            method_name,
            (values, output),
            (op,),
            call_args,
            prog,
            value_type,
            n,
            definition=definition,
        )
        self._native_reduce_plan = plan

    def _record_native_reduce_plan_group(self, values, output, op, method, plans):
        backend = self._native_reduce_backend_for_method(method)
        self._native_reduce_plan_group = _record_native_component_plan_group(
            self._native_reduce_plan_groups,
            backend,
            (values, output),
            (op,),
            plans,
        )

    def _get_field_private_buffers(self, n, dtype):
        self.check_shape(n)
        chunk_size = _REDUCE_FIELD_PRIVATE_CHUNK_SIZE
        num_chunks = (n + chunk_size - 1) // chunk_size
        key = (num_chunks, str(dtype))
        if key not in self._field_buffers:
            partial = field(dtype, shape=num_chunks)
            self._field_buffers[key] = {
                "partial": partial,
                "chunk_size": chunk_size,
                "num_chunks": num_chunks,
            }
            bytes_used = num_chunks * _dtype_nbytes(dtype)
            self.workspace_bytes_current += bytes_used
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
        return self._field_buffers[key]


class DeviceCheckResult:
    """Device scalar result for Python-level native checks."""

    __slots__ = ("_scalar", "_kind", "_truth_when", "_ok_when", "_plan")

    def __init__(
        self,
        scalar,
        *,
        kind="count",
        truth_when="nonzero",
        ok_when=None,
        plan=None,
    ):
        self._scalar = scalar
        self._kind = kind
        self._truth_when = truth_when
        self._ok_when = ok_when
        self._plan = plan

    @property
    def device_scalar(self):
        return self._scalar

    @property
    def kind(self):
        return self._kind

    def _read_count(self):
        if isinstance(self._scalar, Ndarray):
            return int(self._scalar.to_numpy()[0])
        return int(self._scalar[None])

    def to_int(self):
        value = self._read_count()
        if value < 0:
            raise OverflowError("Device check count exceeds its i32 result representation")
        return value

    def to_bool(self):
        value = self._read_count()
        if self._truth_when == "zero":
            return value == 0
        return value != 0

    def ok(self):
        if self._ok_when == "zero":
            return self._read_count() == 0
        if self._ok_when == "nonzero":
            return self._read_count() != 0
        return self.to_bool()

    def assert_ok(self, label="device check"):
        """Read this result once and raise on failure. Call before workspace reuse."""
        from taichi_forge.lang.exception import TaichiAssertionError

        count = self.to_int()
        expected = self._ok_when or self._truth_when
        if (count == 0) == (expected == "zero"):
            return
        detail = ""
        if self._plan is not None and self._plan.definition is not None:
            check = self._plan.definition
            detail = f" op={check.op} dtype={check.dtype} size={check.size}"
            if check.op == "index_oob":
                detail += f" allowed=[{check.lower}, {check.upper})"
        raise TaichiAssertionError(f"{label} failed{detail} count={count} expected={expected}")

    def _as_graph_native_node(self):
        if self._plan is None:
            raise RuntimeError("DeviceCheckResult does not have a native replay plan.")
        return _NativePrimitivePlanGraphNode(self._plan, "device_check")


class CheckWorkspace:
    """Workspace for Python-level device checks.

    These checks are scheduled from Python like sort/reduce native algorithms.
    The backend writes one device-side i32 scalar and Python reads it back only
    when callers ask for ``to_int()``, ``to_bool()``, or ``ok()``.
    """

    def __init__(self, max_items=None):
        self.max_items = max_items
        self._owned_workspace_bytes = 0
        self._native_workspace_bytes = 0
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._result_i32_ndarray = None
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_active = False
        self._native_check_plan = None
        self._native_check_plans = {}

    def clear(self):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        if self._cuda_device_active:
            _call_optional_prog_method(prog, "cuda_device_check_count_clear_workspace")
        if self._cuda_cub_active:
            _call_optional_prog_method(prog, "cuda_cub_check_count_clear_workspace")
        if self._vulkan_active:
            _call_optional_prog_method(prog, "vulkan_check_count_clear_workspace")
        self._owned_workspace_bytes = 0
        self._native_workspace_bytes = 0
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._result_i32_ndarray = None
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_active = False
        self._native_check_plan = None
        self._native_check_plans.clear()

    def check_shape(self, n):
        if n <= 0:
            raise ValueError("device check expects at least one input item.")
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} check items, exceeding max_items={self.max_items}."
            )

    def _reserve_bytes(self, byte_count):
        self._owned_workspace_bytes += byte_count
        self._refresh_workspace_bytes()

    def _refresh_workspace_bytes(self):
        self.workspace_bytes_current = (
            self._owned_workspace_bytes + self._native_workspace_bytes
        )
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _get_result_i32_ndarray(self):
        if self._result_i32_ndarray is None:
            self._result_i32_ndarray = ti_ndarray(i32, shape=1)
            self._reserve_bytes(_dtype_nbytes(i32))
        return self._result_i32_ndarray

    def _mark_native_check_backend_active(self, backend, temp_bytes):
        self._native_workspace_bytes = int(temp_bytes or 0)
        if backend == "cuda_device":
            self._cuda_device_active = True
        elif backend == "cuda_cub":
            self._cuda_cub_active = True
        elif backend == "vulkan_native":
            self._vulkan_active = True
        self._refresh_workspace_bytes()

    def _record_native_check_plan(
        self,
        backend,
        method_name,
        values,
        output,
        value_type,
        check_op_id,
        lower,
        upper,
        call_args,
        n,
        prog,
        definition,
    ):
        plan = _record_native_primitive_plan(
            self._native_check_plans,
            backend,
            method_name,
            (values, output),
            (int(value_type), int(check_op_id), int(lower), int(upper)),
            call_args,
            prog,
            value_type,
            n,
            definition=definition,
        )
        self._native_check_plan = plan
        return plan


class DeviceMetricResult:
    __slots__ = ("_scalar", "_kind", "_plan")

    def __init__(self, scalar, *, kind="metric", plan=None):
        self._scalar = scalar
        self._kind = kind
        self._plan = plan

    @property
    def device_scalar(self):
        return self._scalar

    @property
    def kind(self):
        return self._kind

    def to_float(self):
        if isinstance(self._scalar, Ndarray):
            return float(self._scalar.to_numpy()[0])
        return float(self._scalar[None])

    def _as_graph_native_node(self):
        if self._plan is None:
            raise RuntimeError("DeviceMetricResult does not have a native replay plan.")
        return _NativePrimitivePlanGraphNode(self._plan, "device_metric")


class MetricWorkspace:
    """Workspace for Python-level device metric reductions."""

    def __init__(self, max_items=None):
        self.max_items = max_items
        self._owned_workspace_bytes = 0
        self._native_workspace_bytes = 0
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._result_ndarrays = {}
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_active = False
        self._native_metric_plan = None
        self._native_metric_plans = {}

    def clear(self):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        if self._cuda_device_active:
            _call_optional_prog_method(prog, "cuda_device_metric_reduce_clear_workspace")
        if self._cuda_cub_active:
            _call_optional_prog_method(prog, "cuda_cub_metric_reduce_clear_workspace")
        if self._vulkan_active:
            _call_optional_prog_method(prog, "vulkan_metric_reduce_clear_workspace")
        self._owned_workspace_bytes = 0
        self._native_workspace_bytes = 0
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._result_ndarrays.clear()
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_active = False
        self._native_metric_plan = None
        self._native_metric_plans.clear()

    def check_shape(self, n):
        if n <= 0:
            raise ValueError("device metric expects at least one input item.")
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} metric items, exceeding max_items={self.max_items}."
            )

    def _reserve_bytes(self, byte_count):
        self._owned_workspace_bytes += byte_count
        self._refresh_workspace_bytes()

    def _refresh_workspace_bytes(self):
        self.workspace_bytes_current = (
            self._owned_workspace_bytes + self._native_workspace_bytes
        )
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _get_result_ndarray(self, dtype):
        result = self._result_ndarrays.get(dtype)
        if result is None:
            result = ti_ndarray(dtype, shape=1)
            self._result_ndarrays[dtype] = result
            self._reserve_bytes(_dtype_nbytes(dtype))
        return result

    def _mark_native_metric_backend_active(self, backend, temp_bytes):
        self._native_workspace_bytes = int(temp_bytes or 0)
        if backend == "cuda_device":
            self._cuda_device_active = True
        elif backend == "cuda_cub":
            self._cuda_cub_active = True
        elif backend == "vulkan_native":
            self._vulkan_active = True
        self._refresh_workspace_bytes()

    def _record_native_metric_plan(
        self,
        backend,
        method_name,
        values,
        other,
        output,
        value_type,
        metric_op_id,
        call_args,
        n,
        prog,
        definition,
    ):
        plan = _record_native_primitive_plan(
            self._native_metric_plans,
            backend,
            method_name,
            (values, other, output),
            (int(value_type), int(metric_op_id)),
            call_args,
            prog,
            value_type,
            n,
            definition=definition,
        )
        self._native_metric_plan = plan
        return plan


def _as_check_workspace(workspace, n):
    if workspace is None:
        workspace = CheckWorkspace(max_items=n)
    if not isinstance(workspace, CheckWorkspace):
        raise TypeError("workspace must be a CheckWorkspace instance or None.")
    workspace.check_shape(n)
    return workspace


def _as_metric_workspace(workspace, n):
    if workspace is None:
        workspace = MetricWorkspace(max_items=n)
    if not isinstance(workspace, MetricWorkspace):
        raise TypeError("workspace must be a MetricWorkspace instance or None.")
    workspace.check_shape(n)
    return workspace


def _check_value_type(dtype):
    if dtype not in _CHECK_VALUE_DTYPES:
        raise TypeError(
            "native device check currently supports i32/u32/i64/u64/f32/f64 "
            "scalar ndarray, StructNdarray scalar member, and dense field inputs."
        )
    return _CHECK_VALUE_TYPE[dtype]


def _metric_value_type(dtype):
    if dtype not in _METRIC_VALUE_DTYPES:
        raise TypeError(
            "native device metric currently supports f32/f64 scalar ndarray, "
            "StructNdarray scalar member, and dense field inputs."
        )
    return _METRIC_VALUE_TYPE[dtype]


def _check_numeric_view(op_name, arr, *, dtype=None, integer=False):
    view = _primitive_view(arr)
    if view is None or not (
        view.is_plain_ndarray or view.is_struct_scalar_member or view.is_dense_field
    ):
        raise TypeError(
            f"{op_name} expects a scalar 1D ndarray, StructNdarray scalar "
            "member, or dense field."
        )
    if view.element_shape:
        raise TypeError(f"{op_name} expects scalar 1D values.")
    if len(view.shape) != 1:
        raise ValueError(f"{op_name} expects 1D input.")
    if view.shape[0] <= 0:
        raise ValueError(f"{op_name} expects at least one input item.")
    if dtype is not None and view.dtype != dtype:
        raise TypeError(f"{op_name} expects {dtype} input.")
    if integer and view.dtype not in _CHECK_INTEGER_DTYPES:
        raise TypeError(f"{op_name} expects integer indices.")
    _check_value_type(view.dtype)
    return view


def _metric_numeric_view(op_name, arr):
    view = _primitive_view(arr)
    if view is None or not (
        view.is_plain_ndarray or view.is_struct_scalar_member or view.is_dense_field
    ):
        raise TypeError(
            f"{op_name} expects a scalar 1D ndarray, StructNdarray scalar "
            "member, or dense field."
        )
    if view.element_shape:
        raise TypeError(f"{op_name} expects scalar 1D values.")
    if len(view.shape) != 1:
        raise ValueError(f"{op_name} expects 1D input.")
    if view.shape[0] <= 0:
        raise ValueError(f"{op_name} expects at least one input item.")
    _metric_value_type(view.dtype)
    return view


def _metric_array_call_parts(view):
    if view.is_dense_field:
        raise TypeError("internal error: dense field is not an ndarray call view.")
    if view.is_plain_ndarray:
        return view.payload_arr, 0, _dtype_nbytes(view.dtype)
    return view.payload_arr, view.offset, view.stride


def _check_count_backend(method):
    if method not in _SUPPORTED_CHECK_METHODS:
        raise ValueError(
            f"Unsupported device check method '{method}'. Supported methods: "
            f"{sorted(_SUPPORTED_CHECK_METHODS)}"
        )
    _warn_cuda_toolkit_reference_method(method)
    arch = current_cfg().arch
    if method == "cuda_cub":
        return "cuda_cub" if arch == cuda else None
    if method == "cuda_device":
        return "cuda_device" if arch == cuda else None
    if method == "vulkan_native":
        return "vulkan_native" if arch == vulkan else None
    if method == "cpu_native":
        return "cpu_native" if arch in (x64, arm64) else None
    if arch == cuda:
        return "cuda_device"
    if arch == vulkan:
        return "vulkan_native"
    if arch in (x64, arm64):
        return "cpu_native"
    return None


def _metric_reduce_backend(method):
    if method not in _SUPPORTED_METRIC_METHODS:
        raise ValueError(
            f"Unsupported device metric method '{method}'. Supported methods: "
            f"{sorted(_SUPPORTED_METRIC_METHODS)}"
        )
    _warn_cuda_toolkit_reference_method(method)
    arch = current_cfg().arch
    if method == "cuda_cub":
        return "cuda_cub" if arch == cuda else None
    if method == "cuda_device":
        return "cuda_device" if arch == cuda else None
    if method == "vulkan_native":
        return "vulkan_native" if arch == vulkan else None
    if method == "cpu_native":
        return "cpu_native" if arch in (x64, arm64) else None
    if arch == cuda:
        return "cuda_device"
    if arch == vulkan:
        return "vulkan_native"
    if arch in (x64, arm64):
        return "cpu_native"
    return None


def _native_check_count(
    values,
    *,
    check_op,
    lower=0,
    upper=0,
    kind="count",
    truth_when="nonzero",
    ok_when=None,
    method="auto",
    workspace=None,
):
    reject_unsupported_automatic_ad("check")
    values_view = _check_numeric_view(
        "index_bounds_check" if check_op == "index_oob" else check_op,
        values,
        integer=check_op == "index_oob",
    )
    n = values_view.num_elements
    workspace = _as_check_workspace(workspace, n)
    output = workspace._get_result_i32_ndarray()
    backend = _check_count_backend(method)
    if backend is None:
        raise RuntimeError(
            f"Native device check method '{method}' is unavailable for arch "
            f"{current_cfg().arch}."
        )

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    definition = CheckDefinition(n, values_view.dtype, check_op, lower, upper)
    value_type, check_op_id = definition.value_type, definition.op_id
    lower, upper = definition.lower, definition.upper
    if backend in ("cuda_device", "cuda_cub"):
        prefix = "cuda_device" if backend == "cuda_device" else "cuda_cub"
        if not _prog_available(prog, f"{prefix}_check_count_available"):
            raise RuntimeError(f"CUDA {backend} check_count is unavailable.")
        if values_view.is_dense_field:
            native_method_name = f"{prefix}_check_count_dense_field"
        elif values_view.is_plain_ndarray:
            native_method_name = f"{prefix}_check_count_ndarray"
        else:
            native_method_name = f"{prefix}_check_count_strided_ndarray"
        native_method = _prog_method(prog, native_method_name)
        if native_method is None:
            raise RuntimeError(f"CUDA {backend} check_count method is unavailable.")
    elif backend == "vulkan_native":
        if not _prog_available(prog, "vulkan_check_count_available"):
            raise RuntimeError("Vulkan check_count is unavailable.")
        if not _prog_value_available(
            prog, "vulkan_check_count_value_type_available", value_type
        ):
            raise RuntimeError("Vulkan check_count does not support this dtype.")
        if values_view.is_dense_field:
            native_method_name = "vulkan_check_count_dense_field"
        elif values_view.is_plain_ndarray:
            native_method_name = "vulkan_check_count_ndarray"
        else:
            native_method_name = "vulkan_check_count_strided_ndarray"
        native_method = _prog_method(prog, native_method_name)
        if native_method is None:
            raise RuntimeError("Vulkan check_count method is unavailable.")
    else:
        if not _prog_available(prog, "cpu_check_count_available"):
            raise RuntimeError("CPU check_count is unavailable.")
        if values_view.is_dense_field:
            native_method_name = "cpu_check_count_dense_field"
        elif values_view.is_plain_ndarray:
            native_method_name = "cpu_check_count_ndarray"
        else:
            native_method_name = "cpu_check_count_strided_ndarray"
        native_method = _prog_method(prog, native_method_name)
        if native_method is None:
            raise RuntimeError("CPU check_count method is unavailable.")

    if values_view.is_dense_field:
        call_args = (
            values_view.snode, output.arr, value_type, n, check_op_id, lower, upper
        )
    elif values_view.is_plain_ndarray:
        call_args = (
            values_view.payload_arr, output.arr, value_type, check_op_id, lower, upper
        )
    else:
        call_args = (
            values_view.payload_arr,
            output.arr,
            value_type,
            values_view.offset,
            values_view.stride,
            check_op_id,
            lower,
            upper,
        )
    temp_bytes = native_method(*call_args)
    workspace._mark_native_check_backend_active(backend, temp_bytes)
    plan = workspace._record_native_check_plan(
        backend,
        native_method_name,
        values,
        output,
        value_type,
        check_op_id,
        lower,
        upper,
        call_args,
        n,
        prog,
        definition,
    )
    return DeviceCheckResult(
        output, kind=kind, truth_when=truth_when, ok_when=ok_when, plan=plan
    )


def _native_metric_reduce(
    values,
    *,
    other=None,
    metric_op,
    kind="metric",
    method="auto",
    workspace=None,
):
    reject_unsupported_automatic_ad("metric")
    values_view = _metric_numeric_view(metric_op, values)
    if other is not None:
        other_view = _metric_numeric_view(metric_op, other)
        if other_view.dtype != values_view.dtype or other_view.shape != values_view.shape:
            raise TypeError(f"{metric_op} inputs must have the same dtype and shape.")
    else:
        other_view = values_view
    n = values_view.num_elements
    workspace = _as_metric_workspace(workspace, n)
    output = workspace._get_result_ndarray(values_view.dtype)
    backend = _metric_reduce_backend(method)
    if backend is None:
        raise RuntimeError(
            f"Native device metric method '{method}' is unavailable for arch "
            f"{current_cfg().arch}."
        )

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    definition = MetricDefinition(n, values_view.dtype, metric_op)
    value_type, metric_op_id = definition.value_type, definition.op_id
    mixed_dense_array = values_view.is_dense_field != other_view.is_dense_field
    if backend in ("cuda_device", "cuda_cub"):
        prefix = "cuda_device" if backend == "cuda_device" else "cuda_cub"
        if not _prog_available(prog, f"{prefix}_metric_reduce_available"):
            raise RuntimeError(f"CUDA {backend} metric_reduce is unavailable.")
        if not _prog_value_available(
            prog, f"{prefix}_metric_reduce_value_type_available", value_type
        ):
            raise RuntimeError(
                f"CUDA {backend} metric_reduce does not support this dtype."
            )
        if values_view.is_dense_field and other_view.is_dense_field:
            native_method_name = f"{prefix}_metric_reduce_dense_field"
        elif mixed_dense_array:
            native_method_name = (
                f"{prefix}_metric_reduce_dense_field_strided_ndarray"
            )
        elif values_view.is_plain_ndarray and other_view.is_plain_ndarray:
            native_method_name = f"{prefix}_metric_reduce_ndarray"
        else:
            native_method_name = f"{prefix}_metric_reduce_strided_ndarray"
        native_method = _prog_method(prog, native_method_name)
        if native_method is None:
            raise RuntimeError(
                f"CUDA {backend} metric_reduce method is unavailable."
            )
    elif backend == "vulkan_native":
        if not _prog_available(prog, "vulkan_metric_reduce_available"):
            raise RuntimeError("Vulkan metric_reduce is unavailable.")
        if not _prog_value_available(
            prog, "vulkan_metric_reduce_value_type_available", value_type
        ):
            raise RuntimeError("Vulkan metric_reduce does not support this dtype.")
        if values_view.is_dense_field and other_view.is_dense_field:
            native_method_name = "vulkan_metric_reduce_dense_field"
        elif mixed_dense_array:
            native_method_name = "vulkan_metric_reduce_dense_field_strided_ndarray"
        elif values_view.is_plain_ndarray and other_view.is_plain_ndarray:
            native_method_name = "vulkan_metric_reduce_ndarray"
        else:
            native_method_name = "vulkan_metric_reduce_strided_ndarray"
        native_method = _prog_method(prog, native_method_name)
        if native_method is None:
            raise RuntimeError("Vulkan metric_reduce method is unavailable.")
    else:
        if not _prog_available(prog, "cpu_metric_reduce_available"):
            raise RuntimeError("CPU metric_reduce is unavailable.")
        if not _prog_value_available(
            prog, "cpu_metric_reduce_value_type_available", value_type
        ):
            raise RuntimeError("CPU metric_reduce does not support this dtype.")
        if values_view.is_dense_field and other_view.is_dense_field:
            native_method_name = "cpu_metric_reduce_dense_field"
        elif mixed_dense_array:
            native_method_name = "cpu_metric_reduce_dense_field_strided_ndarray"
        elif values_view.is_plain_ndarray and other_view.is_plain_ndarray:
            native_method_name = "cpu_metric_reduce_ndarray"
        else:
            native_method_name = "cpu_metric_reduce_strided_ndarray"
        native_method = _prog_method(prog, native_method_name)
        if native_method is None:
            raise RuntimeError("CPU metric_reduce method is unavailable.")

    if values_view.is_dense_field and other_view.is_dense_field:
        call_args = (
            values_view.snode, other_view.snode, output.arr, value_type, n, metric_op_id
        )
    elif mixed_dense_array:
        if values_view.is_dense_field:
            field_view = values_view
            array_view = other_view
            field_is_values = True
        else:
            field_view = other_view
            array_view = values_view
            field_is_values = False
        array_arr, array_offset, array_stride = _metric_array_call_parts(array_view)
        call_args = (
            field_view.snode,
            array_arr,
            output.arr,
            value_type,
            n,
            array_offset,
            array_stride,
            field_is_values,
            metric_op_id,
        )
    elif values_view.is_plain_ndarray and other_view.is_plain_ndarray:
        call_args = (
            values_view.payload_arr,
            other_view.payload_arr,
            output.arr,
            value_type,
            metric_op_id,
        )
    else:
        call_args = (
            values_view.payload_arr,
            other_view.payload_arr,
            output.arr,
            value_type,
            values_view.offset,
            values_view.stride,
            other_view.offset,
            other_view.stride,
            metric_op_id,
        )
    temp_bytes = native_method(*call_args)
    workspace._mark_native_metric_backend_active(backend, temp_bytes)
    plan = workspace._record_native_metric_plan(
        backend,
        native_method_name,
        values,
        other,
        output,
        value_type,
        metric_op_id,
        call_args,
        n,
        prog,
        definition,
    )
    return DeviceMetricResult(output, kind=kind, plan=plan)


def count_if(flags, *, method="auto", workspace=None):
    return _native_check_count(
        flags, check_op="nonzero", method=method, workspace=workspace
    )


def any_if(flags, *, method="auto", workspace=None):
    return _native_check_count(
        flags,
        check_op="nonzero",
        kind="predicate",
        truth_when="nonzero",
        ok_when="nonzero",
        method=method,
        workspace=workspace,
    )


def all_if(flags, *, method="auto", workspace=None):
    return _native_check_count(
        flags,
        check_op="zero",
        kind="predicate",
        truth_when="zero",
        ok_when="zero",
        method=method,
        workspace=workspace,
    )


def nan_count(values, *, method="auto", workspace=None):
    return _native_check_count(
        values,
        check_op="nan",
        kind="count",
        truth_when="nonzero",
        ok_when="zero",
        method=method,
        workspace=workspace,
    )


def inf_count(values, *, method="auto", workspace=None):
    return _native_check_count(
        values,
        check_op="inf",
        kind="count",
        truth_when="nonzero",
        ok_when="zero",
        method=method,
        workspace=workspace,
    )


def all_finite(values, *, method="auto", workspace=None):
    return _native_check_count(
        values,
        check_op="not_finite",
        kind="predicate",
        truth_when="zero",
        ok_when="zero",
        method=method,
        workspace=workspace,
    )


def index_bounds_check(indices, upper, *, lower=0, method="auto", workspace=None):
    return _native_check_count(
        indices,
        check_op="index_oob",
        lower=lower,
        upper=upper,
        kind="count",
        truth_when="nonzero",
        ok_when="zero",
        method=method,
        workspace=workspace,
    )


def max_abs(values, *, method="auto", workspace=None):
    return _native_metric_reduce(
        values,
        metric_op="max_abs",
        kind="max_abs",
        method=method,
        workspace=workspace,
    )


def max_abs_delta(values, reference, *, method="auto", workspace=None):
    return _native_metric_reduce(
        values,
        other=reference,
        metric_op="max_abs_delta",
        kind="max_abs_delta",
        method=method,
        workspace=workspace,
    )


class _DeviceCheckNamespace:
    count_if = staticmethod(count_if)
    any_if = staticmethod(any_if)
    all_if = staticmethod(all_if)
    nan_count = staticmethod(nan_count)
    inf_count = staticmethod(inf_count)
    all_finite = staticmethod(all_finite)
    index_bounds_check = staticmethod(index_bounds_check)
    max_abs = staticmethod(max_abs)
    max_abs_delta = staticmethod(max_abs_delta)


check = _DeviceCheckNamespace()


class HistogramWorkspace:
    """Workspace for experimental fixed-bin histogram.

    CUDA production paths use the Driver-only Forge provider; explicit
    ``cuda_cub`` remains a Toolkit reference path. Vulkan ndarray fast path
    uses native compute shaders. Field fallback uses Forge kernels, selecting a
    zero-workspace direct path for small inputs and a chunk-private path for
    larger fixed-bin histograms.
    """

    def __init__(self, max_items=None, max_bins=None):
        self.max_items = max_items
        self.max_bins = max_bins
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._field_buffers = {}
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_native_active = False
        self._native_histogram_plan = None
        self._native_histogram_plans = {}
        self._staged_histogram_plan_group = None
        self._staged_histogram_plan_groups = {}
        self._staged_member_buffers = {}
        self._staged_member_transform_workspace = None

    def clear(self):
        if self._cuda_device_active:
            from taichi_forge.lang import (
                impl,
            )  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "cuda_device_histogram_clear_workspace")
        if self._cuda_cub_active:
            from taichi_forge.lang import (
                impl,
            )  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "cuda_cub_histogram_clear_workspace")
        if self._vulkan_native_active:
            from taichi_forge.lang import (
                impl,
            )  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "vulkan_histogram_clear_workspace")
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._field_buffers.clear()
        self._cuda_device_active = False
        self._cuda_cub_active = False
        self._vulkan_native_active = False
        self._native_histogram_plan = None
        self._native_histogram_plans.clear()
        self._staged_histogram_plan_group = None
        self._staged_histogram_plan_groups.clear()
        self._staged_member_buffers.clear()
        if self._staged_member_transform_workspace is not None:
            self._staged_member_transform_workspace.clear()
        self._staged_member_transform_workspace = None

    def check_shape(self, n, num_bins):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} histogram items, exceeding max_items={self.max_items}."
            )
        if self.max_bins is not None and num_bins > self.max_bins:
            raise ValueError(
                f"Requested {num_bins} histogram bins, exceeding max_bins={self.max_bins}."
            )

    def _get_field_private_buffers(self, n, num_bins):
        self.check_shape(n, num_bins)
        chunk_size = _HISTOGRAM_FIELD_PRIVATE_CHUNK_SIZE
        num_chunks = (n + chunk_size - 1) // chunk_size
        key = (num_chunks, num_bins)
        if key not in self._field_buffers:
            partial = field(i32, shape=num_chunks * num_bins)
            self._field_buffers[key] = {
                "partial": partial,
                "chunk_size": chunk_size,
                "num_chunks": num_chunks,
            }
            bytes_used = num_chunks * num_bins * 4
            self.workspace_bytes_current += bytes_used
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
        return self._field_buffers[key]

    def _native_histogram_backend_for_method(self, method):
        if current_cfg().arch == cuda:
            if method in ("auto", "cuda_device"):
                return "cuda_device"
            if method in ("cuda_cub", "cuda_two_level"):
                return "cuda_cub"
        backend = _aggregation_backend_for_method(
            method,
            cuda_native=("cuda_cub",),
            cuda_two_level=("cuda_two_level",),
            vulkan_native=("vulkan_native",),
            vulkan_two_level=("vulkan_two_level",),
            cpu_native=("cpu_native",),
            cpu_two_level=("cpu_two_level",),
        )
        if backend in ("cuda_native", "cuda_two_level"):
            return "cuda_cub"
        if backend in ("vulkan_native", "vulkan_two_level"):
            return "vulkan_native"
        if backend in ("cpu_native", "cpu_two_level"):
            return "cpu_native"
        return None

    def _mark_native_histogram_backend_active(self, backend, temp_bytes):
        temp_bytes = 0 if temp_bytes is None else temp_bytes
        if backend == "cuda_device":
            self._cuda_device_active = True
        elif backend == "cuda_cub":
            self._cuda_cub_active = True
        if backend == "vulkan_native":
            self._vulkan_native_active = True
        self.workspace_bytes_current = max(self.workspace_bytes_current, temp_bytes)
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _try_native_histogram_plan(self, values, bins, method, value_type, bin_type):
        backend = self._native_histogram_backend_for_method(method)
        semantic_key = (int(value_type), int(bin_type))
        objects = (values, bins)
        return _try_native_plan_from_cache(
            self._native_histogram_plan,
            self._native_histogram_plans,
            backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_histogram_plan", plan),
                self._mark_native_histogram_backend_active(backend, temp_bytes),
            ),
            semantic_key,
        )

    def _try_hot_native_histogram_plan(self, values, bins, method):
        backend = self._native_histogram_backend_for_method(method)
        if backend is None:
            return False
        return _try_hot_native_plan(
            self._native_histogram_plan,
            backend,
            (values, bins),
            lambda plan, temp_bytes: (
                setattr(self, "_native_histogram_plan", plan),
                self._mark_native_histogram_backend_active(backend, temp_bytes),
            ),
        )

    def _record_native_histogram_plan(
        self,
        backend,
        method_name,
        values,
        bins,
        value_type,
        bin_type,
        call_args,
        n,
        prog,
        definition,
    ):
        plan = _record_native_primitive_plan(
            self._native_histogram_plans,
            backend,
            method_name,
            (values, bins),
            (int(value_type), int(bin_type)),
            call_args,
            prog,
            value_type,
            n,
            definition=definition,
        )
        self._native_histogram_plan = plan

    def _staged_histogram_semantic_key(
        self, method, value_type, bin_type, n, num_bins
    ):
        return _component_group_semantic_key(
            "histogram_staged",
            method,
            int(value_type),
            int(bin_type),
            int(n),
            int(num_bins),
        )

    def _try_staged_histogram_plan_group(
        self, values, bins, method, value_type, bin_type, n, num_bins
    ):
        backend = self._native_histogram_backend_for_method(method)
        if backend is None:
            return False
        semantic_key = self._staged_histogram_semantic_key(
            method, value_type, bin_type, n, num_bins
        )
        objects = (values, bins)
        group = self._staged_histogram_plan_group

        def mark_group(matched_group, temp_bytes):
            self._staged_histogram_plan_group = matched_group
            self._native_histogram_plan = (
                matched_group.plans[-1] if matched_group.plans else None
            )
            self._mark_native_histogram_backend_active(backend, temp_bytes)
            self._record_staged_child_workspace(
                self._staged_member_transform_workspace
            )

        return _try_native_plan_group_from_cache(
            group,
            self._staged_histogram_plan_groups,
            backend,
            objects,
            semantic_key,
            mark_group,
        )

    def _try_hot_staged_histogram_plan_group(self, values, bins, method):
        backend = self._native_histogram_backend_for_method(method)
        if backend is None:
            return False
        group = self._staged_histogram_plan_group
        if group is None:
            return False
        if len(group.semantic_key) < 3 or group.semantic_key[2] != method:
            return False
        return _try_hot_native_plan_group(
            group,
            backend,
            (values, bins),
            lambda hot_group, temp_bytes: (
                setattr(self, "_staged_histogram_plan_group", hot_group),
                setattr(
                    self,
                    "_native_histogram_plan",
                    hot_group.plans[-1] if hot_group.plans else None,
                ),
                self._mark_native_histogram_backend_active(backend, temp_bytes),
                self._record_staged_child_workspace(
                    self._staged_member_transform_workspace
                ),
            ),
        )

    def _record_staged_histogram_plan_group(
        self, values, bins, method, value_type, bin_type, n, num_bins, plans
    ):
        backend = self._native_histogram_backend_for_method(method)
        if backend is None or len(plans) < 2:
            return
        semantic_key = self._staged_histogram_semantic_key(
            method, value_type, bin_type, n, num_bins
        )
        self._staged_histogram_plan_group = _record_native_plan_group(
            self._staged_histogram_plan_groups,
            backend,
            (values, bins),
            semantic_key,
            plans,
        )

    def _record_staged_child_workspace(self, child_workspace):
        if child_workspace is None:
            return
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self.workspace_bytes_current + child_workspace.workspace_bytes_peak,
        )

    def _get_staged_member_transform_workspace(self):
        if self._staged_member_transform_workspace is None:
            self._staged_member_transform_workspace = TransformWorkspace()
        return self._staged_member_transform_workspace

    def _get_staged_member_buffer(self, role, dtype, n):
        limit = self.max_bins if role == "bins" else self.max_items
        if limit is not None and n > limit:
            kind = "bins" if role == "bins" else "items"
            raise ValueError(
                f"Requested {n} histogram {kind}, exceeding max_{kind}={limit}."
            )
        key = (role, str(dtype), int(n))
        buffer = self._staged_member_buffers.get(key)
        if buffer is None:
            buffer = ti_ndarray(dtype, shape=n)
            self._staged_member_buffers[key] = buffer
            self.workspace_bytes_current += n * _dtype_nbytes(dtype)
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
            self._native_histogram_plan = None
            self._native_histogram_plans.clear()
            self._staged_histogram_plan_group = None
            self._staged_histogram_plan_groups.clear()
            if self._staged_member_transform_workspace is not None:
                self._staged_member_transform_workspace.clear()
        return buffer


class TransformWorkspace:
    """Workspace metadata for experimental affine transforms.

    CUDA driver and CPU native paths are zero-workspace. Vulkan native uses one
    cached 8-byte params buffer; field/SNode fallback stays in Forge kernels.
    """

    def __init__(self, max_items=None, cache_native_plans=True):
        self.max_items = max_items
        self._cache_native_plans = cache_native_plans
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._vulkan_native_active = False
        self._native_transform_plan = None
        self._native_transform_plans = {}
        self._native_transform_plan_group = None
        self._native_transform_plan_groups = {}

    def check_shape(self, n):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} transform items, exceeding max_items={self.max_items}."
            )

    def _native_transform_backend_for_method(self, method):
        arch = current_cfg().arch
        if arch == cuda and method in ("auto", "cuda_device"):
            return "cuda_device"
        if arch == vulkan and method in ("auto", "vulkan_native"):
            return "vulkan_native"
        if arch in [x64, arm64] and method in ("auto", "cpu_native"):
            return "cpu_native"
        return None

    def _mark_native_transform_backend_active(self, backend, temp_bytes):
        temp_bytes = 0 if temp_bytes is None else temp_bytes
        if backend == "vulkan_native":
            self._vulkan_native_active = True
            temp_bytes = max(temp_bytes, 8)
        self.workspace_bytes_current = max(self.workspace_bytes_current, temp_bytes)
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _try_native_transform_plan(self, src, dst, method, scale, bias):
        backend = self._native_transform_backend_for_method(method)
        return _try_native_plan_from_cache(
            self._native_transform_plan,
            self._native_transform_plans if self._cache_native_plans else None,
            backend,
            (src, dst),
            lambda plan, temp_bytes: (
                setattr(self, "_native_transform_plan", plan),
                self._mark_native_transform_backend_active(backend, temp_bytes),
            ),
            (scale, bias),
        )

    def _try_native_transform_plan_group(self, src, dst, method, scale, bias):
        backend = self._native_transform_backend_for_method(method)
        return _try_native_component_plan_group(
            self._native_transform_plan_groups,
            backend,
            (src, dst),
            (scale, bias),
            lambda group, temp_bytes: self._activate_native_transform_plan_group(
                backend, group, temp_bytes
            ),
            current_group=self._native_transform_plan_group,
        )

    def _activate_native_transform_plan_group(self, backend, group, temp_bytes):
        self._native_transform_plan_group = group
        if group.plans:
            self._native_transform_plan = group.plans[-1]
        self._mark_native_transform_backend_active(backend, temp_bytes)

    def _try_hot_transform_replay(self, src, dst, method, scale, bias):
        backend = self._native_transform_backend_for_method(method)
        semantic_key = (scale, bias)
        if _try_hot_native_plan(
            self._native_transform_plan,
            backend,
            (src, dst),
            lambda plan, temp_bytes: (
                setattr(self, "_native_transform_plan", plan),
                self._mark_native_transform_backend_active(backend, temp_bytes),
            ),
            semantic_key=semantic_key,
        ):
            return True
        return _try_hot_native_plan_group(
            self._native_transform_plan_group,
            backend,
            (src, dst),
            lambda group, temp_bytes: self._activate_native_transform_plan_group(
                backend, group, temp_bytes
            ),
            semantic_key=semantic_key,
        )

    def _record_native_transform_plan(
        self,
        backend,
        method_name,
        src,
        dst,
        value_type,
        scale,
        bias,
        call_args,
        n,
        prog,
        *,
        definition=None,
    ):
        cache = self._native_transform_plans if self._cache_native_plans else None
        plan = _record_native_primitive_plan(
            cache,
            backend,
            method_name,
            (src, dst),
            (scale, bias),
            call_args,
            prog,
            value_type,
            n,
            definition=definition,
        )
        self._native_transform_plan = plan

    def _record_native_transform_plan_group(
        self, src, dst, method, scale, bias, plans
    ):
        backend = self._native_transform_backend_for_method(method)
        self._native_transform_plan_group = _record_native_component_plan_group(
            self._native_transform_plan_groups,
            backend,
            (src, dst),
            (scale, bias),
            plans,
        )

    def clear(self):
        if self._vulkan_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "vulkan_transform_clear_workspace")
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._vulkan_native_active = False
        self._native_transform_plan = None
        self._native_transform_plans.clear()
        self._native_transform_plan_group = None
        self._native_transform_plan_groups.clear()


class IndexedCopyWorkspace:
    """Workspace metadata for experimental indexed gather/scatter.

    Current native paths are zero-workspace. The class exists to keep the
    public experimental primitive contract aligned with sort/scan/transform and
    to leave room for future cached staging or validation buffers.
    """

    def __init__(self, max_items=None, cache_native_plans=True):
        self.max_items = max_items
        self._cache_native_plans = cache_native_plans
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._vulkan_native_active = False
        self._native_indexed_copy_plan = None
        self._native_indexed_copy_plans = {}
        self._native_indexed_copy_plan_group = None
        self._native_indexed_copy_plan_groups = {}

    def check_shape(self, n):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} indexed-copy items, exceeding max_items={self.max_items}."
            )

    def _native_indexed_copy_backend_for_method(self, method):
        arch = current_cfg().arch
        if arch == cuda and method in ("auto", "cuda_device"):
            return "cuda_device"
        if arch == vulkan and method in ("auto", "vulkan_native"):
            return "vulkan_native"
        if arch in [x64, arm64] and method in ("auto", "cpu_native"):
            return "cpu_native"
        return None

    def _mark_native_indexed_copy_backend_active(self, backend, temp_bytes):
        temp_bytes = 0 if temp_bytes is None else temp_bytes
        if backend == "vulkan_native":
            self._vulkan_native_active = True
        self.workspace_bytes_current = max(self.workspace_bytes_current, temp_bytes)
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _try_native_indexed_copy_plan(self, src, indices, dst, method, scatter):
        backend = self._native_indexed_copy_backend_for_method(method)
        return _try_native_plan_from_cache(
            self._native_indexed_copy_plan,
            self._native_indexed_copy_plans if self._cache_native_plans else None,
            backend,
            (src, indices, dst),
            lambda plan, temp_bytes: (
                setattr(self, "_native_indexed_copy_plan", plan),
                self._mark_native_indexed_copy_backend_active(backend, temp_bytes),
            ),
            (bool(scatter),),
        )

    def _try_native_indexed_copy_plan_group(
        self, src, indices, dst, method, scatter
    ):
        backend = self._native_indexed_copy_backend_for_method(method)
        return _try_native_component_plan_group(
            self._native_indexed_copy_plan_groups,
            backend,
            (src, indices, dst),
            (bool(scatter),),
            lambda group, temp_bytes: self._activate_native_indexed_copy_plan_group(
                backend, group, temp_bytes
            ),
            current_group=self._native_indexed_copy_plan_group,
        )

    def _activate_native_indexed_copy_plan_group(self, backend, group, temp_bytes):
        self._native_indexed_copy_plan_group = group
        if group.plans:
            self._native_indexed_copy_plan = group.plans[-1]
        self._mark_native_indexed_copy_backend_active(backend, temp_bytes)

    def _try_hot_indexed_copy_replay(self, src, indices, dst, method, scatter):
        backend = self._native_indexed_copy_backend_for_method(method)
        semantic_key = (bool(scatter),)
        objects = (src, indices, dst)
        if _try_hot_native_plan(
            self._native_indexed_copy_plan,
            backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_indexed_copy_plan", plan),
                self._mark_native_indexed_copy_backend_active(backend, temp_bytes),
            ),
            semantic_key=semantic_key,
        ):
            return True
        return _try_hot_native_plan_group(
            self._native_indexed_copy_plan_group,
            backend,
            objects,
            lambda group, temp_bytes: self._activate_native_indexed_copy_plan_group(
                backend, group, temp_bytes
            ),
            semantic_key=semantic_key,
        )

    def _record_native_indexed_copy_plan(
        self,
        backend,
        method_name,
        src,
        indices,
        dst,
        item_bytes,
        scatter,
        call_args,
        n,
        prog,
        definition,
    ):
        cache = self._native_indexed_copy_plans if self._cache_native_plans else None
        plan = _record_native_primitive_plan(
            cache,
            backend,
            method_name,
            (src, indices, dst),
            (bool(scatter),),
            call_args,
            prog,
            item_bytes,
            n,
            definition=definition,
        )
        self._native_indexed_copy_plan = plan

    def _record_native_indexed_copy_plan_group(
        self, src, indices, dst, method, scatter, plans
    ):
        backend = self._native_indexed_copy_backend_for_method(method)
        self._native_indexed_copy_plan_group = _record_native_component_plan_group(
            self._native_indexed_copy_plan_groups,
            backend,
            (src, indices, dst),
            (bool(scatter),),
            plans,
        )

    def clear(self):
        if self._vulkan_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "vulkan_indexed_copy_clear_workspace")
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._vulkan_native_active = False
        self._native_indexed_copy_plan = None
        self._native_indexed_copy_plans.clear()
        self._native_indexed_copy_plan_group = None
        self._native_indexed_copy_plan_groups.clear()


class ScatterAddWorkspace:
    """Workspace metadata for experimental indexed scatter-add.

    CPU-native paths may reuse bounded, Program-owned host scratch for parallel
    partial sums. Larger host scratch remains call-scoped, while GPU-native
    storage is owned by its backend. This object reports that storage and makes
    retained state explicitly clearable without exposing backend allocations.
    """

    def __init__(self, max_items=None, max_groups=None):
        self.max_items = max_items
        self.max_groups = max_groups
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._cpu_native_active = False
        self._vulkan_native_active = False
        self._native_scatter_add_plan = None
        self._native_scatter_add_plans = {}
        self._native_scatter_add_plan_group = None
        self._native_scatter_add_plan_groups = {}
        self._native_add_merge_plan = None
        self._native_add_merge_plans = {}
        self._two_level_scatter_add_plan_group = None
        self._two_level_scatter_add_plan_groups = {}
        self._two_level_grouped_reduce_workspace = None
        self._two_level_scratch_buffers = {}
        self._two_level_values_buffers = {}
        self._two_level_transform_workspace = None

    def check_shape(self, n, num_groups=None):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} scatter-add items, exceeding max_items={self.max_items}."
            )
        if (
            num_groups is not None
            and self.max_groups is not None
            and num_groups > self.max_groups
        ):
            raise ValueError(
                f"Requested {num_groups} scatter-add groups, exceeding "
                f"max_groups={self.max_groups}."
            )

    def _native_scatter_add_backend_for_method(self, method):
        backend = _aggregation_backend_for_method(
            method,
            cuda_native=("cuda_device",),
            vulkan_native=("vulkan_native",),
            cpu_native=("cpu_native",),
            generic_two_level=(),
        )
        if backend == "cuda_native":
            return "cuda_device"
        if backend == "vulkan_native":
            return "vulkan_native"
        if backend == "cpu_native":
            return "cpu_native"
        return None

    def _native_two_level_scatter_add_backend_for_method(self, method):
        backend = _aggregation_backend_for_method(
            method,
            cuda_two_level=("cuda_two_level",),
            vulkan_two_level=("vulkan_two_level",),
            cpu_two_level=("cpu_two_level",),
            generic_two_level=("two_level",),
            allow_auto=False,
        )
        if backend == "cuda_two_level":
            return "cuda_device_two_level_scatter_add"
        if backend == "vulkan_two_level":
            return "vulkan_native_two_level_scatter_add"
        if backend == "cpu_two_level":
            return "cpu_native_two_level_scatter_add"
        return None

    def _native_add_merge_backend_for_method(self, method):
        backend = _aggregation_backend_for_method(
            method,
            cuda_two_level=("cuda_two_level",),
            vulkan_two_level=("vulkan_two_level",),
            cpu_two_level=("cpu_two_level",),
            generic_two_level=("two_level",),
            allow_auto=False,
        )
        if backend == "cuda_two_level":
            return "cuda_device_add_merge"
        if backend == "vulkan_two_level":
            return "vulkan_native_add_merge"
        if backend == "cpu_two_level":
            return "cpu_native_add_merge"
        return None

    def _mark_native_scatter_add_backend_active(self, backend, temp_bytes):
        temp_bytes = 0 if temp_bytes is None else temp_bytes
        if backend and backend.startswith("cpu_"):
            self._cpu_native_active = True
        if backend and backend.startswith("vulkan_"):
            self._vulkan_native_active = True
        self.workspace_bytes_current = max(self.workspace_bytes_current, temp_bytes)
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _native_scatter_add_request_signature(self, src, indices, dst, value_type):
        src_view = _primitive_view(src)
        dst_view = _primitive_view(dst)
        if src_view is None or dst_view is None:
            return (src, indices, dst), (int(value_type),)
        if src_view.is_struct_scalar_member or dst_view.is_struct_scalar_member:
            src_obj = src_view.payload_arr if src_view.is_struct_scalar_member else src
            dst_obj = dst_view.payload_arr if dst_view.is_struct_scalar_member else dst
            return (
                src_obj,
                indices,
                dst_obj,
            ), (
                int(value_type),
                src_view.storage,
                dst_view.storage,
                int(src_view.offset),
                int(src_view.stride),
                int(dst_view.offset),
                int(dst_view.stride),
            )
        return (src, indices, dst), (int(value_type),)

    def _try_native_scatter_add_plan(self, src, indices, dst, method, value_type):
        backend = self._native_scatter_add_backend_for_method(method)
        objects, semantic_key = self._native_scatter_add_request_signature(
            src, indices, dst, value_type
        )
        return _try_native_plan_from_cache(
            self._native_scatter_add_plan,
            self._native_scatter_add_plans,
            backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_scatter_add_plan", plan),
                self._mark_native_scatter_add_backend_active(backend, temp_bytes),
            ),
            semantic_key,
        )

    def _try_native_scatter_add_plan_group(
        self, src, indices, dst, method, value_type
    ):
        backend = self._native_scatter_add_backend_for_method(method)
        return _try_native_component_plan_group(
            self._native_scatter_add_plan_groups,
            backend,
            (src, indices, dst),
            (int(value_type),),
            lambda group, temp_bytes: (
                setattr(self, "_native_scatter_add_plan_group", group),
                self._mark_native_scatter_add_backend_active(backend, temp_bytes),
            ),
            current_group=self._native_scatter_add_plan_group,
        )

    def _record_native_scatter_add_plan(
        self,
        backend,
        method_name,
        src,
        indices,
        dst,
        value_type,
        call_args,
        n,
        prog,
        definition,
    ):
        objects, semantic_key = self._native_scatter_add_request_signature(
            src, indices, dst, value_type
        )
        plan = _record_native_primitive_plan(
            self._native_scatter_add_plans,
            backend,
            method_name,
            objects,
            semantic_key,
            call_args,
            prog,
            value_type,
            n,
            definition=definition,
        )
        self._native_scatter_add_plan = plan

    def _record_native_scatter_add_plan_group(
        self, src, indices, dst, method, value_type, plans
    ):
        backend = self._native_scatter_add_backend_for_method(method)
        self._native_scatter_add_plan_group = _record_native_component_plan_group(
            self._native_scatter_add_plan_groups,
            backend,
            (src, indices, dst),
            (int(value_type),),
            plans,
        )

    def _native_add_merge_request_signature(self, src, dst, value_type, n):
        src_view = _primitive_view(src)
        dst_view = _primitive_view(dst)
        if src_view is None or dst_view is None:
            return (src, dst), (int(value_type), int(n))
        if src_view.is_struct_scalar_member or dst_view.is_struct_scalar_member:
            src_obj = src_view.payload_arr if src_view.is_struct_scalar_member else src
            dst_obj = dst_view.payload_arr if dst_view.is_struct_scalar_member else dst
            return (
                src_obj,
                dst_obj,
            ), (
                int(value_type),
                int(n),
                src_view.storage,
                dst_view.storage,
                int(src_view.offset),
                int(src_view.stride),
                int(dst_view.offset),
                int(dst_view.stride),
            )
        if dst_view.is_dense_field:
            return (src, dst), (int(value_type), int(n), "dense_field")
        return (src, dst), (int(value_type), int(n))

    def _try_native_add_merge_plan(self, src, dst, method, value_type, n):
        backend = self._native_add_merge_backend_for_method(method)
        objects, semantic_key = self._native_add_merge_request_signature(
            src, dst, value_type, n
        )
        return _try_native_plan_from_cache(
            self._native_add_merge_plan,
            self._native_add_merge_plans,
            backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_add_merge_plan", plan),
                self._mark_native_scatter_add_backend_active(backend, temp_bytes),
            ),
            semantic_key,
        )

    def _record_native_add_merge_plan(
        self, backend, method_name, src, dst, value_type, call_args, n, prog
    ):
        objects, semantic_key = self._native_add_merge_request_signature(
            src, dst, value_type, n
        )
        plan = _record_native_primitive_plan(
            self._native_add_merge_plans,
            backend,
            method_name,
            objects,
            semantic_key,
            call_args,
            prog,
            value_type,
            n,
        )
        self._native_add_merge_plan = plan
        return plan

    def _two_level_scatter_add_semantic_key(self, src, indices, dst, method, value_type):
        return _component_group_semantic_key(
            "scatter_add_two_level",
            method,
            int(value_type),
            int(indices.shape[0]),
            int(dst.shape[0]),
            str(getattr(src, "dtype", getattr(src, "scalar_dtype", ""))),
        )

    def _try_two_level_scatter_add_plan_group(self, src, indices, dst, method, value_type):
        backend = self._native_two_level_scatter_add_backend_for_method(method)
        if backend is None:
            return False
        semantic_key = self._two_level_scatter_add_semantic_key(
            src, indices, dst, method, value_type
        )
        objects = (src, indices, dst)
        group = self._two_level_scatter_add_plan_group

        def mark_group(matched_group, temp_bytes):
            self._two_level_scatter_add_plan_group = matched_group
            self._mark_native_scatter_add_backend_active(backend, temp_bytes)
            self._record_two_level_child_workspace(
                self._two_level_grouped_reduce_workspace
            )
            self._record_two_level_child_workspace(
                self._two_level_transform_workspace
            )

        return _try_native_plan_group_from_cache(
            group,
            self._two_level_scatter_add_plan_groups,
            backend,
            objects,
            semantic_key,
            mark_group,
        )

    def _record_two_level_scatter_add_plan_group(
        self, src, indices, dst, method, value_type, plans
    ):
        backend = self._native_two_level_scatter_add_backend_for_method(method)
        if backend is None or len(plans) < 2:
            return
        semantic_key = self._two_level_scatter_add_semantic_key(
            src, indices, dst, method, value_type
        )
        self._two_level_scatter_add_plan_group = _record_native_plan_group(
            self._two_level_scatter_add_plan_groups,
            backend,
            (src, indices, dst),
            semantic_key,
            plans,
        )

    def _try_hot_scatter_add_replay(self, src, indices, dst, method):
        objects = (src, indices, dst)
        native_backend = self._native_scatter_add_backend_for_method(method)
        if _try_hot_native_plan(
            self._native_scatter_add_plan,
            native_backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_scatter_add_plan", plan),
                self._mark_native_scatter_add_backend_active(
                    native_backend, temp_bytes
                ),
            ),
        ):
            return True
        if _try_hot_native_plan_group(
            self._native_scatter_add_plan_group,
            native_backend,
            objects,
            lambda group, temp_bytes: (
                setattr(self, "_native_scatter_add_plan_group", group),
                self._mark_native_scatter_add_backend_active(
                    native_backend, temp_bytes
                ),
            ),
        ):
            return True

        two_level_backend = self._native_two_level_scatter_add_backend_for_method(
            method
        )

        def mark_two_level_group(group, temp_bytes):
            self._two_level_scatter_add_plan_group = group
            self._mark_native_scatter_add_backend_active(
                two_level_backend, temp_bytes
            )
            self._record_two_level_child_workspace(
                self._two_level_grouped_reduce_workspace
            )
            self._record_two_level_child_workspace(
                self._two_level_transform_workspace
            )

        return _try_hot_native_plan_group(
            self._two_level_scatter_add_plan_group,
            two_level_backend,
            objects,
            mark_two_level_group,
        )

    def _clear_two_level_plan_groups(self):
        self._two_level_scatter_add_plan_group = None
        self._two_level_scatter_add_plan_groups.clear()

    def _clear_two_level_add_merge_plans(self):
        self._native_add_merge_plan = None
        self._native_add_merge_plans.clear()

    def _record_two_level_child_workspace(self, child_workspace):
        if child_workspace is None:
            return
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self.workspace_bytes_current + child_workspace.workspace_bytes_peak,
        )

    def _get_two_level_grouped_reduce_workspace(self, n, num_groups):
        if self._two_level_grouped_reduce_workspace is None:
            self._two_level_grouped_reduce_workspace = GroupedReduceWorkspace(
                max_items=self.max_items, max_groups=self.max_groups
            )
        self._two_level_grouped_reduce_workspace.check_shape(n, num_groups)
        return self._two_level_grouped_reduce_workspace

    def _get_two_level_transform_workspace(self, n):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} scatter-add items, exceeding max_items={self.max_items}."
            )
        if self._two_level_transform_workspace is None:
            self._two_level_transform_workspace = TransformWorkspace(
                max_items=self.max_items
            )
        return self._two_level_transform_workspace

    def _get_two_level_scratch(self, num_groups, dtype):
        key = (str(dtype), int(num_groups))
        scratch = self._two_level_scratch_buffers.get(key)
        if scratch is None:
            scratch = ti_ndarray(dtype, shape=num_groups)
            self._two_level_scratch_buffers[key] = scratch
            self.workspace_bytes_current += num_groups * _dtype_nbytes(dtype)
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
            self._clear_two_level_plan_groups()
            self._clear_two_level_add_merge_plans()
        return scratch

    def _get_two_level_values_scratch(self, n, dtype):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} scatter-add items, exceeding max_items={self.max_items}."
            )
        key = (str(dtype), int(n))
        scratch = self._two_level_values_buffers.get(key)
        if scratch is None:
            scratch = ti_ndarray(dtype, shape=n)
            self._two_level_values_buffers[key] = scratch
            self.workspace_bytes_current += n * _dtype_nbytes(dtype)
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
            self._clear_two_level_plan_groups()
            if self._two_level_transform_workspace is not None:
                self._two_level_transform_workspace.clear()
        return scratch

    def clear(self):
        if self._cpu_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "cpu_scatter_add_clear_workspace")
        if self._vulkan_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "vulkan_scatter_add_clear_workspace")
            _call_optional_prog_method(prog, "vulkan_add_merge_clear_workspace")
        if self._two_level_grouped_reduce_workspace is not None:
            self._two_level_grouped_reduce_workspace.clear()
        if self._two_level_transform_workspace is not None:
            self._two_level_transform_workspace.clear()
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._cpu_native_active = False
        self._vulkan_native_active = False
        self._native_scatter_add_plan = None
        self._native_scatter_add_plans.clear()
        self._native_scatter_add_plan_group = None
        self._native_scatter_add_plan_groups.clear()
        self._clear_two_level_add_merge_plans()
        self._clear_two_level_plan_groups()
        self._two_level_grouped_reduce_workspace = None
        self._two_level_scratch_buffers.clear()
        self._two_level_values_buffers.clear()
        self._two_level_transform_workspace = None


class BucketBuilderWorkspace(_OrderApplyWorkspaceMixin):
    """Workspace for experimental fixed-bin bucket range construction.

    Native CUDA/Vulkan paths use one cached i32 cursor buffer of length
    ``num_bins``. CPU paths reuse a Program-owned count/cursor table; clear()
    retires the CPU bucket-family cache. Field/SNode fallback uses a field
    cursor plus the existing prefix-sum executor over ``offsets``.
    """

    def __init__(self, max_items=None, max_bins=None):
        self.max_items = max_items
        self.max_bins = max_bins
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._cursor_ndarray = None
        self._cursor_field = None
        self._scanner_cache = {}
        self._init_order_apply_workspace("bucket")
        self._native_bucket_builder_plan = None
        self._native_bucket_builder_plans = {}
        self._cpu_native_active = False
        self._vulkan_native_active = False

    def check_shape(self, n, num_bins):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} bucket items, exceeding max_items={self.max_items}."
            )
        if self.max_bins is not None and num_bins > self.max_bins:
            raise ValueError(
                f"Requested {num_bins} buckets, exceeding max_bins={self.max_bins}."
            )

    def clear(self):
        if self._cpu_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "cpu_bucket_builder_clear_workspace")
        if self._vulkan_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "vulkan_bucket_builder_clear_workspace")
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._cursor_ndarray = None
        self._cursor_field = None
        self._scanner_cache.clear()
        self._clear_order_apply_workspace()
        self._clear_native_bucket_builder_plans()
        self._cpu_native_active = False
        self._vulkan_native_active = False

    def _reserve_bytes(self, bytes_used):
        self.workspace_bytes_current += bytes_used
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _clear_native_bucket_builder_plans(self):
        self._native_bucket_builder_plan = None
        self._native_bucket_builder_plans.clear()

    def _native_bucket_builder_backend_for_current_arch(self):
        arch = current_cfg().arch
        if arch == cuda:
            return "cuda_device_bucket_builder"
        if arch == vulkan:
            return "vulkan_native_bucket_builder"
        if arch in [x64, arm64]:
            return "cpu_native_bucket_builder"
        return None

    def _mark_native_bucket_builder_backend_active(self, backend, temp_bytes):
        if backend and backend.startswith("cpu_"):
            self._cpu_native_active = True
        if backend and backend.startswith("vulkan_"):
            self._vulkan_native_active = True
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self.workspace_bytes_current + temp_bytes,
        )

    def _native_bucket_builder_request_signature(
        self, keys, values, offsets, output, value_type, n, num_bins
    ):
        return (
            keys,
            values,
            offsets,
            output,
        ), (
            int(value_type),
            int(n),
            int(num_bins),
        )

    def _try_native_bucket_builder_plan(
        self, keys, values, offsets, output, value_type, n, num_bins
    ):
        backend = self._native_bucket_builder_backend_for_current_arch()
        objects, semantic_key = self._native_bucket_builder_request_signature(
            keys, values, offsets, output, value_type, n, num_bins
        )
        return _try_native_plan_from_cache(
            self._native_bucket_builder_plan,
            self._native_bucket_builder_plans,
            backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_bucket_builder_plan", plan),
                self._mark_native_bucket_builder_backend_active(backend, temp_bytes),
            ),
            semantic_key,
        )

    def _try_hot_bucket_builder_replay(
        self, keys, values, offsets, output, method
    ):
        aggregation_backend = _aggregation_backend_for_method(
            method,
            cuda_native=("cuda_device",),
            cuda_two_level=("cuda_two_level",),
            vulkan_native=("vulkan_native",),
            vulkan_two_level=("vulkan_two_level",),
            cpu_native=("cpu_native",),
            cpu_two_level=("cpu_two_level",),
        )
        if aggregation_backend is None:
            return False
        backend = self._native_bucket_builder_backend_for_current_arch()
        return _try_hot_native_plan(
            self._native_bucket_builder_plan,
            backend,
            (keys, values, offsets, output),
            lambda plan, temp_bytes: (
                setattr(self, "_native_bucket_builder_plan", plan),
                self._mark_native_bucket_builder_backend_active(
                    backend, temp_bytes
                ),
            ),
        )

    def _record_native_bucket_builder_plan(
        self,
        method_name,
        keys,
        values,
        offsets,
        output,
        value_type,
        call_args,
        n,
        num_bins,
        prog,
        definition,
    ):
        backend = self._native_bucket_builder_backend_for_current_arch()
        if backend is None:
            return
        objects, semantic_key = self._native_bucket_builder_request_signature(
            keys, values, offsets, output, value_type, n, num_bins
        )
        plan = _record_native_primitive_plan(
            self._native_bucket_builder_plans,
            backend,
            method_name,
            objects,
            semantic_key,
            call_args,
            prog,
            value_type,
            n,
            definition=definition,
        )
        self._native_bucket_builder_plan = plan

    def _get_cursor_ndarray(self, num_bins):
        if self._cursor_ndarray is None or self._cursor_ndarray.shape[0] < num_bins:
            self._cursor_ndarray = ti_ndarray(i32, shape=num_bins)
            self._reserve_bytes(num_bins * 4)
            self._clear_native_bucket_builder_plans()
        return self._cursor_ndarray

    def _get_cursor_field(self, num_bins):
        if self._cursor_field is None or self._cursor_field.shape[0] < num_bins:
            self._cursor_field = field(i32, shape=num_bins)
            self._reserve_bytes(num_bins * 4)
        return self._cursor_field

    def _get_scanner(self, length):
        if length not in self._scanner_cache:
            scanner = PrefixSumExecutor(length)
            self._scanner_cache[length] = scanner
            self._reserve_bytes(scanner.workspace_length * 4)
        return self._scanner_cache[length]

    def _get_order_buffers(self, n):
        return self._get_order_apply_pair(n)


class GroupedReduceWorkspace:
    """Workspace for experimental grouped reductions.

    Native paths build fixed-bin bucket ranges and then reduce each bucket.
    Python-owned ndarrays cover staged paths; CPU-native parallel partials use
    bounded, Program-owned host scratch, and GPU-native storage stays
    backend-owned. Reusing this object avoids repeated allocation while keeping
    retained state observable and explicitly clearable.
    """

    def __init__(self, max_items=None, max_groups=None):
        self.max_items = max_items
        self.max_groups = max_groups
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._offsets_ndarray = None
        self._scratch_ndarray = None
        self._cursor_ndarray = None
        self._native_grouped_reduce_plan = None
        self._native_grouped_reduce_plans = {}
        self._native_grouped_reduce_plan_group = None
        self._native_grouped_reduce_plan_groups = {}
        self._staged_grouped_reduce_plan_group = None
        self._staged_grouped_reduce_plan_groups = {}
        self._packed_grouped_reduce_plan_group = None
        self._packed_grouped_reduce_plan_groups = {}
        self._staged_member_buffers = {}
        self._staged_member_transform_workspace = None
        self._packed_scatter_add_workspace = None
        self._cpu_native_active = False
        self._vulkan_native_active = False

    def check_shape(self, n, num_groups):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} grouped-reduce items, exceeding max_items={self.max_items}."
            )
        if self.max_groups is not None and num_groups > self.max_groups:
            raise ValueError(
                f"Requested {num_groups} grouped-reduce groups, exceeding max_groups={self.max_groups}."
            )

    def clear(self):
        if self._cpu_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "cpu_grouped_reduce_clear_workspace")
        if self._vulkan_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "vulkan_grouped_reduce_clear_workspace")
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._offsets_ndarray = None
        self._scratch_ndarray = None
        self._cursor_ndarray = None
        self._staged_member_buffers.clear()
        if self._staged_member_transform_workspace is not None:
            self._staged_member_transform_workspace.clear()
        self._staged_member_transform_workspace = None
        if self._packed_scatter_add_workspace is not None:
            self._packed_scatter_add_workspace.clear()
        self._packed_scatter_add_workspace = None
        self._clear_native_grouped_reduce_plans()
        self._cpu_native_active = False
        self._vulkan_native_active = False

    def _reserve_bytes(self, bytes_used):
        self.workspace_bytes_current += bytes_used
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _clear_native_grouped_reduce_plans(self):
        self._native_grouped_reduce_plan = None
        self._native_grouped_reduce_plans.clear()
        self._native_grouped_reduce_plan_group = None
        self._native_grouped_reduce_plan_groups.clear()
        self._staged_grouped_reduce_plan_group = None
        self._staged_grouped_reduce_plan_groups.clear()
        self._packed_grouped_reduce_plan_group = None
        self._packed_grouped_reduce_plan_groups.clear()

    def _mark_native_grouped_reduce_backend_active(self, backend, temp_bytes):
        if backend.startswith("cpu_"):
            self._cpu_native_active = True
        if backend.startswith("vulkan_"):
            self._vulkan_native_active = True
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self.workspace_bytes_current + temp_bytes,
        )

    def _native_grouped_reduce_backend_for_method(self, method):
        backend = _aggregation_backend_for_method(
            method,
            cuda_native=("cuda_device",),
            cuda_two_level=("cuda_segmented", "cuda_two_level"),
            vulkan_native=("vulkan_native",),
            vulkan_two_level=("vulkan_segmented", "vulkan_two_level"),
            cpu_native=("cpu_native",),
            cpu_two_level=("cpu_two_level",),
            generic_two_level=("segmented", "two_level"),
        )
        if backend == "cuda_native":
            return "cuda_device_atomic"
        if backend == "cuda_two_level":
            return "cuda_device_two_level"
        if backend == "vulkan_native":
            return "vulkan_native_atomic"
        if backend == "vulkan_two_level":
            return "vulkan_native_two_level"
        if backend in ("cpu_native", "cpu_two_level"):
            return "cpu_native_two_level"
        return None

    def _native_grouped_reduce_request_signature(
        self, keys, values, output, value_type, op_id, n, num_groups
    ):
        return (
            keys,
            values,
            output,
        ), (
            int(value_type),
            int(op_id),
            int(n),
            int(num_groups),
        )

    def _try_native_grouped_reduce_plan(
        self, backend, keys, values, output, value_type, op_id, n, num_groups
    ):
        objects, semantic_key = self._native_grouped_reduce_request_signature(
            keys, values, output, value_type, op_id, n, num_groups
        )
        return _try_native_plan_from_cache(
            self._native_grouped_reduce_plan,
            self._native_grouped_reduce_plans,
            backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_grouped_reduce_plan", plan),
                self._mark_native_grouped_reduce_backend_active(backend, temp_bytes),
            ),
            semantic_key,
        )

    def _try_native_grouped_reduce_plan_group(
        self, keys, values, output, method, value_type, op_id
    ):
        backend = self._native_grouped_reduce_backend_for_method(method)
        return _try_native_component_plan_group(
            self._native_grouped_reduce_plan_groups,
            backend,
            (keys, values, output),
            (int(value_type), int(op_id), int(output.shape[0])),
            lambda group, temp_bytes: self._activate_native_grouped_reduce_plan_group(
                backend, group, temp_bytes
            ),
            current_group=self._native_grouped_reduce_plan_group,
        )

    def _activate_native_grouped_reduce_plan_group(self, backend, group, temp_bytes):
        self._native_grouped_reduce_plan_group = group
        if group.plans:
            self._native_grouped_reduce_plan = group.plans[-1]
        self._mark_native_grouped_reduce_backend_active(backend, temp_bytes)

    def _try_hot_grouped_reduce_replay(self, keys, values, output, method, op):
        backend = self._native_grouped_reduce_backend_for_method(method)
        if backend is None:
            return False
        signature = _grouped_reduce_replay_signature(keys, values, output, op)
        if signature is None:
            return False
        value_type, op_id, n, num_groups = signature
        objects = (keys, values, output)
        if _try_hot_native_plan(
            self._native_grouped_reduce_plan,
            backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_grouped_reduce_plan", plan),
                self._mark_native_grouped_reduce_backend_active(
                    backend, temp_bytes
                ),
            ),
            semantic_key=(int(value_type), int(op_id), int(n), int(num_groups)),
        ):
            return True
        return _try_hot_native_plan_group(
            self._native_grouped_reduce_plan_group,
            backend,
            objects,
            lambda group, temp_bytes: self._activate_native_grouped_reduce_plan_group(
                backend, group, temp_bytes
            ),
            semantic_key=(int(value_type), int(op_id), int(num_groups)),
        )

    def _record_native_grouped_reduce_plan(
        self,
        backend,
        method_name,
        keys,
        values,
        output,
        value_type,
        op_id,
        call_args,
        n,
        num_groups,
        prog,
        definition,
    ):
        objects, semantic_key = self._native_grouped_reduce_request_signature(
            keys, values, output, value_type, op_id, n, num_groups
        )
        plan = _record_native_primitive_plan(
            self._native_grouped_reduce_plans,
            backend,
            method_name,
            objects,
            semantic_key,
            call_args,
            prog,
            value_type,
            n,
            definition=definition,
        )
        self._native_grouped_reduce_plan = plan

    def _record_native_grouped_reduce_plan_group(
        self, keys, values, output, method, value_type, op_id, plans
    ):
        backend = self._native_grouped_reduce_backend_for_method(method)
        self._native_grouped_reduce_plan_group = _record_native_component_plan_group(
            self._native_grouped_reduce_plan_groups,
            backend,
            (keys, values, output),
            (int(value_type), int(op_id), int(output.shape[0])),
            plans,
        )

    def _packed_grouped_reduce_semantic_key(
        self, method, value_type, op_id, n, num_groups
    ):
        return (
            "packed_matrix_field_grouped_reduce",
            method,
            int(value_type),
            int(op_id),
            int(n),
            int(num_groups),
        )

    def _try_packed_grouped_reduce_plan(
        self, keys, values, output, method, value_type, op_id, n, num_groups
    ):
        backend = self._native_grouped_reduce_backend_for_method(method)
        if backend is None:
            return False
        semantic_key = self._packed_grouped_reduce_semantic_key(
            method, value_type, op_id, n, num_groups
        )

        def mark_group(group, temp_bytes):
            self._packed_grouped_reduce_plan_group = group
            self._native_grouped_reduce_plan_group = group
            self._native_grouped_reduce_plan = group.plans[-1] if group.plans else None
            self._mark_native_grouped_reduce_backend_active(backend, temp_bytes)
            self._record_staged_child_workspace(self._packed_scatter_add_workspace)

        return _try_native_plan_group_from_cache(
            self._packed_grouped_reduce_plan_group,
            self._packed_grouped_reduce_plan_groups,
            backend,
            (keys, values, output),
            semantic_key,
            mark_group,
        )

    def _record_packed_grouped_reduce_plan(
        self,
        keys,
        values,
        output,
        method,
        value_type,
        op_id,
        n,
        num_groups,
        plans,
        temp_bytes,
    ):
        backend = self._native_grouped_reduce_backend_for_method(method)
        if backend is None or len(plans) < 2:
            return
        semantic_key = self._packed_grouped_reduce_semantic_key(
            method, value_type, op_id, n, num_groups
        )
        group = _record_native_plan_group(
            self._packed_grouped_reduce_plan_groups,
            backend,
            (keys, values, output),
            semantic_key,
            plans,
        )
        self._packed_grouped_reduce_plan_group = group
        self._native_grouped_reduce_plan_group = group
        self._native_grouped_reduce_plan = group.plans[-1] if group.plans else None
        self._mark_native_grouped_reduce_backend_active(backend, temp_bytes)

    def _staged_grouped_reduce_semantic_key(
        self, method, value_type, op_id, n, num_groups
    ):
        return _component_group_semantic_key(
            "grouped_reduce_staged",
            method,
            int(value_type),
            int(op_id),
            int(n),
            int(num_groups),
        )

    def _try_staged_grouped_reduce_plan_group(
        self, keys, values, output, method, value_type, op_id, n, num_groups
    ):
        backend = self._native_grouped_reduce_backend_for_method(method)
        if backend != "vulkan_native_two_level":
            return False
        semantic_key = self._staged_grouped_reduce_semantic_key(
            method, value_type, op_id, n, num_groups
        )
        objects = (keys, values, output)
        group = self._staged_grouped_reduce_plan_group

        def mark_group(matched_group, temp_bytes):
            self._staged_grouped_reduce_plan_group = matched_group
            self._native_grouped_reduce_plan = (
                matched_group.plans[-1] if matched_group.plans else None
            )
            self._mark_native_grouped_reduce_backend_active(backend, temp_bytes)
            self._record_staged_child_workspace(
                self._staged_member_transform_workspace
            )

        return _try_native_plan_group_from_cache(
            group,
            self._staged_grouped_reduce_plan_groups,
            backend,
            objects,
            semantic_key,
            mark_group,
        )

    def _record_staged_grouped_reduce_plan_group(
        self, keys, values, output, method, value_type, op_id, n, num_groups, plans
    ):
        backend = self._native_grouped_reduce_backend_for_method(method)
        if backend != "vulkan_native_two_level" or len(plans) < 2:
            return
        semantic_key = self._staged_grouped_reduce_semantic_key(
            method, value_type, op_id, n, num_groups
        )
        self._staged_grouped_reduce_plan_group = _record_native_plan_group(
            self._staged_grouped_reduce_plan_groups,
            backend,
            (keys, values, output),
            semantic_key,
            plans,
        )

    def _record_staged_child_workspace(self, child_workspace):
        if child_workspace is None:
            return
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self.workspace_bytes_current + child_workspace.workspace_bytes_peak,
        )

    def _get_staged_member_transform_workspace(self):
        if self._staged_member_transform_workspace is None:
            self._staged_member_transform_workspace = TransformWorkspace()
        return self._staged_member_transform_workspace

    def _get_staged_member_buffer(self, role, dtype, n):
        if role == "output":
            if self.max_groups is not None and n > self.max_groups:
                raise ValueError(
                    f"Requested {n} grouped-reduce groups, exceeding "
                    f"max_groups={self.max_groups}."
                )
        elif self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} grouped-reduce items, exceeding "
                f"max_items={self.max_items}."
            )
        key = (role, str(dtype), int(n))
        buffer = self._staged_member_buffers.get(key)
        if buffer is None:
            buffer = ti_ndarray(dtype, shape=n)
            self._staged_member_buffers[key] = buffer
            self._reserve_bytes(n * _dtype_nbytes(dtype))
            self._clear_native_grouped_reduce_plans()
            if self._staged_member_transform_workspace is not None:
                self._staged_member_transform_workspace.clear()
        return buffer

    def _get_native_buffers(self, n, num_groups):
        reallocate = False
        if (
            self._offsets_ndarray is None
            or self._offsets_ndarray.shape[0] < num_groups + 1
        ):
            reallocate = True
            self._offsets_ndarray = ti_ndarray(i32, shape=num_groups + 1)
            self._reserve_bytes((num_groups + 1) * 4)
        if self._scratch_ndarray is None or self._scratch_ndarray.shape[0] < n:
            reallocate = True
            self._scratch_ndarray = ti_ndarray(i32, shape=n)
            self._reserve_bytes(n * 4)
        if self._cursor_ndarray is None or self._cursor_ndarray.shape[0] < num_groups:
            reallocate = True
            self._cursor_ndarray = ti_ndarray(i32, shape=num_groups)
            self._reserve_bytes(num_groups * 4)
        if reallocate:
            self._clear_native_grouped_reduce_plans()
        return self._offsets_ndarray, self._scratch_ndarray, self._cursor_ndarray

    def _get_native_buffers_typed(self, n, num_groups, value_dtype):
        reallocate = False
        if (
            self._offsets_ndarray is None
            or self._offsets_ndarray.shape[0] < num_groups + 1
        ):
            reallocate = True
            self._offsets_ndarray = ti_ndarray(i32, shape=num_groups + 1)
            self._reserve_bytes((num_groups + 1) * 4)
        if (
            self._scratch_ndarray is None
            or self._scratch_ndarray.dtype != value_dtype
            or self._scratch_ndarray.shape[0] < n
        ):
            reallocate = True
            self._scratch_ndarray = ti_ndarray(value_dtype, shape=n)
            self._reserve_bytes(n * _dtype_nbytes(value_dtype))
        if self._cursor_ndarray is None or self._cursor_ndarray.shape[0] < num_groups:
            reallocate = True
            self._cursor_ndarray = ti_ndarray(i32, shape=num_groups)
            self._reserve_bytes(num_groups * 4)
        if reallocate:
            self._clear_native_grouped_reduce_plans()
        return self._offsets_ndarray, self._scratch_ndarray, self._cursor_ndarray


def _dtype_nbytes(dtype):
    text = str(dtype)
    if "64" in text:
        return 8
    if "16" in text:
        return 2
    if "8" in text:
        return 1
    return 4


def _is_contiguous_dense_field_view(view):
    return (
        view is not None
        and view.is_dense_field
        and view.stride == _dtype_nbytes(view.dtype)
    )


def _scan_layout(length):
    block_sz = 64
    ele_nums = [length]
    ele_nums_pos = [0]
    ele_num = length
    start_pos = 0
    while ele_num > 1:
        ele_num = int((ele_num + block_sz - 1) / block_sz)
        ele_nums.append(ele_num)
        start_pos += block_sz * ele_num
        ele_nums_pos.append(start_pos)
    return ele_nums, ele_nums_pos, max(start_pos, length)


def _scan_workspace_size(length):
    return _scan_layout(length)[2]


def _parallel_sort_legacy(keys, values=None):
    """Odd-even merge sort implementation used as compatibility fallback.

    References:
        https://developer.nvidia.com/gpugems/gpugems2/part-vi-simulation-and-numerical-algorithms/chapter-46-improved-gpu-sorting
        https://en.wikipedia.org/wiki/Batcher_odd%E2%80%93even_mergesort
    """
    N = keys.shape[0]

    p = 1
    while p < N:
        k = p
        while k >= 1:
            invocations = int((N - k - k % p) / (2 * k)) + 1
            if values is None:
                sort_stage(keys, 0, keys, N, p, k, invocations)
            else:
                sort_stage(keys, 1, values, N, p, k, invocations)
            k = int(k / 2)
        p = int(p * 2)
    # Consecutive dispatches already execute in order. Preserve completion at
    # the public call boundary without waiting between compare-exchange stages.
    if N > 1:
        sync()


def _check_sort_request(
    keys,
    values,
    stable,
    descending,
    method,
    precision,
    workspace,
    nan_policy,
):
    if not hasattr(keys, "shape") or len(keys.shape) != 1:
        raise ValueError("sort() currently expects a 1D Taichi field or ndarray.")
    if _is_opaque_raw_payload(keys):
        raise TypeError(
            "sort() keys must be scalar values; StructNdarray is supported only as a payload."
        )
    if values is not None:
        if not hasattr(values, "shape") or len(values.shape) != 1:
            raise ValueError("sort() values must be a 1D Taichi field or ndarray.")
        if values.shape[0] != keys.shape[0]:
            raise ValueError("sort() keys and values must have the same length.")
        if _is_struct_tensor_member_view(values):
            member_dtype = values.scalar_dtype
            if member_dtype not in _SORT_VALUE_DTYPES:
                raise TypeError(
                    "sort() whole vector/matrix StructNdarray member values "
                    "currently support ti.u32, ti.i32, ti.f32, ti.u64, "
                    "ti.i64, and ti.f64 lanes."
                )
    if stable is not True:
        raise NotImplementedError("Only stable sort is currently implemented.")
    if method not in _SUPPORTED_SORT_METHODS:
        raise NotImplementedError(f"sort method '{method}' is not implemented yet.")
    if descending and method not in ("auto", "cpu_native", "host_stable"):
        raise NotImplementedError(
            "descending=True is currently supported only by method='auto', "
            "method='cpu_native', and method='host_stable'."
        )
    if precision not in _SUPPORTED_SORT_PRECISIONS:
        raise NotImplementedError(f"sort precision '{precision}' is not implemented yet.")
    if nan_policy not in _SUPPORTED_NAN_POLICIES:
        raise ValueError(
            f"nan_policy must be one of {sorted(_SUPPORTED_NAN_POLICIES)}, got {nan_policy!r}."
        )
    if workspace is not None and not isinstance(workspace, SortWorkspace):
        raise TypeError("workspace must be a SortWorkspace instance or None.")
    if (
        workspace is not None
        and workspace.max_items is not None
        and keys.shape[0] > workspace.max_items
    ):
        raise ValueError(
            f"Requested {keys.shape[0]} sort items, exceeding "
            f"max_items={workspace.max_items}."
        )


def _stable_sort_order(keys_np, descending=False):
    if descending:
        # Complement reverses integer order even at the signed minimum. Float
        # negation keeps equal zeros tied and NumPy's stable sort puts NaNs last.
        keys_np = -keys_np if keys_np.dtype.kind == "f" else ~keys_np
    return np.argsort(keys_np, kind="stable")


def _host_stable_sort(keys, values=None, descending=False, nan_policy="last"):
    if nan_policy == "bitwise":
        raise NotImplementedError("nan_policy='bitwise' needs a device sortable-key path.")
    keys_np = keys.to_numpy()
    order = _stable_sort_order(keys_np, descending=descending)
    if values is None:
        keys.from_numpy(np.ascontiguousarray(keys_np[order]))
        sync()
        return

    values_np = values.to_numpy()
    keys.from_numpy(np.ascontiguousarray(keys_np[order]))
    values.from_numpy(np.ascontiguousarray(values_np[order]))
    sync()


def _host_stable_sort_by_key_parts(key_parts, values=None):
    for part in key_parts:
        if _is_opaque_raw_payload(part):
            raise TypeError(
                "sort_by_key() key parts must be scalar values; StructNdarray is supported only as a payload."
            )
    key_arrays = [part.to_numpy() for part in key_parts]
    if len(key_arrays) == 1:
        order = np.argsort(key_arrays[0], kind="stable")
    else:
        stable_tie_breaker = np.arange(key_arrays[0].shape[0])
        order = np.lexsort((stable_tie_breaker, *reversed(key_arrays)))
    for part, part_np in zip(key_parts, key_arrays):
        part.from_numpy(part_np[order])
    if values is not None:
        values_np = values.to_numpy()
        values.from_numpy(np.ascontiguousarray(values_np[order]))
    sync()


def _radix_sort_u32(keys, values=None, workspace=None):
    arch = current_cfg().arch
    if arch not in (cuda, vulkan):
        raise RuntimeError(
            "method='radix_u32' is currently supported only on CUDA/Vulkan."
        )
    if keys.dtype not in (i32, u32):
        raise TypeError("method='radix_u32' currently supports only ti.i32 and ti.u32 keys.")
    N = keys.shape[0]
    if N <= 1:
        return

    signed = 1 if keys.dtype == i32 else 0
    use_values = values is not None
    if workspace is None:
        workspace = SortWorkspace(max_items=N)
    buffers = workspace._get_radix_u32_buffers(
        N, values.dtype if use_values else u32, use_values
    )
    key_in = buffers["key_in"]
    key_out = buffers["key_out"]
    zero_prefix = buffers["zero_prefix"]
    zero_count = buffers["zero_count"]
    scanner = buffers["scanner"]
    if use_values:
        value_in = buffers["value_in"]
        value_out = buffers["value_out"]
        sort_init_value_buffer(values, value_in, N)
    else:
        value_in = key_in
        value_out = key_out

    sort_init_key_buffer_u32(keys, key_in, N, signed)
    for bit in range(32):
        sort_radix_count_zero_bits_u32(key_in, zero_prefix, N, bit)
        scanner.run(zero_prefix)
        sort_radix_store_zero_count(zero_prefix, zero_count, N)
        sort_radix_scatter_u32(
            key_in,
            key_out,
            zero_prefix,
            value_in,
            value_out,
            1 if use_values else 0,
            N,
            bit,
            zero_count,
        )
        key_in, key_out = key_out, key_in
        if use_values:
            value_in, value_out = value_out, value_in

    sort_copy_key_buffer_to_field_u32(key_in, keys, N, signed)
    if use_values:
        sort_copy_value_buffer_to_field(value_in, values, N)
    sync()


class _VulkanGraphRadixU32Executor:
    def __init__(self, n, key_dtype, use_values, buffers):
        from taichi_forge import graph  # pylint: disable=import-outside-toplevel

        self.n = n
        self.key_dtype = key_dtype
        self.use_values = use_values
        self.buffers = buffers
        self.arg_values = {
            "N": n,
            "signed": 1 if key_dtype == i32 else 0,
            "use_values": 1 if use_values else 0,
        }

        key_arg = graph.Arg(graph.ArgKind.NDARRAY, "keys", key_dtype, ndim=1)
        key_in_arg = graph.Arg(graph.ArgKind.NDARRAY, "key_in", u32, ndim=1)
        key_out_arg = graph.Arg(graph.ArgKind.NDARRAY, "key_out", u32, ndim=1)
        scan_arg = graph.Arg(graph.ArgKind.NDARRAY, "scan_arr", i32, ndim=1)
        zero_count_arg = graph.Arg(
            graph.ArgKind.NDARRAY, "zero_count", i32, ndim=1
        )
        n_arg = graph.Arg(graph.ArgKind.SCALAR, "N", i32)
        signed_arg = graph.Arg(graph.ArgKind.SCALAR, "signed", i32)

        builder = graph.GraphBuilder()
        builder.dispatch(sort_init_key_buffer_u32_ndarray, key_arg, key_in_arg, n_arg, signed_arg)
        if use_values:
            values_arg = graph.Arg(graph.ArgKind.NDARRAY, "values", i32, ndim=1)
            value_in_arg = graph.Arg(graph.ArgKind.NDARRAY, "value_in", i32, ndim=1)
            value_out_arg = graph.Arg(graph.ArgKind.NDARRAY, "value_out", i32, ndim=1)
            use_values_arg = graph.Arg(graph.ArgKind.SCALAR, "use_values", i32)
            builder.dispatch(sort_init_value_buffer_i32_ndarray, values_arg, value_in_arg, n_arg)
        else:
            value_in_arg = None
            value_out_arg = None
            use_values_arg = None

        ele_nums, ele_nums_pos, _ = _scan_layout(n)
        scan_stage_args = []
        for level in range(len(ele_nums) - 1):
            beg_name = f"scan_beg_{level}"
            end_name = f"scan_end_{level}"
            single_name = f"scan_single_{level}"
            self.arg_values[beg_name] = ele_nums_pos[level]
            self.arg_values[end_name] = ele_nums_pos[level + 1]
            self.arg_values[single_name] = 1 if level == len(ele_nums) - 2 else 0
            scan_stage_args.append(
                (
                    graph.Arg(graph.ArgKind.SCALAR, beg_name, i32),
                    graph.Arg(graph.ArgKind.SCALAR, end_name, i32),
                    graph.Arg(graph.ArgKind.SCALAR, single_name, i32),
                )
            )

        key_read_arg = key_in_arg
        key_write_arg = key_out_arg
        value_read_arg = value_in_arg
        value_write_arg = value_out_arg
        for bit in range(32):
            bit_name = f"bit_{bit}"
            self.arg_values[bit_name] = bit
            bit_arg = graph.Arg(graph.ArgKind.SCALAR, bit_name, i32)
            builder.dispatch(
                sort_radix_count_zero_bits_u32_ndarray,
                key_read_arg,
                scan_arg,
                n_arg,
                bit_arg,
            )
            for beg_arg, end_arg, single_arg in scan_stage_args:
                builder.dispatch(
                    scan_add_inclusive_ndarray,
                    scan_arg,
                    beg_arg,
                    end_arg,
                    single_arg,
                )
            for level in range(len(ele_nums) - 3, -1, -1):
                beg_arg, end_arg, _ = scan_stage_args[level]
                builder.dispatch(uniform_add_ndarray, scan_arg, beg_arg, end_arg)
            builder.dispatch(
                sort_radix_store_zero_count_ndarray,
                scan_arg,
                zero_count_arg,
                n_arg,
            )
            if use_values:
                builder.dispatch(
                    sort_radix_scatter_u32_i32_ndarray,
                    key_read_arg,
                    key_write_arg,
                    scan_arg,
                    value_read_arg,
                    value_write_arg,
                    use_values_arg,
                    n_arg,
                    bit_arg,
                    zero_count_arg,
                )
            else:
                builder.dispatch(
                    sort_radix_scatter_keys_u32_ndarray,
                    key_read_arg,
                    key_write_arg,
                    scan_arg,
                    n_arg,
                    bit_arg,
                    zero_count_arg,
                )
            key_read_arg, key_write_arg = key_write_arg, key_read_arg
            if use_values:
                value_read_arg, value_write_arg = value_write_arg, value_read_arg

        builder.dispatch(
            sort_copy_key_buffer_to_ndarray_u32,
            key_read_arg,
            key_arg,
            n_arg,
            signed_arg,
        )
        if use_values:
            builder.dispatch(
                sort_copy_value_buffer_to_i32_ndarray,
                value_read_arg,
                values_arg,
                n_arg,
            )
        self.graph = builder.compile()

    def run(self, keys, values=None):
        args = {
            "keys": keys,
            "key_in": self.buffers["key_in"],
            "key_out": self.buffers["key_out"],
            "scan_arr": self.buffers["scan_arr"],
            "zero_count": self.buffers["zero_count"],
            **self.arg_values,
        }
        if self.use_values:
            args["values"] = values
            args["value_in"] = self.buffers["value_in"]
            args["value_out"] = self.buffers["value_out"]
        self.graph.run(args)
        sync()


def _vulkan_graph_radix_sort_u32(keys, values=None, workspace=None):
    arch = current_cfg().arch
    if arch != vulkan:
        raise RuntimeError("method='vulkan_graph_radix_u32' is supported only on Vulkan.")
    if not isinstance(keys, Ndarray):
        raise NotImplementedError(
            "method='vulkan_graph_radix_u32' currently supports only ti.ndarray keys."
        )
    if keys.dtype not in (i32, u32):
        raise TypeError(
            "method='vulkan_graph_radix_u32' currently supports only ti.i32 and ti.u32 keys."
        )
    use_values = values is not None
    if use_values:
        if not isinstance(values, Ndarray):
            raise NotImplementedError(
                "method='vulkan_graph_radix_u32' currently supports only ti.ndarray values."
            )
        if values.dtype != i32:
            raise TypeError(
                "method='vulkan_graph_radix_u32' currently supports only ti.i32 values."
            )
    n = keys.shape[0]
    if n <= 1:
        return
    if workspace is None:
        workspace = SortWorkspace(max_items=n)
    buffers = workspace._get_vulkan_graph_u32_buffers(n, use_values)
    cache_key = (n, str(keys.dtype), use_values)
    executor = workspace._vulkan_graph_u32_execs.get(cache_key)
    if executor is None:
        executor = _VulkanGraphRadixU32Executor(n, keys.dtype, use_values, buffers)
        workspace._vulkan_graph_u32_execs[cache_key] = executor
    executor.run(keys, values)


def _vulkan_native_radix_sort_u32(
    keys, values=None, workspace=None, nan_policy="last"
):
    arch = current_cfg().arch
    if arch != vulkan:
        raise RuntimeError("method='vulkan_native_radix_u32' is supported only on Vulkan.")
    if not isinstance(keys, Ndarray):
        raise NotImplementedError(
            "method='vulkan_native_radix_u32' currently supports only ti.ndarray keys."
        )
    if keys.dtype not in _SORT_KEY_DTYPES:
        raise TypeError(
            "method='vulkan_native_radix_u32' currently supports ti.u32, "
            "ti.i32, ti.f32, ti.u64, ti.i64, and ti.f64 keys."
        )
    if nan_policy != "last" and keys.dtype in (f32, f64):
        raise NotImplementedError(
            "method='vulkan_native_radix_u32' currently supports floating-point "
            "keys only with nan_policy='last'."
        )
    use_values = values is not None
    if use_values:
        if not isinstance(values, Ndarray):
            raise NotImplementedError(
                "method='vulkan_native_radix_u32' currently supports only ti.ndarray values."
            )
        if not _supports_opaque_raw_payload(values, _SORT_VALUE_DTYPES):
            raise TypeError(
                "method='vulkan_native_radix_u32' currently supports ti.u32, "
                "ti.i32, ti.f32, ti.u64, ti.i64, ti.f64, and StructNdarray values."
            )
    if keys.shape[0] <= 1:
        return

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "vulkan_radix_sort_available"):
        raise RuntimeError("method='vulkan_native_radix_u32' requires Vulkan sort support.")
    key_type = _SORT_KEY_TYPE[keys.dtype]
    value_type = (
        _raw_payload_value_type(values, _SORT_VALUE_TYPE, "sort()")
        if values is not None
        else 0
    )
    temp_bytes = (
        _prog_method(prog, "vulkan_radix_sort_u32_ndarray")(
            keys.arr, values.arr, key_type, value_type
        )
        if values is not None
        else _prog_method(prog, "vulkan_radix_sort_u32_keys_ndarray")(
            keys.arr, key_type
        )
    )
    if workspace is not None:
        workspace._vulkan_native_active = True
        workspace.workspace_bytes_current = max(
            workspace.workspace_bytes_current, temp_bytes
        )
        workspace.workspace_bytes_peak = max(
            workspace.workspace_bytes_peak, workspace.workspace_bytes_current
        )


def _cpu_native_stable_sort(keys, values=None, workspace=None, descending=False, nan_policy="last"):
    arch = current_cfg().arch
    if arch not in (x64, arm64):
        raise RuntimeError("method='cpu_native' is supported only on CPU backends.")
    if not isinstance(keys, Ndarray):
        raise NotImplementedError(
            "method='cpu_native' currently supports only 1D ti.ndarray keys."
        )
    if values is not None and not isinstance(values, Ndarray):
        raise NotImplementedError(
            "method='cpu_native' currently supports only ti.ndarray payloads."
        )
    if keys.dtype not in _SORT_KEY_DTYPES:
        raise TypeError(
            "method='cpu_native' currently supports ti.u32, ti.i32, ti.f32, "
            "ti.u64, ti.i64, and ti.f64 keys."
        )
    if values is not None and not _supports_opaque_raw_payload(values, _SORT_VALUE_DTYPES):
        raise TypeError(
            "method='cpu_native' currently supports ti.u32, ti.i32, ti.f32, "
            "ti.u64, ti.i64, ti.f64, and StructNdarray values."
        )
    if keys.shape[0] <= 1:
        return

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cpu_stable_sort_available"):
        raise RuntimeError("method='cpu_native' requires CPU sort support.")
    key_type = _SORT_KEY_TYPE[keys.dtype]
    value_type = (
        _raw_payload_value_type(values, _SORT_VALUE_TYPE, "sort()")
        if values is not None
        else 0
    )
    nan_policy_id = {"last": 0, "bitwise": 1}[nan_policy]
    temp_bytes = (
        _prog_method(prog, "cpu_stable_sort_ndarray")(
            keys.arr, values.arr, key_type, value_type, descending, nan_policy_id
        )
        if values is not None
        else _prog_method(prog, "cpu_stable_sort_keys_ndarray")(
            keys.arr, key_type, descending, nan_policy_id
        )
    )
    if workspace is not None:
        workspace.workspace_bytes_current = max(
            workspace.workspace_bytes_current, temp_bytes
        )
        workspace.workspace_bytes_peak = max(
            workspace.workspace_bytes_peak, workspace.workspace_bytes_current
        )


def _cuda_device_sort_native(
    keys,
    values=None,
    workspace=None,
    nan_policy="last",
):
    if current_cfg().arch != cuda:
        raise RuntimeError("method='cuda_device' is supported only on CUDA.")
    if not isinstance(keys, Ndarray):
        raise NotImplementedError(
            "method='cuda_device' currently supports only 1D ti.ndarray keys."
        )
    if values is not None and not isinstance(values, Ndarray):
        raise NotImplementedError(
            "method='cuda_device' currently supports only ti.ndarray payloads."
        )
    if keys.dtype not in _SORT_KEY_DTYPES:
        raise TypeError(
            "method='cuda_device' supports ti.u32, ti.i32, ti.f32, ti.u64, "
            "ti.i64, and ti.f64 keys."
        )
    if values is not None and not _supports_opaque_raw_payload(
        values, _SORT_VALUE_DTYPES
    ):
        raise TypeError(
            "method='cuda_device' supports scalar numeric and "
            "StructNdarray payloads."
        )
    if keys.shape[0] <= 1:
        return
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cuda_device_radix_sort_available"):
        raise RuntimeError(
            "method='cuda_device' requires the CUDA Driver stable-sort provider."
        )
    key_type = _SORT_KEY_TYPE[keys.dtype]
    value_type = (
        _raw_payload_value_type(values, _SORT_VALUE_TYPE, "sort()")
        if values is not None
        else 0
    )
    nan_policy_id = {"last": 0, "bitwise": 1}[nan_policy]
    temp_bytes = (
        _prog_method(prog, "cuda_device_radix_sort_ndarray")(
            keys.arr, values.arr, key_type, value_type, nan_policy_id
        )
        if values is not None
        else _prog_method(prog, "cuda_device_radix_sort_keys_ndarray")(
            keys.arr, key_type, nan_policy_id
        )
    )
    if workspace is not None:
        workspace._cuda_device_active = True
        workspace.workspace_bytes_current = max(
            workspace.workspace_bytes_current, temp_bytes
        )
        workspace.workspace_bytes_peak = max(
            workspace.workspace_bytes_peak, workspace.workspace_bytes_current
        )


def _cuda_cub_sort_native(
    keys,
    values=None,
    workspace=None,
    method="cuda_cub_native",
    nan_policy="last",
):
    arch = current_cfg().arch
    if arch != cuda:
        raise RuntimeError(f"method='{method}' is supported only on CUDA.")
    if not isinstance(keys, Ndarray):
        raise NotImplementedError(
            f"method='{method}' currently supports only 1D ti.ndarray keys."
        )
    if values is not None and not isinstance(values, Ndarray):
        raise NotImplementedError(
            f"method='{method}' currently supports only ti.ndarray payloads."
        )
    if keys.dtype not in _SORT_KEY_DTYPES:
        raise TypeError(
            f"method='{method}' currently supports ti.u32, ti.i32, ti.f32, "
            "ti.u64, ti.i64, and ti.f64 keys."
        )
    if values is not None and not _supports_opaque_raw_payload(values, _SORT_VALUE_DTYPES):
        raise TypeError(
            f"method='{method}' currently supports ti.u32, ti.i32, ti.f32, "
            "ti.u64, ti.i64, ti.f64, and StructNdarray values."
        )
    if method == "cuda_cub_split32" and keys.dtype not in (u64, i64, f64):
        raise TypeError(
            "method='cuda_cub_split32' supports only ti.u64, ti.i64, and ti.f64 keys."
        )
    if keys.shape[0] <= 1:
        return
    # Keep the implementation tied to Program instead of adding Python-side
    # per-pass behavior. `impl.get_runtime()` is imported lazily to avoid
    # expanding the algorithms module's public surface.
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cuda_cub_radix_sort_available"):
        raise RuntimeError(
            f"method='{method}' requires a reference-enabled developer build, "
            "an explicitly configured CUDART, and a compatible NVIDIA driver. "
            "Standard runtime wheels intentionally omit this deprecated "
            "Toolkit reference provider."
        )
    key_type = _SORT_KEY_TYPE[keys.dtype]
    value_type = (
        _raw_payload_value_type(values, _SORT_VALUE_TYPE, "sort()")
        if values is not None
        else 0
    )
    mode = 1 if method == "cuda_cub_split32" else 0
    nan_policy_id = {"last": 0, "bitwise": 1}[nan_policy]
    temp_bytes = (
        _prog_method(prog, "cuda_cub_radix_sort_ndarray")(
            keys.arr, values.arr, key_type, value_type, mode, nan_policy_id
        )
        if values is not None
        else _prog_method(prog, "cuda_cub_radix_sort_keys_ndarray")(
            keys.arr, key_type, mode, nan_policy_id
        )
    )
    if workspace is not None:
        workspace._cuda_cub_active = True
        workspace.workspace_bytes_current = max(
            workspace.workspace_bytes_current, temp_bytes
        )
        workspace.workspace_bytes_peak = max(
            workspace.workspace_bytes_peak, workspace.workspace_bytes_current
        )


def _member_sort_backend_method(method):
    arch = current_cfg().arch
    if method == "cpu_native" or (method == "auto" and arch in (x64, arm64)):
        return "cpu_native", "cpu_native"
    if method == "cuda_device" or (method == "auto" and arch == cuda):
        return "cuda_device", "cuda_device"
    if method in _CUDA_CUB_SORT_METHODS:
        return method, "cuda_device"
    if method in ("vulkan_native_radix_u32", "vulkan_radix_u32") or (
        method == "auto" and arch == vulkan
    ):
        return "vulkan_native_radix_u32", "vulkan_native"
    raise RuntimeError(
        "sort() whole tensor member native path is available only on CPU, CUDA, "
        "or Vulkan native ndarray backends."
    )


def _prepare_identity_order(workspace, n):
    order = workspace._get_order_buffer(n)
    fill_i32_arange_ndarray(order, n)
    return order


def _prepare_order_apply_pair(workspace, n):
    order_in, order_out = workspace._get_order_buffers(n)
    return order_in, order_out


def _apply_order_to_tensor_member_values(
    values,
    order,
    output,
    *,
    copy_method,
    workspace,
    use_temp,
):
    if not use_temp:
        copy_workspace = None
        if hasattr(workspace, "_get_order_apply_indexed_copy_workspace"):
            copy_workspace = workspace._get_order_apply_indexed_copy_workspace(
                values.shape[0]
            )
        experimental_gather(
            values,
            order,
            output,
            method=copy_method,
            workspace=copy_workspace,
        )
        if hasattr(workspace, "_record_order_apply_child_workspace"):
            workspace._record_order_apply_child_workspace(copy_workspace)
        return
    if not hasattr(workspace, "_get_scalar_temp_buffer"):
        raise RuntimeError("tensor member order apply requires scalar temp buffers.")
    if hasattr(workspace, "_try_order_apply_inplace_plan_group"):
        if workspace._try_order_apply_inplace_plan_group(
            values, order, output, copy_method
        ):
            return
    copy_workspace = None
    transform_workspace = None
    if hasattr(workspace, "_get_order_apply_indexed_copy_workspace"):
        copy_workspace = workspace._get_order_apply_indexed_copy_workspace(
            values.shape[0]
        )
    if hasattr(workspace, "_get_order_apply_transform_workspace"):
        transform_workspace = workspace._get_order_apply_transform_workspace(
            values.shape[0]
        )
    component_plans = []
    for value_component, output_component in zip(
        _struct_tensor_member_components(values),
        _struct_tensor_member_components(output),
    ):
        temp = workspace._get_scalar_temp_buffer(value_component.dtype, values.shape[0])
        experimental_gather(
            value_component,
            order,
            temp,
            method=copy_method,
            workspace=copy_workspace,
        )
        if copy_workspace is not None and copy_workspace._native_indexed_copy_plan:
            component_plans.append(copy_workspace._native_indexed_copy_plan)
        experimental_transform(
            temp,
            output_component,
            scale=1,
            bias=0,
            method=copy_method,
            workspace=transform_workspace,
        )
        if transform_workspace is not None and transform_workspace._native_transform_plan:
            component_plans.append(transform_workspace._native_transform_plan)
    if hasattr(workspace, "_record_order_apply_child_workspace"):
        workspace._record_order_apply_child_workspace(copy_workspace)
        workspace._record_order_apply_child_workspace(transform_workspace)
    if hasattr(workspace, "_record_order_apply_inplace_plan_group"):
        expected_plans = 2 * int(np.prod(values.element_shape, dtype=np.int64))
        if len(component_plans) == expected_plans:
            workspace._record_order_apply_inplace_plan_group(
                values, order, output, copy_method, component_plans
            )


def _apply_order_to_values(
    values,
    order,
    output,
    *,
    copy_method,
    workspace,
    use_temp,
):
    if _is_struct_tensor_member_view(values) or _is_struct_tensor_member_view(output):
        _apply_order_to_tensor_member_values(
            values,
            order,
            output,
            copy_method=copy_method,
            workspace=workspace,
            use_temp=use_temp,
        )
        return
    if use_temp and type(values) in (VectorNdarray, MatrixNdarray):
        # Move complete records, including NaN payloads and signed zero. The
        # identity gather copies back through the same capture-safe native
        # path, without a host synchronization or one launch per component.
        temp = workspace._get_order_apply_tensor_temp_buffer(values)
        identity = workspace._get_order_apply_identity_buffer(values.shape[0])
        copy_workspace = workspace._get_order_apply_indexed_copy_workspace(values.shape[0])
        experimental_gather(values, order, temp, method=copy_method, workspace=copy_workspace)
        experimental_gather(temp, identity, output, method=copy_method, workspace=copy_workspace)
        workspace._record_order_apply_child_workspace(copy_workspace)
        return
    if use_temp:
        if _is_opaque_raw_payload(values) or _is_opaque_raw_payload(output):
            raise RuntimeError(
                "in-place order apply for whole StructNdarray payloads needs a "
                "dedicated raw-payload staging buffer."
            )
        if not hasattr(workspace, "_get_scalar_temp_buffer"):
            raise RuntimeError("in-place order apply requires a scalar temp buffer.")
        temp = workspace._get_scalar_temp_buffer(values.dtype, values.shape[0])
        copy_workspace = None
        transform_workspace = None
        if hasattr(workspace, "_get_order_apply_indexed_copy_workspace"):
            copy_workspace = workspace._get_order_apply_indexed_copy_workspace(
                values.shape[0]
            )
        if hasattr(workspace, "_get_order_apply_transform_workspace"):
            transform_workspace = workspace._get_order_apply_transform_workspace(
                values.shape[0]
            )
        experimental_gather(
            values,
            order,
            temp,
            method=copy_method,
            workspace=copy_workspace,
        )
        experimental_transform(
            temp,
            output,
            scale=1,
            bias=0,
            method=copy_method,
            workspace=transform_workspace,
        )
        if hasattr(workspace, "_record_order_apply_child_workspace"):
            workspace._record_order_apply_child_workspace(copy_workspace)
            workspace._record_order_apply_child_workspace(transform_workspace)
        return
    copy_workspace = None
    if hasattr(workspace, "_get_order_apply_indexed_copy_workspace"):
        copy_workspace = workspace._get_order_apply_indexed_copy_workspace(
            values.shape[0]
        )
    experimental_gather(
        values,
        order,
        output,
        method=copy_method,
        workspace=copy_workspace,
    )
    if hasattr(workspace, "_record_order_apply_child_workspace"):
        workspace._record_order_apply_child_workspace(copy_workspace)


def _native_sort_tensor_member_values(
    keys,
    values,
    *,
    method,
    workspace,
    descending,
    nan_policy,
):
    if descending and method not in ("auto", "cpu_native"):
        raise NotImplementedError(
            "sort() descending whole tensor member values are currently "
            "supported only by method='cpu_native' or method='auto' on CPU."
        )
    if workspace is None:
        workspace = SortWorkspace(max_items=keys.shape[0])
    n = keys.shape[0]
    if n <= 1:
        return workspace

    sort_method, copy_method = _member_sort_backend_method(method)
    order = _prepare_identity_order(workspace, n)
    sort(
        keys,
        order,
        stable=True,
        descending=descending,
        method=sort_method,
        workspace=workspace,
        nan_policy=nan_policy,
    )

    _apply_order_to_values(
        values,
        order,
        values,
        copy_method=copy_method,
        workspace=workspace,
        use_temp=True,
    )
    return workspace


def _prepared_storage_sort_capability(method, descending, nan_policy):
    arch = current_cfg().arch
    if descending:
        return None
    if arch in (x64, arm64) and method in ("auto", "cpu_native") and nan_policy == "last":
        return "cpu_stable_sort_available"
    if arch == cuda and method in ("auto", "cuda_device"):
        return "cuda_device_radix_sort_available"
    if arch == vulkan and method in ("auto", "vulkan_native_radix_u32") and nan_policy == "last":
        return "vulkan_radix_sort_available"
    return None


def _prepared_storage_sort_pair(keys, values):
    return (
        isinstance(keys, ScalarNdarray) and isinstance(values, ScalarField)
        or isinstance(keys, ScalarField) and isinstance(values, ScalarNdarray)
        or isinstance(keys, ScalarField) and isinstance(values, MatrixField)
    )


def _native_prepared_sort_supported(keys, values, *, method, descending, nan_policy):
    """Qualify mixed scalar and tensor Field records without executing a sort."""
    capability = _prepared_storage_sort_capability(method, descending, nan_policy)
    if capability is None or not _prepared_storage_sort_pair(keys, values):
        return False
    if keys.dtype not in _SORT_KEY_DTYPES or values.dtype not in _SORT_VALUE_DTYPES:
        return False
    descriptions = tuple(describe_storage(a, access="readwrite") for a in (keys, values))
    if not all(
        description.supported
        and len(description.descriptor.index_shape) == 1
        and all(description.properties[key] for key in ("compact_contiguous", "ndarray_abi_compatible", "aligned"))
        for description in descriptions
    ):
        return False
    key, value = (description.descriptor for description in descriptions)
    return (
        not key.element_shape
        and tuple(key.index_shape) == tuple(value.index_shape)
        and _prog_available(get_runtime().prog, capability)
    )


def _try_native_prepared_storage_sort(keys, values, *, method, workspace, descending, nan_policy):
    if not _prepared_storage_sort_pair(keys, values):
        return False
    if _prepared_storage_sort_capability(method, descending, nan_policy) is None:
        return False
    plan = None if workspace is None else workspace._prepared_storage_sort_plan
    if not (
        plan is not None
        and plan._command is not None
        and plan._program is get_runtime().prog
        and plan._owners[0] is keys
        and plan._owners[1] is values
        and plan._description["nan_policy"] == nan_policy
    ):
        if not _native_prepared_sort_supported(
            keys, values, method=method, descending=descending, nan_policy=nan_policy
        ):
            return False
        from ._prepared_primitive import PreparedSortPlan

        replacement = PreparedSortPlan(keys, values, nan_policy=nan_policy)
        if plan is not None:
            plan.close()
        plan = replacement
        if workspace is not None:
            # Retain only the current bindings. Rebinding replaces this plan;
            # clearing the workspace releases its owners and storage lease.
            workspace._prepared_storage_sort_plan = plan
    plan.run()
    if workspace is not None:
        if current_cfg().arch == cuda:
            workspace._cuda_device_active = True
        elif current_cfg().arch == vulkan:
            workspace._vulkan_native_active = True
        workspace.workspace_bytes_current = max(workspace.workspace_bytes_current, plan._workspace_bytes)
        workspace.workspace_bytes_peak = max(workspace.workspace_bytes_peak, workspace.workspace_bytes_current)
    return True


def _try_native_dense_field_sort(
    keys,
    values,
    *,
    method,
    workspace,
    descending,
    nan_policy,
):
    key_view = _primitive_view(keys)
    value_view = _primitive_view(values) if values is not None else None
    if key_view is None or not key_view.is_dense_field:
        return False
    if values is not None and (value_view is None or not value_view.is_dense_field):
        return False
    key_type = _SORT_KEY_TYPE.get(keys.dtype)
    if key_type is None:
        return False
    value_type = 0
    if values is not None:
        value_type = _SORT_VALUE_TYPE.get(values.dtype)
        if value_type is None:
            return False
    key_size = _dtype_nbytes(keys.dtype)
    if key_view.stride != key_size:
        return False
    if values is not None and value_view.stride != _dtype_nbytes(values.dtype):
        return False
    n = key_view.num_elements
    if values is not None and value_view.num_elements != n:
        return False
    if n <= 1:
        return True

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    arch = current_cfg().arch
    temp_bytes = None
    if arch in (x64, arm64) and method in ("auto", "cpu_native"):
        if not _prog_available(prog, "cpu_stable_sort_available"):
            return False
        if values is None:
            method_obj = _prog_method(prog, "cpu_stable_sort_keys_dense_field")
            call_args = (key_view.snode, key_type, n, descending, {"last": 0, "bitwise": 1}[nan_policy])
        else:
            method_obj = _prog_method(prog, "cpu_stable_sort_dense_field")
            call_args = (
                key_view.snode,
                value_view.snode,
                key_type,
                value_type,
                n,
                descending,
                {"last": 0, "bitwise": 1}[nan_policy],
            )
        if method_obj is None:
            return False
        temp_bytes = method_obj(*call_args)
    elif arch == cuda and method in ("auto", "cuda_device"):
        if descending:
            return False
        if not _prog_available(prog, "cuda_device_radix_sort_available"):
            return False
        if values is None:
            method_obj = _prog_method(
                prog, "cuda_device_radix_sort_keys_dense_field"
            )
            call_args = (
                key_view.snode,
                key_type,
                n,
                {"last": 0, "bitwise": 1}[nan_policy],
            )
        else:
            method_obj = _prog_method(prog, "cuda_device_radix_sort_dense_field")
            call_args = (
                key_view.snode,
                value_view.snode,
                key_type,
                value_type,
                n,
                {"last": 0, "bitwise": 1}[nan_policy],
            )
        if method_obj is None:
            return False
        temp_bytes = method_obj(*call_args)
    elif arch == cuda and method in _CUDA_CUB_SORT_METHODS:
        if descending:
            return False
        if not _prog_available(prog, "cuda_cub_radix_sort_available"):
            return False
        if values is None:
            method_obj = _prog_method(
                prog, "cuda_cub_radix_sort_keys_dense_field"
            )
            call_args = (
                key_view.snode,
                key_type,
                n,
                1 if method == "cuda_cub_split32" else 0,
                {"last": 0, "bitwise": 1}[nan_policy],
            )
        else:
            method_obj = _prog_method(prog, "cuda_cub_radix_sort_dense_field")
            call_args = (
                key_view.snode,
                value_view.snode,
                key_type,
                value_type,
                n,
                1 if method == "cuda_cub_split32" else 0,
                {"last": 0, "bitwise": 1}[nan_policy],
            )
        if method_obj is None:
            return False
        temp_bytes = method_obj(*call_args)
    elif arch == vulkan and method in (
        "auto",
        "vulkan_native_radix_u32",
        "vulkan_radix_u32",
    ):
        if descending:
            return False
        if nan_policy != "last" and keys.dtype in (f32, f64):
            return False

        if not _prog_available(prog, "vulkan_radix_sort_available"):
            return False
        if values is None:
            method_obj = _prog_method(prog, "vulkan_radix_sort_u32_keys_dense_field")
            call_args = (key_view.snode, key_type, n)
        else:
            method_obj = _prog_method(prog, "vulkan_radix_sort_u32_dense_field")
            call_args = (key_view.snode, value_view.snode, key_type, value_type, n)
        if method_obj is None:
            return False
        temp_bytes = method_obj(*call_args)
    else:
        return False
    if workspace is not None:
        if arch == cuda:
            if method in ("auto", "cuda_device"):
                workspace._cuda_device_active = True
            else:
                workspace._cuda_cub_active = True
        elif arch == vulkan:
            workspace._vulkan_native_active = True
        workspace.workspace_bytes_current = max(
            workspace.workspace_bytes_current, temp_bytes
        )
        workspace.workspace_bytes_peak = max(
            workspace.workspace_bytes_peak, workspace.workspace_bytes_current
        )
    return True


def _can_native_sort_by_key_parts(parts, values):
    if not all(isinstance(part, Ndarray) and part.dtype in _SORT_KEY_DTYPES for part in parts):
        return False
    if values is None:
        return True
    if _is_opaque_raw_payload(values):
        return False
    if _is_struct_tensor_member_view(values):
        return values.scalar_dtype in _SORT_VALUE_DTYPES
    if _is_struct_scalar_member_view(values):
        return values.dtype in _SORT_VALUE_DTYPES
    return isinstance(values, Ndarray) and values.dtype in _SORT_VALUE_DTYPES


def _native_stable_sort_by_key_parts(parts, values, *, method, workspace):
    if not _can_native_sort_by_key_parts(parts, values):
        return None
    if workspace is None:
        workspace = SortWorkspace(max_items=parts[0].shape[0])
    n = parts[0].shape[0]
    workspace.reserve(n=n)
    if n <= 1:
        return workspace
    sort_method, copy_method = _member_sort_backend_method(method)
    apply_targets = list(parts)
    if values is not None:
        apply_targets.append(values)
    for current_key in reversed(parts):
        order = _prepare_identity_order(workspace, n)
        sort(
            current_key,
            order,
            stable=True,
            method=sort_method,
            workspace=workspace,
        )
        for target in apply_targets:
            if target is current_key:
                continue
            _apply_order_to_values(
                target,
                order,
                target,
                copy_method=copy_method,
                workspace=workspace,
                use_temp=True,
            )
    return workspace


def _device_descending_sort_supported(keys, values, nan_policy):
    arch = current_cfg().arch
    if arch not in (cuda, vulkan) or nan_policy != "last":
        return False
    if type(keys) is not ScalarNdarray or keys.dtype not in (i32, u32):
        return False
    if values is not None and (
        type(values) is not ScalarNdarray or values.dtype not in _SORT_VALUE_DTYPES or keys.arr is values.arr
    ):
        return False
    # Below the measured crossover, staging and starting the radix pipeline
    # cost more than the short host sort. Keep small first uses lightweight.
    if keys.shape[0] < (16384 if arch == cuda else 8192):
        return False
    capability = "cuda_device_radix_sort_available" if arch == cuda else "vulkan_radix_sort_available"
    return _prog_available(get_runtime().prog, capability)


def _auto_sort(keys, values=None, workspace=None, nan_policy="last", descending=False):
    arch = current_cfg().arch

    if _is_struct_tensor_member_view(values):
        if descending and arch not in (x64, arm64):
            _host_stable_sort(
                keys, values, descending=True, nan_policy=nan_policy
            )
            return
        _native_sort_tensor_member_values(
            keys,
            values,
            method="auto",
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        )
        return

    if _try_native_dense_field_sort(
        keys,
        values,
        method="auto",
        workspace=workspace,
        descending=descending,
        nan_policy=nan_policy,
    ):
        return

    if (
        arch in (x64, arm64)
        and isinstance(keys, Ndarray)
        and (values is None or isinstance(values, Ndarray))
        and keys.dtype in _SORT_KEY_DTYPES
        and (values is None or _supports_opaque_raw_payload(values, _SORT_VALUE_DTYPES))
    ):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        if _prog_available(prog, "cpu_stable_sort_available"):
            _cpu_native_stable_sort(
                keys,
                values,
                workspace=workspace,
                descending=descending,
                nan_policy=nan_policy,
            )
            return

    if descending:
        if _device_descending_sort_supported(keys, values, nan_policy):
            # Complement reverses integer order including both extrema. Sort
            # private keys so equal-key payloads retain their original order.
            encoded = ScalarNdarray._private_scratch_storage(keys.dtype, keys.shape)
            complement_sort_keys(keys, encoded)
            sort_native = _cuda_device_sort_native if arch == cuda else _vulkan_native_radix_sort_u32
            sort_native(encoded, values, workspace=workspace)
            complement_sort_keys(encoded, keys)
            return
        _host_stable_sort(keys, values, descending=True, nan_policy=nan_policy)
        return

    if (
        arch == cuda
        and isinstance(keys, Ndarray)
        and (values is None or isinstance(values, Ndarray))
        and keys.dtype in _SORT_KEY_DTYPES
        and (values is None or _supports_opaque_raw_payload(values, _SORT_VALUE_DTYPES))
    ):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        if _prog_available(prog, "cuda_device_radix_sort_available"):
            _cuda_device_sort_native(
                keys,
                values,
                workspace=workspace,
                nan_policy=nan_policy,
            )
            return

    if (
        arch == vulkan
        and isinstance(keys, Ndarray)
        and (values is None or isinstance(values, Ndarray))
        and keys.dtype in _SORT_KEY_DTYPES
        and (values is None or _supports_opaque_raw_payload(values, _SORT_VALUE_DTYPES))
        and nan_policy == "last"
    ):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        if _prog_available(prog, "vulkan_radix_sort_available"):
            _vulkan_native_radix_sort_u32(
                keys, values, workspace=workspace, nan_policy=nan_policy
            )
            return

    _host_stable_sort(keys, values, nan_policy=nan_policy)


def sort(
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
    """Sort keys, optionally carrying a value payload.

    This is a Taichi Forge extension. `auto` selects the native CPU stable sort,
    CUDA Driver stable radix fallback on CUDA when available, the native
    Vulkan radix8 path for supported dense key dtypes on Vulkan. CPU/CUDA/Vulkan
    also accept compact scalar Field/ndarray pairs in either direction and scalar
    Field keys with packed vector/matrix Field payloads. These share prepared
    native storage and preserve complete payload records without host readback. Other
    supported storage and order combinations fall back to a host stable sort.
    Use ``method="legacy"`` for the original
    odd-even merge implementation.
    """

    _warn_cuda_toolkit_reference_method(method)
    reject_unsupported_automatic_ad("sort")
    _check_sort_request(
        keys, values, stable, descending, method, precision, workspace, nan_policy
    )
    if _try_native_prepared_storage_sort(
        keys, values, method=method, workspace=workspace, descending=descending, nan_policy=nan_policy
    ):
        return
    if method == "auto":
        _auto_sort(
            keys,
            values,
            workspace=workspace,
            nan_policy=nan_policy,
            descending=descending,
        )
    elif method == "host_stable":
        _host_stable_sort(keys, values, descending=descending, nan_policy=nan_policy)
    elif _is_struct_tensor_member_view(values):
        _native_sort_tensor_member_values(
            keys,
            values,
            method=method,
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        )
    elif method == "cpu_native":
        if _try_native_dense_field_sort(
            keys,
            values,
            method=method,
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        ):
            return
        _cpu_native_stable_sort(
            keys,
            values,
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        )
    elif method == "legacy":
        if _is_opaque_raw_payload(values):
            raise TypeError("method='legacy' does not support StructNdarray payloads.")
        _parallel_sort_legacy(keys, values)
    elif method in ("radix_u32", "vulkan_radix_u32"):
        if _is_opaque_raw_payload(values):
            raise TypeError(f"method='{method}' does not support StructNdarray payloads.")
        _radix_sort_u32(keys, values, workspace=workspace)
    elif method == "vulkan_graph_radix_u32":
        _vulkan_graph_radix_sort_u32(keys, values, workspace=workspace)
    elif method == "vulkan_native_radix_u32":
        if _try_native_dense_field_sort(
            keys,
            values,
            method=method,
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        ):
            return
        _vulkan_native_radix_sort_u32(
            keys, values, workspace=workspace, nan_policy=nan_policy
        )
    elif method == "cuda_device":
        if _try_native_dense_field_sort(
            keys,
            values,
            method=method,
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        ):
            return
        _cuda_device_sort_native(
            keys, values, workspace=workspace, nan_policy=nan_policy
        )
    elif method in _CUDA_CUB_SORT_METHODS:
        if _try_native_dense_field_sort(
            keys,
            values,
            method=method,
            workspace=workspace,
            descending=descending,
            nan_policy=nan_policy,
        ):
            return
        _cuda_cub_sort_native(
            keys, values, workspace=workspace, method=method, nan_policy=nan_policy
        )
    else:
        _host_stable_sort(keys, values, descending=descending, nan_policy=nan_policy)


def sort_by_key(
    key_parts,
    values=None,
    *,
    stable=True,
    order="lexicographic",
    method="auto",
    workspace=None,
):
    """Sort values by key parts.

    Single-part keys route to :func:`sort`. Multi-part exact lexicographic sort
    uses stable native sort passes for ndarray key parts when the current
    backend has a matching native sort and order/apply path; otherwise it falls
    back to the host stable path for compatibility.
    """

    _warn_cuda_toolkit_reference_method(method)
    reject_unsupported_automatic_ad("sort")
    if order != "lexicographic":
        raise ValueError("sort_by_key() currently only supports order='lexicographic'.")
    if isinstance(key_parts, (list, tuple)):
        parts = list(key_parts)
    else:
        parts = [key_parts]
    if len(parts) == 0:
        raise ValueError("sort_by_key() expects at least one key part.")
    _check_sort_request(parts[0], values, stable, False, method, "exact", workspace, "last")
    for part in parts[1:]:
        if not hasattr(part, "shape") or len(part.shape) != 1:
            raise ValueError("sort_by_key() key parts must be 1D Taichi fields or ndarrays.")
        if _is_opaque_raw_payload(part):
            raise TypeError(
                "sort_by_key() key parts must be scalar values; StructNdarray is supported only as a payload."
            )
        if part.shape[0] != parts[0].shape[0]:
            raise ValueError("sort_by_key() key parts must have the same length.")
    if len(parts) > 1 and method == "legacy":
        raise NotImplementedError("Multi-part sort_by_key() needs a stable backend.")
    if len(parts) > 1:
        cpu_auto_uses_host = method == "auto" and current_cfg().arch in (x64, arm64)
        if method != "host_stable" and not cpu_auto_uses_host:
            native_workspace = _native_stable_sort_by_key_parts(
                parts, values, method=method, workspace=workspace
            )
            if native_workspace is not None:
                return
            if method != "auto":
                raise RuntimeError(
                    "Multi-part sort_by_key() native mode requires ndarray key "
                    "parts and a native sort plus order/apply backend for the "
                    "current arch."
                )
        _host_stable_sort_by_key_parts(parts, values)
        return
    sort(
        parts[0],
        values,
        stable=stable,
        method=method,
        workspace=workspace,
    )


_COMPACT_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)
_COMPACT_VALUE_TYPE = {i32: 0, f32: 1, u32: 2, u64: 3, i64: 4, f64: 5}


def _is_1d(obj):
    return hasattr(obj, "shape") and len(obj.shape) == 1


def _shape_tuple(obj):
    if not hasattr(obj, "shape"):
        return None
    return tuple(int(dim) for dim in obj.shape)


def _shape_numel(obj):
    shape = _shape_tuple(obj)
    if shape is None:
        raise ValueError("object has no shape")
    if len(shape) == 0:
        return 1
    return int(np.prod(shape, dtype=np.int64))


def _check_ndarray_payload_compatible(src, dst, op_name):
    if src.element_shape != dst.element_shape:
        raise TypeError(
            f"{op_name} source and destination element_shape must match."
        )
    if src.layout != dst.layout:
        raise TypeError(f"{op_name} source and destination layout must match.")
    if src._get_element_size() != dst._get_element_size():
        raise TypeError(
            f"{op_name} source and destination element byte size must match."
        )
    if src._get_element_size() % 4 != 0:
        raise TypeError(
            f"{op_name} native ndarray payloads must be 4-byte aligned."
        )


def _check_compact_request(values, flags, output, count, method, workspace):
    if method not in _SUPPORTED_COMPACT_METHODS:
        raise NotImplementedError(f"compact method '{method}' is not implemented.")
    if _is_struct_tensor_member_view(values) or _is_struct_tensor_member_view(output):
        raise NotImplementedError(
            "experimental_compact() whole vector/matrix StructNdarray member "
            "views are not native-supported yet. Use a whole StructNdarray raw "
            "payload when all fields should be compacted together, or use "
            "component=... scalar member views after a strided compact backend "
            "is added."
        )
    if not (_is_1d(values) and _is_1d(flags) and _is_1d(output)):
        raise ValueError("experimental_compact() expects 1D values, flags, and output.")
    if values.shape[0] != flags.shape[0]:
        raise ValueError("experimental_compact() values and flags must have the same length.")
    if output.shape[0] < values.shape[0]:
        raise ValueError("experimental_compact() output must have at least input length.")
    if values.dtype != output.dtype:
        raise TypeError("experimental_compact() values and output dtype must match.")
    if flags.dtype != i32:
        raise TypeError("experimental_compact() currently expects ti.i32 flags.")
    if count.dtype != i32:
        raise TypeError("experimental_compact() currently expects ti.i32 count.")
    if isinstance(values, Ndarray) or isinstance(flags, Ndarray) or isinstance(output, Ndarray):
        if not (
            isinstance(values, Ndarray)
            and isinstance(flags, Ndarray)
            and isinstance(output, Ndarray)
            and isinstance(count, Ndarray)
        ):
            raise TypeError(
                "experimental_compact() ndarray mode requires values, flags, "
                "output, and count all to be ti.ndarray."
            )
        if not _is_1d(count) or count.shape[0] < 1:
            raise ValueError("experimental_compact() ndarray count must be shape >= 1.")
        if not _supports_opaque_raw_payload(values, _COMPACT_VALUE_DTYPES):
            raise TypeError(
                "experimental_compact() ndarray mode currently supports ti.u32, "
                "ti.i32, ti.f32, ti.u64, ti.i64, ti.f64, and StructNdarray values."
            )
        _check_ndarray_payload_compatible(
            values, output, "experimental_compact()"
        )
    else:
        count_is_scalar_field = (
            not isinstance(count, Ndarray)
            and hasattr(count, "shape")
            and count.shape == ()
        )
        dense_field_native_mode = False
        if count_is_scalar_field and method in ("auto", "field_scan", "cuda_device"):
            values_view = _primitive_view(values)
            flags_view = _primitive_view(flags)
            output_view = _primitive_view(output)
            count_view = _primitive_view(count)
            dense_field_native_mode = (
                values_view is not None
                and flags_view is not None
                and output_view is not None
                and count_view is not None
                and values_view.is_dense_field
                and flags_view.is_dense_field
                and output_view.is_dense_field
                and count_view.is_scalar_field
                and values_view.dtype in _COMPACT_VALUE_DTYPES
                and flags_view.dtype == i32
                and output_view.dtype == values_view.dtype
                and count_view.dtype == i32
            )
        if not dense_field_native_mode and values.dtype != i32:
            raise TypeError(
                "experimental_compact() field_scan helper fallback currently "
                "supports only ti.i32 values; dense native field mode supports "
                "ti.u32, ti.i32, ti.f32, ti.u64, ti.i64, and ti.f64 values."
            )
        if not count_is_scalar_field:
            raise TypeError(
                "experimental_compact() field mode requires a scalar ti.field count."
            )
    if workspace is not None and not isinstance(workspace, CompactWorkspace):
        raise TypeError("workspace must be a CompactWorkspace instance or None.")


def _try_cuda_device_compact(values, flags, output, count, workspace):
    if current_cfg().arch != cuda:
        return False
    if not (
        isinstance(values, Ndarray)
        and isinstance(flags, Ndarray)
        and isinstance(output, Ndarray)
        and isinstance(count, Ndarray)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cuda_device_compact_available"):
        return False
    method = _prog_method(prog, "cuda_device_compact_ndarray")
    if method is None:
        return False
    value_type = _raw_payload_value_type(
        values, _COMPACT_VALUE_TYPE, "experimental_compact()"
    )
    call_args = (values.arr, flags.arr, output.arr, count.arr, value_type)
    temp_bytes = method(*call_args)
    if workspace is not None:
        workspace._record_native_compact_plan(
            "cuda_device",
            "cuda_device_compact_ndarray",
            values,
            flags,
            output,
            count,
            value_type,
            call_args,
            values.shape[0],
            prog,
        )
        workspace._mark_native_compact_backend_active("cuda_device", temp_bytes)
    return True


def _try_cuda_cub_compact(values, flags, output, count, workspace):
    if current_cfg().arch != cuda:
        return False
    if not (
        isinstance(values, Ndarray)
        and isinstance(flags, Ndarray)
        and isinstance(output, Ndarray)
        and isinstance(count, Ndarray)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cuda_cub_select_available"):
        return False
    method = _prog_method(prog, "cuda_cub_select_ndarray")
    if method is None:
        return False
    value_type = _raw_payload_value_type(
        values, _COMPACT_VALUE_TYPE, "experimental_compact()"
    )
    call_args = (values.arr, flags.arr, output.arr, count.arr, value_type)
    temp_bytes = method(*call_args)
    if workspace is not None:
        workspace._record_native_compact_plan(
            "cuda_cub",
            "cuda_cub_select_ndarray",
            values,
            flags,
            output,
            count,
            value_type,
            call_args,
            values.shape[0],
            prog,
        )
        workspace._mark_native_compact_backend_active("cuda_cub", temp_bytes)
    return True


def _try_vulkan_native_compact(values, flags, output, count, workspace):
    if current_cfg().arch != vulkan:
        return False
    if not (
        isinstance(values, Ndarray)
        and isinstance(flags, Ndarray)
        and isinstance(output, Ndarray)
        and isinstance(count, Ndarray)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "vulkan_compact_available"):
        return False
    method = _prog_method(prog, "vulkan_compact_ndarray")
    if method is None:
        return False
    value_type = _raw_payload_value_type(
        values, _COMPACT_VALUE_TYPE, "experimental_compact()"
    )
    call_args = (values.arr, flags.arr, output.arr, count.arr, value_type)
    temp_bytes = method(*call_args)
    if workspace is not None:
        workspace._record_native_compact_plan(
            "vulkan_native",
            "vulkan_compact_ndarray",
            values,
            flags,
            output,
            count,
            value_type,
            call_args,
            values.shape[0],
            prog,
        )
        workspace._mark_native_compact_backend_active("vulkan_native", temp_bytes)
    return True


def _try_cpu_native_compact(values, flags, output, count, workspace):
    if current_cfg().arch not in [x64, arm64]:
        return False
    if not (
        isinstance(values, Ndarray)
        and isinstance(flags, Ndarray)
        and isinstance(output, Ndarray)
        and isinstance(count, Ndarray)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cpu_compact_available"):
        return False
    method = _prog_method(prog, "cpu_compact_ndarray")
    if method is None:
        return False
    value_type = _raw_payload_value_type(
        values, _COMPACT_VALUE_TYPE, "experimental_compact()"
    )
    call_args = (values.arr, flags.arr, output.arr, count.arr, value_type)
    temp_bytes = method(*call_args)
    if workspace is not None:
        workspace._record_native_compact_plan(
            "cpu_native",
            "cpu_compact_ndarray",
            values,
            flags,
            output,
            count,
            value_type,
            call_args,
            values.shape[0],
            prog,
        )
        workspace._mark_native_compact_backend_active("cpu_native", temp_bytes)
    return True

def _try_native_dense_field_compact(values, flags, output, count, workspace, n):
    values_view = _primitive_view(values)
    flags_view = _primitive_view(flags)
    output_view = _primitive_view(output)
    count_view = _primitive_view(count)
    if not (
        values_view is not None
        and flags_view is not None
        and output_view is not None
        and count_view is not None
        and values_view.is_dense_field
        and flags_view.is_dense_field
        and output_view.is_dense_field
        and count_view.is_scalar_field
        and values_view.dtype in _COMPACT_VALUE_DTYPES
        and flags_view.dtype == i32
        and output_view.dtype == values_view.dtype
        and count_view.dtype == i32
    ):
        return False
    arch = current_cfg().arch
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    value_type = _COMPACT_VALUE_TYPE[values_view.dtype]
    value_size = _dtype_nbytes(values_view.dtype)
    if arch in (x64, arm64):
        method_name = "cpu_compact_dense_field"
        available_name = "cpu_compact_available"
        backend = "cpu_native"
    elif arch == cuda:
        method_name = "cuda_device_compact_dense_field"
        available_name = "cuda_device_compact_available"
        backend = "cuda_device"
    elif arch == vulkan:
        if not (
            values_view.stride == value_size
            and flags_view.stride == 4
            and output_view.stride == value_size
        ):
            return False
        method_name = "vulkan_compact_dense_field"
        available_name = "vulkan_compact_available"
        backend = "vulkan_native"
    else:
        return False
    method = _prog_method(prog, method_name)
    if not _prog_available(prog, available_name) or method is None:
        return False
    call_args = (
        values_view.snode,
        flags_view.snode,
        output_view.snode,
        count_view.snode,
        value_type,
        n,
    )
    temp_bytes = method(*call_args)
    if workspace is not None:
        workspace._record_native_compact_plan(
            backend,
            method_name,
            values,
            flags,
            output,
            count,
            value_type,
            call_args,
            n,
            prog,
        )
        workspace._mark_native_compact_backend_active(backend, temp_bytes)
    return True

def _native_prefix_scan_available_for_current_arch():
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    arch = current_cfg().arch
    if arch == cuda:
        return _prog_available(prog, "cuda_device_scan_available")
    if arch == vulkan:
        return _prog_available(prog, "vulkan_scan_available")
    return False


def _compact_field_native_prefix_scan(values, flags, output, count, workspace, n):
    buffers = workspace._get_native_field_prefix_buffers(n)
    prefix = buffers["prefix"]
    compact_flags_to_prefix_ndarray_from_field(flags, prefix, n)
    scanner = buffers["scanner"]
    scanner.run(prefix)
    compact_scatter_field_from_prefix_ndarray(values, flags, prefix, output, count, n)
    if current_cfg().arch == cuda:
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        if _prog_has(prog, "cuda_device_scan_workspace_bytes"):
            workspace._cuda_device_active = True
            scan_bytes = int(_prog_method(prog, "cuda_device_scan_workspace_bytes")())
            workspace.workspace_bytes_peak = max(
                workspace.workspace_bytes_peak,
                workspace.workspace_bytes_current + scan_bytes,
            )
    return workspace


def _compact_field_scan(values, flags, output, count, workspace, method):
    if isinstance(values, Ndarray) or isinstance(flags, Ndarray) or isinstance(output, Ndarray):
        raise NotImplementedError(
            "method='field_scan' supports only ti.field values/flags/output."
        )
    n = values.shape[0]
    if workspace is None:
        workspace = _get_default_workspace(
            "compact",
            (values, flags, output, count),
            ("compact", method, int(n)),
            lambda: CompactWorkspace(max_items=n),
        )
    if n <= 1:
        compact_single_item_field(values, flags, output, count, n)
        return workspace
    arch = current_cfg().arch
    if _try_native_dense_field_compact(
        values, flags, output, count, workspace, n
    ):
        return workspace
    if values.dtype != i32:
        raise RuntimeError(
            "experimental_compact() dense field values wider than ti.i32 "
            "require an available native dense field compact backend."
        )
    if arch in (x64, arm64):
        compact_stable_serial_field_static_n(values, flags, output, count, n)
        workspace._record_cpu_field_scan_plan(values, flags, output, count, n)
        return workspace
    if _native_prefix_scan_available_for_current_arch():
        return _compact_field_native_prefix_scan(
            values, flags, output, count, workspace, n
        )
    buffers = workspace._get_field_buffers(n)
    scanner = buffers["scanner"]
    prefix = scanner._ensure_large_arr()
    compact_flags_to_prefix_field(flags, prefix, n)
    scanner._run_field_workspace(prefix)
    compact_scatter_field(values, flags, prefix, output, count, n)
    return workspace


def experimental_compact(
    values,
    flags,
    output,
    count,
    *,
    method="auto",
    workspace=None,
):
    """Stable compact values where ``flags[i] != 0``.

    This is an experimental Forge primitive. ``count`` remains on device:
    ndarray mode expects a one-element ndarray, while field mode expects a
    scalar field. Native ndarray mode supports 4-byte-aligned scalar, tensor,
    and StructNdarray raw payloads; field fallback currently supports i32
    payloads. Flags/count are i32.
    """

    _warn_cuda_toolkit_reference_method(method)
    reject_unsupported_automatic_ad("compact")
    if _is_struct_tensor_member_view(values) or _is_struct_tensor_member_view(output):
        _check_matching_struct_tensor_member_views("experimental_compact()", values, output)
        if not (isinstance(flags, Ndarray) and isinstance(count, Ndarray)):
            raise TypeError(
                "experimental_compact() whole tensor member views require "
                "ti.ndarray flags and count."
            )
        if flags.dtype != i32 or count.dtype != i32:
            raise TypeError(
                "experimental_compact() whole tensor member views require "
                "ti.i32 flags and count."
            )
        n = values.shape[0]
        if flags.shape[0] != n or output.shape[0] < n:
            raise ValueError(
                "experimental_compact() values, flags, and output sizes are "
                "incompatible."
            )
        if workspace is None:
            workspace = _get_default_workspace(
                "compact",
                (values, flags, output, count),
                ("compact", method, int(n)),
                lambda: CompactWorkspace(max_items=n),
            )
        copy_method = _native_copy_method_for_current_arch(method)
        order_in, order_out = _prepare_order_apply_pair(workspace, n)
        experimental_compact(
            order_in,
            flags,
            order_out,
            count,
            method=method,
            workspace=workspace,
        )
        _apply_order_to_values(
            values,
            order_out,
            output,
            copy_method=copy_method,
            workspace=workspace,
            use_temp=False,
        )
        return

    if workspace is not None and isinstance(workspace, CompactWorkspace):
        if workspace._try_native_compact_plan(values, flags, output, count, method):
            return
        if workspace._try_cpu_field_scan_plan(values, flags, output, count, method):
            return

    _check_compact_request(values, flags, output, count, method, workspace)
    if workspace is None:
        workspace = _get_default_workspace(
            "compact",
            (values, flags, output, count),
            ("compact", method, int(values.shape[0])),
            lambda: CompactWorkspace(max_items=values.shape[0]),
        )
    if _workspace_uses_default_cache(workspace) and workspace._try_native_compact_plan(
        values, flags, output, count, method
    ):
        return
    if _workspace_uses_default_cache(workspace) and workspace._try_cpu_field_scan_plan(
        values, flags, output, count, method
    ):
        return
    if method in ("auto", "cuda_device") and _try_cuda_device_compact(
        values, flags, output, count, workspace
    ):
        return
    if method == "cuda_device":
        raise RuntimeError(
            "method='cuda_device' requires CUDA ndarray or dense field inputs "
            "and the Driver compact provider."
        )
    if method == "cuda_cub" and _try_cuda_cub_compact(
        values, flags, output, count, workspace
    ):
        return
    if method == "cuda_cub":
        raise RuntimeError(
            "method='cuda_cub' requires CUDA ndarray inputs and available CUB DeviceSelect."
        )
    if method in ("auto", "vulkan_native") and _try_vulkan_native_compact(
        values, flags, output, count, workspace
    ):
        return
    if method == "vulkan_native":
        raise RuntimeError(
            "method='vulkan_native' requires Vulkan ndarray inputs and available "
            "native compact."
        )
    if method in ("auto", "cpu_native") and _try_cpu_native_compact(
        values, flags, output, count, workspace
    ):
        return
    if method == "cpu_native":
        raise RuntimeError(
            "method='cpu_native' requires CPU ndarray inputs and available native "
            "compact."
        )
    if method in ("auto", "field_scan") and _try_native_dense_field_compact(
        values, flags, output, count, workspace, values.shape[0]
    ):
        return
    if _should_record_legacy_helper_fallback(method):
        _record_legacy_helper_fallback(
            "experimental_compact()", method, "field_scan"
        )
    _compact_field_scan(values, flags, output, count, workspace, method)


_RLE_KEY_DTYPES = (u32, i32, u64, i64)


def _rle_uses_ndarray_storage(value):
    view = _primitive_view(value)
    return view is not None and not (view.is_dense_field or view.is_scalar_field)


def _rle_storage_keys(value):
    if _is_matrix_field(value):
        return frozenset(
            _primitive_plan_object_key(component)
            for component in _matrix_field_components(value)
        )
    return frozenset((_primitive_plan_object_key(value),))


def _check_rle_storage_aliases(op_name, inputs, outputs):
    input_keys = frozenset().union(*(_rle_storage_keys(value) for value in inputs))
    output_key_sets = tuple(_rle_storage_keys(value) for value in outputs)
    if any(input_keys.intersection(keys) for keys in output_key_sets):
        raise ValueError(
            f"{op_name} does not support input/output aliasing; use distinct "
            "fixed-capacity output storage."
        )
    for index, keys in enumerate(output_key_sets):
        if any(keys.intersection(other) for other in output_key_sets[index + 1 :]):
            raise ValueError(f"{op_name} output and count storages must not alias.")


def _check_rle_key_output_count(
    op_name, keys, output, count, method, workspace, size
):
    if method not in _SUPPORTED_RLE_METHODS:
        raise NotImplementedError(f"{op_name} method '{method}' is not implemented.")
    if not (_is_1d(keys) and _is_1d(output)):
        raise ValueError(f"{op_name} expects 1D keys and output.")
    if keys.dtype not in _RLE_KEY_DTYPES:
        raise TypeError(
            f"{op_name} currently supports ti.u32, ti.i32, ti.u64, and ti.i64 keys."
        )
    if output.dtype != keys.dtype:
        raise TypeError(f"{op_name} keys and key output dtype must match.")
    capacity = int(keys.shape[0])
    if size is None:
        n = capacity
    elif isinstance(size, bool) or not isinstance(size, (int, np.integer)):
        raise TypeError(f"{op_name} size must be a Python integer or None.")
    else:
        n = int(size)
    if n < 0 or n > capacity:
        raise ValueError(
            f"{op_name} size must satisfy 0 <= size <= input capacity."
        )
    if output.shape[0] < capacity:
        raise ValueError(f"{op_name} key output capacity must be at least input length.")
    key_view = _primitive_view(keys)
    output_view = _primitive_view(output)
    if key_view is None or output_view is None:
        raise TypeError(
            f"{op_name} keys and key output must be ti.ndarray or dense ti.field."
        )
    ndarray_mode = _rle_uses_ndarray_storage(keys)
    if ndarray_mode:
        if not (
            isinstance(keys, Ndarray)
            and not _is_opaque_raw_payload(keys)
            and isinstance(output, Ndarray)
            and not _is_opaque_raw_payload(output)
            and isinstance(count, Ndarray)
        ):
            raise TypeError(
                f"{op_name} ndarray mode requires plain ti.ndarray keys/output "
                "and a ti.ndarray count."
            )
        if not _is_1d(count) or count.shape[0] < 1:
            raise ValueError(f"{op_name} ndarray count must have shape >= 1.")
    else:
        count_view = _primitive_view(count)
        if not (
            key_view.is_dense_field
            and output_view.is_dense_field
            and count_view is not None
            and count_view.is_scalar_field
        ):
            raise TypeError(
                f"{op_name} field mode requires dense key/output fields and "
                "a scalar ti.field count."
            )
    if count.dtype != i32:
        raise TypeError(f"{op_name} count must use ti.i32.")
    if workspace is not None and not isinstance(workspace, RunLengthWorkspace):
        raise TypeError("workspace must be a RunLengthWorkspace instance or None.")
    if workspace is not None:
        workspace.check_shape(capacity)
    elif capacity > 0x7FFFFFFF:
        raise ValueError(
            f"{op_name} supports at most 2^31-1 items because count uses ti.i32."
        )
    return capacity, n, ndarray_mode


def _check_rle_payload(
    op_name,
    keys,
    values,
    unique_values,
    *,
    ndarray_mode,
):
    if _is_struct_tensor_member_view(values) or _is_struct_tensor_member_view(
        unique_values
    ):
        raise NotImplementedError(
            f"{op_name} whole vector/matrix StructNdarray member views are not "
            "supported in the first RLE/Unique release."
        )
    if not (_is_1d(values) and _is_1d(unique_values)):
        raise ValueError(f"{op_name} expects 1D payload input and output.")
    if values.shape[0] != keys.shape[0]:
        raise ValueError(f"{op_name} keys and payload input lengths must match.")
    if unique_values.shape[0] < keys.shape[0]:
        raise ValueError(
            f"{op_name} payload output capacity must be at least input length."
        )
    if values.dtype != unique_values.dtype:
        raise TypeError(f"{op_name} payload input/output dtype must match.")
    if _is_matrix_field(values) or _is_matrix_field(unique_values):
        if not (_is_matrix_field(values) and _is_matrix_field(unique_values)):
            raise TypeError(
                f"{op_name} MatrixField payload input/output must both be "
                "MatrixField instances."
            )
        _check_matching_matrix_fields(op_name, values, unique_values)
        if values.dtype != i32:
            raise TypeError(
                f"{op_name} MatrixField payloads currently support only ti.i32."
            )
    values_ndarray = _rle_uses_ndarray_storage(values)
    output_ndarray = _rle_uses_ndarray_storage(unique_values)
    if values_ndarray != ndarray_mode or output_ndarray != ndarray_mode:
        raise TypeError(
            f"{op_name} keys, payloads, and outputs must use one storage mode."
        )


def _rle_default_workspace(kind, objects, semantic_key, n):
    return _get_default_workspace(
        "rle_unique",
        objects,
        (kind, *semantic_key, int(n)),
        lambda: RunLengthWorkspace(max_items=n),
    )


def _rle_reset_count(count, ndarray_mode):
    if ndarray_mode:
        rle_reset_count_ndarray(count)
    else:
        rle_reset_count_field(count)


def _rle_mark_boundaries(keys, flags, n, capacity, ndarray_mode):
    _consecutive_head_kernel(ndarray_mode=ndarray_mode)(keys, flags, n, capacity)


def _rle_mark_boundaries_and_starts(
    keys, flags, starts, n, capacity, ndarray_mode
):
    _consecutive_head_kernel(with_indices=True, ndarray_mode=ndarray_mode)(keys, flags, starts, n, capacity)


def experimental_unique(
    values,
    output,
    count,
    *,
    mode="consecutive",
    size=None,
    method="auto",
    workspace=None,
):
    """Select the first value from every consecutive equal-value run.

    The operation never sorts or hashes implicitly. For sorted input this is a
    global sorted unique; for arbitrary input it has std::unique-style stable
    consecutive semantics. Only output[:count] is defined.
    """

    _warn_cuda_toolkit_reference_method(method)
    reject_unsupported_automatic_ad("unique")
    if mode != "consecutive":
        raise ValueError("experimental_unique() currently supports mode='consecutive'.")
    capacity, n, ndarray_mode = _check_rle_key_output_count(
        "experimental_unique()",
        values,
        output,
        count,
        method,
        workspace,
        size,
    )
    _check_rle_storage_aliases(
        "experimental_unique()", (values,), (output, count)
    )
    if workspace is None:
        workspace = _rle_default_workspace(
            "unique",
            (values, output, count),
            (mode, size, method),
            capacity,
        )
    workspace.check_shape(capacity)
    if n == 0:
        _rle_reset_count(count, ndarray_mode)
        workspace._update_usage()
        return workspace
    buffers = workspace._get_buffers(values, capacity, need_starts=False)
    flags = buffers["flags"]
    _check_compact_request(
        values,
        flags,
        output,
        count,
        method,
        workspace.compact_workspace,
    )
    _rle_mark_boundaries(values, flags, n, capacity, ndarray_mode)
    experimental_compact(
        values,
        flags,
        output,
        count,
        method=method,
        workspace=workspace.compact_workspace,
    )
    workspace._update_usage()
    return workspace


def experimental_unique_by_key(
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
    """Select one key and the first payload from each consecutive key run."""

    _warn_cuda_toolkit_reference_method(method)
    reject_unsupported_automatic_ad("unique_by_key")
    if mode != "consecutive":
        raise ValueError(
            "experimental_unique_by_key() currently supports mode='consecutive'."
        )
    capacity, n, ndarray_mode = _check_rle_key_output_count(
        "experimental_unique_by_key()",
        keys,
        unique_keys,
        count,
        method,
        workspace,
        size,
    )
    _check_rle_payload(
        "experimental_unique_by_key()",
        keys,
        values,
        unique_values,
        ndarray_mode=ndarray_mode,
    )
    _check_rle_storage_aliases(
        "experimental_unique_by_key()",
        (keys, values),
        (unique_keys, unique_values, count),
    )
    if workspace is None:
        workspace = _rle_default_workspace(
            "unique_by_key",
            (keys, values, unique_keys, unique_values, count),
            (mode, size, method),
            capacity,
        )
    workspace.check_shape(capacity)
    if n == 0:
        _rle_reset_count(count, ndarray_mode)
        workspace._update_usage()
        return workspace
    buffers = workspace._get_buffers(keys, capacity, need_starts=False)
    flags = buffers["flags"]
    _check_compact_request(
        keys,
        flags,
        unique_keys,
        count,
        method,
        workspace.compact_workspace,
    )
    _check_compact_request(
        values,
        flags,
        unique_values,
        count,
        method,
        workspace.compact_workspace,
    )
    _rle_mark_boundaries(keys, flags, n, capacity, ndarray_mode)
    experimental_compact(
        keys,
        flags,
        unique_keys,
        count,
        method=method,
        workspace=workspace.compact_workspace,
    )
    experimental_compact(
        values,
        flags,
        unique_values,
        count,
        method=method,
        workspace=workspace.compact_workspace,
    )
    workspace._update_usage()
    return workspace


def _check_run_length_encode_request(
    keys,
    unique_keys,
    run_lengths,
    run_count,
    *,
    size=None,
    method="auto",
    workspace=None,
):
    capacity, n, ndarray_mode = _check_rle_key_output_count(
        "experimental_run_length_encode()",
        keys,
        unique_keys,
        run_count,
        method,
        workspace,
        size,
    )
    if not _is_1d(run_lengths):
        raise ValueError(
            "experimental_run_length_encode() expects 1D run_lengths."
        )
    if run_lengths.dtype != i32:
        raise TypeError(
            "experimental_run_length_encode() run_lengths must use ti.i32."
        )
    if run_lengths.shape[0] < capacity:
        raise ValueError(
            "experimental_run_length_encode() run_lengths capacity must be at "
            "least input length."
        )
    if _rle_uses_ndarray_storage(run_lengths) != ndarray_mode:
        raise TypeError(
            "experimental_run_length_encode() keys, outputs, and run_lengths "
            "must use one storage mode."
        )
    _check_rle_storage_aliases(
        "experimental_run_length_encode()",
        (keys,),
        (unique_keys, run_lengths, run_count),
    )
    return capacity, n, ndarray_mode


def experimental_run_length_encode(
    keys,
    unique_keys,
    run_lengths,
    run_count,
    *,
    size=None,
    method="auto",
    workspace=None,
):
    """Encode consecutive equal-key runs without host synchronization."""
    _warn_cuda_toolkit_reference_method(method)
    reject_unsupported_automatic_ad("run_length_encode")
    capacity, n, ndarray_mode = _check_run_length_encode_request(
        keys, unique_keys, run_lengths, run_count,
        size=size, method=method, workspace=workspace,
    )
    if workspace is None:
        workspace = _rle_default_workspace(
            "run_length_encode",
            (keys, unique_keys, run_lengths, run_count),
            (size, method),
            capacity,
        )
    workspace.check_shape(capacity)
    if n == 0:
        _rle_reset_count(run_count, ndarray_mode)
        workspace._update_usage()
        return workspace
    buffers = workspace._get_buffers(keys, capacity, need_starts=True)
    flags = buffers["flags"]
    starts = buffers["starts"]
    compacted_starts = buffers["run_starts"]
    _check_compact_request(
        keys,
        flags,
        unique_keys,
        run_count,
        method,
        workspace.compact_workspace,
    )
    _check_compact_request(
        starts,
        flags,
        compacted_starts,
        run_count,
        method,
        workspace.compact_workspace,
    )
    _rle_mark_boundaries_and_starts(
        keys, flags, starts, n, capacity, ndarray_mode
    )
    experimental_compact(
        keys,
        flags,
        unique_keys,
        run_count,
        method=method,
        workspace=workspace.compact_workspace,
    )
    experimental_compact(
        starts,
        flags,
        compacted_starts,
        run_count,
        method=method,
        workspace=workspace.compact_workspace,
    )
    if ndarray_mode:
        rle_finalize_lengths_ndarray(
            compacted_starts, run_lengths, run_count, n, capacity
        )
    else:
        rle_finalize_lengths_field(
            compacted_starts, run_lengths, run_count, n, capacity
        )
    workspace._update_usage()
    return workspace


def _check_segmented_request(
    op_name,
    values,
    layout,
    output,
    *,
    method,
    workspace,
    scan,
):
    supported_methods = (
        _SUPPORTED_SEGMENTED_SCAN_METHODS
        if scan
        else _SUPPORTED_SEGMENTED_REDUCE_METHODS
    )
    if method not in supported_methods:
        raise NotImplementedError(f"{op_name} method '{method}' is not implemented.")
    if not isinstance(layout, SegmentedLayout):
        raise TypeError(f"{op_name} layout must be a SegmentedLayout instance.")
    layout._require_current_runtime()
    if workspace is not None and not isinstance(workspace, SegmentedWorkspace):
        raise TypeError(
            f"{op_name} workspace must be a SegmentedWorkspace instance or None."
        )
    if workspace is not None:
        workspace.check_layout(layout)
    if _is_matrix_field(values) or _is_matrix_field(output):
        raise NotImplementedError(
            f"{op_name} scalar values/output are required in the first release."
        )
    if (
        _is_struct_scalar_member_view(values)
        or _is_struct_scalar_member_view(output)
        or _is_struct_tensor_member_view(values)
        or _is_struct_tensor_member_view(output)
        or _is_opaque_raw_payload(values)
        or _is_opaque_raw_payload(output)
    ):
        raise NotImplementedError(
            f"{op_name} StructNdarray member/raw payloads are not supported "
            "in the first release."
        )
    if not (_is_1d(values) and _is_1d(output)):
        raise ValueError(f"{op_name} expects 1D values and output.")
    if values.dtype not in _SCAN_VALUE_DTYPES or output.dtype != values.dtype:
        raise TypeError(
            f"{op_name} expects matching ti.i32/u32/i64/u64/f32/f64 values "
            "and output."
        )
    if int(values.shape[0]) != layout.capacity:
        raise ValueError(
            f"{op_name} values length must equal layout capacity "
            f"{layout.capacity}."
        )
    expected_output = layout.capacity if scan else layout.num_segments
    if int(output.shape[0]) != expected_output:
        role = "layout capacity" if scan else "layout segment count"
        raise ValueError(f"{op_name} output length must equal {role}.")
    views = []
    for operand in (values, output):
        # The Field kernels apply the logical index origin themselves. A
        # shifted Field need not qualify for a zero-origin raw array binding.
        if isinstance(operand, ScalarField) and operand.snode.ptr.offset:
            view = _dense_field_view(operand)
        else:
            view = _primitive_view(operand)
        if view is None:
            raise TypeError(f"{op_name} values/output must be plain ti.ndarray or root dense scalar ti.field.")
        views.append(view)
    ndarray_mode = isinstance(values, Ndarray) or isinstance(output, Ndarray)
    if ndarray_mode and not all(view.is_plain_ndarray for view in views):
        raise TypeError(f"{op_name} ndarray mode requires plain ti.ndarray values/output.")
    if not ndarray_mode and not all(view.is_dense_field for view in views):
        raise TypeError(f"{op_name} field mode requires root dense scalar fields.")
    in_place = _primitive_view_descriptor_key(views[0]) == _primitive_view_descriptor_key(views[1])
    if not scan and in_place:
        raise ValueError(f"{op_name} values/output must not alias.")
    return ndarray_mode, in_place


def _segmented_default_workspace(kind, values, layout, output, semantic_key):
    return _get_default_workspace(
        "segmented",
        (values, layout, output),
        (kind, *semantic_key, layout.capacity, layout.num_segments),
        lambda: SegmentedWorkspace(
            max_items=layout.capacity,
            max_segments=layout.num_segments,
        ),
    )


def experimental_segmented_reduce(
    values,
    layout,
    output,
    *,
    op="sum",
    method="auto",
    workspace=None,
):
    """Reduce fixed-capacity values over one immutable segment layout.

    `method="grouped"` reuses existing native grouped-reduce providers and is
    the ndarray fast path. `method="serial"` reduces each segment in stable
    left-to-right order and is the dense-field/deterministic path.
    """

    _warn_cuda_toolkit_reference_method(method)
    if op != "sum":
        raise ValueError("experimental_segmented_reduce() currently supports op='sum'.")
    if is_fwd_mode_active():
        raise RuntimeError(
            "experimental_segmented_reduce() does not support ti.ad.FwdMode()."
        )
    ndarray_mode, _in_place = _check_segmented_request(
        "experimental_segmented_reduce()",
        values,
        layout,
        output,
        method=method,
        workspace=workspace,
        scan=False,
    )
    use_grouped = method in ("auto", "grouped") and ndarray_mode
    if method == "grouped" and not ndarray_mode:
        raise RuntimeError(
            "experimental_segmented_reduce() method='grouped' requires plain "
            "ti.ndarray values/output."
        )
    if is_tape_active() and not use_grouped:
        raise RuntimeError(
            "experimental_segmented_reduce() reverse AD requires the ndarray "
            "grouped path; serial/dense-field mode is not differentiable."
        )
    if workspace is None:
        workspace = _segmented_default_workspace(
            "reduce", values, layout, output, (op, method)
        )
    workspace.check_layout(layout)
    definition = workspace._definition("reduce", values.dtype, layout, method, ndarray_mode)
    if definition.method == "grouped":
        grouped_workspace = workspace._get_grouped_reduce_workspace(layout)
        experimental_grouped_reduce(
            layout._segment_ids,
            values,
            output,
            op=op,
            method="auto",
            workspace=grouped_workspace,
        )
    else:
        definition.serial_kernel(values, layout._offsets, output, definition.num_segments)
    workspace._update_usage()
    return workspace


def _select_segmented_scan_method(dtype, layout, method):
    # Selection belongs to the request, not to a workspace's most recent call.
    if method == "auto":
        if (
            dtype not in (f32, f64)
            and current_cfg().arch == cuda
            and layout.num_items >= _SEGMENTED_SCAN_CUDA_GLOBAL_MIN_ITEMS
            and layout.max_segment_length >= _SEGMENTED_SCAN_CUDA_GLOBAL_MIN_SEGMENT_LENGTH
        ):
            return "global_scan"
        return "serial"
    if method == "global_scan" and dtype in (f32, f64):
        raise ValueError(
            "experimental_segmented_scan() global_scan is integer-only; use "
            "method='serial' for numerically stable floating-point segments."
        )
    return method


def experimental_segmented_scan(
    values,
    layout,
    output,
    *,
    inclusive=True,
    op="sum",
    method="auto",
    workspace=None,
):
    """Inclusive/exclusive scan within each immutable segment.

    Floating-point `auto` uses stable segment-local left-to-right accumulation.
    Integer `auto` uses that path on CPU/Vulkan and for short CUDA segments;
    sufficiently large CUDA layouts use global native scan plus a race-free
    two-kernel segment correction.
    """

    _warn_cuda_toolkit_reference_method(method)
    reject_unsupported_automatic_ad("segmented_scan")
    if op != "sum":
        raise ValueError("experimental_segmented_scan() currently supports op='sum'.")
    if not isinstance(inclusive, (bool, np.bool_)):
        raise TypeError("experimental_segmented_scan() inclusive must be bool.")
    ndarray_mode, in_place = _check_segmented_request(
        "experimental_segmented_scan()",
        values,
        layout,
        output,
        method=method,
        workspace=workspace,
        scan=True,
    )
    # Keep invalid floating global scans rejected before creating a workspace.
    selected_method = _select_segmented_scan_method(values.dtype, layout, method)
    if workspace is None:
        workspace = _segmented_default_workspace(
            "scan", values, layout, output, (op, method, bool(inclusive))
        )
    workspace.check_layout(layout)
    definition = workspace._definition(
        "scan", values.dtype, layout, selected_method, ndarray_mode, inclusive=inclusive, in_place=in_place
    )
    workspace._last_scan_method = definition.method
    if definition.method == "serial":
        definition.serial_kernel(values, layout._offsets, output, definition.num_segments, int(definition.inclusive))
        workspace._update_usage()
        return workspace
    scratch = workspace._shifted_scan_storage(values, output, layout)
    if scratch is not None:
        tensor_to_ext_arr(values, scratch)
    elif definition.copy is not None:
        experimental_transform(
            values,
            output,
            scale=definition.copy.scale,
            bias=definition.copy.bias,
            method="auto",
            workspace=workspace._get_transform_workspace(layout),
        )
    executor = workspace._get_scan_executor(layout)
    executor.run(output if scratch is None else scratch)
    if scratch is not None:
        ext_arr_to_tensor(scratch, output)
    bases = workspace._get_base_buffer(values.dtype, layout)
    gather, apply = definition.correction_kernels
    gather(output, layout._offsets, bases, definition.num_segments)
    apply(output, layout._offsets, bases, definition.num_segments, int(definition.inclusive))
    workspace._update_usage(include_scan_provider=True)
    return workspace


def _check_reduce_request(values, output, op, method, workspace):
    if method not in _SUPPORTED_REDUCE_METHODS:
        raise NotImplementedError(f"reduce method '{method}' is not implemented.")
    if op not in _SUPPORTED_REDUCE_OPS:
        raise ValueError(f"reduce op must be one of {sorted(_SUPPORTED_REDUCE_OPS)}.")
    if not _is_1d(values):
        raise ValueError("experimental_reduce() expects 1D values.")
    if values.shape[0] <= 0:
        raise ValueError("experimental_reduce() expects at least one input item.")
    _check_no_struct_numeric_payload("experimental_reduce()", values, output)
    values_is_view = _is_struct_scalar_member_view(values)
    output_is_view = _is_struct_scalar_member_view(output)
    values_view = _primitive_view(values)
    output_view = _primitive_view(output)
    dense_native_view = (
        values_view is not None
        and output_view is not None
        and values_view.is_dense_field
        and output_view.is_scalar_field
        and method in ("auto", "cuda_device", "cuda_cub", "vulkan_native", "cpu_native")
    )
    if (
        isinstance(values, Ndarray)
        or isinstance(output, Ndarray)
        or values_is_view
        or output_is_view
        or dense_native_view
    ):
        supported_dtypes = _REDUCE_VALUE_DTYPES
    else:
        supported_dtypes = _REDUCE_FIELD_DTYPES
    if values.dtype not in supported_dtypes:
        if (
            isinstance(values, Ndarray)
            or isinstance(output, Ndarray)
            or values_is_view
            or output_is_view
            or dense_native_view
        ):
            raise TypeError(
                "experimental_reduce() ndarray mode currently supports ti.u32, "
                "ti.i32, ti.f32, ti.u64, ti.i64, and ti.f64."
            )
        raise TypeError(
            "experimental_reduce() field mode currently supports ti.i32 and ti.f32."
        )
    if output.dtype != values.dtype:
        raise TypeError("experimental_reduce() values and output dtype must match.")
    if (
        isinstance(values, Ndarray)
        or isinstance(output, Ndarray)
        or values_is_view
        or output_is_view
    ):
        if not (
            (isinstance(values, Ndarray) or values_is_view)
            and (isinstance(output, Ndarray) or output_is_view)
            and not _is_opaque_raw_payload(output)
        ):
            raise TypeError(
                "experimental_reduce() ndarray mode requires ti.ndarray or "
                "StructNdarray scalar member view values/output."
            )
        if not _is_1d(output) or output.shape[0] < 1:
            raise ValueError("experimental_reduce() ndarray output must be shape >= 1.")
    else:
        if not hasattr(output, "shape") or output.shape != ():
            raise TypeError(
                "experimental_reduce() field mode requires a scalar ti.field output."
            )
    if workspace is not None and not isinstance(workspace, ReduceWorkspace):
        raise TypeError("workspace must be a ReduceWorkspace instance or None.")


def _reduce_value_type(dtype):
    if dtype in _REDUCE_VALUE_TYPE:
        return _REDUCE_VALUE_TYPE[dtype]
    raise TypeError("unsupported reduce dtype")


def _try_native_dense_matrix_field_reduce(values, output, op, method, workspace):
    if not (_is_matrix_field(values) and _is_matrix_field(output)):
        return False
    values_plan_fn = getattr(values, "_native_dense_packed_plan", None)
    output_plan_fn = getattr(output, "_native_dense_packed_plan", None)
    if values_plan_fn is None or output_plan_fn is None:
        return False
    values_plan = values_plan_fn()
    output_plan = output_plan_fn()
    if values_plan is None or output_plan is None:
        return False
    if (
        values_plan[1] != output_plan[1]
        or values_plan[3] != output_plan[3]
        or output_plan[2] != 1
    ):
        return False
    definition = ReduceDefinition(values_plan[2], values.dtype, op)
    value_type = definition.value_type
    lane_count = values_plan[3]
    op_id = definition.op_id
    arch = current_cfg().arch
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if arch == cuda and method in ("auto", "cuda_device", "cuda_cub"):
        backend = "cuda_cub" if method == "cuda_cub" else "cuda_device"
        prefix = "cuda_cub" if backend == "cuda_cub" else "cuda_device"
        if not _prog_available(prog, f"{prefix}_reduce_available"):
            return False
        method_name = f"{prefix}_reduce_dense_field_packed"
    elif arch == vulkan and method in ("auto", "vulkan_native"):
        backend = "vulkan_native"
        if not _prog_available(prog, "vulkan_reduce_available"):
            return False
        if not _prog_value_available(
            prog, "vulkan_reduce_value_type_available", value_type
        ):
            return False
        method_name = "vulkan_reduce_dense_field_packed"
    elif arch in (x64, arm64) and method in ("auto", "cpu_native"):
        backend = "cpu_native"
        if not _prog_available(prog, "cpu_reduce_available"):
            return False
        method_name = "cpu_reduce_dense_field_packed"
    else:
        return False
    if not _prog_has(prog, method_name):
        return False
    call_args = (
        values_plan[0].snode.ptr,
        output_plan[0].snode.ptr,
        value_type,
        values_plan[2],
        lane_count,
        op_id,
    )
    try:
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    except RuntimeError as exc:
        message = str(exc)
        if "packed dense field reduce" not in message:
            raise
        return False
    if workspace is not None:
        workspace._record_native_reduce_plan(
            backend,
            method_name,
            values,
            output,
            value_type,
            op,
            call_args,
            values_plan[2],
            prog,
            definition=definition,
        )
        workspace._mark_native_reduce_backend_active(backend, temp_bytes)
    return True

def _try_cuda_reduce_provider(values, output, op, workspace, backend):
    if current_cfg().arch != cuda:
        return False
    if backend not in ("cuda_device", "cuda_cub"):
        raise ValueError(f"unsupported CUDA reduce provider: {backend}")
    prefix = "cuda_device" if backend == "cuda_device" else "cuda_cub"
    available_name = f"{prefix}_reduce_available"
    definition = ReduceDefinition(_shape_numel(values), values.dtype, op)
    values_view = _primitive_view(values)
    output_view = _primitive_view(output)
    if (
        values_view is not None
        and output_view is not None
        and values_view.is_dense_field
        and output_view.is_scalar_field
    ):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        impl.get_runtime().materialize()
        prog = impl.get_runtime().prog
        if not _prog_available(prog, available_name):
            return False
        method_name = f"{prefix}_reduce_dense_field"
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        temp_bytes = method(
            values_view.snode,
            output_view.snode,
            definition.value_type,
            definition.size,
            definition.op_id,
        )
        if workspace is not None:
            value_type = definition.value_type
            op_id = definition.op_id
            workspace._record_native_reduce_plan(
                backend,
                method_name,
                values,
                output,
                value_type,
                op,
                (
                    values_view.snode,
                    output_view.snode,
                    value_type,
                    definition.size,
                    op_id,
                ),
                definition.size,
                prog,
                definition=definition,
            )
            workspace._mark_native_reduce_backend_active(backend, temp_bytes)
        return True
    values_is_member = _is_struct_scalar_member_view(values)
    output_is_member = _is_struct_scalar_member_view(output)
    if values_is_member or output_is_member:
        if not (
            (isinstance(values, Ndarray) or values_is_member)
            and (isinstance(output, Ndarray) or output_is_member)
        ):
            return False
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        if not _prog_available(prog, available_name):
            return False
        method_name = f"{prefix}_reduce_strided_ndarray"
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        values_arr, values_offset, values_stride = _scalar_ndarray_payload(values)
        output_arr, output_offset, output_stride = _scalar_ndarray_payload(output)
        temp_bytes = method(
            values_arr,
            output_arr,
            definition.value_type,
            values_offset,
            values_stride,
            output_offset,
            output_stride,
            definition.op_id,
        )
        if workspace is not None:
            workspace._record_native_reduce_plan(
                backend,
                method_name,
                values,
                output,
                definition.value_type,
                op,
                (
                    values_arr,
                    output_arr,
                    definition.value_type,
                    values_offset,
                    values_stride,
                    output_offset,
                    output_stride,
                    definition.op_id,
                ),
                definition.size,
                prog,
                definition=definition,
            )
            workspace._mark_native_reduce_backend_active(backend, temp_bytes)
        return True
    if not (isinstance(values, Ndarray) and isinstance(output, Ndarray)):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, available_name):
        return False
    method_name = f"{prefix}_reduce_ndarray"
    method = _prog_method(prog, method_name)
    if method is None:
        return False
    temp_bytes = method(
        values.arr,
        output.arr,
        definition.value_type,
        definition.op_id,
    )
    if workspace is not None:
        workspace._record_native_reduce_plan(
            backend,
            method_name,
            values,
            output,
            definition.value_type,
            op,
            (
                values.arr,
                output.arr,
                definition.value_type,
                definition.op_id,
            ),
            definition.size,
            prog,
            definition=definition,
        )
        workspace._mark_native_reduce_backend_active(backend, temp_bytes)
    return True


def _try_cuda_device_reduce(values, output, op, workspace):
    return _try_cuda_reduce_provider(values, output, op, workspace, "cuda_device")


def _try_cuda_cub_reduce(values, output, op, workspace):
    return _try_cuda_reduce_provider(values, output, op, workspace, "cuda_cub")


def _try_vulkan_reduce(values, output, op, workspace):
    if current_cfg().arch != vulkan:
        return False
    definition = ReduceDefinition(_shape_numel(values), values.dtype, op)
    values_view = _primitive_view(values)
    output_view = _primitive_view(output)
    if (
        values_view is not None
        and output_view is not None
        and values_view.is_dense_field
        and output_view.is_scalar_field
    ):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        impl.get_runtime().materialize()
        prog = impl.get_runtime().prog
        if not _prog_available(prog, "vulkan_reduce_available"):
            return False
        value_type = definition.value_type
        if not _prog_value_available(
            prog, "vulkan_reduce_value_type_available", value_type
        ):
            return False
        method = _prog_method(prog, "vulkan_reduce_dense_field")
        if method is None:
            return False
        temp_bytes = method(
            values_view.snode,
            output_view.snode,
            value_type,
            definition.size,
            definition.op_id,
        )
        if workspace is not None:
            op_id = definition.op_id
            workspace._record_native_reduce_plan(
                "vulkan_native",
                "vulkan_reduce_dense_field",
                values,
                output,
                value_type,
                op,
                (
                    values_view.snode,
                    output_view.snode,
                    value_type,
                    definition.size,
                    op_id,
                ),
                definition.size,
                prog,
                definition=definition,
            )
            workspace._mark_native_reduce_backend_active("vulkan_native", temp_bytes)
        return True
    values_is_member = _is_struct_scalar_member_view(values)
    output_is_member = _is_struct_scalar_member_view(output)
    if values_is_member or output_is_member:
        if not (
            (isinstance(values, Ndarray) or values_is_member)
            and (isinstance(output, Ndarray) or output_is_member)
        ):
            return False
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        if not _prog_available(prog, "vulkan_reduce_available"):
            return False
        value_type = definition.value_type
        if not _prog_value_available(
            prog, "vulkan_reduce_value_type_available", value_type
        ):
            return False
        method = _prog_method(prog, "vulkan_reduce_strided_ndarray")
        if method is None:
            return False
        values_arr, values_offset, values_stride = _scalar_ndarray_payload(values)
        output_arr, output_offset, output_stride = _scalar_ndarray_payload(output)
        temp_bytes = method(
            values_arr,
            output_arr,
            value_type,
            values_offset,
            values_stride,
            output_offset,
            output_stride,
            definition.op_id,
        )
        if workspace is not None:
            workspace._record_native_reduce_plan(
                "vulkan_native",
                "vulkan_reduce_strided_ndarray",
                values,
                output,
                value_type,
                op,
                (
                    values_arr,
                    output_arr,
                    value_type,
                    values_offset,
                    values_stride,
                    output_offset,
                    output_stride,
                    definition.op_id,
                ),
                definition.size,
                prog,
                definition=definition,
            )
            workspace._mark_native_reduce_backend_active("vulkan_native", temp_bytes)
        return True
    if not (isinstance(values, Ndarray) and isinstance(output, Ndarray)):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "vulkan_reduce_available"):
        return False
    value_type = definition.value_type
    if not _prog_value_available(
        prog, "vulkan_reduce_value_type_available", value_type
    ):
        return False
    method = _prog_method(prog, "vulkan_reduce_ndarray")
    if method is not None:
        method_name = "vulkan_reduce_ndarray"
        call_args = (values.arr, output.arr, value_type, definition.op_id)
        temp_bytes = method(*call_args)
    else:
        if values.dtype != i32:
            return False
        method = _prog_method(prog, "vulkan_reduce_i32_ndarray")
        if method is None:
            return False
        method_name = "vulkan_reduce_i32_ndarray"
        call_args = (values.arr, output.arr, definition.op_id)
        temp_bytes = method(*call_args)
    if workspace is not None:
        workspace._record_native_reduce_plan(
            "vulkan_native",
            method_name,
            values,
            output,
            value_type,
            op,
            call_args,
            definition.size,
            prog,
            definition=definition,
        )
        workspace._mark_native_reduce_backend_active("vulkan_native", temp_bytes)
    return True


def _try_cpu_reduce(values, output, op, workspace):
    if current_cfg().arch not in [x64, arm64]:
        return False
    definition = ReduceDefinition(_shape_numel(values), values.dtype, op)
    values_view = _primitive_view(values)
    output_view = _primitive_view(output)
    if (
        values_view is not None
        and output_view is not None
        and values_view.is_dense_field
        and output_view.is_scalar_field
    ):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        impl.get_runtime().materialize()
        prog = impl.get_runtime().prog
        method = _prog_method(prog, "cpu_reduce_dense_field")
        if method is None or not _prog_available(prog, "cpu_reduce_available"):
            return False
        temp_bytes = method(
            values_view.snode,
            output_view.snode,
            definition.value_type,
            definition.size,
            definition.op_id,
        )
        if workspace is not None:
            value_type = definition.value_type
            op_id = definition.op_id
            workspace._record_native_reduce_plan(
                "cpu_native",
                "cpu_reduce_dense_field",
                values,
                output,
                value_type,
                op,
                (
                    values_view.snode,
                    output_view.snode,
                    value_type,
                    definition.size,
                    op_id,
                ),
                definition.size,
                prog,
                definition=definition,
            )
            workspace._mark_native_reduce_backend_active("cpu_native", temp_bytes)
        return True
    values_is_member = _is_struct_scalar_member_view(values)
    output_is_member = _is_struct_scalar_member_view(output)
    if values_is_member or output_is_member:
        if not (
            (isinstance(values, Ndarray) or values_is_member)
            and (isinstance(output, Ndarray) or output_is_member)
        ):
            return False
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        prog = impl.get_runtime().prog
        if not _prog_available(prog, "cpu_reduce_available"):
            return False
        method = _prog_method(prog, "cpu_reduce_strided_ndarray")
        if method is None:
            return False
        values_arr, values_offset, values_stride = _scalar_ndarray_payload(values)
        output_arr, output_offset, output_stride = _scalar_ndarray_payload(output)
        temp_bytes = method(
            values_arr,
            output_arr,
            definition.value_type,
            values_offset,
            values_stride,
            output_offset,
            output_stride,
            definition.op_id,
        )
        if workspace is not None:
            workspace._record_native_reduce_plan(
                "cpu_native",
                "cpu_reduce_strided_ndarray",
                values,
                output,
                definition.value_type,
                op,
                (
                    values_arr,
                    output_arr,
                    definition.value_type,
                    values_offset,
                    values_stride,
                    output_offset,
                    output_stride,
                    definition.op_id,
                ),
                definition.size,
                prog,
                definition=definition,
            )
            workspace._mark_native_reduce_backend_active("cpu_native", temp_bytes)
        return True
    if not (isinstance(values, Ndarray) and isinstance(output, Ndarray)):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cpu_reduce_available"):
        return False
    method = _prog_method(prog, "cpu_reduce_ndarray")
    if method is None:
        return False
    temp_bytes = method(
        values.arr, output.arr, definition.value_type, definition.op_id
    )
    if workspace is not None:
        workspace._record_native_reduce_plan(
            "cpu_native",
            "cpu_reduce_ndarray",
            values,
            output,
            definition.value_type,
            op,
            (
                values.arr,
                output.arr,
                definition.value_type,
                definition.op_id,
            ),
            definition.size,
            prog,
            definition=definition,
        )
        workspace._mark_native_reduce_backend_active("cpu_native", temp_bytes)
    return True


def _reduce_field_atomic(values, output, op, workspace):
    op_id = _SUPPORTED_REDUCE_OPS[op]
    if values.shape[0] >= _REDUCE_FIELD_PRIVATE_MIN_N:
        buffers = workspace._get_field_private_buffers(values.shape[0], values.dtype)
        partial = buffers["partial"]
        if values.dtype == i32:
            reduce_i32_field_private_count(
                values,
                partial,
                values.shape[0],
                buffers["chunk_size"],
                buffers["num_chunks"],
                op_id,
            )
            reduce_i32_field_private_reduce(
                partial, output, buffers["num_chunks"], op_id
            )
        else:
            reduce_f32_field_private_count(
                values,
                partial,
                values.shape[0],
                buffers["chunk_size"],
                buffers["num_chunks"],
                op_id,
            )
            reduce_f32_field_private_reduce(
                partial, output, buffers["num_chunks"], op_id
            )
        return
    if values.dtype == i32:
        reduce_i32_field(values, output, values.shape[0], op_id)
    else:
        reduce_f32_field(values, output, values.shape[0], op_id)


def experimental_reduce(values, output, *, op="sum", method="auto", workspace=None):
    """Reduce a 1D array into a scalar output.

    This experimental primitive currently supports ``sum``, ``min``, and
    ``max`` for u32/i32/f32/u64/i64/f64 ndarray values. CUDA uses the
    Driver-only Forge provider; ``cuda_cub`` is an explicit reference path.
    Vulkan ndarray input uses native
    compute shaders for supported device types. CPU ndarray input uses a host
    native path. Field/SNode fallback stays in Forge kernels and currently
    supports i32/f32.
    """

    _warn_cuda_toolkit_reference_method(method)
    ad_active = is_tape_active()
    method = native_autodiff_method(
        "reduce",
        method,
        op=op,
        native_supported=ad_active and _can_native_ad_reduce(values, output, op),
        tape_active=ad_active,
    )

    if workspace is not None and isinstance(workspace, ReduceWorkspace):
        if workspace._try_hot_reduce_replay(values, output, op, method):
            _record_native_reduce_ad(values, output, op)
            return workspace

    if _is_matrix_field(values) or _is_matrix_field(output):
        _check_matching_matrix_fields(
            "experimental_reduce()", values, output, require_same_shape=False
        )
        if not _is_1d(values):
            raise ValueError("experimental_reduce() expects 1D values.")
        if values.shape[0] <= 0:
            raise ValueError("experimental_reduce() expects at least one input item.")
        if _shape_tuple(output) != ():
            raise TypeError(
                "experimental_reduce() whole vector/matrix field output must "
                "have scalar field shape=()."
            )
        if workspace is None:
            workspace = _get_default_workspace(
                "reduce",
                (values, output),
                ("reduce", op, method, int(values.shape[0])),
                lambda: ReduceWorkspace(max_items=values.shape[0]),
            )
        workspace.check_shape(values.shape[0])
        if _try_native_dense_matrix_field_reduce(values, output, op, method, workspace):
            _record_native_reduce_ad(values, output, op)
            return workspace
        if workspace._try_native_reduce_plan_group(values, output, op, method):
            return workspace
        backend = workspace._native_reduce_backend_for_method(method)
        component_plans = []
        component_pairs = tuple(
            zip(_matrix_field_components(values), _matrix_field_components(output))
        )
        for values_component, output_component in component_pairs:
            experimental_reduce(
                values_component,
                output_component,
                op=op,
                method=method,
                workspace=workspace,
            )
            plan = workspace._native_reduce_plan
            if (
                backend is not None
                and plan is not None
                and _native_plan_request_matches(
                    plan, backend, (values_component, output_component), (op,)
                )
            ):
                component_plans.append(plan)
        if len(component_plans) == len(component_pairs):
            workspace._record_native_reduce_plan_group(
                values, output, op, method, component_plans
            )
        return workspace

    if _is_struct_tensor_member_view(values) or _is_struct_tensor_member_view(output):
        _check_matching_struct_tensor_member_views(
            "experimental_reduce()", values, output
        )
        if values.shape[0] <= 0:
            raise ValueError("experimental_reduce() expects at least one input item.")
        if output.shape[0] < 1:
            raise ValueError("experimental_reduce() ndarray output must be shape >= 1.")
        if workspace is None:
            workspace = _get_default_workspace(
                "reduce",
                (values, output),
                ("reduce", op, method, int(values.shape[0])),
                lambda: ReduceWorkspace(max_items=values.shape[0]),
            )
        workspace.check_shape(values.shape[0])
        if workspace._try_native_reduce_plan_group(values, output, op, method):
            return workspace
        backend = workspace._native_reduce_backend_for_method(method)
        component_plans = []
        component_pairs = tuple(
            zip(
                _struct_tensor_member_components(values),
                _struct_tensor_member_components(output),
            )
        )
        for values_component, output_component in component_pairs:
            experimental_reduce(
                values_component,
                output_component,
                op=op,
                method=method,
                workspace=workspace,
            )
            plan = workspace._native_reduce_plan
            if (
                backend is not None
                and plan is not None
                and _native_plan_request_matches(
                    plan, backend, (values_component, output_component), (op,)
                )
            ):
                component_plans.append(plan)
        if len(component_plans) == len(component_pairs):
            workspace._record_native_reduce_plan_group(
                values, output, op, method, component_plans
            )
        return workspace

    if workspace is not None and isinstance(workspace, ReduceWorkspace):
        if workspace._try_native_reduce_plan(values, output, op, method):
            _record_native_reduce_ad(values, output, op)
            return workspace

    _check_reduce_request(values, output, op, method, workspace)
    if workspace is None:
        workspace = _get_default_workspace(
            "reduce",
            (values, output),
            ("reduce", op, method, int(values.shape[0])),
            lambda: ReduceWorkspace(max_items=values.shape[0]),
        )
    workspace.check_shape(values.shape[0])
    if _default_workspace_replay_enabled(
        workspace, "reduce"
    ) and workspace._try_native_reduce_plan(values, output, op, method):
        _record_native_reduce_ad(values, output, op)
        return workspace
    if method in ("auto", "cuda_device") and _try_cuda_device_reduce(
        values, output, op, workspace
    ):
        _record_native_reduce_ad(values, output, op)
        return
    if method == "cuda_device":
        raise RuntimeError(
            "method='cuda_device' requires CUDA ndarray or dense field inputs "
            "and the Driver-only reduce provider."
        )
    if method == "cuda_cub" and _try_cuda_cub_reduce(values, output, op, workspace):
        _record_native_reduce_ad(values, output, op)
        return
    if method == "cuda_cub":
        raise RuntimeError(
            "method='cuda_cub' requires CUDA ndarray inputs and available CUB DeviceReduce."
        )
    if method in ("auto", "vulkan_native") and _try_vulkan_reduce(
        values, output, op, workspace
    ):
        _record_native_reduce_ad(values, output, op)
        return
    if method == "vulkan_native":
        raise RuntimeError(
            "method='vulkan_native' requires Vulkan ndarray inputs and "
            "available native reduce shaders."
        )
    if method in ("auto", "cpu_native") and _try_cpu_reduce(
        values, output, op, workspace
    ):
        _record_native_reduce_ad(values, output, op)
        return
    if method == "cpu_native":
        raise RuntimeError(
            "method='cpu_native' requires CPU ndarray or dense field inputs "
            "and available native reduce."
        )
    if isinstance(values, Ndarray) or _is_struct_scalar_member_view(values):
        raise RuntimeError(
            "experimental_reduce() ndarray input is currently supported only "
            "by native CPU/CUDA/Vulkan reduce fast paths. Use a field input "
            "or an available native backend."
        )
    if values.dtype not in _REDUCE_FIELD_DTYPES:
        raise RuntimeError(
            "experimental_reduce() dense field values with this dtype require "
            "an available native CPU/CUDA/Vulkan reduce fast path."
        )
    if _should_record_legacy_helper_fallback(method):
        _record_legacy_helper_fallback("experimental_reduce()", method, "field_atomic")
    _reduce_field_atomic(values, output, op, workspace)


def _check_histogram_request(values, bins, method, workspace):
    if method not in _SUPPORTED_HISTOGRAM_METHODS:
        raise NotImplementedError(f"histogram method '{method}' is not implemented.")
    if _is_struct_tensor_member_view(values) or _is_struct_tensor_member_view(bins):
        raise NotImplementedError(
            "experimental_histogram() whole vector/matrix StructNdarray member "
            "views are not supported because histogram values and bins are "
            "scalar quantities."
        )
    if not (_is_1d(values) and _is_1d(bins)):
        raise ValueError("experimental_histogram() expects 1D values and bins.")
    _check_no_struct_numeric_payload("experimental_histogram()", values, bins)
    values_view = _primitive_view(values)
    bins_view = _primitive_view(bins)
    dense_field_native_mode = (
        values_view is not None
        and bins_view is not None
        and values_view.is_dense_field
        and bins_view.is_dense_field
    )
    struct_member_mode = _is_struct_scalar_member_view(values) or _is_struct_scalar_member_view(bins)
    ndarray_mode = (
        isinstance(values, Ndarray)
        or isinstance(bins, Ndarray)
        or struct_member_mode
    )
    if ndarray_mode or dense_field_native_mode:
        if (
            values.dtype not in _HISTOGRAM_VALUE_DTYPES
            or bins.dtype not in _HISTOGRAM_BIN_DTYPES
        ):
            raise TypeError(
                "experimental_histogram() native mode expects ti.i32/ti.u32 "
                "values and ti.i32/ti.i64 bins."
            )
    elif values.dtype != i32 or bins.dtype != i32:
        raise TypeError(
            "experimental_histogram() field mode currently expects ti.i32 "
            "values and bins."
        )
    if bins.shape[0] <= 0:
        raise ValueError("experimental_histogram() expects at least one bin.")
    if ndarray_mode:
        if not (isinstance(values, Ndarray) and isinstance(bins, Ndarray)):
            if not (
                (isinstance(values, Ndarray) or _is_struct_scalar_member_view(values))
                and (isinstance(bins, Ndarray) or _is_struct_scalar_member_view(bins))
            ):
                raise TypeError(
                    "experimental_histogram() ndarray mode requires values and "
                    "bins to be ti.ndarray or StructNdarray scalar member views."
                )
    if workspace is not None and not isinstance(workspace, HistogramWorkspace):
        raise TypeError("workspace must be a HistogramWorkspace instance or None.")


def _histogram_value_type(dtype):
    if dtype in _HISTOGRAM_VALUE_TYPE:
        return _HISTOGRAM_VALUE_TYPE[dtype]
    raise TypeError("unsupported histogram value dtype")


def _histogram_bin_type(dtype):
    if dtype in _HISTOGRAM_BIN_TYPE:
        return _HISTOGRAM_BIN_TYPE[dtype]
    raise TypeError("unsupported histogram bin dtype")


def _histogram_replay_signature(values, bins):
    value_type = _raw_payload_value_type_or_none(values, _HISTOGRAM_VALUE_TYPE)
    bin_type = _raw_payload_value_type_or_none(bins, _HISTOGRAM_BIN_TYPE)
    n = _shape0_or_none(values)
    num_bins = _shape0_or_none(bins)
    if value_type is None or bin_type is None or n is None or num_bins is None:
        return None
    return value_type, bin_type, n, num_bins


def _dense_histogram_fields_are_contiguous(values_view, bins_view):
    return (
        values_view is not None
        and bins_view is not None
        and values_view.is_dense_field
        and bins_view.is_dense_field
        and values_view.stride == _dtype_nbytes(values_view.dtype)
        and bins_view.stride == _dtype_nbytes(bins_view.dtype)
    )

def _try_cuda_histogram_provider(values, bins, workspace, backend):
    if current_cfg().arch != cuda:
        return False
    if backend not in ("cuda_device", "cuda_cub"):
        raise ValueError(f"unsupported CUDA histogram provider: {backend}")
    prefix = "cuda_device" if backend == "cuda_device" else "cuda_cub"
    values_view = _primitive_view(values)
    bins_view = _primitive_view(bins)
    dense_field_mode = (
        values_view is not None
        and bins_view is not None
        and values_view.is_dense_field
        and bins_view.is_dense_field
    )
    if not (
        (isinstance(values, Ndarray) and isinstance(bins, Ndarray)) or dense_field_mode
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, f"{prefix}_histogram_available"):
        return False
    value_type = _histogram_value_type(values.dtype)
    bin_type = _histogram_bin_type(bins.dtype)
    if workspace is not None and workspace._try_native_histogram_plan(
        values, bins, backend, value_type, bin_type
    ):
        return True
    definition = HistogramDefinition(values.shape[0], bins.shape[0], values.dtype, bins.dtype)
    value_type, bin_type = definition.value_type, definition.bin_type
    if dense_field_mode:
        if backend == "cuda_cub" and not _dense_histogram_fields_are_contiguous(
            values_view, bins_view
        ):
            return False
        method_name = f"{prefix}_histogram_dense_field"
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        call_args = (
            values_view.snode,
            bins_view.snode,
            value_type,
            bin_type,
            definition.size,
            definition.num_bins,
        )
        temp_bytes = method(*call_args)
    elif _prog_has(prog, f"{prefix}_histogram_ndarray"):
        method_name = f"{prefix}_histogram_ndarray"
        call_args = (values.arr, bins.arr, value_type, bin_type)
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif backend == "cuda_cub" and value_type == 0 and bin_type == 0:
        method_name = "cuda_cub_histogram_i32_ndarray"
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        call_args = (values.arr, bins.arr)
        temp_bytes = method(*call_args)
    else:
        return False
    if workspace is not None:
        workspace._mark_native_histogram_backend_active(backend, temp_bytes)
        workspace._record_native_histogram_plan(
            backend,
            method_name,
            values,
            bins,
            value_type,
            bin_type,
            call_args,
            values.shape[0],
            prog,
            definition,
        )
    return True


def _try_cuda_device_histogram(values, bins, workspace):
    return _try_cuda_histogram_provider(values, bins, workspace, "cuda_device")


def _try_cuda_cub_histogram(values, bins, workspace):
    return _try_cuda_histogram_provider(values, bins, workspace, "cuda_cub")


def _try_vulkan_histogram(values, bins, workspace):
    if current_cfg().arch != vulkan:
        return False
    values_view = _primitive_view(values)
    bins_view = _primitive_view(bins)
    dense_field_mode = (
        values_view is not None
        and bins_view is not None
        and values_view.is_dense_field
        and bins_view.is_dense_field
    )
    if not (
        (isinstance(values, Ndarray) and isinstance(bins, Ndarray))
        or dense_field_mode
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "vulkan_histogram_available"):
        return False
    value_type = _histogram_value_type(values.dtype)
    bin_type = _histogram_bin_type(bins.dtype)
    if not _prog_value_available(
        prog, "vulkan_histogram_value_type_available", value_type, bin_type
    ):
        return False
    if workspace is not None and workspace._try_native_histogram_plan(
        values, bins, "vulkan_two_level", value_type, bin_type
    ):
        return True
    definition = HistogramDefinition(values.shape[0], bins.shape[0], values.dtype, bins.dtype)
    value_type, bin_type = definition.value_type, definition.bin_type
    if dense_field_mode:
        if not _dense_histogram_fields_are_contiguous(values_view, bins_view):
            return False
        method_name = "vulkan_histogram_dense_field"
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        call_args = (
            values_view.snode,
            bins_view.snode,
            value_type,
            bin_type,
            definition.size,
            definition.num_bins,
        )
        temp_bytes = method(*call_args)
    elif _prog_has(prog, "vulkan_histogram_ndarray"):
        method_name = "vulkan_histogram_ndarray"
        call_args = (values.arr, bins.arr, value_type, bin_type)
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif value_type == 0 and bin_type == 0:
        method_name = "vulkan_histogram_i32_ndarray"
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        call_args = (values.arr, bins.arr)
        temp_bytes = method(*call_args)
    else:
        return False
    if workspace is not None:
        workspace._mark_native_histogram_backend_active("vulkan_native", temp_bytes)
        workspace._record_native_histogram_plan(
            "vulkan_native",
            method_name,
            values,
            bins,
            value_type,
            bin_type,
            call_args,
            values.shape[0],
            prog,
            definition,
        )
    return True


def _try_cpu_native_histogram(values, bins, workspace):
    if current_cfg().arch not in [x64, arm64]:
        return False
    values_view = _primitive_view(values)
    bins_view = _primitive_view(bins)
    dense_field_mode = (
        values_view is not None
        and bins_view is not None
        and values_view.is_dense_field
        and bins_view.is_dense_field
    )
    if not (
        (isinstance(values, Ndarray) and isinstance(bins, Ndarray))
        or dense_field_mode
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cpu_histogram_available"):
        return False
    value_type = _histogram_value_type(values.dtype)
    bin_type = _histogram_bin_type(bins.dtype)
    if workspace is not None and workspace._try_native_histogram_plan(
        values, bins, "cpu_two_level", value_type, bin_type
    ):
        return True
    definition = HistogramDefinition(values.shape[0], bins.shape[0], values.dtype, bins.dtype)
    value_type, bin_type = definition.value_type, definition.bin_type
    if dense_field_mode:
        method_name = "cpu_histogram_dense_field"
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        call_args = (
            values_view.snode,
            bins_view.snode,
            value_type,
            bin_type,
            definition.size,
            definition.num_bins,
        )
        temp_bytes = method(*call_args)
    elif _prog_has(prog, "cpu_histogram_ndarray"):
        method_name = "cpu_histogram_ndarray"
        call_args = (values.arr, bins.arr, value_type, bin_type)
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif value_type == 0 and bin_type == 0:
        method_name = "cpu_histogram_i32_ndarray"
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        call_args = (values.arr, bins.arr)
        temp_bytes = method(*call_args)
    else:
        return False
    if workspace is not None:
        workspace._mark_native_histogram_backend_active("cpu_native", temp_bytes)
        workspace._record_native_histogram_plan(
            "cpu_native",
            method_name,
            values,
            bins,
            value_type,
            bin_type,
            call_args,
            values.shape[0],
            prog,
            definition,
        )
    return True


def _histogram_should_use_private(n, num_bins):
    return (
        n >= _HISTOGRAM_FIELD_PRIVATE_MIN_N
        and num_bins <= _HISTOGRAM_FIELD_PRIVATE_MAX_BINS
    )


def _histogram_field_direct(values, bins, n, num_bins):
    histogram_i32_field_direct(values, bins, n, num_bins)


def _histogram_field_private(values, bins, workspace, n, num_bins):
    buffers = workspace._get_field_private_buffers(n, num_bins)
    histogram_i32_field_private_count(
        values,
        buffers["partial"],
        n,
        num_bins,
        buffers["chunk_size"],
        buffers["num_chunks"],
    )
    histogram_i32_field_private_reduce(
        buffers["partial"], bins, num_bins, buffers["num_chunks"]
    )


def _histogram_field_atomic(values, bins, workspace, method):
    if isinstance(values, Ndarray) or isinstance(bins, Ndarray):
        raise NotImplementedError(
            f"method='{method}' supports only ti.field values and bins."
        )
    n = values.shape[0]
    num_bins = bins.shape[0]
    if workspace is not None:
        workspace.check_shape(n, num_bins)
    if method == "field_private" or (
        method in ("auto", "field_atomic")
        and _histogram_should_use_private(n, num_bins)
    ):
        _histogram_field_private(values, bins, workspace, n, num_bins)
    else:
        _histogram_field_direct(values, bins, n, num_bins)
    return workspace


def _stage_histogram_member_view(arr, workspace, role, dtype, n, method, plans):
    if not _is_struct_scalar_member_view(arr):
        return arr
    staged = workspace._get_staged_member_buffer(role, dtype, n)
    transform_workspace = workspace._get_staged_member_transform_workspace()
    experimental_transform(
        arr,
        staged,
        scale=1,
        bias=0,
        method=_native_copy_method_for_current_arch(method),
        workspace=transform_workspace,
    )
    plan = transform_workspace._native_transform_plan
    workspace._record_staged_child_workspace(transform_workspace)
    if plan is None:
        return None
    plans.append(plan)
    return staged


def _try_staged_histogram(values, bins, method, workspace, aggregation_backend):
    if aggregation_backend not in (
        "cuda_native",
        "cuda_two_level",
        "vulkan_native",
        "vulkan_two_level",
        "cpu_native",
        "cpu_two_level",
    ):
        return False
    if not (
        _is_struct_scalar_member_view(values) or _is_struct_scalar_member_view(bins)
    ):
        return False
    value_type = _histogram_value_type(values.dtype)
    bin_type = _histogram_bin_type(bins.dtype)
    n = values.shape[0]
    num_bins = bins.shape[0]
    if workspace._try_staged_histogram_plan_group(
        values, bins, method, value_type, bin_type, n, num_bins
    ):
        return True
    plans = []
    staged_values = _stage_histogram_member_view(
        values, workspace, "values", values.dtype, n, method, plans
    )
    if staged_values is None:
        return False
    bins_is_member = _is_struct_scalar_member_view(bins)
    staged_bins = bins
    if bins_is_member:
        staged_bins = workspace._get_staged_member_buffer("bins", bins.dtype, num_bins)
    if aggregation_backend in ("cuda_native", "cuda_two_level"):
        if method in ("auto", "cuda_device"):
            ok = _try_cuda_device_histogram(staged_values, staged_bins, workspace)
        else:
            ok = _try_cuda_cub_histogram(staged_values, staged_bins, workspace)
    elif aggregation_backend in ("vulkan_native", "vulkan_two_level"):
        ok = _try_vulkan_histogram(staged_values, staged_bins, workspace)
    elif aggregation_backend in ("cpu_native", "cpu_two_level"):
        ok = _try_cpu_native_histogram(staged_values, staged_bins, workspace)
    else:
        ok = False
    if not ok:
        return False
    histogram_plan = workspace._native_histogram_plan
    if histogram_plan is not None:
        plans.append(histogram_plan)
    if bins_is_member:
        transform_workspace = workspace._get_staged_member_transform_workspace()
        experimental_transform(
            staged_bins,
            bins,
            scale=1,
            bias=0,
            method=_native_copy_method_for_current_arch(method),
            workspace=transform_workspace,
        )
        bins_plan = transform_workspace._native_transform_plan
        workspace._record_staged_child_workspace(transform_workspace)
        if bins_plan is None:
            return False
        plans.append(bins_plan)
    workspace._record_staged_histogram_plan_group(
        values, bins, method, value_type, bin_type, n, num_bins, tuple(plans)
    )
    return True


def experimental_histogram(values, bins, *, method="auto", workspace=None):
    """Count bin ids in ``values`` into integer ``bins``.

    ``values[i]`` is interpreted as a bin id. Native ndarray paths support
    i32/u32 values and i32/i64 bins. Vulkan native supports i64 bins when the
    device exposes shader int64 and buffer int64 atomics. Values outside
    ``[0, bins.shape[0])`` are ignored. Field fallback currently supports i32
    values and bins.
    """

    _warn_cuda_toolkit_reference_method(method)
    reject_unsupported_automatic_ad("histogram")
    if workspace is not None and isinstance(workspace, HistogramWorkspace):
        if workspace._try_hot_staged_histogram_plan_group(values, bins, method):
            return
        if workspace._try_hot_native_histogram_plan(values, bins, method):
            return
        signature = _histogram_replay_signature(values, bins)
        if signature is not None:
            value_type, bin_type, n, num_bins = signature
            if workspace._try_staged_histogram_plan_group(
                values,
                bins,
                method,
                value_type,
                bin_type,
                n,
                num_bins,
            ):
                return
            if workspace._try_native_histogram_plan(
                values, bins, method, value_type, bin_type
            ):
                return

    _check_histogram_request(values, bins, method, workspace)
    if workspace is None:
        workspace = _get_default_workspace(
            "histogram",
            (values, bins),
            ("histogram", method, int(values.shape[0]), int(bins.shape[0])),
            lambda: HistogramWorkspace(
                max_items=values.shape[0], max_bins=bins.shape[0]
            ),
        )
    workspace.check_shape(values.shape[0], bins.shape[0])
    aggregation_backend = _aggregation_backend_for_method(
        method,
        cuda_native=("cuda_device", "cuda_cub"),
        cuda_two_level=("cuda_two_level",),
        vulkan_native=("vulkan_native",),
        vulkan_two_level=("vulkan_two_level",),
        cpu_native=("cpu_native",),
        cpu_two_level=("cpu_two_level",),
    )
    signature = _histogram_replay_signature(values, bins)
    if _workspace_uses_default_cache(workspace) and signature is not None:
        value_type, bin_type, n, num_bins = signature
        if workspace._try_staged_histogram_plan_group(
            values, bins, method, value_type, bin_type, n, num_bins
        ):
            return
        if workspace._try_native_histogram_plan(
            values, bins, method, value_type, bin_type
        ):
            return
    if _try_staged_histogram(values, bins, method, workspace, aggregation_backend):
        return
    if aggregation_backend in ("cuda_native", "cuda_two_level"):
        if method in ("auto", "cuda_device") and _try_cuda_device_histogram(
            values, bins, workspace
        ):
            return
        if method in ("cuda_cub", "cuda_two_level") and _try_cuda_cub_histogram(
            values, bins, workspace
        ):
            return
    if method == "cuda_device":
        raise RuntimeError(
            "method='cuda_device' requires CUDA ndarray or dense field inputs "
            "and the Driver-only histogram provider."
        )
    if method in ("cuda_cub", "cuda_two_level"):
        raise RuntimeError(
            f"method='{method}' requires CUDA ndarray or contiguous dense field "
            "inputs and available CUB DeviceHistogram."
        )
    if aggregation_backend in (
        "vulkan_native",
        "vulkan_two_level",
    ) and _try_vulkan_histogram(values, bins, workspace):
        return
    if method in ("vulkan_native", "vulkan_two_level"):
        raise RuntimeError(
            f"method='{method}' requires Vulkan ndarray or contiguous dense "
            "field inputs and available native histogram."
        )
    if aggregation_backend in (
        "cpu_native",
        "cpu_two_level",
    ) and _try_cpu_native_histogram(values, bins, workspace):
        return
    if method in ("cpu_native", "cpu_two_level"):
        raise RuntimeError(
            f"method='{method}' requires CPU ndarray or dense field inputs and "
            "available native histogram."
        )
    if isinstance(values, Ndarray) or isinstance(bins, Ndarray):
        if method in ("field_atomic", "field_direct", "field_private"):
            if _should_record_legacy_helper_fallback(method):
                _record_legacy_helper_fallback(
                    "experimental_histogram()", method, method
                )
            _histogram_field_atomic(values, bins, workspace, method)
            return
        raise RuntimeError(
            "experimental_histogram() could not find an available ndarray "
            "backend for the requested value/bin dtypes."
        )
    if method == "two_level":
        if _should_record_legacy_helper_fallback(method):
            _record_legacy_helper_fallback(
                "experimental_histogram()", method, "field_private"
            )
        _histogram_field_atomic(values, bins, workspace, "field_private")
        return
    if _should_record_legacy_helper_fallback(method):
        _record_legacy_helper_fallback(
            "experimental_histogram()", method, "field_atomic"
        )
    _histogram_field_atomic(values, bins, workspace, method)


def _transform_value_type(dtype):
    if dtype in _REDUCE_VALUE_TYPE:
        return _REDUCE_VALUE_TYPE[dtype]
    raise TypeError(
        "experimental_transform() currently supports ti.u32, ti.i32, ti.f32, "
        "ti.u64, ti.i64, and ti.f64 ndarray values."
    )


def _check_transform_request(src, dst, method, workspace):
    if method not in _SUPPORTED_TRANSFORM_METHODS:
        raise NotImplementedError(f"transform method '{method}' is not implemented.")
    src_shape = _shape_tuple(src)
    dst_shape = _shape_tuple(dst)
    if src_shape is None or dst_shape is None or len(src_shape) == 0:
        raise ValueError(
            "experimental_transform() expects shaped source and destination."
        )
    if src_shape != dst_shape:
        raise ValueError(
            "experimental_transform() source and destination shapes differ."
        )
    _check_no_struct_numeric_payload("experimental_transform()", src, dst)
    if src.dtype != dst.dtype:
        raise TypeError("experimental_transform() source and destination dtype must match.")
    if isinstance(src, Ndarray) and isinstance(dst, Ndarray):
        _check_ndarray_payload_compatible(src, dst, "experimental_transform()")
    src_is_view = _is_struct_scalar_member_view(src)
    dst_is_view = _is_struct_scalar_member_view(dst)
    src_view = _primitive_view(src, allow_dense_nd=True)
    dst_view = _primitive_view(dst, allow_dense_nd=True)
    dense_native_view = (
        src_view is not None
        and dst_view is not None
        and src_view.is_dense_field
        and dst_view.is_dense_field
        and method in ("auto", "cuda_device", "vulkan_native", "cpu_native")
    )
    if (
        isinstance(src, Ndarray)
        or src_is_view
        or isinstance(dst, Ndarray)
        or dst_is_view
        or dense_native_view
    ):
        if not dense_native_view and not (
            (isinstance(src, Ndarray) or src_is_view)
            and (isinstance(dst, Ndarray) or dst_is_view)
            and not _is_opaque_raw_payload(src)
            and not _is_opaque_raw_payload(dst)
        ):
            raise TypeError(
                "experimental_transform() ndarray mode requires a ti.ndarray "
                "or StructNdarray scalar member view source and destination."
            )
        if src.dtype not in (u32, i32, f32, u64, i64, f64):
            raise TypeError(
                "experimental_transform() ndarray mode currently supports "
                "ti.u32, ti.i32, ti.f32, ti.u64, ti.i64, and ti.f64."
            )
    elif src.dtype not in (i32, f32):
        raise TypeError(
            "experimental_transform() field mode currently supports ti.i32 and "
            "ti.f32. Use ndarray native mode for wider scalar values."
        )
    if workspace is not None and not isinstance(workspace, TransformWorkspace):
        raise TypeError("workspace must be a TransformWorkspace instance or None.")


def _try_cuda_device_transform(src, dst, value_type, scale, bias, workspace):
    if current_cfg().arch != cuda:
        return False
    definition = TransformDefinition(_shape_numel(src), src.dtype, scale, bias)
    value_type, scale, bias = definition.value_type, definition.scale, definition.bias
    src_view = _primitive_view(src, allow_dense_nd=True)
    dst_view = _primitive_view(dst, allow_dense_nd=True)
    if (
        src_view is not None
        and dst_view is not None
        and src_view.is_dense_field
        and dst_view.is_dense_field
    ):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        impl.get_runtime().materialize()
        prog = impl.get_runtime().prog
        if not _prog_available(prog, "cuda_device_transform_available"):
            return False
        method = _prog_method(prog, "cuda_device_transform_affine_dense_field")
        if method is None:
            return False
        temp_bytes = method(
            src_view.snode,
            dst_view.snode,
            value_type,
            src_view.num_elements,
            scale,
            bias,
        )
        if workspace is not None:
            workspace._record_native_transform_plan(
                "cuda_device",
                "cuda_device_transform_affine_dense_field",
                src,
                dst,
                value_type,
                scale,
                bias,
                (
                    src_view.snode,
                    dst_view.snode,
                    value_type,
                    src_view.num_elements,
                    scale,
                    bias,
                ),
                src_view.num_elements,
                prog,
                definition=definition,
            )
            workspace._mark_native_transform_backend_active("cuda_device", temp_bytes)
        return True
    src_is_member = _is_struct_scalar_member_view(src)
    dst_is_member = _is_struct_scalar_member_view(dst)
    if not (
        (isinstance(src, Ndarray) or src_is_member)
        and (isinstance(dst, Ndarray) or dst_is_member)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if src_is_member or dst_is_member:
        method = _prog_method(prog, "cuda_device_transform_affine_strided_ndarray")
        if method is None:
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        temp_bytes = method(
            src_arr,
            dst_arr,
            value_type,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
            scale,
            bias,
        )
        if workspace is not None:
            workspace._record_native_transform_plan(
                "cuda_device",
                "cuda_device_transform_affine_strided_ndarray",
                src,
                dst,
                value_type,
                scale,
                bias,
                (
                    src_arr,
                    dst_arr,
                    value_type,
                    src_offset,
                    src_stride,
                    dst_offset,
                    dst_stride,
                    scale,
                    bias,
                ),
                _shape_numel(src),
                prog,
                definition=definition,
            )
            workspace._mark_native_transform_backend_active("cuda_device", temp_bytes)
        return True
    if not _prog_available(prog, "cuda_device_transform_available"):
        return False
    method = _prog_method(prog, "cuda_device_transform_affine_ndarray")
    if method is None:
        return False
    temp_bytes = method(
        src.arr, dst.arr, value_type, scale, bias
    )
    if workspace is not None:
        workspace._record_native_transform_plan(
            "cuda_device",
            "cuda_device_transform_affine_ndarray",
            src,
            dst,
            value_type,
            scale,
            bias,
            (src.arr, dst.arr, value_type, scale, bias),
            _shape_numel(src),
            prog,
            definition=definition,
        )
        workspace._mark_native_transform_backend_active("cuda_device", temp_bytes)
    return True


def _try_vulkan_transform(src, dst, value_type, scale, bias, workspace):
    if current_cfg().arch != vulkan:
        return False
    definition = TransformDefinition(_shape_numel(src), src.dtype, scale, bias)
    value_type, scale, bias = definition.value_type, definition.scale, definition.bias
    src_view = _primitive_view(src, allow_dense_nd=True)
    dst_view = _primitive_view(dst, allow_dense_nd=True)
    if (
        src_view is not None
        and dst_view is not None
        and src_view.is_dense_field
        and dst_view.is_dense_field
    ):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        impl.get_runtime().materialize()
        prog = impl.get_runtime().prog
        if not _prog_available(prog, "vulkan_transform_available"):
            return False
        if not _prog_value_available(
            prog, "vulkan_transform_value_type_available", value_type
        ):
            return False
        method_name = (
            "vulkan_transform_affine_dense_field_trusted"
            if _prog_has(prog, "vulkan_transform_affine_dense_field_trusted")
            else "vulkan_transform_affine_dense_field"
        )
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        temp_bytes = method(
            src_view.snode,
            dst_view.snode,
            value_type,
            src_view.num_elements,
            scale,
            bias,
        )
        if workspace is not None:
            workspace._record_native_transform_plan(
                "vulkan_native",
                method_name,
                src,
                dst,
                value_type,
                scale,
                bias,
                (
                    src_view.snode,
                    dst_view.snode,
                    value_type,
                    src_view.num_elements,
                    scale,
                    bias,
                ),
                src_view.num_elements,
                prog,
                definition=definition,
            )
            workspace._mark_native_transform_backend_active(
                "vulkan_native", temp_bytes
            )
        return True
    src_is_member = _is_struct_scalar_member_view(src)
    dst_is_member = _is_struct_scalar_member_view(dst)
    if not (
        (isinstance(src, Ndarray) or src_is_member)
        and (isinstance(dst, Ndarray) or dst_is_member)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "vulkan_transform_available"):
        return False
    if not _prog_value_available(
        prog, "vulkan_transform_value_type_available", value_type
    ):
        return False
    if src_is_member or dst_is_member:
        method_name = (
            "vulkan_transform_affine_strided_ndarray_trusted"
            if _prog_has(prog, "vulkan_transform_affine_strided_ndarray_trusted")
            else "vulkan_transform_affine_strided_ndarray"
        )
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        call_args = (
            src_arr,
            dst_arr,
            value_type,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
            scale,
            bias,
        )
        temp_bytes = method(*call_args)
    else:
        method_name = (
            "vulkan_transform_affine_ndarray_trusted"
            if _prog_has(prog, "vulkan_transform_affine_ndarray_trusted")
            else "vulkan_transform_affine_ndarray"
        )
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        call_args = (src.arr, dst.arr, value_type, scale, bias)
        temp_bytes = method(*call_args)
    if workspace is not None:
        workspace._record_native_transform_plan(
            "vulkan_native",
            method_name,
            src,
            dst,
            value_type,
            scale,
            bias,
            call_args,
            _shape_numel(src),
            prog,
            definition=definition,
        )
        workspace._mark_native_transform_backend_active("vulkan_native", temp_bytes)
    return True


def _try_cpu_transform(src, dst, value_type, scale, bias, workspace):
    if current_cfg().arch not in [x64, arm64]:
        return False
    definition = TransformDefinition(_shape_numel(src), src.dtype, scale, bias)
    value_type, scale, bias = definition.value_type, definition.scale, definition.bias
    src_view = _primitive_view(src, allow_dense_nd=True)
    dst_view = _primitive_view(dst, allow_dense_nd=True)
    if (
        src_view is not None
        and dst_view is not None
        and src_view.is_dense_field
        and dst_view.is_dense_field
    ):
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        impl.get_runtime().materialize()
        prog = impl.get_runtime().prog
        method = _prog_method(prog, "cpu_transform_affine_dense_field")
        if method is None or not _prog_available(prog, "cpu_transform_available"):
            return False
        temp_bytes = method(
            src_view.snode,
            dst_view.snode,
            value_type,
            src_view.num_elements,
            scale,
            bias,
        )
        if workspace is not None:
            workspace._record_native_transform_plan(
                "cpu_native",
                "cpu_transform_affine_dense_field",
                src,
                dst,
                value_type,
                scale,
                bias,
                (
                    src_view.snode,
                    dst_view.snode,
                    value_type,
                    src_view.num_elements,
                    scale,
                    bias,
                ),
                src_view.num_elements,
                prog,
                definition=definition,
            )
            workspace._mark_native_transform_backend_active("cpu_native", temp_bytes)
        return True
    src_is_member = _is_struct_scalar_member_view(src)
    dst_is_member = _is_struct_scalar_member_view(dst)
    if not (
        (isinstance(src, Ndarray) or src_is_member)
        and (isinstance(dst, Ndarray) or dst_is_member)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cpu_transform_available"):
        return False
    if src_is_member or dst_is_member:
        method = _prog_method(prog, "cpu_transform_affine_strided_ndarray")
        if method is None:
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        temp_bytes = method(
            src_arr,
            dst_arr,
            value_type,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
            scale,
            bias,
        )
        if workspace is not None:
            workspace._record_native_transform_plan(
                "cpu_native",
                "cpu_transform_affine_strided_ndarray",
                src,
                dst,
                value_type,
                scale,
                bias,
                (
                    src_arr,
                    dst_arr,
                    value_type,
                    src_offset,
                    src_stride,
                    dst_offset,
                    dst_stride,
                    scale,
                    bias,
                ),
                _shape_numel(src),
                prog,
                definition=definition,
            )
            workspace._mark_native_transform_backend_active("cpu_native", temp_bytes)
        return True
    method = _prog_method(prog, "cpu_transform_affine_ndarray")
    if method is None:
        return False
    temp_bytes = method(src.arr, dst.arr, value_type, scale, bias)
    if workspace is not None:
        workspace._record_native_transform_plan(
            "cpu_native",
            "cpu_transform_affine_ndarray",
            src,
            dst,
            value_type,
            scale,
            bias,
            (src.arr, dst.arr, value_type, scale, bias),
            _shape_numel(src),
            prog,
            definition=definition,
        )
        workspace._mark_native_transform_backend_active("cpu_native", temp_bytes)
    return True


def _try_native_dense_matrix_field_transform(
    src, dst, method, value_type, scale, bias, workspace
):
    if not (_is_matrix_field(src) and _is_matrix_field(dst)):
        return False
    src_plan_fn = getattr(src, "_native_dense_packed_plan", None)
    dst_plan_fn = getattr(dst, "_native_dense_packed_plan", None)
    if src_plan_fn is None or dst_plan_fn is None:
        return False
    src_plan = src_plan_fn()
    dst_plan = dst_plan_fn()
    if src_plan is None or dst_plan is None:
        return False
    if src_plan[1] != dst_plan[1] or src_plan[2] != dst_plan[2] or src_plan[3] != dst_plan[3]:
        return False
    if src_plan[1] != value_type:
        return False
    definition = TransformDefinition(_shape_numel(src), src.dtype, scale, bias)
    value_type, scale, bias = definition.value_type, definition.scale, definition.bias
    arch = current_cfg().arch
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if arch == cuda and method in ("auto", "cuda_device"):
        backend = "cuda_device"
        if not _prog_available(prog, "cuda_device_transform_available"):
            return False
    elif arch == vulkan and method in ("auto", "vulkan_native"):
        backend = "vulkan_native"
        if not _prog_available(prog, "vulkan_transform_available"):
            return False
        if not _prog_value_available(
            prog, "vulkan_transform_value_type_available", value_type
        ):
            return False
    elif arch in (x64, arm64) and method in ("auto", "cpu_native"):
        backend = "cpu_native"
        if not _prog_available(prog, "cpu_transform_available"):
            return False
    else:
        return False
    method_name = "transform_affine_dense_field_packed"
    method_obj = _prog_method(prog, method_name)
    if method_obj is None:
        return False
    call_args = (
        src_plan[0].snode.ptr,
        dst_plan[0].snode.ptr,
        value_type,
        src_plan[2],
        src_plan[3],
        scale,
        bias,
    )
    try:
        temp_bytes = method_obj(*call_args)
    except RuntimeError as exc:
        message = str(exc)
        if "packed dense field" not in message and "Native dense field path" not in message:
            raise
        return False
    if workspace is not None:
        workspace._record_native_transform_plan(
            backend,
            method_name,
            src,
            dst,
            value_type,
            scale,
            bias,
            call_args,
            src_plan[2],
            prog,
            definition=definition,
        )
        workspace._mark_native_transform_backend_active(backend, temp_bytes)
    return True


def _try_native_packed_tensor_transform(src, dst, method, value_type, scale, bias, workspace):
    def payload(array):
        if isinstance(array, (VectorNdarray, MatrixNdarray)):
            item_bytes = array._get_element_size()
            return array.arr, 0, item_bytes, item_bytes
        return _packed_tensor_member_payload(array)

    src_payload = payload(src)
    dst_payload = payload(dst)
    if src_payload is None or dst_payload is None:
        return False
    src_arr, src_offset, src_stride, src_item_bytes = src_payload
    dst_arr, dst_offset, dst_stride, dst_item_bytes = dst_payload
    if src_item_bytes != dst_item_bytes:
        return False
    scalar_bytes = _dtype_nbytes(src.dtype if isinstance(src, Ndarray) else src.scalar_dtype)
    if scalar_bytes <= 0:
        return False
    definition = TransformDefinition(
        _shape_numel(src), src.dtype if isinstance(src, Ndarray) else src.scalar_dtype, scale, bias
    )
    value_type, scale, bias = definition.value_type, definition.scale, definition.bias
    lane_count = src_item_bytes // scalar_bytes
    if lane_count < 1:
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if method in ("auto", "cuda_device") and current_cfg().arch == cuda:
        method_obj = _prog_method(
            prog, "cuda_device_transform_affine_packed_strided_ndarray"
        )
        if method_obj is not None and _prog_available(
            prog, "cuda_device_transform_available"
        ):
            call_args = (
                src_arr,
                dst_arr,
                value_type,
                lane_count,
                src_offset,
                src_stride,
                dst_offset,
                dst_stride,
                scale,
                bias,
            )
            temp_bytes = method_obj(*call_args)
            if workspace is not None:
                workspace._record_native_transform_plan(
                    "cuda_device",
                    "cuda_device_transform_affine_packed_strided_ndarray",
                    src,
                    dst,
                    value_type,
                    scale,
                    bias,
                    call_args,
                    _shape_numel(src),
                    prog,
                    definition=definition,
                )
                workspace._mark_native_transform_backend_active(
                    "cuda_device", temp_bytes
                )
            return True
        if method == "cuda_device":
            return False
    if method in ("auto", "vulkan_native") and current_cfg().arch == vulkan:
        method_obj = _prog_method(
            prog, "vulkan_transform_affine_packed_strided_ndarray"
        )
        if (
            method_obj is not None
            and _prog_available(prog, "vulkan_transform_available")
            and _prog_value_available(
                prog, "vulkan_transform_value_type_available", value_type
            )
        ):
            call_args = (
                src_arr,
                dst_arr,
                value_type,
                lane_count,
                src_offset,
                src_stride,
                dst_offset,
                dst_stride,
                scale,
                bias,
            )
            temp_bytes = method_obj(*call_args)
            if workspace is not None:
                workspace._record_native_transform_plan(
                    "vulkan_native",
                    "vulkan_transform_affine_packed_strided_ndarray",
                    src,
                    dst,
                    value_type,
                    scale,
                    bias,
                    call_args,
                    _shape_numel(src),
                    prog,
                    definition=definition,
                )
                workspace._mark_native_transform_backend_active(
                    "vulkan_native", temp_bytes
                )
            return True
        if method == "vulkan_native":
            return False
    if method in ("auto", "cpu_native") and current_cfg().arch in [x64, arm64]:
        method_obj = _prog_method(
            prog, "cpu_transform_affine_packed_strided_ndarray"
        )
        if method_obj is not None and _prog_available(
            prog, "cpu_transform_available"
        ):
            call_args = (
                src_arr,
                dst_arr,
                value_type,
                lane_count,
                src_offset,
                src_stride,
                dst_offset,
                dst_stride,
                scale,
                bias,
            )
            temp_bytes = method_obj(*call_args)
            if workspace is not None:
                workspace._record_native_transform_plan(
                    "cpu_native",
                    "cpu_transform_affine_packed_strided_ndarray",
                    src,
                    dst,
                    value_type,
                    scale,
                    bias,
                    call_args,
                    _shape_numel(src),
                    prog,
                    definition=definition,
                )
                workspace._mark_native_transform_backend_active(
                    "cpu_native", temp_bytes
                )
            return True
    return False


def _transform_kernel(src, dst, scale, bias):
    if _is_struct_scalar_member_view(src):
        raise RuntimeError(
            "experimental_transform() StructNdarray scalar member views require "
            "a native strided-view backend."
        )
    if not _is_1d(src) or not _is_1d(dst):
        raise RuntimeError(
            "experimental_transform() kernel fallback currently supports only "
            "1D fields/ndarrays; use a native ndarray backend for dense ND "
            "transform."
        )
    n = src.shape[0]
    if isinstance(src, Ndarray):
        if src.dtype == i32:
            transform_affine_i32_ndarray(src, dst, scale, bias, n)
        elif src.dtype == f32:
            transform_affine_f32_ndarray(src, dst, scale, bias, n)
        else:
            raise RuntimeError(
                "experimental_transform() ndarray dtype requires an available "
                "native backend."
            )
    else:
        if src.dtype == i32:
            transform_affine_i32_field(src, dst, scale, bias, n)
        else:
            transform_affine_f32_field(src, dst, scale, bias, n)


def experimental_transform(
    src,
    dst,
    *,
    scale=1,
    bias=0,
    method="auto",
    workspace=None,
):
    """Apply ``dst = src * scale + bias`` elementwise.

    This is an experimental primitive. Contiguous ndarray inputs route to
    backend native implementations when available: CUDA uses driver-level
    device API/PTX, Vulkan uses compute shaders, and CPU uses a host native
    loop. Field/SNode fallback stays in Forge kernels to preserve layout and
    offset semantics and remains 1D-only.
    """

    _warn_cuda_toolkit_reference_method(method)
    ad_active = is_tape_active()
    method = native_autodiff_method(
        "transform",
        method,
        native_supported=ad_active and _can_native_ad_transform(src, dst),
        tape_active=ad_active,
    )

    if workspace is not None and isinstance(workspace, TransformWorkspace):
        if workspace._try_hot_transform_replay(src, dst, method, scale, bias):
            _record_native_transform_ad(src, dst, scale)
            return workspace

    if _is_matrix_field(src) or _is_matrix_field(dst):
        _check_matching_matrix_fields("experimental_transform()", src, dst)
        n = _shape_numel(src)
        if workspace is None:
            workspace = _get_default_workspace(
                "transform",
                (src, dst),
                ("transform", method, int(n), scale, bias),
                lambda: TransformWorkspace(max_items=n),
            )
        workspace.check_shape(n)
        scale, bias = _normalize_transform_args(src.dtype, scale, bias)
        value_type = _transform_value_type(src.dtype)
        if workspace._try_native_transform_plan(src, dst, method, scale, bias):
            _record_native_transform_ad(src, dst, scale)
            return workspace
        if _try_native_dense_matrix_field_transform(
            src, dst, method, value_type, scale, bias, workspace
        ):
            _record_native_transform_ad(src, dst, scale)
            return workspace
        if workspace._try_native_transform_plan_group(src, dst, method, scale, bias):
            _record_native_transform_ad(src, dst, scale)
            return workspace
        backend = workspace._native_transform_backend_for_method(method)
        component_plans = []
        component_pairs = tuple(
            zip(_matrix_field_components(src), _matrix_field_components(dst))
        )
        for src_component, dst_component in component_pairs:
            experimental_transform(
                src_component,
                dst_component,
                scale=scale,
                bias=bias,
                method=method,
                workspace=workspace,
            )
            plan = workspace._native_transform_plan
            if (
                backend is not None
                and plan is not None
                and _native_plan_request_matches(
                    plan, backend, (src_component, dst_component), (scale, bias)
                )
            ):
                component_plans.append(plan)
        if len(component_plans) == len(component_pairs):
            workspace._record_native_transform_plan_group(
                src, dst, method, scale, bias, component_plans
            )
        return workspace

    if _is_struct_tensor_member_view(src) or _is_struct_tensor_member_view(dst):
        _check_matching_struct_tensor_member_views("experimental_transform()", src, dst)
        if _shape_tuple(src) != _shape_tuple(dst):
            raise ValueError(
                "experimental_transform() source and destination shapes differ."
        )
        n = _shape_numel(src)
        if workspace is None:
            workspace = _get_default_workspace(
                "transform",
                (src, dst),
                ("transform", method, int(n), scale, bias),
                lambda: TransformWorkspace(max_items=n),
            )
        workspace.check_shape(n)
        normalized_scale, normalized_bias = _normalize_transform_args(
            src.scalar_dtype, scale, bias
        )
        value_type = _transform_value_type(src.scalar_dtype)
        if workspace._try_native_transform_plan(
            src, dst, method, normalized_scale, normalized_bias
        ):
            return workspace
        if _try_native_packed_tensor_transform(
            src,
            dst,
            method,
            value_type,
            normalized_scale,
            normalized_bias,
            workspace,
        ):
            return workspace
        if workspace._try_native_transform_plan_group(
            src, dst, method, normalized_scale, normalized_bias
        ):
            return workspace
        backend = workspace._native_transform_backend_for_method(method)
        component_plans = []
        component_pairs = tuple(
            zip(
                _struct_tensor_member_components(src),
                _struct_tensor_member_components(dst),
            )
        )
        for src_component, dst_component in component_pairs:
            experimental_transform(
                src_component,
                dst_component,
                scale=scale,
                bias=bias,
                method=method,
                workspace=workspace,
            )
            plan = workspace._native_transform_plan
            if (
                backend is not None
                and plan is not None
                and _native_plan_request_matches(
                    plan,
                    backend,
                    (src_component, dst_component),
                    (normalized_scale, normalized_bias),
                )
            ):
                component_plans.append(plan)
        if len(component_plans) == len(component_pairs):
            workspace._record_native_transform_plan_group(
                src, dst, method, normalized_scale, normalized_bias, component_plans
            )
        return workspace

    if workspace is not None and isinstance(workspace, TransformWorkspace):
        if workspace._try_native_transform_plan(src, dst, method, scale, bias):
            _record_native_transform_ad(src, dst, scale)
            return workspace

    _check_transform_request(src, dst, method, workspace)
    n = _shape_numel(src)
    if workspace is None:
        workspace = _get_default_workspace(
            "transform",
            (src, dst),
            ("transform", method, int(n), scale, bias),
            lambda: TransformWorkspace(max_items=n),
        )
    workspace.check_shape(n)
    scale, bias = _normalize_transform_args(src.dtype, scale, bias)
    value_type = _transform_value_type(src.dtype)
    if n == 0:
        return workspace
    if _default_workspace_replay_enabled(workspace, "transform") and workspace._try_native_transform_plan(
        src, dst, method, scale, bias
    ):
        _record_native_transform_ad(src, dst, scale)
        return workspace
    if isinstance(src, (VectorNdarray, MatrixNdarray)) and method in (
        "auto", "cpu_native", "cuda_device", "vulkan_native"
    ):
        if not _try_native_packed_tensor_transform(
            src, dst, method, value_type, scale, bias, workspace
        ):
            raise RuntimeError("Tensor ndarray transform requires a packed native backend.")
        _record_native_transform_ad(src, dst, scale)
        return workspace
    if method in ("auto", "cuda_device") and _try_cuda_device_transform(
        src, dst, value_type, scale, bias, workspace
    ):
        _record_native_transform_ad(src, dst, scale)
        return workspace
    if method == "cuda_device":
        raise RuntimeError(
            "method='cuda_device' requires CUDA ndarray inputs and available "
            "CUDA driver transform support."
        )
    if method in ("auto", "vulkan_native") and _try_vulkan_transform(
        src, dst, value_type, scale, bias, workspace
    ):
        _record_native_transform_ad(src, dst, scale)
        return workspace
    if method == "vulkan_native":
        raise RuntimeError(
            "method='vulkan_native' requires Vulkan ndarray inputs and available "
            "native transform shaders."
        )
    if method in ("auto", "cpu_native") and _try_cpu_transform(
        src, dst, value_type, scale, bias, workspace
    ):
        _record_native_transform_ad(src, dst, scale)
        return workspace
    if method == "cpu_native":
        raise RuntimeError(
            "method='cpu_native' requires CPU ndarray or dense field inputs "
            "and available native transform."
        )
    if src.dtype not in (i32, f32):
        raise RuntimeError(
            "experimental_transform() dense field values with this dtype "
            "require an available native CPU/CUDA/Vulkan transform fast path."
        )
    if method in ("kernel", "field_kernel", "auto"):
        if _should_record_legacy_helper_fallback(method):
            _record_legacy_helper_fallback(
                "experimental_transform()", method, "field_kernel"
            )
        _transform_kernel(src, dst, scale, bias)
        return workspace
    raise RuntimeError("experimental_transform() could not find an available backend.")


def _check_indexed_copy_request(src, indices, dst, method, workspace, op_name):
    if method not in _SUPPORTED_INDEXED_COPY_METHODS:
        raise NotImplementedError(f"{op_name} method '{method}' is not implemented.")
    if not (_is_1d(src) and _is_1d(indices) and _is_1d(dst)):
        raise ValueError(f"{op_name} expects 1D source, indices, and destination.")
    if indices.dtype != i32:
        raise TypeError(f"{op_name} currently expects ti.i32 indices.")
    if src.dtype != dst.dtype:
        raise TypeError(f"{op_name} source and destination dtype must match.")
    src_is_member = _is_struct_scalar_member_view(src)
    dst_is_member = _is_struct_scalar_member_view(dst)
    src_view = _primitive_view(src)
    indices_view = _primitive_view(indices)
    dst_view = _primitive_view(dst)
    dense_field_mode = (
        src_view is not None
        and indices_view is not None
        and dst_view is not None
        and src_view.is_dense_field
        and (isinstance(indices, Ndarray) or indices_view.is_dense_field)
        and dst_view.is_dense_field
    )
    if dense_field_mode:
        if src.dtype not in _INDEXED_COPY_VALUE_DTYPES:
            raise TypeError(
                f"{op_name} dense field native mode currently supports "
                "ti.u32, ti.i32, ti.f32, ti.u64, ti.i64, and ti.f64 values."
            )
    if (
        not dense_field_mode
        and (
            isinstance(src, Ndarray)
            or isinstance(indices, Ndarray)
            or isinstance(dst, Ndarray)
            or src_is_member
            or dst_is_member
        )
    ):
        if not (
            (isinstance(src, Ndarray) or src_is_member)
            and isinstance(indices, Ndarray)
            and (isinstance(dst, Ndarray) or dst_is_member)
        ):
            raise TypeError(
                f"{op_name} ndarray mode requires source, indices, and "
                "destination to be ti.ndarray or StructNdarray scalar member "
                "views, with ti.ndarray indices."
            )
        if not _supports_opaque_raw_payload(src, _INDEXED_COPY_VALUE_DTYPES):
            raise TypeError(
                f"{op_name} ndarray mode currently supports ti.u32, ti.i32, "
                "ti.f32, ti.u64, ti.i64, ti.f64, and StructNdarray values."
            )
        if not (src_is_member or dst_is_member):
            _check_ndarray_payload_compatible(src, dst, op_name)
    elif src.dtype not in _INDEXED_COPY_VALUE_DTYPES:
        raise TypeError(
            f"{op_name} currently supports ti.u32, ti.i32, ti.f32, "
            "ti.u64, ti.i64, and ti.f64 values."
        )
    if workspace is not None and not isinstance(workspace, IndexedCopyWorkspace):
        raise TypeError("workspace must be an IndexedCopyWorkspace instance or None.")


def _indexed_copy_item_count(src, indices, dst, scatter):
    return IndexedCopyDefinition.check_size(indices.shape[0], src.shape[0], dst.shape[0], scatter)


def _indexed_copy_definition(src, indices, dst, scatter):
    shape = _matrix_field_element_shape(src) if _is_matrix_field(src) else getattr(src, "element_shape", ())
    return IndexedCopyDefinition(
        indices.shape[0],
        src.shape[0],
        dst.shape[0],
        getattr(src, "scalar_dtype", src.dtype),
        tuple(shape),
        bool(scatter),
    )


def _try_native_dense_field_indexed_copy(src, indices, dst, method, workspace, definition):
    scatter = definition.scatter
    src_view = _primitive_view(src)
    indices_view = _primitive_view(indices)
    dst_view = _primitive_view(dst)
    if not (
        src_view is not None
        and indices_view is not None
        and dst_view is not None
        and src_view.is_dense_field
        and dst_view.is_dense_field
    ):
        return False
    indices_is_ndarray = isinstance(indices, Ndarray)
    indices_is_dense_field = _is_contiguous_dense_field_view(indices_view)
    if not indices_is_ndarray and not indices_is_dense_field:
        return False
    if indices_view.dtype != i32:
        return False
    value_type = definition.value_type
    if value_type is None:
        return False
    if indices_is_dense_field and not (
        _is_contiguous_dense_field_view(src_view)
        and _is_contiguous_dense_field_view(dst_view)
    ):
        return False
    arch = current_cfg().arch
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if arch == cuda and method in ("auto", "cuda_device"):
        backend = "cuda_device"
        item_bytes = _dtype_nbytes(src_view.dtype)
        if not _prog_value_available(
            prog, "cuda_device_indexed_copy_payload_available", item_bytes
        ):
            return False
        if indices_is_dense_field:
            method_name = (
                "cuda_device_scatter_dense_field_indices_field"
                if scatter
                else "cuda_device_gather_dense_field_indices_field"
            )
        else:
            method_name = (
                "cuda_device_scatter_dense_field"
                if scatter
                else "cuda_device_gather_dense_field"
            )
    elif arch == vulkan and method in ("auto", "vulkan_native"):
        backend = "vulkan_native"
        if not _prog_available(prog, "vulkan_indexed_copy_available"):
            return False
        if indices_is_dense_field:
            method_name = (
                "vulkan_scatter_dense_field_indices_field"
                if scatter
                else "vulkan_gather_dense_field_indices_field"
            )
        else:
            method_name = (
                "vulkan_scatter_dense_field" if scatter else "vulkan_gather_dense_field"
            )
    elif arch in (x64, arm64) and method in ("auto", "cpu_native"):
        backend = "cpu_native"
        if not _prog_available(prog, "cpu_indexed_copy_available"):
            return False
        if indices_is_dense_field:
            method_name = (
                "cpu_scatter_dense_field_indices_field"
                if scatter
                else "cpu_gather_dense_field_indices_field"
            )
        else:
            method_name = (
                "cpu_scatter_dense_field" if scatter else "cpu_gather_dense_field"
            )
    else:
        return False
    if not _prog_has(prog, method_name):
        return False
    if indices_is_dense_field:
        call_args = (
            src_view.snode,
            indices_view.snode,
            dst_view.snode,
            value_type,
            definition.src_items,
            definition.size,
            definition.dst_items,
        )
    else:
        call_args = (
            src_view.snode,
            indices.arr,
            dst_view.snode,
            value_type,
            definition.src_items,
            definition.dst_items,
        )
    temp_bytes = _prog_method(prog, method_name)(*call_args)
    if workspace is not None:
        workspace._record_native_indexed_copy_plan(
            backend,
            method_name,
            src,
            indices,
            dst,
            _dtype_nbytes(src_view.dtype),
            scatter,
            call_args,
            definition.size,
            prog,
            definition,
        )
        workspace._mark_native_indexed_copy_backend_active(backend, temp_bytes)
    return True


def _try_native_dense_matrix_field_indexed_copy(src, indices, dst, method, workspace, definition):
    scatter = definition.scatter
    if not (_is_matrix_field(src) and _is_matrix_field(dst)):
        return False
    indices_view = _primitive_view(indices)
    indices_is_ndarray = isinstance(indices, Ndarray)
    indices_is_dense_field = _is_contiguous_dense_field_view(indices_view)
    if not indices_is_ndarray and not indices_is_dense_field:
        return False
    if indices_view is None or indices_view.dtype != i32:
        return False
    src_plan_fn = getattr(src, "_native_dense_packed_plan", None)
    dst_plan_fn = getattr(dst, "_native_dense_packed_plan", None)
    if src_plan_fn is None or dst_plan_fn is None:
        return False
    src_plan = src_plan_fn()
    dst_plan = dst_plan_fn()
    if src_plan is None or dst_plan is None:
        return False
    if src_plan[1] != dst_plan[1] or src_plan[3] != dst_plan[3]:
        return False
    value_type = src_plan[1]
    lane_count = src_plan[3]
    item_bytes = _dtype_nbytes(src.dtype) * lane_count
    arch = current_cfg().arch
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if arch == cuda and method in ("auto", "cuda_device"):
        backend = "cuda_device"
        if not _prog_value_available(
            prog, "cuda_device_indexed_copy_payload_available", item_bytes
        ):
            return False
        if indices_is_dense_field:
            method_name = (
                "cuda_device_scatter_dense_field_packed_indices_field"
                if scatter
                else "cuda_device_gather_dense_field_packed_indices_field"
            )
        else:
            method_name = (
                "cuda_device_scatter_dense_field_packed"
                if scatter
                else "cuda_device_gather_dense_field_packed"
            )
    elif arch == vulkan and method in ("auto", "vulkan_native"):
        backend = "vulkan_native"
        if not _prog_available(prog, "vulkan_indexed_copy_available"):
            return False
        if indices_is_dense_field:
            method_name = (
                "vulkan_scatter_dense_field_packed_indices_field"
                if scatter
                else "vulkan_gather_dense_field_packed_indices_field"
            )
        else:
            method_name = (
                "vulkan_scatter_dense_field_packed"
                if scatter
                else "vulkan_gather_dense_field_packed"
            )
    elif arch in (x64, arm64) and method in ("auto", "cpu_native"):
        backend = "cpu_native"
        if not _prog_available(prog, "cpu_indexed_copy_available"):
            return False
        if indices_is_dense_field:
            method_name = (
                "cpu_scatter_dense_field_packed_indices_field"
                if scatter
                else "cpu_gather_dense_field_packed_indices_field"
            )
        else:
            method_name = (
                "cpu_scatter_dense_field_packed"
                if scatter
                else "cpu_gather_dense_field_packed"
            )
    else:
        return False
    if not _prog_has(prog, method_name):
        return False
    if indices_is_dense_field:
        call_args = (
            src_plan[0].snode.ptr,
            indices_view.snode,
            dst_plan[0].snode.ptr,
            value_type,
            definition.src_items,
            definition.size,
            definition.dst_items,
            lane_count,
        )
        request_items = definition.size
    else:
        call_args = (
            src_plan[0].snode.ptr,
            indices.arr,
            dst_plan[0].snode.ptr,
            value_type,
            definition.src_items,
            definition.dst_items,
            lane_count,
        )
        request_items = definition.size
    try:
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    except RuntimeError as exc:
        message = str(exc)
        if "packed dense field" not in message and "Native dense field path" not in message:
            raise
        return False
    if workspace is not None:
        workspace._record_native_indexed_copy_plan(
            backend,
            method_name,
            src,
            indices,
            dst,
            item_bytes,
            scatter,
            call_args,
            request_items,
            prog,
            definition,
        )
        workspace._mark_native_indexed_copy_backend_active(backend, temp_bytes)
    return True


def _try_cuda_device_indexed_copy(src, indices, dst, definition, workspace):
    scatter = definition.scatter
    if current_cfg().arch != cuda:
        return False
    src_is_member = _is_struct_scalar_member_view(src)
    dst_is_member = _is_struct_scalar_member_view(dst)
    if not (
        (isinstance(src, Ndarray) or src_is_member)
        and isinstance(indices, Ndarray)
        and (isinstance(dst, Ndarray) or dst_is_member)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cuda_device_indexed_copy_available"):
        return False
    if src_is_member or dst_is_member:
        method_name = (
            "cuda_device_scatter_strided_ndarray"
            if scatter
            else "cuda_device_gather_strided_ndarray"
        )
        if not _prog_has(prog, method_name):
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        item_bytes = _dtype_nbytes(src.dtype)
        call_args = (
            src_arr,
            indices.arr,
            dst_arr,
            item_bytes,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
        if workspace is not None:
            workspace._record_native_indexed_copy_plan(
                "cuda_device",
                method_name,
                src,
                indices,
                dst,
                item_bytes,
                scatter,
                call_args,
                definition.size,
                prog,
                definition,
            )
            workspace._mark_native_indexed_copy_backend_active(
                "cuda_device", temp_bytes
            )
        return True
    if not _prog_value_available(
        prog, "cuda_device_indexed_copy_payload_available", src._get_element_size()
    ):
        return False
    method_name = (
        "cuda_device_scatter_ndarray" if scatter else "cuda_device_gather_ndarray"
    )
    call_args = (src.arr, indices.arr, dst.arr)
    method = _prog_method(prog, method_name)
    if method is None:
        return False
    temp_bytes = method(*call_args)
    if workspace is not None:
        workspace._record_native_indexed_copy_plan(
            "cuda_device",
            method_name,
            src,
            indices,
            dst,
            src._get_element_size(),
            scatter,
            call_args,
            definition.size,
            prog,
            definition,
        )
        workspace._mark_native_indexed_copy_backend_active("cuda_device", temp_bytes)
    return True


def _try_vulkan_indexed_copy(src, indices, dst, definition, workspace):
    scatter = definition.scatter
    if current_cfg().arch != vulkan:
        return False
    src_is_member = _is_struct_scalar_member_view(src)
    dst_is_member = _is_struct_scalar_member_view(dst)
    if not (
        (isinstance(src, Ndarray) or src_is_member)
        and isinstance(indices, Ndarray)
        and (isinstance(dst, Ndarray) or dst_is_member)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "vulkan_indexed_copy_available"):
        return False
    if src_is_member or dst_is_member:
        method_name = (
            "vulkan_scatter_strided_ndarray"
            if scatter
            else "vulkan_gather_strided_ndarray"
        )
        if not _prog_has(prog, method_name):
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        item_bytes = _dtype_nbytes(src.dtype)
        call_args = (
            src_arr,
            indices.arr,
            dst_arr,
            item_bytes,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    else:
        method_name = "vulkan_scatter_ndarray" if scatter else "vulkan_gather_ndarray"
        call_args = (src.arr, indices.arr, dst.arr)
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        temp_bytes = method(*call_args)
    if workspace is not None:
        workspace._record_native_indexed_copy_plan(
            "vulkan_native",
            method_name,
            src,
            indices,
            dst,
            (_dtype_nbytes(src.dtype) if src_is_member or dst_is_member else src._get_element_size()),
            scatter,
            call_args,
            definition.size,
            prog,
            definition,
        )
        workspace._mark_native_indexed_copy_backend_active(
            "vulkan_native", temp_bytes
        )
    return True


def _try_cpu_indexed_copy(src, indices, dst, definition, workspace):
    scatter = definition.scatter
    if current_cfg().arch not in [x64, arm64]:
        return False
    src_is_member = _is_struct_scalar_member_view(src)
    dst_is_member = _is_struct_scalar_member_view(dst)
    if not (
        (isinstance(src, Ndarray) or src_is_member)
        and isinstance(indices, Ndarray)
        and (isinstance(dst, Ndarray) or dst_is_member)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cpu_indexed_copy_available"):
        return False
    if src_is_member or dst_is_member:
        method_name = (
            "cpu_scatter_strided_ndarray"
            if scatter
            else "cpu_gather_strided_ndarray"
        )
        if not _prog_has(prog, method_name):
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        item_bytes = _dtype_nbytes(src.dtype)
        call_args = (
            src_arr,
            indices.arr,
            dst_arr,
            item_bytes,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
        if workspace is not None:
            workspace._record_native_indexed_copy_plan(
                "cpu_native",
                method_name,
                src,
                indices,
                dst,
                item_bytes,
                scatter,
                call_args,
                definition.size,
                prog,
                definition,
            )
            workspace._mark_native_indexed_copy_backend_active(
                "cpu_native", temp_bytes
            )
        return True
    method_name = "cpu_scatter_ndarray" if scatter else "cpu_gather_ndarray"
    call_args = (src.arr, indices.arr, dst.arr)
    method = _prog_method(prog, method_name)
    if method is None:
        return False
    temp_bytes = method(*call_args)
    if workspace is not None:
        workspace._record_native_indexed_copy_plan(
            "cpu_native",
            method_name,
            src,
            indices,
            dst,
            src._get_element_size(),
            scatter,
            call_args,
            definition.size,
            prog,
            definition,
        )
        workspace._mark_native_indexed_copy_backend_active("cpu_native", temp_bytes)
    return True


def _try_native_tensor_member_indexed_copy(src, indices, dst, method, workspace, definition):
    scatter = definition.scatter
    src_payload = _packed_tensor_member_payload(src)
    dst_payload = _packed_tensor_member_payload(dst)
    if src_payload is None or dst_payload is None:
        return False
    src_arr, src_offset, src_stride, src_item_bytes = src_payload
    dst_arr, dst_offset, dst_stride, dst_item_bytes = dst_payload
    if src_item_bytes != dst_item_bytes:
        return False
    arch = current_cfg().arch
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if arch == cuda and method in ("auto", "cuda_device"):
        backend = "cuda_device"
        if not _prog_value_available(
            prog, "cuda_device_indexed_copy_payload_available", src_item_bytes
        ):
            return False
        method_name = (
            "cuda_device_scatter_strided_ndarray"
            if scatter
            else "cuda_device_gather_strided_ndarray"
        )
    elif arch == vulkan and method in ("auto", "vulkan_native"):
        backend = "vulkan_native"
        if not _prog_available(prog, "vulkan_indexed_copy_available"):
            return False
        method_name = (
            "vulkan_scatter_strided_ndarray"
            if scatter
            else "vulkan_gather_strided_ndarray"
        )
    elif arch in (x64, arm64) and method in ("auto", "cpu_native"):
        backend = "cpu_native"
        if not _prog_available(prog, "cpu_indexed_copy_available"):
            return False
        method_name = (
            "cpu_scatter_strided_ndarray"
            if scatter
            else "cpu_gather_strided_ndarray"
        )
    else:
        return False
    if not _prog_has(prog, method_name):
        return False
    call_args = (
        src_arr,
        indices.arr,
        dst_arr,
        src_item_bytes,
        src_offset,
        src_stride,
        dst_offset,
        dst_stride,
    )
    temp_bytes = _prog_method(prog, method_name)(*call_args)
    if workspace is not None:
        workspace._record_native_indexed_copy_plan(
            backend,
            method_name,
            src,
            indices,
            dst,
            src_item_bytes,
            scatter,
            call_args,
            definition.size,
            prog,
            definition,
        )
        workspace._mark_native_indexed_copy_backend_active(backend, temp_bytes)
    return True


def _indexed_copy_kernel(src, indices, dst, scatter):
    if src.dtype not in _INDEXED_COPY_KERNEL_DTYPES:
        raise RuntimeError(
            "Forge kernel indexed-copy fallback currently supports only ti.i32 "
            "and ti.f32 values. Wider scalar values require an ndarray native "
            "backend."
        )
    n = indices.shape[0]
    if isinstance(src, Ndarray):
        if scatter:
            if src.dtype == i32:
                scatter_i32_ndarray(src, indices, dst, n)
            else:
                scatter_f32_ndarray(src, indices, dst, n)
        else:
            if src.dtype == i32:
                gather_i32_ndarray(src, indices, dst, n)
            else:
                gather_f32_ndarray(src, indices, dst, n)
    else:
        if scatter:
            if src.dtype == i32:
                scatter_i32_field(src, indices, dst, n)
            else:
                scatter_f32_field(src, indices, dst, n)
        else:
            if src.dtype == i32:
                gather_i32_field(src, indices, dst, n)
            else:
                gather_f32_field(src, indices, dst, n)


def _experimental_indexed_copy(
    src, indices, dst, *, method, workspace, scatter, record_ad=False
):
    op_name = "experimental_scatter()" if scatter else "experimental_gather()"

    def record_native_ad():
        if record_ad and scatter:
            _record_native_scatter_ad(src, indices, dst)
        elif record_ad:
            _record_native_gather_ad(src, indices, dst)

    if workspace is not None and isinstance(workspace, IndexedCopyWorkspace):
        if workspace._try_hot_indexed_copy_replay(
            src, indices, dst, method, scatter
        ):
            record_native_ad()
            return workspace

    if _is_matrix_field(src) or _is_matrix_field(dst):
        _check_matching_matrix_fields(op_name, src, dst, require_same_shape=False)
        if not (_is_1d(src) and _is_1d(indices) and _is_1d(dst)):
            raise ValueError(f"{op_name} expects 1D source, indices, and destination.")
        n = _indexed_copy_item_count(src, indices, dst, scatter)
        if workspace is None:
            workspace = _get_default_workspace(
                "indexed_copy",
                (src, indices, dst),
                ("indexed_copy", method, bool(scatter), int(n)),
                lambda: IndexedCopyWorkspace(max_items=n),
            )
        workspace.check_shape(n)
        if n == 0:
            return workspace
        if workspace._try_native_indexed_copy_plan(src, indices, dst, method, scatter):
            record_native_ad()
            return workspace
        definition = _indexed_copy_definition(src, indices, dst, scatter)
        if _try_native_dense_matrix_field_indexed_copy(src, indices, dst, method, workspace, definition):
            record_native_ad()
            return workspace
        if workspace._try_native_indexed_copy_plan_group(
            src, indices, dst, method, scatter
        ):
            record_native_ad()
            return workspace
        backend = workspace._native_indexed_copy_backend_for_method(method)
        component_plans = []
        component_pairs = tuple(
            zip(_matrix_field_components(src), _matrix_field_components(dst))
        )
        for src_component, dst_component in component_pairs:
            _experimental_indexed_copy(
                src_component,
                indices,
                dst_component,
                method=method,
                workspace=workspace,
                scatter=scatter,
            )
            plan = workspace._native_indexed_copy_plan
            if (
                backend is not None
                and plan is not None
                and _native_plan_request_matches(
                    plan,
                    backend,
                    (src_component, indices, dst_component),
                    (bool(scatter),),
                )
            ):
                component_plans.append(plan)
        if len(component_plans) == len(component_pairs):
            workspace._record_native_indexed_copy_plan_group(
                src, indices, dst, method, scatter, component_plans
            )
        return workspace

    if _is_struct_tensor_member_view(src) or _is_struct_tensor_member_view(dst):
        _check_matching_struct_tensor_member_views(op_name, src, dst)
        if not isinstance(indices, Ndarray):
            raise TypeError(f"{op_name} whole tensor member views require ti.ndarray indices.")
        n = _indexed_copy_item_count(src, indices, dst, scatter)
        if workspace is None:
            workspace = _get_default_workspace(
                "indexed_copy",
                (src, indices, dst),
                ("indexed_copy", method, bool(scatter), int(n)),
                lambda: IndexedCopyWorkspace(max_items=n),
            )
        workspace.check_shape(n)
        if n == 0:
            return workspace
        if workspace._try_native_indexed_copy_plan(
            src, indices, dst, method, scatter
        ):
            record_native_ad()
            return workspace
        definition = _indexed_copy_definition(src, indices, dst, scatter)
        if _try_native_tensor_member_indexed_copy(src, indices, dst, method, workspace, definition):
            record_native_ad()
            return workspace
        raise RuntimeError(
            f"{op_name} whole tensor member views require an available "
            "packed strided CPU/CUDA/Vulkan native indexed-copy backend."
        )

    src_is_member = _is_struct_scalar_member_view(src)
    dst_is_member = _is_struct_scalar_member_view(dst)
    if (
        workspace is not None
        and isinstance(workspace, IndexedCopyWorkspace)
        and workspace._try_native_indexed_copy_plan(src, indices, dst, method, scatter)
    ):
        record_native_ad()
        return workspace

    _check_indexed_copy_request(src, indices, dst, method, workspace, op_name)
    n = _indexed_copy_item_count(src, indices, dst, scatter)
    if workspace is None:
        workspace = _get_default_workspace(
            "indexed_copy",
            (src, indices, dst),
            ("indexed_copy", method, bool(scatter), int(n)),
            lambda: IndexedCopyWorkspace(max_items=n),
        )
    workspace.check_shape(n)
    if n == 0:
        return workspace
    if workspace._try_native_indexed_copy_plan(src, indices, dst, method, scatter):
        record_native_ad()
        return workspace
    definition = _indexed_copy_definition(src, indices, dst, scatter)
    if _try_native_dense_field_indexed_copy(src, indices, dst, method, workspace, definition):
        record_native_ad()
        return workspace
    if method in ("auto", "cuda_device") and _try_cuda_device_indexed_copy(src, indices, dst, definition, workspace):
        record_native_ad()
        return workspace
    if method == "cuda_device":
        raise RuntimeError(
            f"{op_name} method='cuda_device' requires CUDA ndarray or dense "
            "field inputs and available CUDA indexed-copy support."
        )
    if method in ("auto", "vulkan_native") and _try_vulkan_indexed_copy(src, indices, dst, definition, workspace):
        record_native_ad()
        return workspace
    if method == "vulkan_native":
        raise RuntimeError(
            f"{op_name} method='vulkan_native' requires Vulkan ndarray or "
            "dense field inputs and available native indexed-copy shaders."
        )
    if method in ("auto", "cpu_native") and _try_cpu_indexed_copy(src, indices, dst, definition, workspace):
        record_native_ad()
        return workspace
    if method == "cpu_native":
        raise RuntimeError(
            f"{op_name} method='cpu_native' requires CPU ndarray or dense "
            "field inputs and available native indexed-copy support."
        )
    if src_is_member or dst_is_member:
        raise RuntimeError(
            f"{op_name} StructNdarray scalar member views require an available "
            "native strided indexed-copy backend."
        )
    if method in ("kernel", "field_kernel", "auto"):
        if _should_record_legacy_helper_fallback(method):
            _record_legacy_helper_fallback(op_name, method, "field_kernel")
        _indexed_copy_kernel(src, indices, dst, scatter)
        return workspace
    raise RuntimeError(f"{op_name} could not find an available backend.")


def experimental_gather(src, indices, dst, *, method="auto", workspace=None):
    """Apply ``dst[i] = src[indices[i]]`` for 1D arrays.

    Indices must be valid. Native ndarray paths are provided for CUDA, Vulkan,
    and CPU. Field/SNode inputs use Forge kernels.
    """

    _warn_cuda_toolkit_reference_method(method)
    ad_active = is_tape_active()
    method = native_autodiff_method(
        "gather",
        method,
        native_supported=ad_active and _can_native_ad_gather(src, indices, dst),
        tape_active=ad_active,
    )
    return _experimental_indexed_copy(
        src,
        indices,
        dst,
        method=method,
        workspace=workspace,
        scatter=False,
        record_ad=True,
    )


def experimental_scatter(src, indices, dst, *, method="auto", workspace=None):
    """Apply ``dst[indices[i]] = src[i]`` for 1D arrays.

    Indices must be valid and unique for deterministic native scatter. Duplicate
    write conflict handling belongs to future scatter-add / segmented-reduction
    primitives.
    """

    _warn_cuda_toolkit_reference_method(method)
    ad_active = is_tape_active()
    method = native_autodiff_method(
        "scatter",
        method,
        native_supported=ad_active and _can_native_ad_scatter(src, indices, dst),
        tape_active=ad_active,
    )
    return _experimental_indexed_copy(
        src,
        indices,
        dst,
        method=method,
        workspace=workspace,
        scatter=True,
        record_ad=True,
    )


def _check_scatter_add_request(src, indices, dst, method, workspace):
    op_name = "experimental_scatter_add()"
    if method not in _SUPPORTED_SCATTER_ADD_METHODS:
        raise NotImplementedError(f"{op_name} method '{method}' is not implemented.")
    if not (_is_1d(src) and _is_1d(indices) and _is_1d(dst)):
        raise ValueError(f"{op_name} expects 1D source, indices, and destination.")
    src_view = _primitive_view(src)
    indices_view = _primitive_view(indices)
    dst_view = _primitive_view(dst)
    src_is_member = _is_struct_scalar_member_view(src)
    dst_is_member = _is_struct_scalar_member_view(dst)
    dense_field_native_mode = (
        src_view is not None
        and indices_view is not None
        and dst_view is not None
        and src_view.is_dense_field
        and (isinstance(indices, Ndarray) or indices_view.is_dense_field)
        and dst_view.is_dense_field
    )
    two_level_dense_dst_mode = (
        method in ("two_level", "cuda_two_level", "vulkan_two_level", "cpu_two_level")
        and dst_view is not None
        and dst_view.is_dense_field
        and isinstance(indices, Ndarray)
        and (isinstance(src, Ndarray) or src_is_member)
    )
    ndarray_mode = (
        isinstance(src, Ndarray)
        or src_is_member
        or isinstance(indices, Ndarray)
        or isinstance(dst, Ndarray)
        or dst_is_member
    )
    if indices.dtype != i32:
        raise TypeError(f"{op_name} currently expects ti.i32 indices.")
    _check_no_struct_numeric_payload(op_name, src, dst)
    if src.dtype != dst.dtype:
        raise TypeError(f"{op_name} source and destination dtype must match.")
    if dense_field_native_mode or ndarray_mode or two_level_dense_dst_mode:
        supported_dtypes = _SCATTER_ADD_VALUE_DTYPES
    else:
        supported_dtypes = _SCATTER_ADD_FIELD_DTYPES
    if src.dtype not in supported_dtypes:
        if dense_field_native_mode or ndarray_mode:
            raise TypeError(
                f"{op_name} native mode currently supports ti.u32, ti.i32, "
                "ti.f32, ti.u64, ti.i64, and ti.f64 values."
            )
        raise TypeError(f"{op_name} field mode currently supports ti.i32 and ti.f32 values.")
    if src.shape[0] != indices.shape[0]:
        raise ValueError(f"{op_name} expects source and indices sizes to match.")
    if ndarray_mode and not dense_field_native_mode and not two_level_dense_dst_mode:
        if not (
            (isinstance(src, Ndarray) or src_is_member)
            and isinstance(indices, Ndarray)
            and (isinstance(dst, Ndarray) or dst_is_member)
        ):
            raise TypeError(
                f"{op_name} ndarray mode requires source, indices, and "
                "destination all to be ti.ndarray, except that source and "
                "destination may be StructNdarray scalar member views."
            )
    if dense_field_native_mode and src_view.dtype != dst_view.dtype:
        raise TypeError(f"{op_name} dense field source and destination dtype must match.")
    if workspace is not None and not isinstance(workspace, ScatterAddWorkspace):
        raise TypeError("workspace must be a ScatterAddWorkspace instance or None.")


def _scatter_add_value_type(dtype):
    return ScatterAddDefinition.value_type_for(dtype)


def _scatter_add_replay_signature(src, indices, dst):
    value_type = _SCATTER_ADD_VALUE_TYPE.get(getattr(src, "dtype", None))
    n = _shape0_or_none(indices)
    num_groups = _shape0_or_none(dst)
    if value_type is None or n is None or num_groups is None:
        return None
    return value_type, n, num_groups


def _scalar_ndarray_payload(arr):
    if _is_struct_scalar_member_view(arr):
        return arr.base.arr, arr.offset, arr.stride
    return arr.arr, 0, arr._get_element_size()


def _try_cuda_device_scatter_add(src, indices, dst, workspace):
    if current_cfg().arch != cuda:
        return False
    src_view = _primitive_view(src)
    indices_view = _primitive_view(indices)
    dst_view = _primitive_view(dst)
    indices_is_ndarray = isinstance(indices, Ndarray)
    indices_is_dense_field = _is_contiguous_dense_field_view(indices_view)
    if src_view is None or dst_view is None:
        return False
    if not indices_is_ndarray and not indices_is_dense_field:
        return False
    if indices_view is None or indices_view.dtype != i32:
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cuda_device_scatter_add_available"):
        return False
    value_type = _scatter_add_value_type(src_view.dtype)
    if workspace is not None and workspace._try_native_scatter_add_plan(
        src, indices, dst, "cuda_device", value_type
    ):
        return True
    definition = ScatterAddDefinition(src.shape[0], dst.shape[0], src_view.dtype)
    value_type = definition.value_type
    if src_view.is_dense_field or dst_view.is_dense_field:
        if not (src_view.is_dense_field and dst_view.is_dense_field):
            return False
        if indices_is_dense_field and not (
            _is_contiguous_dense_field_view(src_view)
            and _is_contiguous_dense_field_view(dst_view)
        ):
            return False
        method_name = (
            "cuda_device_scatter_add_dense_field_indices_field"
            if indices_is_dense_field
            else "cuda_device_scatter_add_dense_field"
        )
        if not _prog_has(prog, method_name):
            return False
        if indices_is_dense_field:
            call_args = (
                src_view.snode,
                indices_view.snode,
                dst_view.snode,
                value_type,
                definition.size,
                indices_view.num_elements,
                definition.dst_items,
            )
        else:
            call_args = (
                src_view.snode,
                indices.arr,
                dst_view.snode,
                value_type,
                definition.size,
                definition.dst_items,
            )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif src_view.is_struct_scalar_member or dst_view.is_struct_scalar_member:
        if not indices_is_ndarray:
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        method_name = "cuda_device_scatter_add_strided_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (
            src_arr,
            indices.arr,
            dst_arr,
            value_type,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif src_view.is_plain_ndarray and dst_view.is_plain_ndarray:
        if not indices_is_ndarray:
            return False
        method_name = "cuda_device_scatter_add_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (src.arr, indices.arr, dst.arr, value_type)
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    else:
        return False
    if workspace is not None:
        workspace._mark_native_scatter_add_backend_active("cuda_device", temp_bytes)
        workspace._record_native_scatter_add_plan(
            "cuda_device",
            method_name,
            src,
            indices,
            dst,
            value_type,
            call_args,
            indices.shape[0],
            prog,
            definition,
        )
    return True


def _try_vulkan_scatter_add(src, indices, dst, workspace):
    if current_cfg().arch != vulkan:
        return False
    src_view = _primitive_view(src)
    indices_view = _primitive_view(indices)
    dst_view = _primitive_view(dst)
    indices_is_ndarray = isinstance(indices, Ndarray)
    indices_is_dense_field = _is_contiguous_dense_field_view(indices_view)
    if src_view is None or dst_view is None:
        return False
    if not indices_is_ndarray and not indices_is_dense_field:
        return False
    if indices_view is None or indices_view.dtype != i32:
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "vulkan_scatter_add_available"):
        return False
    value_type = _scatter_add_value_type(src_view.dtype)
    if not _prog_value_available(
        prog, "vulkan_scatter_add_value_type_available", value_type
    ):
        return False
    if workspace is not None and workspace._try_native_scatter_add_plan(
        src, indices, dst, "vulkan_native", value_type
    ):
        return True
    definition = ScatterAddDefinition(src.shape[0], dst.shape[0], src_view.dtype)
    value_type = definition.value_type
    if src_view.is_dense_field or dst_view.is_dense_field:
        if not (src_view.is_dense_field and dst_view.is_dense_field):
            return False
        if indices_is_dense_field and not (
            _is_contiguous_dense_field_view(src_view)
            and _is_contiguous_dense_field_view(dst_view)
        ):
            return False
        method_name = (
            "vulkan_scatter_add_dense_field_indices_field"
            if indices_is_dense_field
            else "vulkan_scatter_add_dense_field"
        )
        if not _prog_has(prog, method_name):
            return False
        if indices_is_dense_field:
            call_args = (
                src_view.snode,
                indices_view.snode,
                dst_view.snode,
                value_type,
                definition.size,
                indices_view.num_elements,
                definition.dst_items,
            )
        else:
            call_args = (
                src_view.snode,
                indices.arr,
                dst_view.snode,
                value_type,
                definition.size,
                definition.dst_items,
            )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif src_view.is_struct_scalar_member or dst_view.is_struct_scalar_member:
        if not indices_is_ndarray:
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        method_name = "vulkan_scatter_add_strided_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (
            src_arr,
            indices.arr,
            dst_arr,
            value_type,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif src_view.is_plain_ndarray and dst_view.is_plain_ndarray:
        if not indices_is_ndarray:
            return False
        method_name = "vulkan_scatter_add_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (src.arr, indices.arr, dst.arr, value_type)
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    else:
        return False
    if workspace is not None:
        workspace._mark_native_scatter_add_backend_active("vulkan_native", temp_bytes)
        workspace._record_native_scatter_add_plan(
            "vulkan_native",
            method_name,
            src,
            indices,
            dst,
            value_type,
            call_args,
            indices.shape[0],
            prog,
            definition,
        )
    return True


def _try_cpu_scatter_add(src, indices, dst, workspace):
    if current_cfg().arch not in [x64, arm64]:
        return False
    src_view = _primitive_view(src)
    indices_view = _primitive_view(indices)
    dst_view = _primitive_view(dst)
    indices_is_ndarray = isinstance(indices, Ndarray)
    indices_is_dense_field = _is_contiguous_dense_field_view(indices_view)
    if src_view is None or dst_view is None:
        return False
    if not indices_is_ndarray and not indices_is_dense_field:
        return False
    if indices_view is None or indices_view.dtype != i32:
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cpu_scatter_add_available"):
        return False
    value_type = _scatter_add_value_type(src_view.dtype)
    if workspace is not None and workspace._try_native_scatter_add_plan(
        src, indices, dst, "cpu_native", value_type
    ):
        return True
    definition = ScatterAddDefinition(src.shape[0], dst.shape[0], src_view.dtype)
    value_type = definition.value_type
    if src_view.is_dense_field or dst_view.is_dense_field:
        if not (src_view.is_dense_field and dst_view.is_dense_field):
            return False
        method_name = (
            "cpu_scatter_add_dense_field_indices_field"
            if indices_is_dense_field
            else "cpu_scatter_add_dense_field"
        )
        if not _prog_has(prog, method_name):
            return False
        if indices_is_dense_field:
            call_args = (
                src_view.snode,
                indices_view.snode,
                dst_view.snode,
                value_type,
                definition.size,
                indices_view.num_elements,
                definition.dst_items,
            )
        else:
            call_args = (
                src_view.snode,
                indices.arr,
                dst_view.snode,
                value_type,
                definition.size,
                definition.dst_items,
            )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif src_view.is_struct_scalar_member or dst_view.is_struct_scalar_member:
        if not indices_is_ndarray:
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        method_name = "cpu_scatter_add_strided_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (
            src_arr,
            indices.arr,
            dst_arr,
            value_type,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif src_view.is_plain_ndarray and dst_view.is_plain_ndarray:
        if not indices_is_ndarray:
            return False
        method_name = "cpu_scatter_add_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (src.arr, indices.arr, dst.arr, value_type)
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    else:
        return False
    if workspace is not None:
        workspace._mark_native_scatter_add_backend_active("cpu_native", temp_bytes)
        workspace._record_native_scatter_add_plan(
            "cpu_native",
            method_name,
            src,
            indices,
            dst,
            value_type,
            call_args,
            indices.shape[0],
            prog,
            definition,
        )
    return True


def _try_native_dense_matrix_field_scatter_add(
    src, indices, dst, method, workspace, value_type
):
    if not (_is_matrix_field(src) and _is_matrix_field(dst)):
        return False
    indices_view = _primitive_view(indices)
    indices_is_ndarray = isinstance(indices, Ndarray)
    indices_is_dense_field = _is_contiguous_dense_field_view(indices_view)
    if not indices_is_ndarray and not indices_is_dense_field:
        return False
    if indices_view is None or indices_view.dtype != i32:
        return False
    src_plan_fn = getattr(src, "_native_dense_packed_plan", None)
    dst_plan_fn = getattr(dst, "_native_dense_packed_plan", None)
    if src_plan_fn is None or dst_plan_fn is None:
        return False
    src_plan = src_plan_fn()
    dst_plan = dst_plan_fn()
    if src_plan is None or dst_plan is None:
        return False
    if src_plan[1] != dst_plan[1] or src_plan[3] != dst_plan[3]:
        return False
    if src_plan[1] != value_type:
        return False
    indices_n = indices_view.num_elements if indices_is_dense_field else indices.shape[0]
    if int(indices_n) != int(src_plan[2]):
        return False
    arch = current_cfg().arch
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if arch == cuda and method in ("auto", "cuda_device"):
        backend = "cuda_device"
        if not _prog_available(prog, "cuda_device_scatter_add_available"):
            return False
    elif arch == vulkan and method in ("auto", "vulkan_native"):
        backend = "vulkan_native"
        if not _prog_available(prog, "vulkan_scatter_add_available"):
            return False
        if not _prog_value_available(
            prog, "vulkan_scatter_add_value_type_available", value_type
        ):
            return False
    elif arch in (x64, arm64) and method in ("auto", "cpu_native"):
        backend = "cpu_native"
        if not _prog_available(prog, "cpu_scatter_add_available"):
            return False
    else:
        return False
    method_name = (
        "scatter_add_dense_field_packed_indices_field"
        if indices_is_dense_field
        else "scatter_add_dense_field_packed"
    )
    method_obj = _prog_method(prog, method_name)
    if method_obj is None:
        return False
    if workspace is not None and workspace._try_native_scatter_add_plan(
        src, indices, dst, method, value_type
    ):
        return True
    definition = ScatterAddDefinition(src.shape[0], dst.shape[0], src.dtype, _matrix_field_element_shape(src))
    value_type = definition.value_type
    if indices_is_dense_field:
        call_args = (
            src_plan[0].snode.ptr,
            indices_view.snode,
            dst_plan[0].snode.ptr,
            value_type,
            definition.size,
            indices_view.num_elements,
            definition.dst_items,
            src_plan[3],
        )
        request_items = indices_view.num_elements
    else:
        call_args = (
            src_plan[0].snode.ptr,
            indices.arr,
            dst_plan[0].snode.ptr,
            value_type,
            definition.size,
            definition.dst_items,
            src_plan[3],
        )
        request_items = indices.shape[0]
    try:
        temp_bytes = method_obj(*call_args)
    except RuntimeError as exc:
        message = str(exc)
        if "packed dense field" not in message and "Native dense field path" not in message:
            raise
        return False
    if workspace is not None:
        workspace._mark_native_scatter_add_backend_active(backend, temp_bytes)
        workspace._record_native_scatter_add_plan(
            backend,
            method_name,
            src,
            indices,
            dst,
            value_type,
            call_args,
            request_items,
            prog,
            definition,
        )
    return True


def _try_native_add_merge(src, dst, method, workspace, value_type, n):
    backend = workspace._native_add_merge_backend_for_method(method)
    if backend is None:
        return False
    src_view = _primitive_view(src)
    dst_view = _primitive_view(dst)
    if src_view is None or dst_view is None:
        return False
    if _ad_scalar_dtype(src) != _ad_scalar_dtype(dst):
        return False
    if not _ad_payload_compatible(src, dst):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if workspace._try_native_add_merge_plan(src, dst, method, value_type, n):
        return True
    if backend == "cuda_device_add_merge":
        if not _prog_available(prog, "cuda_device_add_merge_available"):
            return False
        prefix = "cuda_device"
    elif backend == "vulkan_native_add_merge":
        if not _prog_available(prog, "vulkan_add_merge_available"):
            return False
        if not _prog_value_available(
            prog, "vulkan_add_merge_value_type_available", value_type
        ):
            return False
        prefix = "vulkan"
    elif backend == "cpu_native_add_merge":
        if not _prog_available(prog, "cpu_add_merge_available"):
            return False
        prefix = "cpu"
    else:
        return False

    if dst_view.is_dense_field:
        if not src_view.is_plain_ndarray:
            return False
        method_name = (
            "cuda_device_add_merge_dense_field"
            if prefix == "cuda_device"
            else f"{prefix}_add_merge_dense_field"
        )
        if not _prog_has(prog, method_name):
            return False
        call_args = (src.arr, dst_view.snode, value_type, n)
    elif src_view.is_struct_scalar_member or dst_view.is_struct_scalar_member:
        method_name = (
            "cuda_device_add_merge_strided_ndarray"
            if prefix == "cuda_device"
            else f"{prefix}_add_merge_strided_ndarray"
        )
        if not _prog_has(prog, method_name):
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        call_args = (
            src_arr,
            dst_arr,
            value_type,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
        )
    elif src_view.is_plain_ndarray and dst_view.is_plain_ndarray:
        method_name = (
            "cuda_device_add_merge_ndarray"
            if prefix == "cuda_device"
            else f"{prefix}_add_merge_ndarray"
        )
        if not _prog_has(prog, method_name):
            return False
        call_args = (src.arr, dst.arr, value_type)
    else:
        return False
    temp_bytes = _prog_method(prog, method_name)(*call_args)
    workspace._mark_native_scatter_add_backend_active(backend, temp_bytes)
    workspace._record_native_add_merge_plan(
        backend, method_name, src, dst, value_type, call_args, n, prog
    )
    return True


def _stage_two_level_scatter_add_values_if_needed(
    src, method, workspace, src_view, value_type, n
):
    if not src_view.is_struct_scalar_member:
        return src, ()
    if current_cfg().arch != vulkan:
        return src, ()
    staged = workspace._get_two_level_values_scratch(n, src_view.dtype)
    transform_workspace = workspace._get_two_level_transform_workspace(n)
    experimental_transform(
        src,
        staged,
        scale=1,
        bias=0,
        method=_native_copy_method_for_current_arch(method),
        workspace=transform_workspace,
    )
    transform_plan = transform_workspace._native_transform_plan
    workspace._record_two_level_child_workspace(transform_workspace)
    if transform_plan is None:
        return None, ()
    if transform_plan.value_type != value_type:
        return None, ()
    return staged, (transform_plan,)


def _try_two_level_scatter_add(src, indices, dst, method, workspace, value_type):
    backend = workspace._native_two_level_scatter_add_backend_for_method(method)
    if backend is None:
        return False
    if not isinstance(indices, Ndarray):
        return False
    src_view = _primitive_view(src)
    dst_view = _primitive_view(dst)
    if src_view is None or dst_view is None:
        return False
    if not (
        src_view.is_plain_ndarray
        or src_view.is_struct_scalar_member
    ):
        return False
    if not (
        dst_view.is_plain_ndarray
        or dst_view.is_struct_scalar_member
        or dst_view.is_dense_field
    ):
        return False
    n = indices.shape[0]
    num_groups = dst.shape[0]
    if workspace._try_two_level_scatter_add_plan_group(
        src, indices, dst, method, value_type
    ):
        return True
    scratch = workspace._get_two_level_scratch(num_groups, src_view.dtype)
    reduce_workspace = workspace._get_two_level_grouped_reduce_workspace(
        n, num_groups
    )
    reduce_src, prefix_plans = _stage_two_level_scatter_add_values_if_needed(
        src, method, workspace, src_view, value_type, n
    )
    if reduce_src is None:
        return False
    experimental_grouped_reduce(
        indices,
        reduce_src,
        scratch,
        op="sum",
        method=method,
        workspace=reduce_workspace,
    )
    workspace._record_two_level_child_workspace(reduce_workspace)
    reduce_plan = reduce_workspace._native_grouped_reduce_plan
    if not _try_native_add_merge(
        scratch, dst, method, workspace, value_type, num_groups
    ):
        return False
    add_plan = workspace._native_add_merge_plan
    if reduce_plan is not None and add_plan is not None:
        workspace._record_two_level_scatter_add_plan_group(
            src,
            indices,
            dst,
            method,
            value_type,
            (*prefix_plans, reduce_plan, add_plan),
        )
    return True


def _scatter_add_kernel(src, indices, dst):
    n = indices.shape[0]
    if isinstance(src, Ndarray):
        if src.dtype == i32:
            scatter_add_i32_ndarray(src, indices, dst, n)
        elif src.dtype == f32:
            scatter_add_f32_ndarray(src, indices, dst, n)
        else:
            raise RuntimeError(
                "experimental_scatter_add() kernel fallback currently supports "
                "only i32/f32 ndarray values."
            )
    else:
        if src.dtype == i32:
            scatter_add_i32_field(src, indices, dst, n)
        else:
            scatter_add_f32_field(src, indices, dst, n)


def experimental_scatter_add(src, indices, dst, *, method="auto", workspace=None):
    """Apply ``dst[indices[i]] += src[i]`` for 1D arrays.

    Invalid indices are ignored. Duplicate target indices are accumulated using
    backend atomics; floating-point accumulation order is backend-dependent.
    """

    _warn_cuda_toolkit_reference_method(method)
    ad_active = is_tape_active()
    method = native_autodiff_method(
        "scatter_add",
        method,
        native_supported=ad_active
        and _can_native_ad_scatter_add(src, indices, dst),
        tape_active=ad_active,
    )

    if workspace is not None and isinstance(workspace, ScatterAddWorkspace):
        if workspace._try_hot_scatter_add_replay(src, indices, dst, method):
            _record_native_scatter_add_ad(src, indices, dst)
            return workspace

    if _is_matrix_field(src) or _is_matrix_field(dst):
        _check_matching_matrix_fields(
            "experimental_scatter_add()", src, dst, require_same_shape=False
        )
        if not (_is_1d(src) and _is_1d(indices) and _is_1d(dst)):
            raise ValueError(
                "experimental_scatter_add() expects 1D source, indices, and "
                "destination."
            )
        if src.shape[0] != indices.shape[0]:
            raise ValueError(
                "experimental_scatter_add() expects source and indices sizes to match."
            )
        n = indices.shape[0]
        if workspace is None:
            workspace = _get_default_workspace(
                "scatter_add",
                (src, indices, dst),
                ("scatter_add", method, int(n), int(dst.shape[0])),
                lambda: ScatterAddWorkspace(max_items=n, max_groups=dst.shape[0]),
            )
        workspace.check_shape(n, dst.shape[0])
        if n == 0:
            return workspace
        value_type = _scatter_add_value_type(src.dtype)
        if _try_native_dense_matrix_field_scatter_add(
            src, indices, dst, method, workspace, value_type
        ):
            _record_native_scatter_add_ad(src, indices, dst)
            return workspace
        if workspace._try_native_scatter_add_plan_group(
            src, indices, dst, method, value_type
        ):
            _record_native_scatter_add_ad(src, indices, dst)
            return workspace
        backend = workspace._native_scatter_add_backend_for_method(method)
        component_plans = []
        component_pairs = tuple(
            zip(_matrix_field_components(src), _matrix_field_components(dst))
        )
        for src_component, dst_component in component_pairs:
            experimental_scatter_add(
                src_component,
                indices,
                dst_component,
                method=method,
                workspace=workspace,
            )
            plan = workspace._native_scatter_add_plan
            if backend is not None and plan is not None:
                objects, semantic_key = workspace._native_scatter_add_request_signature(
                    src_component, indices, dst_component, value_type
                )
                if _native_plan_request_matches(plan, backend, objects, semantic_key):
                    component_plans.append(plan)
        if len(component_plans) == len(component_pairs):
            workspace._record_native_scatter_add_plan_group(
                src, indices, dst, method, value_type, component_plans
            )
        return workspace

    if _is_struct_tensor_member_view(src) or _is_struct_tensor_member_view(dst):
        _check_matching_struct_tensor_member_views(
            "experimental_scatter_add()", src, dst
        )
        if src.shape[0] != indices.shape[0]:
            raise ValueError(
                "experimental_scatter_add() expects source and indices sizes to match."
            )
        if workspace is None:
            workspace = _get_default_workspace(
                "scatter_add",
                (src, indices, dst),
                ("scatter_add", method, int(indices.shape[0]), int(dst.shape[0])),
                lambda: ScatterAddWorkspace(
                    max_items=indices.shape[0], max_groups=dst.shape[0]
                ),
            )
        workspace.check_shape(indices.shape[0], dst.shape[0])
        if indices.shape[0] == 0:
            return workspace
        value_type = _scatter_add_value_type(src.scalar_dtype)
        if workspace._try_native_scatter_add_plan_group(
            src, indices, dst, method, value_type
        ):
            return workspace
        backend = workspace._native_scatter_add_backend_for_method(method)
        component_plans = []
        component_pairs = tuple(
            zip(
                _struct_tensor_member_components(src),
                _struct_tensor_member_components(dst),
            )
        )
        for src_component, dst_component in component_pairs:
            experimental_scatter_add(
                src_component,
                indices,
                dst_component,
                method=method,
                workspace=workspace,
            )
            plan = workspace._native_scatter_add_plan
            if backend is not None and plan is not None:
                objects, semantic_key = workspace._native_scatter_add_request_signature(
                    src_component, indices, dst_component, value_type
                )
                if _native_plan_request_matches(plan, backend, objects, semantic_key):
                    component_plans.append(plan)
        if len(component_plans) == len(component_pairs):
            workspace._record_native_scatter_add_plan_group(
                src, indices, dst, method, value_type, component_plans
            )
        return workspace

    if workspace is not None and isinstance(workspace, ScatterAddWorkspace):
        signature = _scatter_add_replay_signature(src, indices, dst)
        if signature is not None:
            value_type, _, _ = signature
            if workspace._try_two_level_scatter_add_plan_group(
                src, indices, dst, method, value_type
            ):
                _record_native_scatter_add_ad(src, indices, dst)
                return workspace
            if workspace._try_native_scatter_add_plan(
                src, indices, dst, method, value_type
            ):
                _record_native_scatter_add_ad(src, indices, dst)
                return workspace

    _check_scatter_add_request(src, indices, dst, method, workspace)
    n = indices.shape[0]
    if workspace is None:
        workspace = _get_default_workspace(
            "scatter_add",
            (src, indices, dst),
            ("scatter_add", method, int(n), int(dst.shape[0])),
            lambda: ScatterAddWorkspace(max_items=n, max_groups=dst.shape[0]),
        )
    workspace.check_shape(n, dst.shape[0])
    if n == 0:
        return workspace
    signature = _scatter_add_replay_signature(src, indices, dst)
    if _workspace_uses_default_cache(workspace) and signature is not None:
        value_type, _, _ = signature
        if workspace._try_two_level_scatter_add_plan_group(
            src, indices, dst, method, value_type
        ):
            _record_native_scatter_add_ad(src, indices, dst)
            return workspace
        if workspace._try_native_scatter_add_plan(
            src, indices, dst, method, value_type
        ):
            _record_native_scatter_add_ad(src, indices, dst)
            return workspace
    if _try_two_level_scatter_add(src, indices, dst, method, workspace, _scatter_add_value_type(src.dtype)):
        _record_native_scatter_add_ad(src, indices, dst)
        return workspace
    if method in ("two_level", "cuda_two_level", "vulkan_two_level", "cpu_two_level"):
        raise RuntimeError(
            f"experimental_scatter_add() method='{method}' requires ndarray or "
            "StructNdarray scalar member values, ti.ndarray i32 indices, and a "
            "native grouped-reduce plus add-merge backend for the current arch."
        )
    if method in ("auto", "cuda_device") and _try_cuda_device_scatter_add(
        src, indices, dst, workspace
    ):
        _record_native_scatter_add_ad(src, indices, dst)
        return workspace
    if method == "cuda_device":
        raise RuntimeError(
            "experimental_scatter_add() method='cuda_device' requires CUDA "
            "ndarray or dense field inputs and CUDA toolkit scatter-add support."
        )
    if method in ("auto", "vulkan_native") and _try_vulkan_scatter_add(
        src, indices, dst, workspace
    ):
        _record_native_scatter_add_ad(src, indices, dst)
        return workspace
    if method == "vulkan_native":
        raise RuntimeError(
            "experimental_scatter_add() method='vulkan_native' currently "
            "requires Vulkan ndarray or dense field inputs and an available native "
            "scatter-add shader for the value dtype."
        )
    if method in ("auto", "cpu_native") and _try_cpu_scatter_add(
        src, indices, dst, workspace
    ):
        _record_native_scatter_add_ad(src, indices, dst)
        return workspace
    if method == "cpu_native":
        raise RuntimeError(
            "experimental_scatter_add() method='cpu_native' requires CPU ndarray "
            "or dense field inputs and available native scatter-add support."
        )
    if _is_struct_scalar_member_view(src) or _is_struct_scalar_member_view(dst):
        raise RuntimeError(
            "experimental_scatter_add() StructNdarray member views require an "
            "available native ndarray backend; field/kernel fallback cannot "
            "consume strided member views."
        )
    if method in ("kernel", "field_kernel", "auto"):
        if _should_record_legacy_helper_fallback(method):
            _record_legacy_helper_fallback(
                "experimental_scatter_add()", method, "field_kernel"
            )
        _scatter_add_kernel(src, indices, dst)
        return workspace
    raise RuntimeError("experimental_scatter_add() could not find an available backend.")


def _check_bucket_builder_request(keys, values, offsets, output, method, workspace):
    if method not in _SUPPORTED_BUCKET_BUILDER_METHODS:
        raise NotImplementedError(
            f"bucket builder method '{method}' is not implemented."
        )
    if _is_struct_tensor_member_view(values) or _is_struct_tensor_member_view(output):
        raise NotImplementedError(
            "experimental_bucket_builder() whole vector/matrix StructNdarray "
            "member views are not native-supported yet. Use a whole "
            "StructNdarray raw payload when all fields should be bucketed "
            "together, or wait for a strided bucket scatter backend."
        )
    if not (_is_1d(keys) and _is_1d(values) and _is_1d(offsets) and _is_1d(output)):
        raise ValueError(
            "experimental_bucket_builder() expects 1D keys, values, offsets, and output."
        )
    if keys.dtype != i32 or offsets.dtype != i32:
        raise TypeError(
            "experimental_bucket_builder() currently expects ti.i32 keys and offsets."
        )
    if values.dtype != output.dtype:
        raise TypeError(
            "experimental_bucket_builder() values and output dtype must match."
        )
    ndarray_mode = (
        isinstance(keys, Ndarray)
        or isinstance(values, Ndarray)
        or isinstance(offsets, Ndarray)
        or isinstance(output, Ndarray)
    )
    views = tuple(_primitive_view(arr) for arr in (keys, values, offsets, output))
    dense_field_native_mode = (
        not ndarray_mode
        and method
        in (
            "auto",
            "two_level",
            "cuda_device",
            "cuda_two_level",
            "vulkan_native",
            "vulkan_two_level",
            "cpu_native",
            "cpu_two_level",
        )
        and all(view is not None and view.is_dense_field for view in views)
        and values.dtype in _BUCKET_BUILDER_VALUE_DTYPES
        and output.dtype == values.dtype
        and keys.dtype == i32
        and offsets.dtype == i32
    )
    if ndarray_mode and not _supports_opaque_raw_payload(
        values, _BUCKET_BUILDER_VALUE_DTYPES
    ):
        raise TypeError(
            "experimental_bucket_builder() ndarray mode currently supports "
            "ti.u32, ti.i32, ti.f32, ti.u64, ti.i64, ti.f64, and StructNdarray values."
        )
    elif (
        not ndarray_mode
        and not dense_field_native_mode
        and values.dtype not in _BUCKET_BUILDER_FIELD_DTYPES
    ):
        raise TypeError(
            "experimental_bucket_builder() field helper fallback currently "
            "supports ti.i32 values; dense native field mode supports ti.u32, "
            "ti.i32, ti.f32, ti.u64, ti.i64, and ti.f64 values."
        )
    if keys.shape[0] != values.shape[0]:
        raise ValueError("experimental_bucket_builder() keys and values sizes must match.")
    if offsets.shape[0] < 2:
        raise ValueError("experimental_bucket_builder() offsets must have at least 2 items.")
    if output.shape[0] < values.shape[0]:
        raise ValueError(
            "experimental_bucket_builder() output must have at least values length."
        )
    if isinstance(keys, Ndarray) or isinstance(values, Ndarray) or isinstance(offsets, Ndarray) or isinstance(output, Ndarray):
        if not (
            isinstance(keys, Ndarray)
            and isinstance(values, Ndarray)
            and isinstance(offsets, Ndarray)
            and isinstance(output, Ndarray)
        ):
            raise TypeError(
                "experimental_bucket_builder() ndarray mode requires all inputs "
                "and outputs to be ti.ndarray."
            )
        _check_ndarray_payload_compatible(
            values, output, "experimental_bucket_builder()"
        )
    if workspace is not None and not isinstance(workspace, BucketBuilderWorkspace):
        raise TypeError("workspace must be a BucketBuilderWorkspace instance or None.")


def _bucket_builder_value_type(values):
    return _raw_payload_value_type(
        values, _BUCKET_BUILDER_VALUE_TYPE, "experimental_bucket_builder()"
    )


def _bucket_builder_replay_signature(keys, values, offsets):
    value_type = _raw_payload_value_type_or_none(values, _BUCKET_BUILDER_VALUE_TYPE)
    n = _shape0_or_none(keys)
    offsets_len = _shape0_or_none(offsets)
    if value_type is None or n is None or offsets_len is None or offsets_len < 1:
        return None
    return value_type, n, offsets_len - 1


def _try_cuda_device_bucket_builder(keys, values, offsets, output, workspace, num_bins):
    if current_cfg().arch != cuda:
        return False
    views = tuple(_primitive_view(arr) for arr in (keys, values, offsets, output))
    dense_field_mode = all(view is not None and view.is_dense_field for view in views)
    ndarray_mode = (
        isinstance(keys, Ndarray)
        and isinstance(values, Ndarray)
        and isinstance(offsets, Ndarray)
        and isinstance(output, Ndarray)
    )
    if not (dense_field_mode or ndarray_mode):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cuda_device_bucket_builder_available"):
        return False
    cursor = workspace._get_cursor_ndarray(num_bins)
    value_type = _bucket_builder_value_type(values)
    n = keys.shape[0]
    if workspace._try_native_bucket_builder_plan(
        keys, values, offsets, output, value_type, n, num_bins
    ):
        return True
    definition = BucketBuilderDefinition(
        n, num_bins, values.dtype, getattr(values, "element_shape", ()), _is_opaque_raw_payload(values)
    )
    value_type, n, num_bins = definition.value_type, definition.size, definition.num_bins
    if dense_field_mode:
        value_size = _dtype_nbytes(values.dtype)
        if not (
            views[0].stride == 4
            and views[1].stride == value_size
            and views[2].stride == 4
            and views[3].stride == value_size
            and _prog_has(prog, "cuda_device_bucket_builder_dense_field")
        ):
            return False
        method_name = "cuda_device_bucket_builder_dense_field"
        call_args = (
            views[0].snode,
            views[1].snode,
            views[2].snode,
            views[3].snode,
            cursor.arr,
            value_type,
            n,
            num_bins,
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif _prog_has(prog, "cuda_device_bucket_builder_ndarray"):
        method_name = "cuda_device_bucket_builder_ndarray"
        call_args = (
            keys.arr, values.arr, offsets.arr, output.arr, cursor.arr, value_type
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif value_type == 0:
        method_name = "cuda_device_bucket_builder_i32_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (
            keys.arr, values.arr, offsets.arr, output.arr, cursor.arr
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    else:
        return False
    workspace._mark_native_bucket_builder_backend_active(
        "cuda_device_bucket_builder", temp_bytes
    )
    workspace._record_native_bucket_builder_plan(
        method_name,
        keys,
        values,
        offsets,
        output,
        value_type,
        call_args,
        n,
        num_bins,
        prog,
        definition,
    )
    return True


def _try_vulkan_bucket_builder(keys, values, offsets, output, workspace, num_bins):
    if current_cfg().arch != vulkan:
        return False
    views = tuple(_primitive_view(arr) for arr in (keys, values, offsets, output))
    dense_field_mode = all(view is not None and view.is_dense_field for view in views)
    ndarray_mode = (
        isinstance(keys, Ndarray)
        and isinstance(values, Ndarray)
        and isinstance(offsets, Ndarray)
        and isinstance(output, Ndarray)
    )
    if not (dense_field_mode or ndarray_mode):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if not _prog_available(prog, "vulkan_bucket_builder_available"):
        return False
    value_type = _bucket_builder_value_type(values)
    if not _prog_value_available(
        prog, "vulkan_bucket_builder_value_type_available", value_type
    ):
        return False
    cursor = workspace._get_cursor_ndarray(num_bins)
    n = keys.shape[0]
    if workspace._try_native_bucket_builder_plan(
        keys, values, offsets, output, value_type, n, num_bins
    ):
        return True
    definition = BucketBuilderDefinition(
        n, num_bins, values.dtype, getattr(values, "element_shape", ()), _is_opaque_raw_payload(values)
    )
    value_type, n, num_bins = definition.value_type, definition.size, definition.num_bins
    if dense_field_mode:
        value_size = _dtype_nbytes(values.dtype)
        if not (
            views[0].stride == 4
            and views[1].stride == value_size
            and views[2].stride == 4
            and views[3].stride == value_size
            and _prog_has(prog, "vulkan_bucket_builder_dense_field")
        ):
            return False
        method_name = "vulkan_bucket_builder_dense_field"
        call_args = (
            views[0].snode,
            views[1].snode,
            views[2].snode,
            views[3].snode,
            cursor.arr,
            value_type,
            n,
            num_bins,
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif _prog_has(prog, "vulkan_bucket_builder_ndarray"):
        method_name = "vulkan_bucket_builder_ndarray"
        call_args = (
            keys.arr, values.arr, offsets.arr, output.arr, cursor.arr, value_type
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    else:
        method_name = "vulkan_bucket_builder_i32_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (
            keys.arr, values.arr, offsets.arr, output.arr, cursor.arr
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    workspace._mark_native_bucket_builder_backend_active(
        "vulkan_native_bucket_builder", temp_bytes
    )
    workspace._record_native_bucket_builder_plan(
        method_name,
        keys,
        values,
        offsets,
        output,
        value_type,
        call_args,
        n,
        num_bins,
        prog,
        definition,
    )
    return True


def _try_cpu_bucket_builder(keys, values, offsets, output, workspace):
    if current_cfg().arch not in [x64, arm64]:
        return False
    views = tuple(_primitive_view(arr) for arr in (keys, values, offsets, output))
    dense_field_mode = all(view is not None and view.is_dense_field for view in views)
    ndarray_mode = (
        isinstance(keys, Ndarray)
        and isinstance(values, Ndarray)
        and isinstance(offsets, Ndarray)
        and isinstance(output, Ndarray)
    )
    if not (dense_field_mode or ndarray_mode):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cpu_bucket_builder_available"):
        return False
    value_type = _bucket_builder_value_type(values)
    n = keys.shape[0]
    num_bins = offsets.shape[0] - 1
    if workspace._try_native_bucket_builder_plan(
        keys, values, offsets, output, value_type, n, num_bins
    ):
        return True
    definition = BucketBuilderDefinition(
        n, num_bins, values.dtype, getattr(values, "element_shape", ()), _is_opaque_raw_payload(values)
    )
    value_type, n, num_bins = definition.value_type, definition.size, definition.num_bins
    if dense_field_mode:
        value_size = _dtype_nbytes(values.dtype)
        if not (
            views[0].stride == 4
            and views[1].stride == value_size
            and views[2].stride == 4
            and views[3].stride == value_size
            and _prog_has(prog, "cpu_bucket_builder_dense_field")
        ):
            return False
        method_name = "cpu_bucket_builder_dense_field"
        call_args = (
            views[0].snode,
            views[1].snode,
            views[2].snode,
            views[3].snode,
            value_type,
            n,
            num_bins,
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif _prog_has(prog, "cpu_bucket_builder_ndarray"):
        method_name = "cpu_bucket_builder_ndarray"
        call_args = (
            keys.arr, values.arr, offsets.arr, output.arr, value_type
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif value_type == 0:
        method_name = "cpu_bucket_builder_i32_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (
            keys.arr, values.arr, offsets.arr, output.arr
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    else:
        return False
    workspace._mark_native_bucket_builder_backend_active(
        "cpu_native_bucket_builder", temp_bytes
    )
    workspace._record_native_bucket_builder_plan(
        method_name,
        keys,
        values,
        offsets,
        output,
        value_type,
        call_args,
        n,
        num_bins,
        prog,
        definition,
    )
    return True


def _bucket_builder_kernel(keys, values, offsets, output, workspace, num_bins):
    n = keys.shape[0]
    if isinstance(keys, Ndarray):
        if values.dtype != i32:
            raise RuntimeError(
                "experimental_bucket_builder() kernel fallback currently supports "
                "only ti.i32 ndarray values; select a native backend for wider values."
            )
        cursor = workspace._get_cursor_ndarray(num_bins)
        bucket_count_i32_ndarray(keys, offsets, n, num_bins)
        PrefixSumExecutor(num_bins + 1).run(offsets)
        bucket_copy_offsets_to_cursor_ndarray(offsets, cursor, num_bins)
        bucket_scatter_i32_ndarray(keys, values, cursor, output, n, num_bins)
    else:
        if values.dtype != i32:
            raise RuntimeError(
                "experimental_bucket_builder() field helper fallback currently "
                "supports only ti.i32 values; select a native dense field "
                "backend for wider values."
            )
        cursor = workspace._get_cursor_field(num_bins)
        bucket_count_i32_field(keys, offsets, n, num_bins)
        if current_cfg().arch in [x64, arm64]:
            bucket_prefix_offsets_i32_field_serial(offsets, num_bins)
        else:
            scanner = workspace._get_scanner(num_bins + 1)
            scanner.run(offsets)
        bucket_copy_offsets_to_cursor_field(offsets, cursor, num_bins)
        bucket_scatter_i32_field(keys, values, cursor, output, n, num_bins)


def experimental_bucket_builder(
    keys, values, offsets, output, *, method="auto", workspace=None
):
    """Build fixed-bin bucket ranges and compacted values.

    ``keys[i]`` is interpreted as a bucket id. Valid ids are in
    ``[0, offsets.shape[0] - 1)``. Invalid keys are ignored. On return,
    ``offsets`` has length ``num_bins + 1`` and stores exclusive bucket
    ranges; ``output[offsets[b]:offsets[b + 1]]`` contains values for bucket
    ``b`` in an unspecified order. Native ndarray mode treats StructNdarray
    values as opaque raw payloads.
    """

    _warn_cuda_toolkit_reference_method(method)
    reject_unsupported_automatic_ad("bucket_builder")
    if _is_struct_tensor_member_view(values) or _is_struct_tensor_member_view(output):
        _check_matching_struct_tensor_member_views(
            "experimental_bucket_builder()", values, output
        )
        if not (
            isinstance(keys, Ndarray)
            and isinstance(offsets, Ndarray)
            and keys.dtype == i32
            and offsets.dtype == i32
        ):
            raise TypeError(
                "experimental_bucket_builder() whole tensor member views "
                "require ti.ndarray i32 keys and offsets."
            )
        n = keys.shape[0]
        num_bins = offsets.shape[0] - 1
        if values.shape[0] != n or output.shape[0] < n or num_bins <= 0:
            raise ValueError(
                "experimental_bucket_builder() keys, values, offsets, and "
                "output sizes are incompatible."
            )
        if workspace is None:
            workspace = _get_default_workspace(
                "bucket_builder",
                (keys, values, offsets, output),
                ("bucket_builder", method, int(n), int(num_bins)),
                lambda: BucketBuilderWorkspace(max_items=n, max_bins=num_bins),
            )
        workspace.check_shape(n, num_bins)
        copy_method = _native_copy_method_for_current_arch(method)
        order_in, order_out = _prepare_order_apply_pair(workspace, n)
        experimental_bucket_builder(
            keys,
            order_in,
            offsets,
            order_out,
            method=method,
            workspace=workspace,
        )
        _apply_order_to_values(
            values,
            order_out,
            output,
            copy_method=copy_method,
            workspace=workspace,
            use_temp=False,
        )
        return workspace

    if workspace is not None and isinstance(workspace, BucketBuilderWorkspace):
        if workspace._try_hot_bucket_builder_replay(
            keys, values, offsets, output, method
        ):
            return workspace
        aggregation_backend = _aggregation_backend_for_method(
            method,
            cuda_native=("cuda_device",),
            cuda_two_level=("cuda_two_level",),
            vulkan_native=("vulkan_native",),
            vulkan_two_level=("vulkan_two_level",),
            cpu_native=("cpu_native",),
            cpu_two_level=("cpu_two_level",),
        )
        if aggregation_backend in (
            "cuda_native",
            "cuda_two_level",
            "vulkan_native",
            "vulkan_two_level",
            "cpu_native",
            "cpu_two_level",
        ):
            signature = _bucket_builder_replay_signature(keys, values, offsets)
            if signature is not None:
                value_type, n, num_bins = signature
                if workspace._try_native_bucket_builder_plan(
                    keys, values, offsets, output, value_type, n, num_bins
                ):
                    return workspace

    _check_bucket_builder_request(keys, values, offsets, output, method, workspace)
    n = keys.shape[0]
    num_bins = offsets.shape[0] - 1
    if workspace is None:
        workspace = _get_default_workspace(
            "bucket_builder",
            (keys, values, offsets, output),
            ("bucket_builder", method, int(n), int(num_bins)),
            lambda: BucketBuilderWorkspace(max_items=n, max_bins=num_bins),
        )
    workspace.check_shape(n, num_bins)
    aggregation_backend = _aggregation_backend_for_method(
        method,
        cuda_native=("cuda_device",),
        cuda_two_level=("cuda_two_level",),
        vulkan_native=("vulkan_native",),
        vulkan_two_level=("vulkan_two_level",),
        cpu_native=("cpu_native",),
        cpu_two_level=("cpu_two_level",),
    )
    if _workspace_uses_default_cache(workspace) and aggregation_backend in (
        "cuda_native",
        "cuda_two_level",
        "vulkan_native",
        "vulkan_two_level",
        "cpu_native",
        "cpu_two_level",
    ):
        signature = _bucket_builder_replay_signature(keys, values, offsets)
        if signature is not None:
            value_type, n, num_bins = signature
            if workspace._try_native_bucket_builder_plan(
                keys, values, offsets, output, value_type, n, num_bins
            ):
                return workspace
    if aggregation_backend in ("cuda_native", "cuda_two_level") and _try_cuda_device_bucket_builder(
        keys, values, offsets, output, workspace, num_bins
    ):
        return workspace
    if method in ("cuda_device", "cuda_two_level"):
        raise RuntimeError(
            f"experimental_bucket_builder() method='{method}' requires CUDA "
            "ndarray or dense field inputs and the CUDA Driver bucket-builder "
            "provider."
        )
    if aggregation_backend in ("vulkan_native", "vulkan_two_level") and _try_vulkan_bucket_builder(
        keys, values, offsets, output, workspace, num_bins
    ):
        return workspace
    if method in ("vulkan_native", "vulkan_two_level"):
        raise RuntimeError(
            f"experimental_bucket_builder() method='{method}' requires Vulkan "
            "ndarray or contiguous dense field inputs and available native "
            "bucket-builder shaders."
        )
    if aggregation_backend in ("cpu_native", "cpu_two_level") and _try_cpu_bucket_builder(
        keys, values, offsets, output, workspace
    ):
        return workspace
    if method in ("cpu_native", "cpu_two_level"):
        raise RuntimeError(
            f"experimental_bucket_builder() method='{method}' requires CPU ndarray "
            "or contiguous dense field inputs and available native bucket-builder "
            "support."
        )
    if method in ("kernel", "field_kernel", "auto", "two_level"):
        if _should_record_legacy_helper_fallback(method):
            _record_legacy_helper_fallback(
                "experimental_bucket_builder()", method, "field_kernel"
            )
        _bucket_builder_kernel(keys, values, offsets, output, workspace, num_bins)
        return workspace
    raise RuntimeError("experimental_bucket_builder() could not find an available backend.")


def _check_grouped_reduce_request(keys, values, output, op, method, workspace):
    if method not in _SUPPORTED_GROUPED_REDUCE_METHODS:
        raise NotImplementedError(f"grouped reduce method '{method}' is not implemented.")
    if op not in _SUPPORTED_GROUPED_REDUCE_OPS:
        raise ValueError(
            f"grouped reduce op must be one of {sorted(_SUPPORTED_GROUPED_REDUCE_OPS)}."
        )
    if not (_is_1d(keys) and _is_1d(values) and _is_1d(output)):
        raise ValueError("experimental_grouped_reduce() expects 1D keys, values, and output.")
    keys_is_member = _is_struct_scalar_member_view(keys)
    values_is_member = _is_struct_scalar_member_view(values)
    output_is_member = _is_struct_scalar_member_view(output)
    _check_no_struct_numeric_payload(
        "experimental_grouped_reduce()", keys, values, output
    )
    if keys.dtype != i32:
        raise TypeError("experimental_grouped_reduce() currently expects ti.i32 keys.")
    if values.dtype != output.dtype:
        raise TypeError("experimental_grouped_reduce() values and output dtype must match.")
    views = tuple(_primitive_view(arr) for arr in (keys, values, output))
    dense_field_native_mode = (
        all(view is not None and view.is_dense_field for view in views)
        and method
        in (
            "auto",
            "cuda_device",
            "cuda_segmented",
            "cuda_two_level",
            "vulkan_native",
            "vulkan_segmented",
            "vulkan_two_level",
            "segmented",
            "two_level",
            "cpu_native",
            "cpu_two_level",
        )
    )
    ndarray_mode = (
        isinstance(keys, Ndarray)
        or keys_is_member
        or isinstance(values, Ndarray)
        or values_is_member
        or isinstance(output, Ndarray)
        or output_is_member
    )
    supported_dtypes = (
        _GROUPED_REDUCE_VALUE_DTYPES
        if ndarray_mode or dense_field_native_mode
        else _GROUPED_REDUCE_FIELD_DTYPES
    )
    if values.dtype not in supported_dtypes:
        if ndarray_mode:
            raise TypeError(
                "experimental_grouped_reduce() ndarray mode currently supports "
                "ti.u32, ti.i32, ti.f32, ti.u64, ti.i64, and ti.f64 values."
            )
        raise TypeError("experimental_grouped_reduce() field mode currently supports ti.i32 values.")
    if keys.shape[0] != values.shape[0]:
        raise ValueError("experimental_grouped_reduce() keys and values sizes must match.")
    if output.shape[0] <= 0:
        raise ValueError("experimental_grouped_reduce() output must contain at least one group.")
    if ndarray_mode:
        if not (
            (isinstance(keys, Ndarray) or keys_is_member)
            and (isinstance(values, Ndarray) or values_is_member)
            and (isinstance(output, Ndarray) or output_is_member)
        ):
            raise TypeError(
                "experimental_grouped_reduce() ndarray mode requires keys, values, "
                "and output all to be ti.ndarray, except that scalar keys, "
                "values, and output may be StructNdarray scalar member views."
            )
    if workspace is not None and not isinstance(workspace, GroupedReduceWorkspace):
        raise TypeError("workspace must be a GroupedReduceWorkspace instance or None.")


def _grouped_reduce_value_type(dtype):
    if dtype in _GROUPED_REDUCE_VALUE_TYPE:
        return _GROUPED_REDUCE_VALUE_TYPE[dtype]
    raise TypeError("unsupported grouped_reduce dtype")


def _grouped_reduce_replay_signature(keys, values, output, op):
    value_type = _GROUPED_REDUCE_VALUE_TYPE.get(
        getattr(values, "dtype", getattr(values, "scalar_dtype", None))
    )
    op_id = _SUPPORTED_GROUPED_REDUCE_OPS.get(op)
    n = _shape0_or_none(keys)
    num_groups = _shape0_or_none(output)
    if value_type is None or op_id is None or n is None or num_groups is None:
        return None
    return value_type, op_id, n, num_groups


def _try_cuda_device_grouped_reduce(
    keys, values, output, workspace, num_groups, op, *, segmented=False
):
    if current_cfg().arch != cuda:
        return False
    views = tuple(_primitive_view(arr) for arr in (keys, values, output))
    dense_field_mode = all(view is not None and view.is_dense_field for view in views)
    keys_is_member = _is_struct_scalar_member_view(keys)
    values_is_member = _is_struct_scalar_member_view(values)
    output_is_member = _is_struct_scalar_member_view(output)
    if not dense_field_mode and not (
        (isinstance(keys, Ndarray) or keys_is_member)
        and (isinstance(values, Ndarray) or values_is_member)
        and (isinstance(output, Ndarray) or output_is_member)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cuda_device_grouped_reduce_available"):
        return False
    value_type = _grouped_reduce_value_type(values.dtype)
    op_id = _SUPPORTED_GROUPED_REDUCE_OPS[op]
    n = keys.shape[0]
    backend = "cuda_device_two_level" if segmented else "cuda_device_atomic"
    if workspace._try_native_grouped_reduce_plan(
        backend, keys, values, output, value_type, op_id, n, num_groups
    ):
        return True

    definition = GroupedReduceDefinition(n, num_groups, values.dtype, op)
    value_type, op_id = definition.value_type, definition.op_id
    n, num_groups = definition.size, definition.num_groups

    def finish(method_name, call_args, temp_bytes):
        workspace._mark_native_grouped_reduce_backend_active(backend, temp_bytes)
        workspace._record_native_grouped_reduce_plan(
            backend,
            method_name,
            keys,
            values,
            output,
            value_type,
            op_id,
            call_args,
            n,
            num_groups,
            prog,
            definition,
        )
        return True
    if dense_field_mode:
        if segmented:
            return False
        value_size = _dtype_nbytes(values.dtype)
        if not (
            views[0].stride == 4
            and views[1].stride == value_size
            and views[2].stride == value_size
            and _prog_has(prog, "cuda_device_grouped_reduce_atomic_dense_field")
        ):
            return False
        call_args = (
            views[0].snode,
            views[1].snode,
            views[2].snode,
            value_type,
            n,
            num_groups,
            op_id,
        )
        temp_bytes = _prog_method(
            prog, "cuda_device_grouped_reduce_atomic_dense_field"
        )(*call_args)
        return finish(
            "cuda_device_grouped_reduce_atomic_dense_field", call_args, temp_bytes
        )
    if (keys_is_member or values_is_member or output_is_member) and _prog_has(
        prog, "cuda_device_grouped_reduce_atomic_strided_keys_ndarray"
    ):
        # CUDA's segmented/two-level entry already executes zero + atomic
        # scatter. Bind that actual implementation without allocating the
        # unused offsets, reordered values and cursor of a bucket plan.
        keys_arr, keys_offset, keys_stride = _scalar_ndarray_payload(keys)
        values_arr, values_offset, values_stride = _scalar_ndarray_payload(values)
        output_arr, output_offset, output_stride = _scalar_ndarray_payload(output)
        call_args = (
            keys_arr,
            values_arr,
            output_arr,
            value_type,
            keys_offset,
            keys_stride,
            values_offset,
            values_stride,
            output_offset,
            output_stride,
            op_id,
        )
        temp_bytes = _prog_method(
            prog, "cuda_device_grouped_reduce_atomic_strided_keys_ndarray"
        )(*call_args)
        return finish(
            "cuda_device_grouped_reduce_atomic_strided_keys_ndarray",
            call_args,
            temp_bytes,
        )
    if keys_is_member or values_is_member or output_is_member:
        return False
    if _prog_has(prog, "cuda_device_grouped_reduce_atomic_ndarray"):
        call_args = (keys.arr, values.arr, output.arr, value_type, op_id)
        temp_bytes = _prog_method(
            prog, "cuda_device_grouped_reduce_atomic_ndarray"
        )(*call_args)
        return finish(
            "cuda_device_grouped_reduce_atomic_ndarray", call_args, temp_bytes
        )
    return False


def _try_vulkan_grouped_reduce(
    keys, values, output, workspace, num_groups, op, *, segmented=False
):
    if current_cfg().arch != vulkan:
        return False
    views = tuple(_primitive_view(arr) for arr in (keys, values, output))
    dense_field_mode = all(view is not None and view.is_dense_field for view in views)
    keys_is_member = _is_struct_scalar_member_view(keys)
    values_is_member = _is_struct_scalar_member_view(values)
    output_is_member = _is_struct_scalar_member_view(output)
    if (keys_is_member or values_is_member or output_is_member) and segmented:
        return False
    if not dense_field_mode and not (
        (isinstance(keys, Ndarray) or keys_is_member)
        and (isinstance(values, Ndarray) or values_is_member)
        and (isinstance(output, Ndarray) or output_is_member)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if not _prog_available(prog, "vulkan_grouped_reduce_available"):
        return False
    value_type = _grouped_reduce_value_type(values.dtype)
    if not segmented and not _prog_value_available(
        prog, "vulkan_grouped_reduce_atomic_value_type_available", value_type
    ):
        return False
    if segmented and not _prog_value_available(
        prog, "vulkan_grouped_reduce_value_type_available", value_type
    ):
        return False
    op_id = _SUPPORTED_GROUPED_REDUCE_OPS[op]
    n = keys.shape[0]
    backend = "vulkan_native_two_level" if segmented else "vulkan_native_atomic"
    if workspace._try_native_grouped_reduce_plan(
        backend, keys, values, output, value_type, op_id, n, num_groups
    ):
        return True

    definition = GroupedReduceDefinition(n, num_groups, values.dtype, op)
    value_type, op_id = definition.value_type, definition.op_id
    n, num_groups = definition.size, definition.num_groups

    def finish(method_name, call_args, temp_bytes):
        workspace._mark_native_grouped_reduce_backend_active(backend, temp_bytes)
        workspace._record_native_grouped_reduce_plan(
            backend,
            method_name,
            keys,
            values,
            output,
            value_type,
            op_id,
            call_args,
            n,
            num_groups,
            prog,
            definition,
        )
        return True

    if dense_field_mode:
        if segmented:
            return False
        value_size = _dtype_nbytes(values.dtype)
        if not (
            views[0].stride == 4
            and views[1].stride == value_size
            and views[2].stride == value_size
            and _prog_has(prog, "vulkan_grouped_reduce_atomic_dense_field")
        ):
            return False
        call_args = (
            views[0].snode,
            views[1].snode,
            views[2].snode,
            value_type,
            n,
            num_groups,
            op_id,
        )
        temp_bytes = _prog_method(
            prog, "vulkan_grouped_reduce_atomic_dense_field"
        )(*call_args)
        return finish(
            "vulkan_grouped_reduce_atomic_dense_field", call_args, temp_bytes
        )
    if (
        (keys_is_member or values_is_member or output_is_member)
        and not segmented
        and _prog_has(prog, "vulkan_grouped_reduce_atomic_strided_keys_ndarray")
    ):
        keys_arr, keys_offset, keys_stride = _scalar_ndarray_payload(keys)
        values_arr, values_offset, values_stride = _scalar_ndarray_payload(values)
        output_arr, output_offset, output_stride = _scalar_ndarray_payload(output)
        call_args = (
            keys_arr,
            values_arr,
            output_arr,
            value_type,
            keys_offset,
            keys_stride,
            values_offset,
            values_stride,
            output_offset,
            output_stride,
            op_id,
        )
        temp_bytes = _prog_method(
            prog, "vulkan_grouped_reduce_atomic_strided_keys_ndarray"
        )(*call_args)
        return finish(
            "vulkan_grouped_reduce_atomic_strided_keys_ndarray",
            call_args,
            temp_bytes,
        )
    if keys_is_member or values_is_member or output_is_member:
        return False
    if not segmented and _prog_has(prog, "vulkan_grouped_reduce_atomic_ndarray"):
        call_args = (keys.arr, values.arr, output.arr, value_type, op_id)
        temp_bytes = _prog_method(
            prog, "vulkan_grouped_reduce_atomic_ndarray"
        )(*call_args)
        return finish(
            "vulkan_grouped_reduce_atomic_ndarray", call_args, temp_bytes
        )
    if not segmented and value_type == 0 and _prog_has(
        prog, "vulkan_grouped_reduce_i32_atomic_ndarray"
    ):
        call_args = (keys.arr, values.arr, output.arr, op_id)
        temp_bytes = _prog_method(
            prog, "vulkan_grouped_reduce_i32_atomic_ndarray"
        )(*call_args)
        return finish(
            "vulkan_grouped_reduce_i32_atomic_ndarray", call_args, temp_bytes
        )
    if segmented and _prog_has(prog, "vulkan_grouped_reduce_ndarray"):
        offsets, scratch, cursor = workspace._get_native_buffers_typed(
            n, num_groups, values.dtype
        )
        call_args = (
            keys.arr,
            values.arr,
            output.arr,
            offsets.arr,
            scratch.arr,
            cursor.arr,
            value_type,
            op_id,
        )
        temp_bytes = _prog_method(prog, "vulkan_grouped_reduce_ndarray")(
            *call_args
        )
        return finish("vulkan_grouped_reduce_ndarray", call_args, temp_bytes)
    if segmented and value_type != 0:
        return False
    if not _prog_has(prog, "vulkan_grouped_reduce_i32_ndarray"):
        return False
    offsets, scratch, cursor = workspace._get_native_buffers(n, num_groups)
    call_args = (
        keys.arr,
        values.arr,
        output.arr,
        offsets.arr,
        scratch.arr,
        cursor.arr,
        op_id,
    )
    temp_bytes = _prog_method(prog, "vulkan_grouped_reduce_i32_ndarray")(*call_args)
    return finish("vulkan_grouped_reduce_i32_ndarray", call_args, temp_bytes)


def _stage_grouped_reduce_member_view(
    arr, workspace, role, dtype, n, method, plans
):
    if not _is_struct_scalar_member_view(arr):
        return arr
    staged = workspace._get_staged_member_buffer(role, dtype, n)
    transform_workspace = workspace._get_staged_member_transform_workspace()
    experimental_transform(
        arr,
        staged,
        scale=1,
        bias=0,
        method=_native_copy_method_for_current_arch(method),
        workspace=transform_workspace,
    )
    plan = transform_workspace._native_transform_plan
    workspace._record_staged_child_workspace(transform_workspace)
    if plan is None:
        return None
    plans.append(plan)
    return staged


def _try_vulkan_grouped_reduce_staged(
    keys, values, output, workspace, num_groups, op, method, value_type
):
    if current_cfg().arch != vulkan:
        return False
    if not (
        _is_struct_scalar_member_view(keys)
        or _is_struct_scalar_member_view(values)
        or _is_struct_scalar_member_view(output)
    ):
        return False
    op_id = _SUPPORTED_GROUPED_REDUCE_OPS[op]
    n = keys.shape[0]
    if workspace._try_staged_grouped_reduce_plan_group(
        keys, values, output, method, value_type, op_id, n, num_groups
    ):
        return True
    plans = []
    staged_keys = _stage_grouped_reduce_member_view(
        keys, workspace, "keys", i32, n, method, plans
    )
    staged_values = _stage_grouped_reduce_member_view(
        values, workspace, "values", values.dtype, n, method, plans
    )
    if staged_keys is None or staged_values is None:
        return False
    staged_output = output
    output_is_member = _is_struct_scalar_member_view(output)
    if output_is_member:
        staged_output = workspace._get_staged_member_buffer(
            "output", output.dtype, num_groups
        )
    if not _try_vulkan_grouped_reduce(
        staged_keys,
        staged_values,
        staged_output,
        workspace,
        num_groups,
        op,
        segmented=True,
    ):
        return False
    reduce_plan = workspace._native_grouped_reduce_plan
    if reduce_plan is not None:
        plans.append(reduce_plan)
    if output_is_member:
        transform_workspace = workspace._get_staged_member_transform_workspace()
        experimental_transform(
            staged_output,
            output,
            scale=1,
            bias=0,
            method=_native_copy_method_for_current_arch(method),
            workspace=transform_workspace,
        )
        output_plan = transform_workspace._native_transform_plan
        workspace._record_staged_child_workspace(transform_workspace)
        if output_plan is None:
            return False
        plans.append(output_plan)
    workspace._record_staged_grouped_reduce_plan_group(
        keys, values, output, method, value_type, op_id, n, num_groups, tuple(plans)
    )
    return True


def _try_cpu_grouped_reduce(keys, values, output, workspace, op):
    if current_cfg().arch not in [x64, arm64]:
        return False
    views = tuple(_primitive_view(arr) for arr in (keys, values, output))
    dense_field_mode = all(view is not None and view.is_dense_field for view in views)
    keys_is_member = _is_struct_scalar_member_view(keys)
    values_is_member = _is_struct_scalar_member_view(values)
    output_is_member = _is_struct_scalar_member_view(output)
    if not dense_field_mode and not (
        (isinstance(keys, Ndarray) or keys_is_member)
        and (isinstance(values, Ndarray) or values_is_member)
        and (isinstance(output, Ndarray) or output_is_member)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cpu_grouped_reduce_available"):
        return False
    value_type = _grouped_reduce_value_type(values.dtype)
    op_id = _SUPPORTED_GROUPED_REDUCE_OPS[op]
    n = keys.shape[0]
    num_groups = output.shape[0]
    backend = "cpu_native_two_level"
    if workspace._try_native_grouped_reduce_plan(
        backend, keys, values, output, value_type, op_id, n, num_groups
    ):
        return True

    definition = GroupedReduceDefinition(n, num_groups, values.dtype, op)
    value_type, op_id = definition.value_type, definition.op_id
    n, num_groups = definition.size, definition.num_groups

    def finish(method_name, call_args, temp_bytes):
        workspace._mark_native_grouped_reduce_backend_active(backend, temp_bytes)
        workspace._record_native_grouped_reduce_plan(
            backend,
            method_name,
            keys,
            values,
            output,
            value_type,
            op_id,
            call_args,
            n,
            num_groups,
            prog,
            definition,
        )
        return True

    if dense_field_mode:
        value_size = _dtype_nbytes(values.dtype)
        if not (
            views[0].stride == 4
            and views[1].stride == value_size
            and views[2].stride == value_size
            and _prog_has(prog, "cpu_grouped_reduce_dense_field")
        ):
            return False
        call_args = (
            views[0].snode,
            views[1].snode,
            views[2].snode,
            value_type,
            n,
            num_groups,
            op_id,
        )
        temp_bytes = _prog_method(prog, "cpu_grouped_reduce_dense_field")(*call_args)
        return finish("cpu_grouped_reduce_dense_field", call_args, temp_bytes)
    elif (keys_is_member or values_is_member or output_is_member) and _prog_has(
        prog, "cpu_grouped_reduce_strided_keys_ndarray"
    ):
        keys_arr, keys_offset, keys_stride = _scalar_ndarray_payload(keys)
        values_arr, values_offset, values_stride = _scalar_ndarray_payload(values)
        output_arr, output_offset, output_stride = _scalar_ndarray_payload(output)
        call_args = (
            keys_arr,
            values_arr,
            output_arr,
            value_type,
            keys_offset,
            keys_stride,
            values_offset,
            values_stride,
            output_offset,
            output_stride,
            op_id,
        )
        temp_bytes = _prog_method(
            prog, "cpu_grouped_reduce_strided_keys_ndarray"
        )(*call_args)
        return finish(
            "cpu_grouped_reduce_strided_keys_ndarray", call_args, temp_bytes
        )
    elif keys_is_member or values_is_member or output_is_member:
        return False
    elif _prog_has(prog, "cpu_grouped_reduce_ndarray"):
        call_args = (keys.arr, values.arr, output.arr, value_type, op_id)
        temp_bytes = _prog_method(prog, "cpu_grouped_reduce_ndarray")(*call_args)
        return finish("cpu_grouped_reduce_ndarray", call_args, temp_bytes)
    else:
        if value_type != 0:
            return False
        if not _prog_has(prog, "cpu_grouped_reduce_i32_ndarray"):
            return False
        call_args = (keys.arr, values.arr, output.arr, op_id)
        temp_bytes = _prog_method(prog, "cpu_grouped_reduce_i32_ndarray")(
            *call_args
        )
        return finish("cpu_grouped_reduce_i32_ndarray", call_args, temp_bytes)


def _try_native_dense_matrix_field_grouped_reduce(
    keys, values, output, method, workspace, op
):
    if op != "sum":
        return False
    if not (_is_matrix_field(values) and _is_matrix_field(output)):
        return False
    if method not in ("auto", "cpu_native", "cuda_device", "vulkan_native"):
        return False
    backend = workspace._native_grouped_reduce_backend_for_method(method)
    if backend is None:
        return False
    if not (_is_1d(keys) and _is_1d(values) and _is_1d(output)):
        return False
    if keys.dtype != i32 or keys.shape[0] != values.shape[0]:
        return False
    value_type = _grouped_reduce_value_type(values.dtype)
    op_id = _SUPPORTED_GROUPED_REDUCE_OPS[op]
    n = int(keys.shape[0])
    num_groups = int(output.shape[0])
    if workspace._try_packed_grouped_reduce_plan(
        keys, values, output, method, value_type, op_id, n, num_groups
    ):
        return True

    values_plan_fn = getattr(values, "_native_dense_packed_plan", None)
    output_plan_fn = getattr(output, "_native_dense_packed_plan", None)
    if values_plan_fn is None or output_plan_fn is None:
        return False
    values_plan = values_plan_fn()
    output_plan = output_plan_fn()
    if values_plan is None or output_plan is None:
        return False
    if (
        values_plan[1] != value_type
        or output_plan[1] != value_type
        or values_plan[2] != n
        or output_plan[2] != num_groups
        or values_plan[3] != output_plan[3]
    ):
        return False

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    fill_method = _prog_method(prog, "fill_dense_field_packed")
    if fill_method is None:
        return False
    fill_args = (
        output_plan[0].snode.ptr,
        value_type,
        0,
        num_groups,
        output_plan[3],
    )
    fill_temp_bytes = fill_method(*fill_args)
    fill_plan = _NativePrimitivePlan(
        backend=backend,
        method_name="fill_dense_field_packed",
        objects=(output,),
        semantic_key=(
            "packed_grouped_reduce_zero_fill",
            int(value_type),
            int(num_groups),
            int(output_plan[3]),
        ),
        call_args=fill_args,
        prog=prog,
        value_type=value_type,
        n=num_groups,
    )

    if workspace._packed_scatter_add_workspace is None:
        workspace._packed_scatter_add_workspace = ScatterAddWorkspace(
            max_items=n, max_groups=num_groups
        )
    scatter_workspace = workspace._packed_scatter_add_workspace
    if not _try_native_dense_matrix_field_scatter_add(
        values, keys, output, method, scatter_workspace, value_type
    ):
        return False
    scatter_plan = scatter_workspace._native_scatter_add_plan
    if scatter_plan is None:
        return True
    temp_bytes = max(
        0 if fill_temp_bytes is None else fill_temp_bytes,
        scatter_workspace.workspace_bytes_peak,
    )
    workspace.workspace_bytes_peak = max(workspace.workspace_bytes_peak, temp_bytes)
    workspace._record_packed_grouped_reduce_plan(
        keys,
        values,
        output,
        method,
        value_type,
        op_id,
        n,
        num_groups,
        (fill_plan, scatter_plan),
        temp_bytes,
    )
    return True


def _grouped_reduce_kernel(keys, values, output):
    n = keys.shape[0]
    num_groups = output.shape[0]
    if isinstance(keys, Ndarray):
        grouped_reduce_sum_i32_ndarray(keys, values, output, n, num_groups)
    else:
        grouped_reduce_sum_i32_field(keys, values, output, n, num_groups)


def experimental_grouped_reduce(
    keys, values, output, *, op="sum", method="auto", workspace=None
):
    """Reduce values into fixed groups selected by ``keys``.

    Invalid negative or out-of-range keys are ignored; empty groups produce
    zero. Native ndarray paths support the standard scalar dtype set on CPU and
    CUDA. Vulkan native atomics support i32/u32, f32/f64 when the device exposes
    matching shader buffer float atomic add capabilities, and u64/i64 when the
    device exposes shader buffer int64 atomics; the explicit
    ``method="segmented"`` reuses the native bucket-builder payload path for the
    standard scalar dtype set behind shader capability gates. Field/SNode
    fallback stays in Forge kernels.
    """

    _warn_cuda_toolkit_reference_method(method)
    ad_active = is_tape_active()
    method = native_autodiff_method(
        "grouped_reduce",
        method,
        op=op,
        native_supported=ad_active
        and _can_native_ad_grouped_reduce(keys, values, output, op),
        tape_active=ad_active,
    )

    if _is_struct_tensor_member_view(keys):
        raise TypeError(
            "experimental_grouped_reduce() keys must be scalar; use "
            "arr.field(..., component=...) for vector/matrix key members."
        )
    if _is_matrix_field(values) or _is_matrix_field(output):
        if method not in _SUPPORTED_GROUPED_REDUCE_METHODS:
            raise NotImplementedError(
                f"grouped reduce method '{method}' is not implemented."
            )
        if op not in _SUPPORTED_GROUPED_REDUCE_OPS:
            raise ValueError(
                f"grouped reduce op must be one of {sorted(_SUPPORTED_GROUPED_REDUCE_OPS)}."
            )
        _check_matching_matrix_fields(
            "experimental_grouped_reduce()", values, output, require_same_shape=False
        )
        if not (_is_1d(keys) and _is_1d(values) and _is_1d(output)):
            raise ValueError(
                "experimental_grouped_reduce() expects 1D keys, values, and output."
            )
        if keys.dtype != i32:
            raise TypeError("experimental_grouped_reduce() currently expects ti.i32 keys.")
        if keys.shape[0] != values.shape[0]:
            raise ValueError(
                "experimental_grouped_reduce() keys and values sizes must match."
            )
        if output.shape[0] <= 0:
            raise ValueError(
                "experimental_grouped_reduce() output must contain at least one group."
            )
        if workspace is not None and not isinstance(workspace, GroupedReduceWorkspace):
            raise TypeError("workspace must be a GroupedReduceWorkspace instance or None.")
        if workspace is None:
            workspace = _get_default_workspace(
                "grouped_reduce",
                (keys, values, output),
                ("grouped_reduce", op, method, int(keys.shape[0]), int(output.shape[0])),
                lambda: GroupedReduceWorkspace(
                    max_items=keys.shape[0], max_groups=output.shape[0]
                ),
            )
        workspace.check_shape(keys.shape[0], output.shape[0])
        if keys.shape[0] == 0:
            output.fill(0)
            return workspace
        if _try_native_dense_matrix_field_grouped_reduce(
            keys, values, output, method, workspace, op
        ):
            _record_native_grouped_reduce_ad(keys, values, output, op)
            return workspace
        scatter_method = {
            "cuda_segmented": "cuda_two_level",
            "vulkan_segmented": "vulkan_two_level",
            "segmented": "two_level",
        }.get(method, method)
        if workspace._packed_scatter_add_workspace is None:
            workspace._packed_scatter_add_workspace = ScatterAddWorkspace(
                max_items=keys.shape[0], max_groups=output.shape[0]
            )
        output.fill(0)
        experimental_scatter_add(
            values,
            keys,
            output,
            method=scatter_method,
            workspace=workspace._packed_scatter_add_workspace,
        )
        workspace.workspace_bytes_peak = max(
            workspace.workspace_bytes_peak,
            workspace._packed_scatter_add_workspace.workspace_bytes_peak,
        )
        return workspace
    if _is_struct_tensor_member_view(values) or _is_struct_tensor_member_view(output):
        if method not in _SUPPORTED_GROUPED_REDUCE_METHODS:
            raise NotImplementedError(
                f"grouped reduce method '{method}' is not implemented."
            )
        if op not in _SUPPORTED_GROUPED_REDUCE_OPS:
            raise ValueError(
                f"grouped reduce op must be one of {sorted(_SUPPORTED_GROUPED_REDUCE_OPS)}."
            )
        if workspace is not None and not isinstance(workspace, GroupedReduceWorkspace):
            raise TypeError("workspace must be a GroupedReduceWorkspace instance or None.")
        _check_matching_struct_tensor_member_views(
            "experimental_grouped_reduce()", values, output
        )
        if keys.shape[0] != values.shape[0]:
            raise ValueError(
                "experimental_grouped_reduce() keys and values sizes must match."
            )
        if output.shape[0] <= 0:
            raise ValueError(
                "experimental_grouped_reduce() output must contain at least one group."
            )
        if workspace is None:
            workspace = _get_default_workspace(
                "grouped_reduce",
                (keys, values, output),
                ("grouped_reduce", op, method, int(keys.shape[0]), int(output.shape[0])),
                lambda: GroupedReduceWorkspace(
                    max_items=keys.shape[0], max_groups=output.shape[0]
                ),
            )
        workspace.check_shape(keys.shape[0], output.shape[0])
        value_type = _grouped_reduce_value_type(values.scalar_dtype)
        op_id = _SUPPORTED_GROUPED_REDUCE_OPS[op]
        if workspace._try_native_grouped_reduce_plan_group(
            keys, values, output, method, value_type, op_id
        ):
            return workspace
        backend = workspace._native_grouped_reduce_backend_for_method(method)
        component_plans = []
        component_pairs = tuple(
            zip(
                _struct_tensor_member_components(values),
                _struct_tensor_member_components(output),
            )
        )
        for values_component, output_component in component_pairs:
            workspace._native_grouped_reduce_plan = None
            experimental_grouped_reduce(
                keys,
                values_component,
                output_component,
                op=op,
                method=method,
                workspace=workspace,
            )
            plan = workspace._native_grouped_reduce_plan
            if backend is not None and plan is not None:
                objects, semantic_key = workspace._native_grouped_reduce_request_signature(
                    keys,
                    values_component,
                    output_component,
                    value_type,
                    op_id,
                    keys.shape[0],
                    output.shape[0],
                )
                if _native_plan_request_matches(plan, backend, objects, semantic_key):
                    component_plans.append(plan)
        if len(component_plans) == len(component_pairs):
            workspace._record_native_grouped_reduce_plan_group(
                keys, values, output, method, value_type, op_id, component_plans
            )
        return workspace

    if workspace is not None and isinstance(workspace, GroupedReduceWorkspace):
        if workspace._try_hot_grouped_reduce_replay(
            keys, values, output, method, op
        ):
            _record_native_grouped_reduce_ad(keys, values, output, op)
            return workspace
        aggregation_backend = _aggregation_backend_for_method(
            method,
            cuda_native=("cuda_device",),
            cuda_two_level=("cuda_segmented", "cuda_two_level"),
            vulkan_native=("vulkan_native",),
            vulkan_two_level=("vulkan_segmented", "vulkan_two_level"),
            cpu_native=("cpu_native",),
            cpu_two_level=("cpu_two_level",),
            generic_two_level=("segmented", "two_level"),
        )
        backend = workspace._native_grouped_reduce_backend_for_method(method)
        if aggregation_backend is not None and backend is not None:
            signature = _grouped_reduce_replay_signature(keys, values, output, op)
            if signature is not None:
                value_type, op_id, n, num_groups = signature
                if aggregation_backend == "vulkan_two_level" and workspace._try_staged_grouped_reduce_plan_group(
                    keys, values, output, method, value_type, op_id, n, num_groups
                ):
                    _record_native_grouped_reduce_ad(keys, values, output, op)
                    return workspace
                if workspace._try_native_grouped_reduce_plan(
                    backend, keys, values, output, value_type, op_id, n, num_groups
                ):
                    _record_native_grouped_reduce_ad(keys, values, output, op)
                    return workspace

    _check_grouped_reduce_request(keys, values, output, op, method, workspace)
    n = keys.shape[0]
    num_groups = output.shape[0]
    if workspace is None:
        workspace = _get_default_workspace(
            "grouped_reduce",
            (keys, values, output),
            ("grouped_reduce", op, method, int(n), int(num_groups)),
            lambda: GroupedReduceWorkspace(max_items=n, max_groups=num_groups),
        )
    workspace.check_shape(n, num_groups)
    aggregation_backend = _aggregation_backend_for_method(
        method,
        cuda_native=("cuda_device",),
        cuda_two_level=("cuda_segmented", "cuda_two_level"),
        vulkan_native=("vulkan_native",),
        vulkan_two_level=("vulkan_segmented", "vulkan_two_level"),
        cpu_native=("cpu_native",),
        cpu_two_level=("cpu_two_level",),
        generic_two_level=("segmented", "two_level"),
    )
    backend = workspace._native_grouped_reduce_backend_for_method(method)
    if (
        _workspace_uses_default_cache(workspace)
        and aggregation_backend is not None
        and backend is not None
    ):
        signature = _grouped_reduce_replay_signature(keys, values, output, op)
        if signature is not None:
            value_type, op_id, n, num_groups = signature
            if workspace._try_native_grouped_reduce_plan(
                backend, keys, values, output, value_type, op_id, n, num_groups
            ):
                _record_native_grouped_reduce_ad(keys, values, output, op)
                return workspace
    if aggregation_backend == "cuda_native" and _try_cuda_device_grouped_reduce(
        keys, values, output, workspace, num_groups, op, segmented=False
    ):
        _record_native_grouped_reduce_ad(keys, values, output, op)
        return workspace
    if aggregation_backend == "cuda_two_level" and _try_cuda_device_grouped_reduce(
        keys, values, output, workspace, num_groups, op, segmented=True
    ):
        _record_native_grouped_reduce_ad(keys, values, output, op)
        return workspace
    if method in ("cuda_segmented", "cuda_two_level"):
        raise RuntimeError(
            f"experimental_grouped_reduce() method='{method}' requires CUDA "
            "ndarray inputs and CUDA toolkit two-level grouped-reduce support."
        )
    if method == "cuda_device":
        raise RuntimeError(
            "experimental_grouped_reduce() method='cuda_device' requires CUDA "
            "ndarray or contiguous dense field inputs and CUDA toolkit "
            "grouped-reduce support."
        )
    if aggregation_backend == "vulkan_native" and _try_vulkan_grouped_reduce(
        keys, values, output, workspace, num_groups, op, segmented=False
    ):
        _record_native_grouped_reduce_ad(keys, values, output, op)
        return workspace
    if aggregation_backend == "vulkan_two_level" and _try_vulkan_grouped_reduce_staged(
        keys,
        values,
        output,
        workspace,
        num_groups,
        op,
        method,
        _grouped_reduce_value_type(values.dtype),
    ):
        _record_native_grouped_reduce_ad(keys, values, output, op)
        return workspace
    if aggregation_backend == "vulkan_two_level" and _try_vulkan_grouped_reduce(
        keys, values, output, workspace, num_groups, op, segmented=True
    ):
        _record_native_grouped_reduce_ad(keys, values, output, op)
        return workspace
    if method in ("vulkan_segmented", "vulkan_two_level"):
        raise RuntimeError(
            f"experimental_grouped_reduce() method='{method}' requires Vulkan "
            "ndarray inputs and available native two-level grouped-reduce shaders."
        )
    if method == "vulkan_native":
        raise RuntimeError(
            "experimental_grouped_reduce() method='vulkan_native' requires Vulkan "
            "ndarray or contiguous dense field inputs and available native "
            "grouped-reduce shaders."
        )
    if aggregation_backend in ("cpu_native", "cpu_two_level") and _try_cpu_grouped_reduce(
        keys, values, output, workspace, op
    ):
        _record_native_grouped_reduce_ad(keys, values, output, op)
        return workspace
    if method in ("cpu_native", "cpu_two_level"):
        raise RuntimeError(
            f"experimental_grouped_reduce() method='{method}' requires CPU ndarray "
            "or contiguous dense field inputs and available native grouped-reduce "
            "support."
        )
    if method in ("segmented", "two_level"):
        raise RuntimeError(
            f"experimental_grouped_reduce() method='{method}' requires CUDA, "
            "Vulkan, or CPU ndarray native grouped-reduce support."
        )
    if (
        _is_struct_scalar_member_view(keys)
        or _is_struct_scalar_member_view(values)
        or _is_struct_scalar_member_view(output)
    ):
        raise RuntimeError(
            "experimental_grouped_reduce() StructNdarray member views require "
            "an available native ndarray backend; field/kernel fallback cannot "
            "consume strided member views."
        )
    if method in ("kernel", "field_kernel", "auto"):
        if values.dtype != i32:
            raise RuntimeError(
                "experimental_grouped_reduce() field helper fallback currently "
                "supports only ti.i32 values; select a native dense field "
                "backend for wider values."
            )
        if _should_record_legacy_helper_fallback(method):
            _record_legacy_helper_fallback(
                "experimental_grouped_reduce()", method, "field_kernel"
            )
        _grouped_reduce_kernel(keys, values, output)
        return workspace
    raise RuntimeError("experimental_grouped_reduce() could not find an available backend.")


def parallel_sort(keys, values=None):
    """Compatibility wrapper for the legacy public sorting API."""

    sort(keys, values, stable=True, method="legacy", precision="exact")


@data_oriented
class PrefixSumExecutor:
    """Parallel Prefix Sum (Scan) Helper

    Use this helper to perform an inclusive in-place's parallel prefix sum.

    References:
        https://developer.download.nvidia.com/compute/cuda/1.1-Beta/x86_website/projects/scan/doc/scan.pdf
        https://github.com/NVIDIA/cuda-samples/blob/master/Samples/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu
    """

    def __init__(self, length):
        self.sorting_length = length

        BLOCK_SZ = 256 if current_cfg().arch == cuda and length >= 65536 else 64
        self.block_sz = BLOCK_SZ
        GRID_SZ = int((length + BLOCK_SZ - 1) / BLOCK_SZ)

        # Buffer position and length
        # This is a single buffer implementation for ease of aot usage
        ele_num = length
        self.ele_nums = [ele_num]
        start_pos = 0
        self.ele_nums_pos = [start_pos]

        while ele_num > 1:
            ele_num = int((ele_num + BLOCK_SZ - 1) / BLOCK_SZ)
            self.ele_nums.append(ele_num)
            start_pos += BLOCK_SZ * ele_num
            self.ele_nums_pos.append(start_pos)

        self.workspace_length = start_pos
        self.large_arr = None
        self._native_scan_plan = None
        self._native_scan_plans = {}
        self._native_scan_plan_group = None
        self._native_scan_plan_groups = {}

    def _ensure_large_arr(self):
        if self.large_arr is None:
            self.large_arr = field(i32, shape=self.workspace_length)
        return self.large_arr

    def _native_scan_backend_for_arch(self):
        arch = current_cfg().arch
        if arch == cuda:
            return "cuda_device"
        if arch == vulkan:
            return "vulkan_native"
        if arch in [x64, arm64]:
            return "cpu_native"
        return None

    def _try_native_scan_plan(self, input_arr):
        backend = self._native_scan_backend_for_arch()
        return _try_native_plan_from_cache(
            self._native_scan_plan,
            self._native_scan_plans,
            backend,
            (input_arr,),
            lambda plan, _temp_bytes: setattr(self, "_native_scan_plan", plan),
            (self.sorting_length,),
        )

    def _try_native_scan_plan_group(self, input_arr):
        backend = self._native_scan_backend_for_arch()
        return _try_native_component_plan_group(
            self._native_scan_plan_groups,
            backend,
            (input_arr,),
            (self.sorting_length,),
            self._activate_native_scan_plan_group,
            current_group=self._native_scan_plan_group,
        )

    def _activate_native_scan_plan_group(self, group, _temp_bytes):
        self._native_scan_plan_group = group
        if group.plans:
            self._native_scan_plan = group.plans[-1]

    def _record_native_scan_plan_raw(
        self, backend, method_name, input_arr, value_type, n, call_args, prog, definition=None
    ):
        plan = _record_native_primitive_plan(
            self._native_scan_plans,
            backend,
            method_name,
            (input_arr,),
            (self.sorting_length,),
            call_args,
            prog,
            value_type,
            n,
            definition=definition,
        )
        self._native_scan_plan = plan

    def _record_native_scan_plan_group(self, input_arr, plans):
        backend = self._native_scan_backend_for_arch()
        self._native_scan_plan_group = _record_native_component_plan_group(
            self._native_scan_plan_groups,
            backend,
            (input_arr,),
            (self.sorting_length,),
            plans,
        )

    def _try_native_dense_matrix_field_scan(self, input_arr):
        if not _is_matrix_field(input_arr) or not _is_1d(input_arr):
            return False
        plan_fn = getattr(input_arr, "_native_dense_packed_plan", None)
        if plan_fn is None:
            return False
        plan = plan_fn()
        if plan is None:
            return False
        first_component, value_type, n, lane_count = plan
        if n != self.sorting_length:
            return False

        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        impl.get_runtime().materialize()
        prog = impl.get_runtime().prog
        arch = current_cfg().arch
        if arch == cuda:
            backend = "cuda_device"
            if not _prog_available(prog, "cuda_device_scan_available"):
                return False
            method_name = "cuda_device_inclusive_scan_dense_field_packed"
        elif arch == vulkan:
            backend = "vulkan_native"
            if not _prog_available(prog, "vulkan_scan_available"):
                return False
            if not _prog_value_available(
                prog, "vulkan_scan_value_type_available", value_type
            ):
                return False
            method_name = "vulkan_inclusive_scan_dense_field_packed"
        elif arch in (x64, arm64):
            backend = "cpu_native"
            if not _prog_available(prog, "cpu_scan_available"):
                return False
            method_name = "cpu_inclusive_scan_dense_field_packed"
        else:
            return False
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        call_args = (first_component.snode.ptr, value_type, n, lane_count)
        method(*call_args)
        self._record_native_scan_plan_raw(
            backend, method_name, input_arr, value_type, n, call_args, prog
        )
        return True

    def _try_native_scalar_scan(self, input_arr, backend, prefix):
        view = _primitive_view(input_arr)
        if view is None or not (view.is_native_numeric_dense or view.is_dense_field):
            return False
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        if view.is_dense_field:
            impl.get_runtime().materialize()
        prog = impl.get_runtime().prog
        if not _prog_available(prog, prefix + "_scan_available"):
            return False
        definition = ScanDefinition(view.num_elements, view.dtype)
        if backend == "vulkan_native" and not _prog_value_available(
            prog, "vulkan_scan_value_type_available", definition.value_type
        ):
            return False
        if view.is_dense_field:
            suffix = "dense_field"
            call_args = (view.snode, definition.value_type, definition.size)
        elif view.is_struct_scalar_member:
            suffix = "member_ndarray"
            call_args = (view.payload_arr, definition.value_type, view.offset, view.stride)
        else:
            suffix = "ndarray"
            call_args = (view.payload_arr, definition.value_type)
        method_name = prefix + "_inclusive_scan_" + suffix
        method = _prog_method(prog, method_name)
        if method is None:
            return False
        method(*call_args)
        self._record_native_scan_plan_raw(
            backend, method_name, input_arr, definition.value_type, definition.size,
            call_args, prog, definition=definition,
        )
        return True

    def _try_cuda_device_scan(self, input_arr):
        return current_cfg().arch == cuda and self._try_native_scalar_scan(input_arr, "cuda_device", "cuda_device")

    def _try_vulkan_native_scan(self, input_arr):
        return current_cfg().arch == vulkan and self._try_native_scalar_scan(input_arr, "vulkan_native", "vulkan")

    def _try_cpu_native_scan(self, input_arr):
        return current_cfg().arch in (x64, arm64) and self._try_native_scalar_scan(input_arr, "cpu_native", "cpu")

    def _run_field_workspace(self, large_arr):
        ele_nums = self.ele_nums
        ele_nums_pos = self.ele_nums_pos
        if current_cfg().arch == cuda:
            inclusive_add = warp_shfl_up_i32
            use_cuda_large_scan = self.block_sz == 256
            scan_kernel = scan_add_inclusive_cuda if use_cuda_large_scan else scan_add_inclusive
            uniform_kernel = uniform_add_cuda if use_cuda_large_scan else uniform_add
        elif current_cfg().arch == vulkan:
            inclusive_add = subgroup.inclusive_add
            use_cuda_large_scan = False
            scan_kernel = scan_add_inclusive
            uniform_kernel = uniform_add
        else:
            raise RuntimeError(f"{str(current_cfg().arch)} is not supported for prefix sum.")

        for i in range(len(ele_nums) - 1):
            single_block = i == len(ele_nums) - 2
            if use_cuda_large_scan:
                scan_kernel(large_arr, ele_nums_pos[i], ele_nums_pos[i + 1], single_block)
            else:
                scan_kernel(
                    large_arr,
                    ele_nums_pos[i],
                    ele_nums_pos[i + 1],
                    single_block,
                    inclusive_add,
                )

        for i in range(len(ele_nums) - 3, -1, -1):
            uniform_kernel(large_arr, ele_nums_pos[i], ele_nums_pos[i + 1])

    def run(self, input_arr):
        if is_fwd_mode_active():
            raise RuntimeError(
                "PrefixSumExecutor.run() does not support ti.ad.FwdMode(); "
                "run scan outside forward automatic differentiation"
            )
        length = self.sorting_length
        record_scan_ad = _ensure_native_scan_ad_supported(input_arr)

        if _is_matrix_field(input_arr):
            if self._try_native_scan_plan(input_arr):
                if record_scan_ad:
                    _record_native_scan_ad(input_arr)
                return
            if self._try_native_dense_matrix_field_scan(input_arr):
                if record_scan_ad:
                    _record_native_scan_ad(input_arr)
                return
            if self._try_native_scan_plan_group(input_arr):
                if record_scan_ad:
                    _record_native_scan_ad(input_arr)
                return
            if input_arr.dtype not in _SCAN_VALUE_DTYPES:
                raise RuntimeError(
                    "PrefixSumExecutor vector/matrix field input supports "
                    "only ti.i32/ti.u32/ti.f32/ti.i64/ti.u64/ti.f64."
                )
            backend = self._native_scan_backend_for_arch()
            component_plans = []
            components = tuple(_matrix_field_components(input_arr))
            for component in components:
                self.run(component)
                plan = self._native_scan_plan
                if (
                    backend is not None
                    and plan is not None
                    and _native_plan_request_matches(
                        plan, backend, (component,), (self.sorting_length,)
                    )
                ):
                    component_plans.append(plan)
            if len(component_plans) == len(components):
                self._record_native_scan_plan_group(input_arr, component_plans)
            return

        if self._try_native_scan_plan(input_arr):
            if record_scan_ad:
                _record_native_scan_ad(input_arr)
            return

        view = _primitive_view(input_arr)

        if view is not None and view.is_struct_tensor_member:
            if view.dtype not in _SCAN_VALUE_DTYPES:
                raise RuntimeError(
                    "PrefixSumExecutor ndarray input supports only "
                    "ti.i32/ti.u32/ti.f32/ti.i64/ti.u64/ti.f64."
                )
            if self._try_native_scan_plan_group(input_arr):
                return
            backend = self._native_scan_backend_for_arch()
            component_plans = []
            components = tuple(_struct_tensor_member_components(input_arr))
            for component in components:
                self.run(component)
                plan = self._native_scan_plan
                if (
                    backend is not None
                    and plan is not None
                    and _native_plan_request_matches(
                        plan, backend, (component,), (self.sorting_length,)
                    )
                ):
                    component_plans.append(plan)
            if len(component_plans) == len(components):
                self._record_native_scan_plan_group(input_arr, component_plans)
            return

        if view is not None:
            if view.storage == "struct_ndarray":
                _reject_struct_numeric_primitive("PrefixSumExecutor.run()")
            if (
                view.is_native_numeric_dense or view.is_dense_field
            ) and view.dtype not in _SCAN_VALUE_DTYPES:
                raise RuntimeError(
                    "PrefixSumExecutor ndarray input supports only "
                    "ti.i32/ti.u32/ti.f32/ti.i64/ti.u64/ti.f64."
                )
        elif input_arr.dtype != i32:
            raise RuntimeError(
                "PrefixSumExecutor field input currently supports only ti.i32."
            )
        if self._try_cuda_device_scan(input_arr):
            if record_scan_ad:
                _record_native_scan_ad(input_arr)
            return
        if self._try_vulkan_native_scan(input_arr):
            if record_scan_ad:
                _record_native_scan_ad(input_arr)
            return
        if self._try_cpu_native_scan(input_arr):
            if record_scan_ad:
                _record_native_scan_ad(input_arr)
            return
        if view is not None and view.is_dense_field:
            if current_cfg().arch in (cuda, vulkan) and view.dtype == i32:
                pass
            else:
                raise RuntimeError(
                    "PrefixSumExecutor dense field input with this dtype "
                    "requires an available native CPU/CUDA/Vulkan scan fast "
                    "path."
                )
        elif view is not None and view.is_native_numeric_dense:
            raise RuntimeError(
                "PrefixSumExecutor native input is currently supported only by "
                "available CPU/CUDA/Vulkan scan fast paths. Ensure the backend "
                "runtime primitive is available, or use an i32 field fallback."
            )

        _record_legacy_helper_fallback(
            "PrefixSumExecutor.run()", "auto", "i32 field fallback"
        )
        large_arr = self._ensure_large_arr()
        blit_from_field_to_field(large_arr, input_arr, 0, length)
        self._run_field_workspace(large_arr)
        blit_from_field_to_field(input_arr, large_arr, 0, length)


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
