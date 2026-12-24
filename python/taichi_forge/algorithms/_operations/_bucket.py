"""Bucket construction, storage and provider selection."""

from taichi_forge.algorithms._autodiff import reject_unsupported_automatic_ad
from taichi_forge.algorithms._planning._primitive_capabilities import supported_primitive_methods
from taichi_forge.algorithms._planning._primitive_definitions import (
    BucketBuilderDefinition,
    NATIVE_VALUE_TYPE as _BUCKET_BUILDER_VALUE_TYPE,
)
from taichi_forge._kernels import (
    bucket_copy_offsets_to_cursor_field,
    bucket_copy_offsets_to_cursor_ndarray,
    bucket_count_i32_field,
    bucket_count_i32_ndarray,
    bucket_prefix_offsets_i32_field_serial,
    bucket_scatter_i32_field,
    bucket_scatter_i32_ndarray,
)
from taichi_forge.lang.impl import current_cfg, field, ndarray as ti_ndarray
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.algorithms._operations._scan_executor import PrefixSumExecutor
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.types.primitive_types import f32, f64, i32, i64, u32, u64
from taichi_forge.algorithms._planning._diagnostics import (
    _record_legacy_helper_fallback,
    _should_record_legacy_helper_fallback,
    _warn_cuda_toolkit_reference_method,
)
from taichi_forge.algorithms._planning._plans import _record_native_primitive_plan, _try_hot_native_plan, _try_native_plan_from_cache
from taichi_forge.algorithms._planning import _providers
from taichi_forge.algorithms._planning._providers import (
    _aggregation_backend_for_method,
    _call_optional_prog_method,
    _native_copy_method_for_current_arch,
    _prog_available,
    _prog_has,
    _prog_method,
)
from ._sort import _OrderApplyWorkspaceMixin, _apply_order_to_values, _prepare_order_apply_pair
from taichi_forge.algorithms._planning._views import (
    _check_matching_struct_tensor_member_views,
    _check_ndarray_payload_compatible,
    _dtype_nbytes,
    _is_1d,
    _is_opaque_raw_payload,
    _is_struct_tensor_member_view,
    _primitive_view,
    _raw_payload_value_type,
    _raw_payload_value_type_or_none,
    _shape0_or_none,
    _supports_opaque_raw_payload,
)
from taichi_forge.algorithms._planning._workspaces import _get_default_workspace, _workspace_uses_default_cache

_SUPPORTED_BUCKET_BUILDER_METHODS = supported_primitive_methods("bucket_builder")

_BUCKET_BUILDER_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)

_BUCKET_BUILDER_FIELD_DTYPES = (i32,)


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
    if not _providers._prog_value_available(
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
