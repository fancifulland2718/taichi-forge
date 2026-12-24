"""Compaction and prefix scans for dense fields."""

from taichi_forge.algorithms._autodiff import reject_unsupported_automatic_ad
from taichi_forge.algorithms._planning._primitive_capabilities import supported_primitive_methods
from taichi_forge._kernels import (
    compact_flags_to_prefix_field,
    compact_flags_to_prefix_ndarray_from_field,
    compact_scatter_field_from_prefix_ndarray,
    compact_scatter_field,
    compact_stable_serial_field_static_n,
    compact_single_item_field,
)
from taichi_forge.lang.impl import current_cfg, ndarray as ti_ndarray
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.algorithms._operations._scan_executor import PrefixSumExecutor
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.types.primitive_types import f32, f64, i32, i64, u32, u64
from taichi_forge.algorithms._planning import _diagnostics
from taichi_forge.algorithms._planning._diagnostics import (
    _record_legacy_helper_fallback,
    _record_primitive_diagnostic,
    _should_record_legacy_helper_fallback,
    _warn_cuda_toolkit_reference_method,
)
from taichi_forge.algorithms._planning._plans import _record_native_primitive_plan, _try_hot_native_plan, _try_native_plan_from_cache
from taichi_forge.algorithms._planning._providers import (
    _call_optional_prog_method,
    _native_copy_method_for_current_arch,
    _prog_available,
    _prog_has,
    _prog_method,
)
from ._sort import _OrderApplyWorkspaceMixin, _apply_order_to_values, _prepare_order_apply_pair
from taichi_forge.algorithms._planning._views import (
    _RLE_KEY_DTYPES,
    _check_matching_struct_tensor_member_views,
    _check_ndarray_payload_compatible,
    _dtype_nbytes,
    _is_1d,
    _is_struct_tensor_member_view,
    _primitive_plan_object_key,
    _primitive_view,
    _raw_payload_value_type,
    _supports_opaque_raw_payload,
)
from taichi_forge.algorithms._planning._workspaces import _get_default_workspace, _workspace_uses_default_cache

_SUPPORTED_COMPACT_METHODS = supported_primitive_methods("compact")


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
        if _diagnostics._primitive_diagnostics_enabled:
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
            if _diagnostics._primitive_diagnostics_enabled:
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

_COMPACT_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)

_COMPACT_VALUE_TYPE = {i32: 0, f32: 1, u32: 2, u64: 3, i64: 4, f64: 5}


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
        if not dense_field_native_mode and values.dtype not in _RLE_KEY_DTYPES:
            raise TypeError(
                "experimental_compact() field_scan helper fallback currently "
                "supports 32- and 64-bit integers; dense native field mode supports "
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
    if values.dtype not in _RLE_KEY_DTYPES:
        raise RuntimeError(
            "experimental_compact() floating-point field values "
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
    and StructNdarray raw payloads. Field fallback supports signed and unsigned
    32- and 64-bit integer payloads. Flags/count are i32.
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
