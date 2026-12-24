"""Device checks, metrics and result workspaces."""

from taichi_forge.algorithms._autodiff import reject_unsupported_automatic_ad
from taichi_forge.algorithms._planning._primitive_capabilities import supported_primitive_methods
from taichi_forge.algorithms._planning._primitive_definitions import (
    CheckDefinition,
    MetricDefinition,
    NATIVE_VALUE_TYPE as _CHECK_VALUE_TYPE,
    METRIC_VALUE_TYPE as _METRIC_VALUE_TYPE,
)
from taichi_forge.lang.impl import current_cfg, ndarray as ti_ndarray
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.types.primitive_types import f32, f64, i32, i64, u32, u64
from taichi_forge.algorithms._planning._diagnostics import _warn_cuda_toolkit_reference_method
from taichi_forge.algorithms._planning._plans import _NativePrimitivePlanGraphNode, _record_native_primitive_plan
from taichi_forge.algorithms._planning import _providers
from taichi_forge.algorithms._planning._providers import _call_optional_prog_method, _prog_available, _prog_method
from taichi_forge.algorithms._planning._views import _dtype_nbytes, _primitive_view

_SUPPORTED_CHECK_METHODS = supported_primitive_methods("check")

_CHECK_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)

_CHECK_INTEGER_DTYPES = (u32, i32, u64, i64)

_SUPPORTED_METRIC_METHODS = supported_primitive_methods("metric")

_METRIC_VALUE_DTYPES = (f32, f64)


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
        if not _providers._prog_value_available(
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
        if not _providers._prog_value_available(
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
        if not _providers._prog_value_available(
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
        if not _providers._prog_value_available(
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
    """Count integers outside [lower, upper). Fractional endpoints retain their comparison semantics."""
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
