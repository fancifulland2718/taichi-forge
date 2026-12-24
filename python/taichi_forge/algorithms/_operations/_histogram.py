"""Histogram operand checks, field staging, providers and fallback."""

from taichi_forge.algorithms._autodiff import reject_unsupported_automatic_ad
from taichi_forge.algorithms._planning._primitive_capabilities import supported_primitive_methods
from taichi_forge.algorithms._planning._primitive_definitions import (
    HistogramDefinition,
    HISTOGRAM_VALUE_TYPE as _HISTOGRAM_VALUE_TYPE,
    HISTOGRAM_BIN_TYPE as _HISTOGRAM_BIN_TYPE,
)
from taichi_forge._kernels import (
    histogram_i32_field_direct,
    histogram_i32_field_private_count,
    histogram_i32_field_private_reduce,
)
from taichi_forge.lang.impl import current_cfg, field, ndarray as ti_ndarray
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.types.primitive_types import i32, i64, u32
from taichi_forge.algorithms._planning._diagnostics import (
    _record_legacy_helper_fallback,
    _should_record_legacy_helper_fallback,
    _warn_cuda_toolkit_reference_method,
)
from ._differentiable import experimental_transform
from taichi_forge.algorithms._planning._plans import (
    _component_group_semantic_key,
    _record_native_plan_group,
    _record_native_primitive_plan,
    _try_hot_native_plan,
    _try_hot_native_plan_group,
    _try_native_plan_from_cache,
    _try_native_plan_group_from_cache,
)
from taichi_forge.algorithms._planning import _providers
from taichi_forge.algorithms._planning._providers import (
    _aggregation_backend_for_method,
    _call_optional_prog_method,
    _native_copy_method_for_current_arch,
    _prog_available,
    _prog_has,
    _prog_method,
)
from ._transform import TransformWorkspace
from taichi_forge.algorithms._planning._views import (
    _check_no_struct_numeric_payload,
    _dtype_nbytes,
    _is_1d,
    _is_struct_scalar_member_view,
    _is_struct_tensor_member_view,
    _primitive_view,
    _raw_payload_value_type_or_none,
    _shape0_or_none,
)
from taichi_forge.algorithms._planning._workspaces import _get_default_workspace, _workspace_uses_default_cache

_HISTOGRAM_VALUE_DTYPES = (i32, u32)

_HISTOGRAM_BIN_DTYPES = (i32, i64)

_SUPPORTED_HISTOGRAM_METHODS = supported_primitive_methods("histogram")

_HISTOGRAM_FIELD_PRIVATE_MIN_N = 65536

_HISTOGRAM_FIELD_PRIVATE_MAX_BINS = 512

_HISTOGRAM_FIELD_PRIVATE_CHUNK_SIZE = 2048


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
    if not _providers._prog_value_available(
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
