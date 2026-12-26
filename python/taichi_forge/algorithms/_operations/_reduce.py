"""Reduction planning, private field accumulation and provider dispatch."""

from taichi_forge.algorithms._autodiff import is_tape_active, native_autodiff_method, native_primitive_ad
from taichi_forge.algorithms._planning._primitive_capabilities import supported_primitive_methods
from taichi_forge.algorithms._planning._primitive_definitions import (
    NATIVE_VALUE_TYPE as _REDUCE_VALUE_TYPE,
    REDUCE_OPS as _SUPPORTED_REDUCE_OPS,
    ReduceDefinition,
)
from taichi_forge._kernels import (
    add_scalar_field_to_dense_field,
    reduce_f32_field,
    reduce_f32_field_private_count,
    reduce_f32_field_private_reduce,
    reduce_i32_field,
    reduce_i32_field_private_count,
    reduce_i32_field_private_reduce,
)
from taichi_forge.lang.impl import current_cfg, field, ndarray as ti_ndarray
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.types.primitive_types import f32, f64, i32, i64, u32, u64
from taichi_forge.algorithms._planning._diagnostics import (
    _record_legacy_helper_fallback,
    _should_record_legacy_helper_fallback,
    _warn_cuda_toolkit_reference_method,
)
from ._differentiable import (
    _ad_native_accum,
    _ad_native_scalar_to_dense_accum,
    _ad_native_scalar_to_dense_supported,
    _ad_native_scalar_to_ndarray_accum,
    _ad_plain_ndarray,
    _ad_real_dtype,
    _ad_sync_before_native_grad_read,
    _ad_vulkan_ndarray_grad_unsupported,
    _native_ad_backend_label,
    experimental_gather,
)
from ._indexed import IndexedCopyWorkspace
from taichi_forge.algorithms._planning._plans import (
    _native_plan_request_matches,
    _record_native_component_plan_group,
    _record_native_primitive_plan,
    _try_hot_native_plan,
    _try_hot_native_plan_group,
    _try_native_component_plan_group,
    _try_native_plan_from_cache,
)
from taichi_forge.algorithms._planning import _providers
from taichi_forge.algorithms._planning._providers import (
    _call_optional_prog_method,
    _native_copy_method_for_current_arch,
    _prog_available,
    _prog_has,
    _prog_method,
)
from taichi_forge.algorithms._planning._views import (
    _ad_grad,
    _check_matching_matrix_fields,
    _check_matching_struct_tensor_member_views,
    _check_no_struct_numeric_payload,
    _dtype_nbytes,
    _is_1d,
    _is_matrix_field,
    _is_opaque_raw_payload,
    _is_struct_scalar_member_view,
    _is_struct_tensor_member_view,
    _matrix_field_components,
    _primitive_view,
    _scalar_ndarray_payload,
    _shape_numel,
    _shape_tuple,
    _struct_tensor_member_components,
)
from taichi_forge.algorithms._planning._workspaces import _default_workspace_replay_enabled, _get_default_workspace

_SUPPORTED_REDUCE_METHODS = supported_primitive_methods("reduce")

_REDUCE_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)

_REDUCE_FIELD_DTYPES = (i32, f32)

_REDUCE_FIELD_PRIVATE_MIN_N = 65536

_REDUCE_FIELD_PRIVATE_CHUNK_SIZE = 2048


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
        if not _providers._prog_value_available(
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
        if not _providers._prog_value_available(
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
        if not _providers._prog_value_available(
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
    if not _providers._prog_value_available(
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


def argmin(values, output, indices, *, count=None):
    """Write the minimum and first original i32 index of a scalar ndarray.

    Reduce a positive prefix (default all). Write only element zero in each
    disjoint output. Ignore NaNs, returning (NaN, -1) when no number exists.
    Negative zero precedes positive zero.
    """
    from taichi_forge.graph._operators._arg_reduction import locate

    locate(values, output, indices, count, "min")


def argmax(values, output, indices, *, count=None):
    """Like argmin, selecting the maximum and its first original i32 index."""
    from taichi_forge.graph._operators._arg_reduction import locate

    locate(values, output, indices, count, "max")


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
