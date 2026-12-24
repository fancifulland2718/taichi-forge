"""Transform, copy and tensor member staging."""

from taichi_forge.algorithms._planning._primitive_capabilities import supported_primitive_methods
from taichi_forge.algorithms._planning._primitive_definitions import (
    NATIVE_VALUE_TYPE as _REDUCE_VALUE_TYPE,
    TransformDefinition,
)
from taichi_forge._kernels import (
    transform_affine_f32_field,
    transform_affine_f32_ndarray,
    transform_affine_i32_field,
    transform_affine_i32_ndarray,
)
from taichi_forge.lang.impl import current_cfg
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.types.primitive_types import f32, f64, i32, i64, u32, u64
from taichi_forge.algorithms._planning._plans import (
    _record_native_component_plan_group,
    _record_native_primitive_plan,
    _try_hot_native_plan,
    _try_hot_native_plan_group,
    _try_native_component_plan_group,
    _try_native_plan_from_cache,
)
from taichi_forge.algorithms._planning import _providers
from taichi_forge.algorithms._planning._providers import _call_optional_prog_method, _prog_available, _prog_has, _prog_method
from taichi_forge.algorithms._planning._views import (
    _check_ndarray_payload_compatible,
    _check_no_struct_numeric_payload,
    _dtype_nbytes,
    _is_1d,
    _is_matrix_field,
    _is_opaque_raw_payload,
    _is_struct_scalar_member_view,
    _packed_tensor_member_payload,
    _primitive_view,
    _scalar_ndarray_payload,
    _shape_numel,
    _shape_tuple,
)

_SUPPORTED_TRANSFORM_METHODS = supported_primitive_methods("transform")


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
        if not _providers._prog_value_available(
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
    if not _providers._prog_value_available(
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
        if not _providers._prog_value_available(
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
            and _providers._prog_value_available(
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
