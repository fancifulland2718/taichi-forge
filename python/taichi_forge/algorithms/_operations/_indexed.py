"""Gather and scatter workspaces, indexed copy checks and providers."""

from taichi_forge.algorithms._planning._primitive_capabilities import supported_primitive_methods
from taichi_forge.algorithms._planning._primitive_definitions import IndexedCopyDefinition
from taichi_forge._kernels import (
    gather_f32_field,
    gather_f32_ndarray,
    gather_i32_field,
    gather_i32_ndarray,
    indexed_f32_field_ndarray_indices,
    scatter_f32_field,
    scatter_f32_ndarray,
    scatter_i32_field,
    scatter_i32_ndarray,
)
from taichi_forge.lang.impl import current_cfg
from taichi_forge.lang._ndarray import Ndarray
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
    _dtype_nbytes,
    _helper_ad_indices,
    _is_1d,
    _is_contiguous_dense_field_view,
    _is_matrix_field,
    _is_struct_scalar_member_view,
    _matrix_field_element_shape,
    _packed_tensor_member_payload,
    _primitive_view,
    _scalar_ndarray_payload,
    _supports_opaque_raw_payload,
)

_SUPPORTED_INDEXED_COPY_METHODS = supported_primitive_methods("gather")

_INDEXED_COPY_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)

_INDEXED_COPY_KERNEL_DTYPES = (i32, f32)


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
        if not _providers._prog_value_available(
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
        if not _providers._prog_value_available(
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
    if not _providers._prog_value_available(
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
        if not _providers._prog_value_available(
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
    if src.dtype == f32:
        indices = _helper_ad_indices(src, indices, dst)
        if not isinstance(src, Ndarray) and isinstance(indices, Ndarray):
            indexed_f32_field_ndarray_indices(src, indices, dst, n, "scatter" if scatter else "gather")
            return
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
