"""Differentiable operations that use one another in backward passes.

The forward and reverse calls share the same entry points, including the
transform used for staging and the scatter/gather pair. Workspaces, request
checks and individual providers live with each operation.
"""

from taichi_forge.algorithms._autodiff import is_tape_active, native_autodiff_method, native_primitive_ad
from taichi_forge.algorithms._planning._primitive_definitions import (
    GROUPED_REDUCE_OPS as _SUPPORTED_GROUPED_REDUCE_OPS,
    NATIVE_VALUE_TYPE as _SCATTER_ADD_VALUE_TYPE,
    normalize_transform_args as _normalize_transform_args,
)
from taichi_forge._kernels import add_ndarray_to_ndarray, fill_i32_arange_ndarray
from taichi_forge.lang.impl import current_cfg, field, ndarray as ti_ndarray
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang.field import ScalarField
from taichi_forge.lang.matrix import Matrix, MatrixNdarray, VectorNdarray
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.lang.runtime_ops import sync
from taichi_forge.types.primitive_types import f32, f64, i32
from taichi_forge.algorithms._planning._diagnostics import (
    _record_legacy_helper_fallback,
    _should_record_legacy_helper_fallback,
    _warn_cuda_toolkit_reference_method,
)
from ._grouped_reduce import (
    GroupedReduceWorkspace,
    ScatterAddWorkspace,
    _SUPPORTED_GROUPED_REDUCE_METHODS,
    _check_grouped_reduce_request,
    _check_scatter_add_request,
    _grouped_reduce_kernel,
    _grouped_reduce_replay_signature,
    _grouped_reduce_value_type,
    _scatter_add_kernel,
    _scatter_add_replay_signature,
    _scatter_add_value_type,
    _try_cpu_grouped_reduce,
    _try_cpu_scatter_add,
    _try_cuda_device_grouped_reduce,
    _try_cuda_device_scatter_add,
    _try_native_add_merge,
    _try_native_dense_matrix_field_grouped_reduce,
    _try_native_dense_matrix_field_scatter_add,
    _try_vulkan_grouped_reduce,
    _try_vulkan_scatter_add,
)
from ._indexed import (
    IndexedCopyWorkspace,
    _check_indexed_copy_request,
    _indexed_copy_definition,
    _indexed_copy_item_count,
    _indexed_copy_kernel,
    _try_cpu_indexed_copy,
    _try_cuda_device_indexed_copy,
    _try_native_dense_field_indexed_copy,
    _try_native_dense_matrix_field_indexed_copy,
    _try_native_tensor_member_indexed_copy,
    _try_vulkan_indexed_copy,
)
from taichi_forge.algorithms._planning._plans import _native_plan_request_matches
from taichi_forge.algorithms._planning import _providers
from taichi_forge.algorithms._planning._providers import (
    _aggregation_backend_for_method,
    _current_program,
    _native_add_merge_method_for_current_arch,
    _native_copy_method_for_current_arch,
    _prog_available,
    _prog_has,
    _prog_method,
)
from ._transform import (
    TransformWorkspace,
    _check_transform_request,
    _transform_kernel,
    _transform_value_type,
    _try_cpu_transform,
    _try_cuda_device_transform,
    _try_native_dense_matrix_field_transform,
    _try_native_packed_tensor_transform,
    _try_vulkan_transform,
)
from taichi_forge.algorithms._planning._views import (
    _ad_grad,
    _ad_payload_compatible,
    _ad_scalar_dtype,
    _check_matching_matrix_fields,
    _check_matching_struct_tensor_member_views,
    _is_1d,
    _is_contiguous_dense_field_view,
    _is_matrix_field,
    _is_struct_scalar_member_view,
    _is_struct_tensor_member_view,
    _matrix_field_components,
    _primitive_plan_object_key,
    _primitive_view,
    _same_ndarray_storage,
    _save_ad_indices,
    _shape_numel,
    _shape_tuple,
    _struct_tensor_member_components,
)
from taichi_forge.algorithms._planning._workspaces import _default_workspace_replay_enabled, _get_default_workspace, _workspace_uses_default_cache


def _native_ad_backend_label():
    arch = current_cfg().arch
    if arch == cuda:
        return "cuda_device"
    if arch == vulkan:
        return "vulkan_native"
    if arch in (x64, arm64):
        return "cpu_native"
    return "native"


def _ad_real_dtype(arr):
    return _ad_scalar_dtype(arr) in (f32, f64)


def _ad_value_type(arr):
    dtype = _ad_scalar_dtype(arr)
    if dtype in _SCATTER_ADD_VALUE_TYPE:
        return _SCATTER_ADD_VALUE_TYPE[dtype]
    raise TypeError("unsupported native autodiff dtype")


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
        return _prog_available(prog, "vulkan_add_merge_available") and _providers._prog_value_available(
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
        if not _providers._prog_value_available(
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
        return _prog_available(prog, "vulkan_add_merge_available") and _providers._prog_value_available(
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
    native_primitive_ad.record_callable(
        "gather",
        _native_ad_backend_label(),
        _native_ad_gather_backward,
        src,
        _save_ad_indices(indices),
        dst,
    )


def _native_ad_gather_backward(src, indices, dst):
    src_grad = _ad_grad(src)
    dst_grad = _ad_grad(dst)
    if src_grad is None or dst_grad is None:
        return
    experimental_scatter_add(
        dst_grad,
        indices,
        src_grad,
        # A native indexed copy does not imply native float atomics. Resolve
        # the adjoint's own value type and allow its device kernel fallback.
        method="auto",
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
        _save_ad_indices(indices),
        dst,
    )


def _native_ad_scatter_add_backward(src, indices, dst):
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
        _save_ad_indices(indices),
        dst,
    )


def _native_ad_scatter_backward(src, indices, dst):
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


def experimental_scatter_add(src, indices, dst, *, method="auto", workspace=None):
    """Apply ``dst[indices[i]] += src[i]`` for 1D arrays.

    Invalid indices are ignored. Duplicate target indices are accumulated using
    backend atomics on direct GPU paths. For scalar f64 ndarrays with i32
    indices, method="ordered" adds to the existing destination in input order
    using a single device writer. It requires no atomic addition.
    """

    if method == "ordered":
        from ._ordered_sum import run_ordered_sum

        return run_ordered_sum("scatter_add", (src, indices, dst), workspace)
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
    if (method == "auto" and current_cfg().arch == vulkan
            and _try_two_level_scatter_add(src, indices, dst, "vulkan_two_level", workspace,
                                           _scatter_add_value_type(src.dtype))):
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


def experimental_grouped_reduce(
    keys, values, output, *, op="sum", method="auto", workspace=None, indices=None, extent=None
):
    """Reduce values into fixed groups selected by ``keys``.

    Ignore negative or out-of-range keys. With min/max and method="auto",
    rank-one scalar ndarrays accept an optional DeviceExtent and an optional
    i32 index per group. Indices refer to the current input. Empty or all-NaN
    groups get -1 and NaN (integer extrema use their reduction identity).

    Empty sums produce zero. For scalar f64 ndarrays with i32 keys,
    method="ordered" clears the groups and sums in input order on device
    without atomics. Native sum paths support the standard scalar dtype set on CPU and
    CUDA. Vulkan supports i32/u32 and f32 (native add or storage-buffer CAS),
    f64 with shader buffer float64 atomic add, and u64/i64 when the
    device exposes shader buffer int64 atomics; the explicit
    ``method="segmented"`` reuses the native bucket-builder payload path for the
    standard scalar dtype set behind shader capability gates. Field/SNode
    fallback stays in Forge kernels.
    """

    if op in ("min", "max"):
        from taichi_forge.graph._operators._aggregation import run_keyed_extrema

        if method != "auto":
            raise NotImplementedError("Grouped min/max require method='auto'")
        return run_keyed_extrema(keys, values, output, op, indices, extent, workspace)
    if indices is not None or extent is not None:
        raise ValueError("Keyed indices and extent require min or max")
    if method == "ordered":
        from ._ordered_sum import run_ordered_sum

        return run_ordered_sum("grouped_reduce", (keys, values, output), workspace, op=op)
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
    if method == "auto" and aggregation_backend == "vulkan_native":
        aggregation_backend = "vulkan_two_level"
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
