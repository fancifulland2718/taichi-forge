"""Native scan differentiation and reverse accumulation."""

from taichi_forge.algorithms._autodiff import is_tape_active, native_primitive_ad
from taichi_forge.algorithms._planning._primitive_definitions import NATIVE_VALUE_TYPE as _SCAN_VALUE_TYPE
from taichi_forge.lang.impl import current_cfg
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from ._differentiable import _ad_real_dtype
from taichi_forge.algorithms._planning import _providers
from taichi_forge.algorithms._planning._providers import _prog_available, _prog_method
from taichi_forge.algorithms._planning._views import _ad_grad, _is_1d, _is_matrix_field, _primitive_view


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
            if not _providers._prog_value_available(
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
        if not _providers._prog_value_available(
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
