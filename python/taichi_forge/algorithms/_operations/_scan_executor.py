"""Reusable inclusive scan with native plans and a padded field fallback."""

from taichi_forge._kernels import (
    blit_from_field_to_field,
    scan_add_inclusive_cuda,
    uniform_add,
    uniform_add_cuda,
)
from taichi_forge.algorithms._autodiff import is_fwd_mode_active
from taichi_forge.algorithms._group import workgroup_exclusive_sum
from taichi_forge.algorithms._planning._primitive_definitions import ScanDefinition
from taichi_forge.lang.impl import current_cfg, field
from taichi_forge.lang.kernel_impl import data_oriented, func, kernel
from taichi_forge.lang.misc import arm64, cuda, loop_config, vulkan, x64
from taichi_forge.types import ndarray_type, template
from taichi_forge.types.primitive_types import i32


def _scan_layout(length, block_sz=64):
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


@func
def _scan_tile(arr: template(), i, begin, end, single_block):
    # Padded workspaces always supply full 64-lane tiles. Vulkan subgroup
    # width and lane ordering need not match a CUDA warp.
    value = arr[i]
    prefix, total = workgroup_exclusive_sum(value, 64)
    arr[i] = prefix + value
    if not single_block and (i - begin) % 64 == 63:
        arr[end + (i - begin) // 64] = total


@kernel
def scan_add_inclusive_ndarray(
    arr_in: ndarray_type.ndarray(dtype=i32, ndim=1), in_beg: i32, in_end: i32, single_block: i32
):
    loop_config(block_dim=64)
    for i in range(in_beg, in_end):
        _scan_tile(arr_in, i, in_beg, in_end, single_block)


@kernel
def _scan_field_tile(arr: template(), begin: i32, end: i32, single_block: i32):
    loop_config(block_dim=64)
    for i in range(begin, end):
        _scan_tile(arr, i, begin, end, single_block)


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
        self.ele_nums, self.ele_nums_pos, self.workspace_length = _scan_layout(
            length, self.block_sz
        )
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
        from taichi_forge.algorithms import _algorithms as primitives

        backend = self._native_scan_backend_for_arch()
        return primitives._try_native_plan_from_cache(
            self._native_scan_plan,
            self._native_scan_plans,
            backend,
            (input_arr,),
            lambda plan, _temp_bytes: setattr(self, "_native_scan_plan", plan),
            (self.sorting_length,),
        )

    def _try_native_scan_plan_group(self, input_arr):
        from taichi_forge.algorithms import _algorithms as primitives

        backend = self._native_scan_backend_for_arch()
        return primitives._try_native_component_plan_group(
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
        self,
        backend,
        method_name,
        input_arr,
        value_type,
        n,
        call_args,
        prog,
        definition=None,
    ):
        from taichi_forge.algorithms import _algorithms as primitives

        plan = primitives._record_native_primitive_plan(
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
        from taichi_forge.algorithms import _algorithms as primitives

        backend = self._native_scan_backend_for_arch()
        self._native_scan_plan_group = primitives._record_native_component_plan_group(
            self._native_scan_plan_groups,
            backend,
            (input_arr,),
            (self.sorting_length,),
            plans,
        )

    def _try_native_dense_matrix_field_scan(self, input_arr):
        from taichi_forge.algorithms import _algorithms as primitives

        if not primitives._is_matrix_field(input_arr) or not primitives._is_1d(
            input_arr
        ):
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
            if not primitives._prog_available(prog, "cuda_device_scan_available"):
                return False
            method_name = "cuda_device_inclusive_scan_dense_field_packed"
        elif arch == vulkan:
            backend = "vulkan_native"
            if not primitives._prog_available(prog, "vulkan_scan_available"):
                return False
            if not primitives._prog_value_available(
                prog, "vulkan_scan_value_type_available", value_type
            ):
                return False
            method_name = "vulkan_inclusive_scan_dense_field_packed"
        elif arch in (x64, arm64):
            backend = "cpu_native"
            if not primitives._prog_available(prog, "cpu_scan_available"):
                return False
            method_name = "cpu_inclusive_scan_dense_field_packed"
        else:
            return False
        method = primitives._prog_method(prog, method_name)
        if method is None:
            return False
        call_args = (first_component.snode.ptr, value_type, n, lane_count)
        method(*call_args)
        self._record_native_scan_plan_raw(
            backend, method_name, input_arr, value_type, n, call_args, prog
        )
        return True

    def _try_native_scalar_scan(self, input_arr, backend, prefix):
        from taichi_forge.algorithms import _algorithms as primitives

        view = primitives._primitive_view(input_arr)
        if view is None or not (view.is_native_numeric_dense or view.is_dense_field):
            return False
        from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

        if view.is_dense_field:
            impl.get_runtime().materialize()
        prog = impl.get_runtime().prog
        if not primitives._prog_available(prog, prefix + "_scan_available"):
            return False
        definition = ScanDefinition(view.num_elements, view.dtype)
        if backend == "vulkan_native" and not primitives._prog_value_available(
            prog, "vulkan_scan_value_type_available", definition.value_type
        ):
            return False
        if view.is_dense_field:
            suffix = "dense_field"
            call_args = (view.snode, definition.value_type, definition.size)
        elif view.is_struct_scalar_member:
            suffix = "member_ndarray"
            call_args = (
                view.payload_arr,
                definition.value_type,
                view.offset,
                view.stride,
            )
        else:
            suffix = "ndarray"
            call_args = (view.payload_arr, definition.value_type)
        method_name = prefix + "_inclusive_scan_" + suffix
        method = primitives._prog_method(prog, method_name)
        if method is None:
            return False
        method(*call_args)
        self._record_native_scan_plan_raw(
            backend,
            method_name,
            input_arr,
            definition.value_type,
            definition.size,
            call_args,
            prog,
            definition=definition,
        )
        return True

    def _try_cuda_device_scan(self, input_arr):
        return current_cfg().arch == cuda and self._try_native_scalar_scan(
            input_arr, "cuda_device", "cuda_device"
        )

    def _try_vulkan_native_scan(self, input_arr):
        return current_cfg().arch == vulkan and self._try_native_scalar_scan(
            input_arr, "vulkan_native", "vulkan"
        )

    def _try_cpu_native_scan(self, input_arr):
        return current_cfg().arch in (x64, arm64) and self._try_native_scalar_scan(
            input_arr, "cpu_native", "cpu"
        )

    def _run_field_workspace(self, large_arr):
        ele_nums = self.ele_nums
        ele_nums_pos = self.ele_nums_pos
        arch = current_cfg().arch
        if arch not in (cuda, vulkan):
            raise RuntimeError(f"{arch} is not supported for prefix sum.")

        for i in range(len(ele_nums) - 1):
            single_block = i == len(ele_nums) - 2
            begin, end = ele_nums_pos[i], ele_nums_pos[i + 1]
            if arch == cuda:
                scan_add_inclusive_cuda(large_arr, begin, end, single_block, self.block_sz)
            else:
                _scan_field_tile(large_arr, begin, end, int(single_block))

        uniform_kernel = uniform_add_cuda if self.block_sz == 256 else uniform_add
        for i in range(len(ele_nums) - 3, -1, -1):
            uniform_kernel(large_arr, ele_nums_pos[i], ele_nums_pos[i + 1])

    def run(self, input_arr):
        from taichi_forge.algorithms import _algorithms as primitives

        if is_fwd_mode_active():
            raise RuntimeError(
                "PrefixSumExecutor.run() does not support ti.ad.FwdMode(); "
                "run scan outside forward automatic differentiation"
            )
        length = self.sorting_length
        record_scan_ad = primitives._ensure_native_scan_ad_supported(input_arr)

        if primitives._is_matrix_field(input_arr):
            if self._try_native_scan_plan(input_arr):
                if record_scan_ad:
                    primitives._record_native_scan_ad(input_arr)
                return
            if self._try_native_dense_matrix_field_scan(input_arr):
                if record_scan_ad:
                    primitives._record_native_scan_ad(input_arr)
                return
            if self._try_native_scan_plan_group(input_arr):
                if record_scan_ad:
                    primitives._record_native_scan_ad(input_arr)
                return
            if input_arr.dtype not in primitives._SCAN_VALUE_DTYPES:
                raise RuntimeError(
                    "PrefixSumExecutor vector/matrix field input supports "
                    "only ti.i32/ti.u32/ti.f32/ti.i64/ti.u64/ti.f64."
                )
            backend = self._native_scan_backend_for_arch()
            component_plans = []
            components = tuple(primitives._matrix_field_components(input_arr))
            for component in components:
                self.run(component)
                plan = self._native_scan_plan
                if (
                    backend is not None
                    and plan is not None
                    and primitives._native_plan_request_matches(
                        plan, backend, (component,), (self.sorting_length,)
                    )
                ):
                    component_plans.append(plan)
            if len(component_plans) == len(components):
                self._record_native_scan_plan_group(input_arr, component_plans)
            return

        if self._try_native_scan_plan(input_arr):
            if record_scan_ad:
                primitives._record_native_scan_ad(input_arr)
            return

        view = primitives._primitive_view(input_arr)

        if view is not None and view.is_struct_tensor_member:
            if view.dtype not in primitives._SCAN_VALUE_DTYPES:
                raise RuntimeError(
                    "PrefixSumExecutor ndarray input supports only "
                    "ti.i32/ti.u32/ti.f32/ti.i64/ti.u64/ti.f64."
                )
            if self._try_native_scan_plan_group(input_arr):
                return
            backend = self._native_scan_backend_for_arch()
            component_plans = []
            components = tuple(primitives._struct_tensor_member_components(input_arr))
            for component in components:
                self.run(component)
                plan = self._native_scan_plan
                if (
                    backend is not None
                    and plan is not None
                    and primitives._native_plan_request_matches(
                        plan, backend, (component,), (self.sorting_length,)
                    )
                ):
                    component_plans.append(plan)
            if len(component_plans) == len(components):
                self._record_native_scan_plan_group(input_arr, component_plans)
            return

        if view is not None:
            if view.storage == "struct_ndarray":
                primitives._reject_struct_numeric_primitive("PrefixSumExecutor.run()")
            if (
                view.is_native_numeric_dense or view.is_dense_field
            ) and view.dtype not in primitives._SCAN_VALUE_DTYPES:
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
                primitives._record_native_scan_ad(input_arr)
            return
        if self._try_vulkan_native_scan(input_arr):
            if record_scan_ad:
                primitives._record_native_scan_ad(input_arr)
            return
        if self._try_cpu_native_scan(input_arr):
            if record_scan_ad:
                primitives._record_native_scan_ad(input_arr)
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

        primitives._record_legacy_helper_fallback(
            "PrefixSumExecutor.run()", "auto", "i32 field fallback"
        )
        large_arr = self._ensure_large_arr()
        blit_from_field_to_field(large_arr, input_arr, 0, length)
        self._run_field_workspace(large_arr)
        blit_from_field_to_field(input_arr, large_arr, 0, length)
