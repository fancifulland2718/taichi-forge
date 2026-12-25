"""Scatter-add and grouped reduction workspaces, providers and dense layouts."""

from taichi_forge.algorithms._planning._primitive_capabilities import supported_primitive_methods
from taichi_forge.algorithms._planning._primitive_definitions import (
    NATIVE_VALUE_TYPE as _GROUPED_REDUCE_VALUE_TYPE,
    GroupedReduceDefinition,
    GROUPED_REDUCE_OPS as _SUPPORTED_GROUPED_REDUCE_OPS,
    ScatterAddDefinition,
    NATIVE_VALUE_TYPE as _SCATTER_ADD_VALUE_TYPE,
)
from taichi_forge._kernels import (
    grouped_reduce_sum_i32_field,
    grouped_reduce_sum_i32_ndarray,
    indexed_f32_field_ndarray_indices,
    scatter_add_f32_field,
    scatter_add_f32_ndarray,
    scatter_add_i32_field,
    scatter_add_i32_ndarray,
)
from taichi_forge.lang.impl import current_cfg, ndarray as ti_ndarray
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.types.primitive_types import f32, f64, i32, i64, u32, u64
from taichi_forge.algorithms._planning._plans import (
    _NativePrimitivePlan,
    _component_group_semantic_key,
    _record_native_component_plan_group,
    _record_native_plan_group,
    _record_native_primitive_plan,
    _try_hot_native_plan,
    _try_hot_native_plan_group,
    _try_native_component_plan_group,
    _try_native_plan_from_cache,
    _try_native_plan_group_from_cache,
)
from taichi_forge.algorithms._planning import _providers
from taichi_forge.algorithms._planning._providers import (
    _aggregation_backend_for_method,
    _call_optional_prog_method,
    _prog_available,
    _prog_has,
    _prog_method,
)
from ._transform import TransformWorkspace
from taichi_forge.algorithms._planning._views import (
    _ad_payload_compatible,
    _ad_scalar_dtype,
    _check_no_struct_numeric_payload,
    _dtype_nbytes,
    _helper_ad_indices,
    _is_1d,
    _is_contiguous_dense_field_view,
    _is_matrix_field,
    _is_struct_scalar_member_view,
    _matrix_field_element_shape,
    _primitive_view,
    _scalar_ndarray_payload,
    _shape0_or_none,
)

_SUPPORTED_SCATTER_ADD_METHODS = supported_primitive_methods("scatter_add")

_SCATTER_ADD_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)

_SCATTER_ADD_FIELD_DTYPES = (i32, f32)

_SUPPORTED_GROUPED_REDUCE_METHODS = supported_primitive_methods("grouped_reduce")

_GROUPED_REDUCE_VALUE_DTYPES = (u32, i32, f32, u64, i64, f64)

_GROUPED_REDUCE_FIELD_DTYPES = (i32,)


class ScatterAddWorkspace:
    """Workspace metadata for experimental indexed scatter-add.

    CPU-native paths may reuse bounded, Program-owned host scratch for parallel
    partial sums. Larger host scratch remains call-scoped, while GPU-native
    storage is owned by its backend. This object reports that storage and makes
    retained state explicitly clearable without exposing backend allocations.
    """

    def __init__(self, max_items=None, max_groups=None):
        self.max_items = max_items
        self.max_groups = max_groups
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._cpu_native_active = False
        self._vulkan_native_active = False
        self._native_scatter_add_plan = None
        self._native_scatter_add_plans = {}
        self._native_scatter_add_plan_group = None
        self._native_scatter_add_plan_groups = {}
        self._native_add_merge_plan = None
        self._native_add_merge_plans = {}
        self._two_level_scatter_add_plan_group = None
        self._two_level_scatter_add_plan_groups = {}
        self._two_level_grouped_reduce_workspace = None
        self._two_level_scratch_buffers = {}
        self._two_level_values_buffers = {}
        self._two_level_transform_workspace = None

    def check_shape(self, n, num_groups=None):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} scatter-add items, exceeding max_items={self.max_items}."
            )
        if (
            num_groups is not None
            and self.max_groups is not None
            and num_groups > self.max_groups
        ):
            raise ValueError(
                f"Requested {num_groups} scatter-add groups, exceeding "
                f"max_groups={self.max_groups}."
            )

    def _native_scatter_add_backend_for_method(self, method):
        backend = _aggregation_backend_for_method(
            method,
            cuda_native=("cuda_device",),
            vulkan_native=("vulkan_native",),
            cpu_native=("cpu_native",),
            generic_two_level=(),
        )
        if backend == "cuda_native":
            return "cuda_device"
        if backend == "vulkan_native":
            return "vulkan_native"
        if backend == "cpu_native":
            return "cpu_native"
        return None

    def _native_two_level_scatter_add_backend_for_method(self, method):
        backend = _aggregation_backend_for_method(
            method,
            cuda_two_level=("cuda_two_level",),
            vulkan_two_level=("vulkan_two_level",),
            cpu_two_level=("cpu_two_level",),
            generic_two_level=("two_level",),
            allow_auto=False,
        )
        if backend == "cuda_two_level":
            return "cuda_device_two_level_scatter_add"
        if backend == "vulkan_two_level":
            return "vulkan_native_two_level_scatter_add"
        if backend == "cpu_two_level":
            return "cpu_native_two_level_scatter_add"
        return None

    def _native_add_merge_backend_for_method(self, method):
        backend = _aggregation_backend_for_method(
            method,
            cuda_two_level=("cuda_two_level",),
            vulkan_two_level=("vulkan_two_level",),
            cpu_two_level=("cpu_two_level",),
            generic_two_level=("two_level",),
            allow_auto=False,
        )
        if backend == "cuda_two_level":
            return "cuda_device_add_merge"
        if backend == "vulkan_two_level":
            return "vulkan_native_add_merge"
        if backend == "cpu_two_level":
            return "cpu_native_add_merge"
        return None

    def _mark_native_scatter_add_backend_active(self, backend, temp_bytes):
        temp_bytes = 0 if temp_bytes is None else temp_bytes
        if backend and backend.startswith("cpu_"):
            self._cpu_native_active = True
        if backend and backend.startswith("vulkan_"):
            self._vulkan_native_active = True
        self.workspace_bytes_current = max(self.workspace_bytes_current, temp_bytes)
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _native_scatter_add_request_signature(self, src, indices, dst, value_type):
        src_view = _primitive_view(src)
        dst_view = _primitive_view(dst)
        if src_view is None or dst_view is None:
            return (src, indices, dst), (int(value_type),)
        if src_view.is_struct_scalar_member or dst_view.is_struct_scalar_member:
            src_obj = src_view.payload_arr if src_view.is_struct_scalar_member else src
            dst_obj = dst_view.payload_arr if dst_view.is_struct_scalar_member else dst
            return (
                src_obj,
                indices,
                dst_obj,
            ), (
                int(value_type),
                src_view.storage,
                dst_view.storage,
                int(src_view.offset),
                int(src_view.stride),
                int(dst_view.offset),
                int(dst_view.stride),
            )
        return (src, indices, dst), (int(value_type),)

    def _try_native_scatter_add_plan(self, src, indices, dst, method, value_type):
        backend = self._native_scatter_add_backend_for_method(method)
        objects, semantic_key = self._native_scatter_add_request_signature(
            src, indices, dst, value_type
        )
        return _try_native_plan_from_cache(
            self._native_scatter_add_plan,
            self._native_scatter_add_plans,
            backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_scatter_add_plan", plan),
                self._mark_native_scatter_add_backend_active(backend, temp_bytes),
            ),
            semantic_key,
        )

    def _try_native_scatter_add_plan_group(
        self, src, indices, dst, method, value_type
    ):
        backend = self._native_scatter_add_backend_for_method(method)
        return _try_native_component_plan_group(
            self._native_scatter_add_plan_groups,
            backend,
            (src, indices, dst),
            (int(value_type),),
            lambda group, temp_bytes: (
                setattr(self, "_native_scatter_add_plan_group", group),
                self._mark_native_scatter_add_backend_active(backend, temp_bytes),
            ),
            current_group=self._native_scatter_add_plan_group,
        )

    def _record_native_scatter_add_plan(
        self,
        backend,
        method_name,
        src,
        indices,
        dst,
        value_type,
        call_args,
        n,
        prog,
        definition,
    ):
        objects, semantic_key = self._native_scatter_add_request_signature(
            src, indices, dst, value_type
        )
        plan = _record_native_primitive_plan(
            self._native_scatter_add_plans,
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
        self._native_scatter_add_plan = plan

    def _record_native_scatter_add_plan_group(
        self, src, indices, dst, method, value_type, plans
    ):
        backend = self._native_scatter_add_backend_for_method(method)
        self._native_scatter_add_plan_group = _record_native_component_plan_group(
            self._native_scatter_add_plan_groups,
            backend,
            (src, indices, dst),
            (int(value_type),),
            plans,
        )

    def _native_add_merge_request_signature(self, src, dst, value_type, n):
        src_view = _primitive_view(src)
        dst_view = _primitive_view(dst)
        if src_view is None or dst_view is None:
            return (src, dst), (int(value_type), int(n))
        if src_view.is_struct_scalar_member or dst_view.is_struct_scalar_member:
            src_obj = src_view.payload_arr if src_view.is_struct_scalar_member else src
            dst_obj = dst_view.payload_arr if dst_view.is_struct_scalar_member else dst
            return (
                src_obj,
                dst_obj,
            ), (
                int(value_type),
                int(n),
                src_view.storage,
                dst_view.storage,
                int(src_view.offset),
                int(src_view.stride),
                int(dst_view.offset),
                int(dst_view.stride),
            )
        if dst_view.is_dense_field:
            return (src, dst), (int(value_type), int(n), "dense_field")
        return (src, dst), (int(value_type), int(n))

    def _try_native_add_merge_plan(self, src, dst, method, value_type, n):
        backend = self._native_add_merge_backend_for_method(method)
        objects, semantic_key = self._native_add_merge_request_signature(
            src, dst, value_type, n
        )
        return _try_native_plan_from_cache(
            self._native_add_merge_plan,
            self._native_add_merge_plans,
            backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_add_merge_plan", plan),
                self._mark_native_scatter_add_backend_active(backend, temp_bytes),
            ),
            semantic_key,
        )

    def _record_native_add_merge_plan(
        self, backend, method_name, src, dst, value_type, call_args, n, prog
    ):
        objects, semantic_key = self._native_add_merge_request_signature(
            src, dst, value_type, n
        )
        plan = _record_native_primitive_plan(
            self._native_add_merge_plans,
            backend,
            method_name,
            objects,
            semantic_key,
            call_args,
            prog,
            value_type,
            n,
        )
        self._native_add_merge_plan = plan
        return plan

    def _two_level_scatter_add_semantic_key(self, src, indices, dst, method, value_type):
        return _component_group_semantic_key(
            "scatter_add_two_level",
            method,
            int(value_type),
            int(indices.shape[0]),
            int(dst.shape[0]),
            str(getattr(src, "dtype", getattr(src, "scalar_dtype", ""))),
        )

    def _try_two_level_scatter_add_plan_group(self, src, indices, dst, method, value_type):
        backend = self._native_two_level_scatter_add_backend_for_method(method)
        if backend is None:
            return False
        semantic_key = self._two_level_scatter_add_semantic_key(
            src, indices, dst, method, value_type
        )
        objects = (src, indices, dst)
        group = self._two_level_scatter_add_plan_group

        def mark_group(matched_group, temp_bytes):
            self._two_level_scatter_add_plan_group = matched_group
            self._mark_native_scatter_add_backend_active(backend, temp_bytes)
            self._record_two_level_child_workspace(
                self._two_level_grouped_reduce_workspace
            )
            self._record_two_level_child_workspace(
                self._two_level_transform_workspace
            )

        return _try_native_plan_group_from_cache(
            group,
            self._two_level_scatter_add_plan_groups,
            backend,
            objects,
            semantic_key,
            mark_group,
        )

    def _record_two_level_scatter_add_plan_group(
        self, src, indices, dst, method, value_type, plans
    ):
        backend = self._native_two_level_scatter_add_backend_for_method(method)
        if backend is None or len(plans) < 2:
            return
        semantic_key = self._two_level_scatter_add_semantic_key(
            src, indices, dst, method, value_type
        )
        self._two_level_scatter_add_plan_group = _record_native_plan_group(
            self._two_level_scatter_add_plan_groups,
            backend,
            (src, indices, dst),
            semantic_key,
            plans,
        )

    def _try_hot_scatter_add_replay(self, src, indices, dst, method):
        objects = (src, indices, dst)
        native_backend = self._native_scatter_add_backend_for_method(method)
        if _try_hot_native_plan(
            self._native_scatter_add_plan,
            native_backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_scatter_add_plan", plan),
                self._mark_native_scatter_add_backend_active(
                    native_backend, temp_bytes
                ),
            ),
        ):
            return True
        if _try_hot_native_plan_group(
            self._native_scatter_add_plan_group,
            native_backend,
            objects,
            lambda group, temp_bytes: (
                setattr(self, "_native_scatter_add_plan_group", group),
                self._mark_native_scatter_add_backend_active(
                    native_backend, temp_bytes
                ),
            ),
        ):
            return True

        two_level_backend = self._native_two_level_scatter_add_backend_for_method(
            method
        )

        def mark_two_level_group(group, temp_bytes):
            self._two_level_scatter_add_plan_group = group
            self._mark_native_scatter_add_backend_active(
                two_level_backend, temp_bytes
            )
            self._record_two_level_child_workspace(
                self._two_level_grouped_reduce_workspace
            )
            self._record_two_level_child_workspace(
                self._two_level_transform_workspace
            )

        return _try_hot_native_plan_group(
            self._two_level_scatter_add_plan_group,
            two_level_backend,
            objects,
            mark_two_level_group,
        )

    def _clear_two_level_plan_groups(self):
        self._two_level_scatter_add_plan_group = None
        self._two_level_scatter_add_plan_groups.clear()

    def _clear_two_level_add_merge_plans(self):
        self._native_add_merge_plan = None
        self._native_add_merge_plans.clear()

    def _record_two_level_child_workspace(self, child_workspace):
        if child_workspace is None:
            return
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self.workspace_bytes_current + child_workspace.workspace_bytes_peak,
        )

    def _get_two_level_grouped_reduce_workspace(self, n, num_groups):
        if self._two_level_grouped_reduce_workspace is None:
            self._two_level_grouped_reduce_workspace = GroupedReduceWorkspace(
                max_items=self.max_items, max_groups=self.max_groups
            )
        self._two_level_grouped_reduce_workspace.check_shape(n, num_groups)
        return self._two_level_grouped_reduce_workspace

    def _get_two_level_transform_workspace(self, n):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} scatter-add items, exceeding max_items={self.max_items}."
            )
        if self._two_level_transform_workspace is None:
            self._two_level_transform_workspace = TransformWorkspace(
                max_items=self.max_items
            )
        return self._two_level_transform_workspace

    def _get_two_level_scratch(self, num_groups, dtype):
        key = (str(dtype), int(num_groups))
        scratch = self._two_level_scratch_buffers.get(key)
        if scratch is None:
            scratch = ti_ndarray(dtype, shape=num_groups)
            self._two_level_scratch_buffers[key] = scratch
            self.workspace_bytes_current += num_groups * _dtype_nbytes(dtype)
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
            self._clear_two_level_plan_groups()
            self._clear_two_level_add_merge_plans()
        return scratch

    def _get_two_level_values_scratch(self, n, dtype):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} scatter-add items, exceeding max_items={self.max_items}."
            )
        key = (str(dtype), int(n))
        scratch = self._two_level_values_buffers.get(key)
        if scratch is None:
            scratch = ti_ndarray(dtype, shape=n)
            self._two_level_values_buffers[key] = scratch
            self.workspace_bytes_current += n * _dtype_nbytes(dtype)
            self.workspace_bytes_peak = max(
                self.workspace_bytes_peak, self.workspace_bytes_current
            )
            self._clear_two_level_plan_groups()
            if self._two_level_transform_workspace is not None:
                self._two_level_transform_workspace.clear()
        return scratch

    def clear(self):
        if self._cpu_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "cpu_scatter_add_clear_workspace")
        if self._vulkan_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "vulkan_scatter_add_clear_workspace")
            _call_optional_prog_method(prog, "vulkan_add_merge_clear_workspace")
        if self._two_level_grouped_reduce_workspace is not None:
            self._two_level_grouped_reduce_workspace.clear()
        if self._two_level_transform_workspace is not None:
            self._two_level_transform_workspace.clear()
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._cpu_native_active = False
        self._vulkan_native_active = False
        self._native_scatter_add_plan = None
        self._native_scatter_add_plans.clear()
        self._native_scatter_add_plan_group = None
        self._native_scatter_add_plan_groups.clear()
        self._clear_two_level_add_merge_plans()
        self._clear_two_level_plan_groups()
        self._two_level_grouped_reduce_workspace = None
        self._two_level_scratch_buffers.clear()
        self._two_level_values_buffers.clear()
        self._two_level_transform_workspace = None


class GroupedReduceWorkspace:
    """Workspace for experimental grouped reductions.

    Native paths build fixed-bin bucket ranges and then reduce each bucket.
    Python-owned ndarrays cover staged paths; CPU-native parallel partials use
    bounded, Program-owned host scratch, and GPU-native storage stays
    backend-owned. Reusing this object avoids repeated allocation while keeping
    retained state observable and explicitly clearable.
    """

    def __init__(self, max_items=None, max_groups=None):
        self.max_items = max_items
        self.max_groups = max_groups
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._offsets_ndarray = None
        self._scratch_ndarray = None
        self._cursor_ndarray = None
        self._native_grouped_reduce_plan = None
        self._native_grouped_reduce_plans = {}
        self._native_grouped_reduce_plan_group = None
        self._native_grouped_reduce_plan_groups = {}
        self._staged_grouped_reduce_plan_group = None
        self._staged_grouped_reduce_plan_groups = {}
        self._packed_grouped_reduce_plan_group = None
        self._packed_grouped_reduce_plan_groups = {}
        self._staged_member_buffers = {}
        self._staged_member_transform_workspace = None
        self._packed_scatter_add_workspace = None
        self._cpu_native_active = False
        self._vulkan_native_active = False

    def check_shape(self, n, num_groups):
        if self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} grouped-reduce items, exceeding max_items={self.max_items}."
            )
        if self.max_groups is not None and num_groups > self.max_groups:
            raise ValueError(
                f"Requested {num_groups} grouped-reduce groups, exceeding max_groups={self.max_groups}."
            )

    def clear(self):
        if self._cpu_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "cpu_grouped_reduce_clear_workspace")
        if self._vulkan_native_active:
            from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

            prog = impl.get_runtime().prog
            _call_optional_prog_method(prog, "vulkan_grouped_reduce_clear_workspace")
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._offsets_ndarray = None
        self._scratch_ndarray = None
        self._cursor_ndarray = None
        self._staged_member_buffers.clear()
        if self._staged_member_transform_workspace is not None:
            self._staged_member_transform_workspace.clear()
        self._staged_member_transform_workspace = None
        if self._packed_scatter_add_workspace is not None:
            self._packed_scatter_add_workspace.clear()
        self._packed_scatter_add_workspace = None
        self._clear_native_grouped_reduce_plans()
        self._cpu_native_active = False
        self._vulkan_native_active = False

    def _reserve_bytes(self, bytes_used):
        self.workspace_bytes_current += bytes_used
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak, self.workspace_bytes_current
        )

    def _clear_native_grouped_reduce_plans(self):
        self._native_grouped_reduce_plan = None
        self._native_grouped_reduce_plans.clear()
        self._native_grouped_reduce_plan_group = None
        self._native_grouped_reduce_plan_groups.clear()
        self._staged_grouped_reduce_plan_group = None
        self._staged_grouped_reduce_plan_groups.clear()
        self._packed_grouped_reduce_plan_group = None
        self._packed_grouped_reduce_plan_groups.clear()

    def _mark_native_grouped_reduce_backend_active(self, backend, temp_bytes):
        if backend.startswith("cpu_"):
            self._cpu_native_active = True
        if backend.startswith("vulkan_"):
            self._vulkan_native_active = True
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self.workspace_bytes_current + temp_bytes,
        )

    def _native_grouped_reduce_backend_for_method(self, method):
        backend = _aggregation_backend_for_method(
            method,
            cuda_native=("cuda_device",),
            cuda_two_level=("cuda_segmented", "cuda_two_level"),
            vulkan_native=("vulkan_native",),
            vulkan_two_level=("vulkan_segmented", "vulkan_two_level"),
            cpu_native=("cpu_native",),
            cpu_two_level=("cpu_two_level",),
            generic_two_level=("segmented", "two_level"),
        )
        if backend == "cuda_native":
            return "cuda_device_atomic"
        if backend == "cuda_two_level":
            return "cuda_device_two_level"
        if backend == "vulkan_native":
            return "vulkan_native_atomic"
        if backend == "vulkan_two_level":
            return "vulkan_native_two_level"
        if backend in ("cpu_native", "cpu_two_level"):
            return "cpu_native_two_level"
        return None

    def _native_grouped_reduce_request_signature(
        self, keys, values, output, value_type, op_id, n, num_groups
    ):
        return (
            keys,
            values,
            output,
        ), (
            int(value_type),
            int(op_id),
            int(n),
            int(num_groups),
        )

    def _try_native_grouped_reduce_plan(
        self, backend, keys, values, output, value_type, op_id, n, num_groups
    ):
        objects, semantic_key = self._native_grouped_reduce_request_signature(
            keys, values, output, value_type, op_id, n, num_groups
        )
        return _try_native_plan_from_cache(
            self._native_grouped_reduce_plan,
            self._native_grouped_reduce_plans,
            backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_grouped_reduce_plan", plan),
                self._mark_native_grouped_reduce_backend_active(backend, temp_bytes),
            ),
            semantic_key,
        )

    def _try_native_grouped_reduce_plan_group(
        self, keys, values, output, method, value_type, op_id
    ):
        backend = self._native_grouped_reduce_backend_for_method(method)
        return _try_native_component_plan_group(
            self._native_grouped_reduce_plan_groups,
            backend,
            (keys, values, output),
            (int(value_type), int(op_id), int(output.shape[0])),
            lambda group, temp_bytes: self._activate_native_grouped_reduce_plan_group(
                backend, group, temp_bytes
            ),
            current_group=self._native_grouped_reduce_plan_group,
        )

    def _activate_native_grouped_reduce_plan_group(self, backend, group, temp_bytes):
        self._native_grouped_reduce_plan_group = group
        if group.plans:
            self._native_grouped_reduce_plan = group.plans[-1]
        self._mark_native_grouped_reduce_backend_active(backend, temp_bytes)

    def _try_hot_grouped_reduce_replay(self, keys, values, output, method, op):
        backend = self._native_grouped_reduce_backend_for_method(method)
        if backend is None:
            return False
        signature = _grouped_reduce_replay_signature(keys, values, output, op)
        if signature is None:
            return False
        value_type, op_id, n, num_groups = signature
        objects = (keys, values, output)
        if _try_hot_native_plan(
            self._native_grouped_reduce_plan,
            backend,
            objects,
            lambda plan, temp_bytes: (
                setattr(self, "_native_grouped_reduce_plan", plan),
                self._mark_native_grouped_reduce_backend_active(
                    backend, temp_bytes
                ),
            ),
            semantic_key=(int(value_type), int(op_id), int(n), int(num_groups)),
        ):
            return True
        return _try_hot_native_plan_group(
            self._native_grouped_reduce_plan_group,
            backend,
            objects,
            lambda group, temp_bytes: self._activate_native_grouped_reduce_plan_group(
                backend, group, temp_bytes
            ),
            semantic_key=(int(value_type), int(op_id), int(num_groups)),
        )

    def _record_native_grouped_reduce_plan(
        self,
        backend,
        method_name,
        keys,
        values,
        output,
        value_type,
        op_id,
        call_args,
        n,
        num_groups,
        prog,
        definition,
    ):
        objects, semantic_key = self._native_grouped_reduce_request_signature(
            keys, values, output, value_type, op_id, n, num_groups
        )
        plan = _record_native_primitive_plan(
            self._native_grouped_reduce_plans,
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
        self._native_grouped_reduce_plan = plan

    def _record_native_grouped_reduce_plan_group(
        self, keys, values, output, method, value_type, op_id, plans
    ):
        backend = self._native_grouped_reduce_backend_for_method(method)
        self._native_grouped_reduce_plan_group = _record_native_component_plan_group(
            self._native_grouped_reduce_plan_groups,
            backend,
            (keys, values, output),
            (int(value_type), int(op_id), int(output.shape[0])),
            plans,
        )

    def _packed_grouped_reduce_semantic_key(
        self, method, value_type, op_id, n, num_groups
    ):
        return (
            "packed_matrix_field_grouped_reduce",
            method,
            int(value_type),
            int(op_id),
            int(n),
            int(num_groups),
        )

    def _try_packed_grouped_reduce_plan(
        self, keys, values, output, method, value_type, op_id, n, num_groups
    ):
        backend = self._native_grouped_reduce_backend_for_method(method)
        if backend is None:
            return False
        semantic_key = self._packed_grouped_reduce_semantic_key(
            method, value_type, op_id, n, num_groups
        )

        def mark_group(group, temp_bytes):
            self._packed_grouped_reduce_plan_group = group
            self._native_grouped_reduce_plan_group = group
            self._native_grouped_reduce_plan = group.plans[-1] if group.plans else None
            self._mark_native_grouped_reduce_backend_active(backend, temp_bytes)
            self._record_staged_child_workspace(self._packed_scatter_add_workspace)

        return _try_native_plan_group_from_cache(
            self._packed_grouped_reduce_plan_group,
            self._packed_grouped_reduce_plan_groups,
            backend,
            (keys, values, output),
            semantic_key,
            mark_group,
        )

    def _record_packed_grouped_reduce_plan(
        self,
        keys,
        values,
        output,
        method,
        value_type,
        op_id,
        n,
        num_groups,
        plans,
        temp_bytes,
    ):
        backend = self._native_grouped_reduce_backend_for_method(method)
        if backend is None or len(plans) < 2:
            return
        semantic_key = self._packed_grouped_reduce_semantic_key(
            method, value_type, op_id, n, num_groups
        )
        group = _record_native_plan_group(
            self._packed_grouped_reduce_plan_groups,
            backend,
            (keys, values, output),
            semantic_key,
            plans,
        )
        self._packed_grouped_reduce_plan_group = group
        self._native_grouped_reduce_plan_group = group
        self._native_grouped_reduce_plan = group.plans[-1] if group.plans else None
        self._mark_native_grouped_reduce_backend_active(backend, temp_bytes)

    def _staged_grouped_reduce_semantic_key(
        self, method, value_type, op_id, n, num_groups
    ):
        return _component_group_semantic_key(
            "grouped_reduce_staged",
            method,
            int(value_type),
            int(op_id),
            int(n),
            int(num_groups),
        )

    def _try_staged_grouped_reduce_plan_group(
        self, keys, values, output, method, value_type, op_id, n, num_groups
    ):
        backend = self._native_grouped_reduce_backend_for_method(method)
        if backend != "vulkan_native_two_level":
            return False
        semantic_key = self._staged_grouped_reduce_semantic_key(
            method, value_type, op_id, n, num_groups
        )
        objects = (keys, values, output)
        group = self._staged_grouped_reduce_plan_group

        def mark_group(matched_group, temp_bytes):
            self._staged_grouped_reduce_plan_group = matched_group
            self._native_grouped_reduce_plan = (
                matched_group.plans[-1] if matched_group.plans else None
            )
            self._mark_native_grouped_reduce_backend_active(backend, temp_bytes)
            self._record_staged_child_workspace(
                self._staged_member_transform_workspace
            )

        return _try_native_plan_group_from_cache(
            group,
            self._staged_grouped_reduce_plan_groups,
            backend,
            objects,
            semantic_key,
            mark_group,
        )

    def _record_staged_grouped_reduce_plan_group(
        self, keys, values, output, method, value_type, op_id, n, num_groups, plans
    ):
        backend = self._native_grouped_reduce_backend_for_method(method)
        if backend != "vulkan_native_two_level" or len(plans) < 2:
            return
        semantic_key = self._staged_grouped_reduce_semantic_key(
            method, value_type, op_id, n, num_groups
        )
        self._staged_grouped_reduce_plan_group = _record_native_plan_group(
            self._staged_grouped_reduce_plan_groups,
            backend,
            (keys, values, output),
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
        if role == "output":
            if self.max_groups is not None and n > self.max_groups:
                raise ValueError(
                    f"Requested {n} grouped-reduce groups, exceeding "
                    f"max_groups={self.max_groups}."
                )
        elif self.max_items is not None and n > self.max_items:
            raise ValueError(
                f"Requested {n} grouped-reduce items, exceeding "
                f"max_items={self.max_items}."
            )
        key = (role, str(dtype), int(n))
        buffer = self._staged_member_buffers.get(key)
        if buffer is None:
            buffer = ti_ndarray(dtype, shape=n)
            self._staged_member_buffers[key] = buffer
            self._reserve_bytes(n * _dtype_nbytes(dtype))
            self._clear_native_grouped_reduce_plans()
            if self._staged_member_transform_workspace is not None:
                self._staged_member_transform_workspace.clear()
        return buffer

    def _get_native_buffers(self, n, num_groups):
        reallocate = False
        if (
            self._offsets_ndarray is None
            or self._offsets_ndarray.shape[0] < num_groups + 1
        ):
            reallocate = True
            self._offsets_ndarray = ti_ndarray(i32, shape=num_groups + 1)
            self._reserve_bytes((num_groups + 1) * 4)
        if self._scratch_ndarray is None or self._scratch_ndarray.shape[0] < n:
            reallocate = True
            self._scratch_ndarray = ti_ndarray(i32, shape=n)
            self._reserve_bytes(n * 4)
        if self._cursor_ndarray is None or self._cursor_ndarray.shape[0] < num_groups:
            reallocate = True
            self._cursor_ndarray = ti_ndarray(i32, shape=num_groups)
            self._reserve_bytes(num_groups * 4)
        if reallocate:
            self._clear_native_grouped_reduce_plans()
        return self._offsets_ndarray, self._scratch_ndarray, self._cursor_ndarray

    def _get_native_buffers_typed(self, n, num_groups, value_dtype):
        reallocate = False
        if (
            self._offsets_ndarray is None
            or self._offsets_ndarray.shape[0] < num_groups + 1
        ):
            reallocate = True
            self._offsets_ndarray = ti_ndarray(i32, shape=num_groups + 1)
            self._reserve_bytes((num_groups + 1) * 4)
        if (
            self._scratch_ndarray is None
            or self._scratch_ndarray.dtype != value_dtype
            or self._scratch_ndarray.shape[0] < n
        ):
            reallocate = True
            self._scratch_ndarray = ti_ndarray(value_dtype, shape=n)
            self._reserve_bytes(n * _dtype_nbytes(value_dtype))
        if self._cursor_ndarray is None or self._cursor_ndarray.shape[0] < num_groups:
            reallocate = True
            self._cursor_ndarray = ti_ndarray(i32, shape=num_groups)
            self._reserve_bytes(num_groups * 4)
        if reallocate:
            self._clear_native_grouped_reduce_plans()
        return self._offsets_ndarray, self._scratch_ndarray, self._cursor_ndarray


def _check_scatter_add_request(src, indices, dst, method, workspace):
    op_name = "experimental_scatter_add()"
    if method not in _SUPPORTED_SCATTER_ADD_METHODS:
        raise NotImplementedError(f"{op_name} method '{method}' is not implemented.")
    if not (_is_1d(src) and _is_1d(indices) and _is_1d(dst)):
        raise ValueError(f"{op_name} expects 1D source, indices, and destination.")
    src_view = _primitive_view(src)
    indices_view = _primitive_view(indices)
    dst_view = _primitive_view(dst)
    src_is_member = _is_struct_scalar_member_view(src)
    dst_is_member = _is_struct_scalar_member_view(dst)
    dense_field_native_mode = (
        src_view is not None
        and indices_view is not None
        and dst_view is not None
        and src_view.is_dense_field
        and (isinstance(indices, Ndarray) or indices_view.is_dense_field)
        and dst_view.is_dense_field
    )
    two_level_dense_dst_mode = (
        method in ("two_level", "cuda_two_level", "vulkan_two_level", "cpu_two_level")
        and dst_view is not None
        and dst_view.is_dense_field
        and isinstance(indices, Ndarray)
        and (isinstance(src, Ndarray) or src_is_member)
    )
    ndarray_mode = (
        isinstance(src, Ndarray)
        or src_is_member
        or isinstance(indices, Ndarray)
        or isinstance(dst, Ndarray)
        or dst_is_member
    )
    if indices.dtype != i32:
        raise TypeError(f"{op_name} currently expects ti.i32 indices.")
    _check_no_struct_numeric_payload(op_name, src, dst)
    if src.dtype != dst.dtype:
        raise TypeError(f"{op_name} source and destination dtype must match.")
    if dense_field_native_mode or ndarray_mode or two_level_dense_dst_mode:
        supported_dtypes = _SCATTER_ADD_VALUE_DTYPES
    else:
        supported_dtypes = _SCATTER_ADD_FIELD_DTYPES
    if src.dtype not in supported_dtypes:
        if dense_field_native_mode or ndarray_mode:
            raise TypeError(
                f"{op_name} native mode currently supports ti.u32, ti.i32, "
                "ti.f32, ti.u64, ti.i64, and ti.f64 values."
            )
        raise TypeError(f"{op_name} field mode currently supports ti.i32 and ti.f32 values.")
    if src.shape[0] != indices.shape[0]:
        raise ValueError(f"{op_name} expects source and indices sizes to match.")
    if ndarray_mode and not dense_field_native_mode and not two_level_dense_dst_mode:
        if not (
            (isinstance(src, Ndarray) or src_is_member)
            and isinstance(indices, Ndarray)
            and (isinstance(dst, Ndarray) or dst_is_member)
        ):
            raise TypeError(
                f"{op_name} ndarray mode requires source, indices, and "
                "destination all to be ti.ndarray, except that source and "
                "destination may be StructNdarray scalar member views."
            )
    if dense_field_native_mode and src_view.dtype != dst_view.dtype:
        raise TypeError(f"{op_name} dense field source and destination dtype must match.")
    if workspace is not None and not isinstance(workspace, ScatterAddWorkspace):
        raise TypeError("workspace must be a ScatterAddWorkspace instance or None.")


def _scatter_add_value_type(dtype):
    return ScatterAddDefinition.value_type_for(dtype)


def _scatter_add_replay_signature(src, indices, dst):
    value_type = _SCATTER_ADD_VALUE_TYPE.get(getattr(src, "dtype", None))
    n = _shape0_or_none(indices)
    num_groups = _shape0_or_none(dst)
    if value_type is None or n is None or num_groups is None:
        return None
    return value_type, n, num_groups


def _try_cuda_device_scatter_add(src, indices, dst, workspace):
    if current_cfg().arch != cuda:
        return False
    src_view = _primitive_view(src)
    indices_view = _primitive_view(indices)
    dst_view = _primitive_view(dst)
    indices_is_ndarray = isinstance(indices, Ndarray)
    indices_is_dense_field = _is_contiguous_dense_field_view(indices_view)
    if src_view is None or dst_view is None:
        return False
    if not indices_is_ndarray and not indices_is_dense_field:
        return False
    if indices_view is None or indices_view.dtype != i32:
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cuda_device_scatter_add_available"):
        return False
    value_type = _scatter_add_value_type(src_view.dtype)
    if workspace is not None and workspace._try_native_scatter_add_plan(
        src, indices, dst, "cuda_device", value_type
    ):
        return True
    definition = ScatterAddDefinition(src.shape[0], dst.shape[0], src_view.dtype)
    value_type = definition.value_type
    if src_view.is_dense_field or dst_view.is_dense_field:
        if not (src_view.is_dense_field and dst_view.is_dense_field):
            return False
        if indices_is_dense_field and not (
            _is_contiguous_dense_field_view(src_view)
            and _is_contiguous_dense_field_view(dst_view)
        ):
            return False
        method_name = (
            "cuda_device_scatter_add_dense_field_indices_field"
            if indices_is_dense_field
            else "cuda_device_scatter_add_dense_field"
        )
        if not _prog_has(prog, method_name):
            return False
        if indices_is_dense_field:
            call_args = (
                src_view.snode,
                indices_view.snode,
                dst_view.snode,
                value_type,
                definition.size,
                indices_view.num_elements,
                definition.dst_items,
            )
        else:
            call_args = (
                src_view.snode,
                indices.arr,
                dst_view.snode,
                value_type,
                definition.size,
                definition.dst_items,
            )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif src_view.is_struct_scalar_member or dst_view.is_struct_scalar_member:
        if not indices_is_ndarray:
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        method_name = "cuda_device_scatter_add_strided_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (
            src_arr,
            indices.arr,
            dst_arr,
            value_type,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif src_view.is_plain_ndarray and dst_view.is_plain_ndarray:
        if not indices_is_ndarray:
            return False
        method_name = "cuda_device_scatter_add_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (src.arr, indices.arr, dst.arr, value_type)
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    else:
        return False
    if workspace is not None:
        workspace._mark_native_scatter_add_backend_active("cuda_device", temp_bytes)
        workspace._record_native_scatter_add_plan(
            "cuda_device",
            method_name,
            src,
            indices,
            dst,
            value_type,
            call_args,
            indices.shape[0],
            prog,
            definition,
        )
    return True


def _try_vulkan_scatter_add(src, indices, dst, workspace):
    if current_cfg().arch != vulkan:
        return False
    src_view = _primitive_view(src)
    indices_view = _primitive_view(indices)
    dst_view = _primitive_view(dst)
    indices_is_ndarray = isinstance(indices, Ndarray)
    indices_is_dense_field = _is_contiguous_dense_field_view(indices_view)
    if src_view is None or dst_view is None:
        return False
    if not indices_is_ndarray and not indices_is_dense_field:
        return False
    if indices_view is None or indices_view.dtype != i32:
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "vulkan_scatter_add_available"):
        return False
    value_type = _scatter_add_value_type(src_view.dtype)
    if not _providers._prog_value_available(
        prog, "vulkan_scatter_add_value_type_available", value_type
    ):
        return False
    if workspace is not None and workspace._try_native_scatter_add_plan(
        src, indices, dst, "vulkan_native", value_type
    ):
        return True
    definition = ScatterAddDefinition(src.shape[0], dst.shape[0], src_view.dtype)
    value_type = definition.value_type
    if src_view.is_dense_field or dst_view.is_dense_field:
        if not (src_view.is_dense_field and dst_view.is_dense_field):
            return False
        if indices_is_dense_field and not (
            _is_contiguous_dense_field_view(src_view)
            and _is_contiguous_dense_field_view(dst_view)
        ):
            return False
        method_name = (
            "vulkan_scatter_add_dense_field_indices_field"
            if indices_is_dense_field
            else "vulkan_scatter_add_dense_field"
        )
        if not _prog_has(prog, method_name):
            return False
        if indices_is_dense_field:
            call_args = (
                src_view.snode,
                indices_view.snode,
                dst_view.snode,
                value_type,
                definition.size,
                indices_view.num_elements,
                definition.dst_items,
            )
        else:
            call_args = (
                src_view.snode,
                indices.arr,
                dst_view.snode,
                value_type,
                definition.size,
                definition.dst_items,
            )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif src_view.is_struct_scalar_member or dst_view.is_struct_scalar_member:
        if not indices_is_ndarray:
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        method_name = "vulkan_scatter_add_strided_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (
            src_arr,
            indices.arr,
            dst_arr,
            value_type,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif src_view.is_plain_ndarray and dst_view.is_plain_ndarray:
        if not indices_is_ndarray:
            return False
        method_name = "vulkan_scatter_add_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (src.arr, indices.arr, dst.arr, value_type)
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    else:
        return False
    if workspace is not None:
        workspace._mark_native_scatter_add_backend_active("vulkan_native", temp_bytes)
        workspace._record_native_scatter_add_plan(
            "vulkan_native",
            method_name,
            src,
            indices,
            dst,
            value_type,
            call_args,
            indices.shape[0],
            prog,
            definition,
        )
    return True


def _try_cpu_scatter_add(src, indices, dst, workspace):
    if current_cfg().arch not in [x64, arm64]:
        return False
    src_view = _primitive_view(src)
    indices_view = _primitive_view(indices)
    dst_view = _primitive_view(dst)
    indices_is_ndarray = isinstance(indices, Ndarray)
    indices_is_dense_field = _is_contiguous_dense_field_view(indices_view)
    if src_view is None or dst_view is None:
        return False
    if not indices_is_ndarray and not indices_is_dense_field:
        return False
    if indices_view is None or indices_view.dtype != i32:
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cpu_scatter_add_available"):
        return False
    value_type = _scatter_add_value_type(src_view.dtype)
    if workspace is not None and workspace._try_native_scatter_add_plan(
        src, indices, dst, "cpu_native", value_type
    ):
        return True
    definition = ScatterAddDefinition(src.shape[0], dst.shape[0], src_view.dtype)
    value_type = definition.value_type
    if src_view.is_dense_field or dst_view.is_dense_field:
        if not (src_view.is_dense_field and dst_view.is_dense_field):
            return False
        method_name = (
            "cpu_scatter_add_dense_field_indices_field"
            if indices_is_dense_field
            else "cpu_scatter_add_dense_field"
        )
        if not _prog_has(prog, method_name):
            return False
        if indices_is_dense_field:
            call_args = (
                src_view.snode,
                indices_view.snode,
                dst_view.snode,
                value_type,
                definition.size,
                indices_view.num_elements,
                definition.dst_items,
            )
        else:
            call_args = (
                src_view.snode,
                indices.arr,
                dst_view.snode,
                value_type,
                definition.size,
                definition.dst_items,
            )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif src_view.is_struct_scalar_member or dst_view.is_struct_scalar_member:
        if not indices_is_ndarray:
            return False
        src_arr, src_offset, src_stride = _scalar_ndarray_payload(src)
        dst_arr, dst_offset, dst_stride = _scalar_ndarray_payload(dst)
        method_name = "cpu_scatter_add_strided_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (
            src_arr,
            indices.arr,
            dst_arr,
            value_type,
            src_offset,
            src_stride,
            dst_offset,
            dst_stride,
        )
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    elif src_view.is_plain_ndarray and dst_view.is_plain_ndarray:
        if not indices_is_ndarray:
            return False
        method_name = "cpu_scatter_add_ndarray"
        if not _prog_has(prog, method_name):
            return False
        call_args = (src.arr, indices.arr, dst.arr, value_type)
        temp_bytes = _prog_method(prog, method_name)(*call_args)
    else:
        return False
    if workspace is not None:
        workspace._mark_native_scatter_add_backend_active("cpu_native", temp_bytes)
        workspace._record_native_scatter_add_plan(
            "cpu_native",
            method_name,
            src,
            indices,
            dst,
            value_type,
            call_args,
            indices.shape[0],
            prog,
            definition,
        )
    return True


def _try_native_dense_matrix_field_scatter_add(
    src, indices, dst, method, workspace, value_type
):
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
    if src_plan[1] != value_type:
        return False
    indices_n = indices_view.num_elements if indices_is_dense_field else indices.shape[0]
    if int(indices_n) != int(src_plan[2]):
        return False
    arch = current_cfg().arch
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if arch == cuda and method in ("auto", "cuda_device"):
        backend = "cuda_device"
        if not _prog_available(prog, "cuda_device_scatter_add_available"):
            return False
    elif arch == vulkan and method in ("auto", "vulkan_native"):
        backend = "vulkan_native"
        if not _prog_available(prog, "vulkan_scatter_add_available"):
            return False
        if not _providers._prog_value_available(
            prog, "vulkan_scatter_add_value_type_available", value_type
        ):
            return False
    elif arch in (x64, arm64) and method in ("auto", "cpu_native"):
        backend = "cpu_native"
        if not _prog_available(prog, "cpu_scatter_add_available"):
            return False
    else:
        return False
    method_name = (
        "scatter_add_dense_field_packed_indices_field"
        if indices_is_dense_field
        else "scatter_add_dense_field_packed"
    )
    method_obj = _prog_method(prog, method_name)
    if method_obj is None:
        return False
    if workspace is not None and workspace._try_native_scatter_add_plan(
        src, indices, dst, method, value_type
    ):
        return True
    definition = ScatterAddDefinition(src.shape[0], dst.shape[0], src.dtype, _matrix_field_element_shape(src))
    value_type = definition.value_type
    if indices_is_dense_field:
        call_args = (
            src_plan[0].snode.ptr,
            indices_view.snode,
            dst_plan[0].snode.ptr,
            value_type,
            definition.size,
            indices_view.num_elements,
            definition.dst_items,
            src_plan[3],
        )
        request_items = indices_view.num_elements
    else:
        call_args = (
            src_plan[0].snode.ptr,
            indices.arr,
            dst_plan[0].snode.ptr,
            value_type,
            definition.size,
            definition.dst_items,
            src_plan[3],
        )
        request_items = indices.shape[0]
    try:
        temp_bytes = method_obj(*call_args)
    except RuntimeError as exc:
        message = str(exc)
        if "packed dense field" not in message and "Native dense field path" not in message:
            raise
        return False
    if workspace is not None:
        workspace._mark_native_scatter_add_backend_active(backend, temp_bytes)
        workspace._record_native_scatter_add_plan(
            backend,
            method_name,
            src,
            indices,
            dst,
            value_type,
            call_args,
            request_items,
            prog,
            definition,
        )
    return True


def _try_native_add_merge(src, dst, method, workspace, value_type, n):
    backend = workspace._native_add_merge_backend_for_method(method)
    if backend is None:
        return False
    src_view = _primitive_view(src)
    dst_view = _primitive_view(dst)
    if src_view is None or dst_view is None:
        return False
    if _ad_scalar_dtype(src) != _ad_scalar_dtype(dst):
        return False
    if not _ad_payload_compatible(src, dst):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    prog = impl.get_runtime().prog
    if workspace._try_native_add_merge_plan(src, dst, method, value_type, n):
        return True
    if backend == "cuda_device_add_merge":
        if not _prog_available(prog, "cuda_device_add_merge_available"):
            return False
        prefix = "cuda_device"
    elif backend == "vulkan_native_add_merge":
        if not _prog_available(prog, "vulkan_add_merge_available"):
            return False
        if not _providers._prog_value_available(
            prog, "vulkan_add_merge_value_type_available", value_type
        ):
            return False
        prefix = "vulkan"
    elif backend == "cpu_native_add_merge":
        if not _prog_available(prog, "cpu_add_merge_available"):
            return False
        prefix = "cpu"
    else:
        return False

    if dst_view.is_dense_field:
        if not src_view.is_plain_ndarray:
            return False
        method_name = (
            "cuda_device_add_merge_dense_field"
            if prefix == "cuda_device"
            else f"{prefix}_add_merge_dense_field"
        )
        if not _prog_has(prog, method_name):
            return False
        call_args = (src.arr, dst_view.snode, value_type, n)
    elif src_view.is_struct_scalar_member or dst_view.is_struct_scalar_member:
        method_name = (
            "cuda_device_add_merge_strided_ndarray"
            if prefix == "cuda_device"
            else f"{prefix}_add_merge_strided_ndarray"
        )
        if not _prog_has(prog, method_name):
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
        )
    elif src_view.is_plain_ndarray and dst_view.is_plain_ndarray:
        method_name = (
            "cuda_device_add_merge_ndarray"
            if prefix == "cuda_device"
            else f"{prefix}_add_merge_ndarray"
        )
        if not _prog_has(prog, method_name):
            return False
        call_args = (src.arr, dst.arr, value_type)
    else:
        return False
    temp_bytes = _prog_method(prog, method_name)(*call_args)
    workspace._mark_native_scatter_add_backend_active(backend, temp_bytes)
    workspace._record_native_add_merge_plan(
        backend, method_name, src, dst, value_type, call_args, n, prog
    )
    return True


def _scatter_add_kernel(src, indices, dst):
    n = indices.shape[0]
    if src.dtype == f32:
        indices = _helper_ad_indices(src, indices, dst)
        if not isinstance(src, Ndarray) and isinstance(indices, Ndarray):
            indexed_f32_field_ndarray_indices(src, indices, dst, n, "scatter_add")
            return
    if isinstance(src, Ndarray):
        if src.dtype == i32:
            scatter_add_i32_ndarray(src, indices, dst, n)
        elif src.dtype == f32:
            scatter_add_f32_ndarray(src, indices, dst, n)
        else:
            raise RuntimeError(
                "experimental_scatter_add() kernel fallback currently supports "
                "only i32/f32 ndarray values."
            )
    else:
        if src.dtype == i32:
            scatter_add_i32_field(src, indices, dst, n)
        else:
            scatter_add_f32_field(src, indices, dst, n)


def _check_grouped_reduce_request(keys, values, output, op, method, workspace):
    if method not in _SUPPORTED_GROUPED_REDUCE_METHODS:
        raise NotImplementedError(f"grouped reduce method '{method}' is not implemented.")
    if op not in _SUPPORTED_GROUPED_REDUCE_OPS:
        raise ValueError(
            f"grouped reduce op must be one of {sorted(_SUPPORTED_GROUPED_REDUCE_OPS)}."
        )
    _check_grouped_reduce_storage(keys, values, output, method)
    if workspace is not None and not isinstance(workspace, GroupedReduceWorkspace):
        raise TypeError("workspace must be a GroupedReduceWorkspace instance or None.")


def _check_grouped_reduce_storage(keys, values, output, method):
    if not (_is_1d(keys) and _is_1d(values) and _is_1d(output)):
        raise ValueError("experimental_grouped_reduce() expects 1D keys, values, and output.")
    keys_is_member = _is_struct_scalar_member_view(keys)
    values_is_member = _is_struct_scalar_member_view(values)
    output_is_member = _is_struct_scalar_member_view(output)
    _check_no_struct_numeric_payload(
        "experimental_grouped_reduce()", keys, values, output
    )
    if keys.dtype != i32:
        raise TypeError("experimental_grouped_reduce() currently expects ti.i32 keys.")
    if values.dtype != output.dtype:
        raise TypeError("experimental_grouped_reduce() values and output dtype must match.")
    views = tuple(_primitive_view(arr) for arr in (keys, values, output))
    dense_field_native_mode = (
        all(view is not None and view.is_dense_field for view in views)
        and method
        in (
            "auto",
            "cuda_device",
            "cuda_segmented",
            "cuda_two_level",
            "vulkan_native",
            "vulkan_segmented",
            "vulkan_two_level",
            "segmented",
            "two_level",
            "cpu_native",
            "cpu_two_level",
        )
    )
    ndarray_mode = (
        isinstance(keys, Ndarray)
        or keys_is_member
        or isinstance(values, Ndarray)
        or values_is_member
        or isinstance(output, Ndarray)
        or output_is_member
    )
    supported_dtypes = (
        _GROUPED_REDUCE_VALUE_DTYPES
        if ndarray_mode or dense_field_native_mode
        else _GROUPED_REDUCE_FIELD_DTYPES
    )
    if values.dtype not in supported_dtypes:
        if ndarray_mode:
            raise TypeError(
                "experimental_grouped_reduce() ndarray mode currently supports "
                "ti.u32, ti.i32, ti.f32, ti.u64, ti.i64, and ti.f64 values."
            )
        raise TypeError("experimental_grouped_reduce() field mode currently supports ti.i32 values.")
    if keys.shape[0] != values.shape[0]:
        raise ValueError("experimental_grouped_reduce() keys and values sizes must match.")
    if output.shape[0] <= 0:
        raise ValueError("experimental_grouped_reduce() output must contain at least one group.")
    if ndarray_mode:
        if not (
            (isinstance(keys, Ndarray) or keys_is_member)
            and (isinstance(values, Ndarray) or values_is_member)
            and (isinstance(output, Ndarray) or output_is_member)
        ):
            raise TypeError(
                "experimental_grouped_reduce() ndarray mode requires keys, values, "
                "and output all to be ti.ndarray, except that scalar keys, "
                "values, and output may be StructNdarray scalar member views."
            )


def _grouped_reduce_value_type(dtype):
    if dtype in _GROUPED_REDUCE_VALUE_TYPE:
        return _GROUPED_REDUCE_VALUE_TYPE[dtype]
    raise TypeError("unsupported grouped_reduce dtype")


def _grouped_reduce_replay_signature(keys, values, output, op):
    value_type = _GROUPED_REDUCE_VALUE_TYPE.get(
        getattr(values, "dtype", getattr(values, "scalar_dtype", None))
    )
    op_id = _SUPPORTED_GROUPED_REDUCE_OPS.get(op)
    n = _shape0_or_none(keys)
    num_groups = _shape0_or_none(output)
    if value_type is None or op_id is None or n is None or num_groups is None:
        return None
    return value_type, op_id, n, num_groups


def _try_cuda_device_grouped_reduce(
    keys, values, output, workspace, num_groups, op, *, segmented=False
):
    if current_cfg().arch != cuda:
        return False
    views = tuple(_primitive_view(arr) for arr in (keys, values, output))
    dense_field_mode = all(view is not None and view.is_dense_field for view in views)
    keys_is_member = _is_struct_scalar_member_view(keys)
    values_is_member = _is_struct_scalar_member_view(values)
    output_is_member = _is_struct_scalar_member_view(output)
    if not dense_field_mode and not (
        (isinstance(keys, Ndarray) or keys_is_member)
        and (isinstance(values, Ndarray) or values_is_member)
        and (isinstance(output, Ndarray) or output_is_member)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cuda_device_grouped_reduce_available"):
        return False
    value_type = _grouped_reduce_value_type(values.dtype)
    op_id = _SUPPORTED_GROUPED_REDUCE_OPS[op]
    n = keys.shape[0]
    backend = "cuda_device_two_level" if segmented else "cuda_device_atomic"
    if workspace._try_native_grouped_reduce_plan(
        backend, keys, values, output, value_type, op_id, n, num_groups
    ):
        return True

    definition = GroupedReduceDefinition(n, num_groups, values.dtype, op)
    value_type, op_id = definition.value_type, definition.op_id
    n, num_groups = definition.size, definition.num_groups

    def finish(method_name, call_args, temp_bytes):
        workspace._mark_native_grouped_reduce_backend_active(backend, temp_bytes)
        workspace._record_native_grouped_reduce_plan(
            backend,
            method_name,
            keys,
            values,
            output,
            value_type,
            op_id,
            call_args,
            n,
            num_groups,
            prog,
            definition,
        )
        return True
    if dense_field_mode:
        if segmented:
            return False
        value_size = _dtype_nbytes(values.dtype)
        if not (
            views[0].stride == 4
            and views[1].stride == value_size
            and views[2].stride == value_size
            and _prog_has(prog, "cuda_device_grouped_reduce_atomic_dense_field")
        ):
            return False
        call_args = (
            views[0].snode,
            views[1].snode,
            views[2].snode,
            value_type,
            n,
            num_groups,
            op_id,
        )
        temp_bytes = _prog_method(
            prog, "cuda_device_grouped_reduce_atomic_dense_field"
        )(*call_args)
        return finish(
            "cuda_device_grouped_reduce_atomic_dense_field", call_args, temp_bytes
        )
    if (keys_is_member or values_is_member or output_is_member) and _prog_has(
        prog, "cuda_device_grouped_reduce_atomic_strided_keys_ndarray"
    ):
        # CUDA's segmented/two-level entry already executes zero + atomic
        # scatter. Bind that actual implementation without allocating the
        # unused offsets, reordered values and cursor of a bucket plan.
        keys_arr, keys_offset, keys_stride = _scalar_ndarray_payload(keys)
        values_arr, values_offset, values_stride = _scalar_ndarray_payload(values)
        output_arr, output_offset, output_stride = _scalar_ndarray_payload(output)
        call_args = (
            keys_arr,
            values_arr,
            output_arr,
            value_type,
            keys_offset,
            keys_stride,
            values_offset,
            values_stride,
            output_offset,
            output_stride,
            op_id,
        )
        temp_bytes = _prog_method(
            prog, "cuda_device_grouped_reduce_atomic_strided_keys_ndarray"
        )(*call_args)
        return finish(
            "cuda_device_grouped_reduce_atomic_strided_keys_ndarray",
            call_args,
            temp_bytes,
        )
    if keys_is_member or values_is_member or output_is_member:
        return False
    if _prog_has(prog, "cuda_device_grouped_reduce_atomic_ndarray"):
        call_args = (keys.arr, values.arr, output.arr, value_type, op_id)
        temp_bytes = _prog_method(
            prog, "cuda_device_grouped_reduce_atomic_ndarray"
        )(*call_args)
        return finish(
            "cuda_device_grouped_reduce_atomic_ndarray", call_args, temp_bytes
        )
    return False


def _try_vulkan_grouped_reduce(
    keys, values, output, workspace, num_groups, op, *, segmented=False
):
    if current_cfg().arch != vulkan:
        return False
    views = tuple(_primitive_view(arr) for arr in (keys, values, output))
    dense_field_mode = all(view is not None and view.is_dense_field for view in views)
    keys_is_member = _is_struct_scalar_member_view(keys)
    values_is_member = _is_struct_scalar_member_view(values)
    output_is_member = _is_struct_scalar_member_view(output)
    if (keys_is_member or values_is_member or output_is_member) and segmented:
        return False
    if not dense_field_mode and not (
        (isinstance(keys, Ndarray) or keys_is_member)
        and (isinstance(values, Ndarray) or values_is_member)
        and (isinstance(output, Ndarray) or output_is_member)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if not _prog_available(prog, "vulkan_grouped_reduce_available"):
        return False
    value_type = _grouped_reduce_value_type(values.dtype)
    if not segmented and not _providers._prog_value_available(
        prog, "vulkan_grouped_reduce_atomic_value_type_available", value_type
    ):
        return False
    if segmented and not _providers._prog_value_available(
        prog, "vulkan_grouped_reduce_value_type_available", value_type
    ):
        return False
    op_id = _SUPPORTED_GROUPED_REDUCE_OPS[op]
    n = keys.shape[0]
    backend = "vulkan_native_two_level" if segmented else "vulkan_native_atomic"
    if workspace._try_native_grouped_reduce_plan(
        backend, keys, values, output, value_type, op_id, n, num_groups
    ):
        return True

    definition = GroupedReduceDefinition(n, num_groups, values.dtype, op)
    value_type, op_id = definition.value_type, definition.op_id
    n, num_groups = definition.size, definition.num_groups

    def finish(method_name, call_args, temp_bytes):
        workspace._mark_native_grouped_reduce_backend_active(backend, temp_bytes)
        workspace._record_native_grouped_reduce_plan(
            backend,
            method_name,
            keys,
            values,
            output,
            value_type,
            op_id,
            call_args,
            n,
            num_groups,
            prog,
            definition,
        )
        return True

    if dense_field_mode:
        if segmented:
            return False
        value_size = _dtype_nbytes(values.dtype)
        if not (
            views[0].stride == 4
            and views[1].stride == value_size
            and views[2].stride == value_size
            and _prog_has(prog, "vulkan_grouped_reduce_atomic_dense_field")
        ):
            return False
        call_args = (
            views[0].snode,
            views[1].snode,
            views[2].snode,
            value_type,
            n,
            num_groups,
            op_id,
        )
        temp_bytes = _prog_method(
            prog, "vulkan_grouped_reduce_atomic_dense_field"
        )(*call_args)
        return finish(
            "vulkan_grouped_reduce_atomic_dense_field", call_args, temp_bytes
        )
    if (
        (keys_is_member or values_is_member or output_is_member)
        and not segmented
        and _prog_has(prog, "vulkan_grouped_reduce_atomic_strided_keys_ndarray")
    ):
        keys_arr, keys_offset, keys_stride = _scalar_ndarray_payload(keys)
        values_arr, values_offset, values_stride = _scalar_ndarray_payload(values)
        output_arr, output_offset, output_stride = _scalar_ndarray_payload(output)
        call_args = (
            keys_arr,
            values_arr,
            output_arr,
            value_type,
            keys_offset,
            keys_stride,
            values_offset,
            values_stride,
            output_offset,
            output_stride,
            op_id,
        )
        temp_bytes = _prog_method(
            prog, "vulkan_grouped_reduce_atomic_strided_keys_ndarray"
        )(*call_args)
        return finish(
            "vulkan_grouped_reduce_atomic_strided_keys_ndarray",
            call_args,
            temp_bytes,
        )
    if keys_is_member or values_is_member or output_is_member:
        return False
    if not segmented and _prog_has(prog, "vulkan_grouped_reduce_atomic_ndarray"):
        call_args = (keys.arr, values.arr, output.arr, value_type, op_id)
        temp_bytes = _prog_method(
            prog, "vulkan_grouped_reduce_atomic_ndarray"
        )(*call_args)
        return finish(
            "vulkan_grouped_reduce_atomic_ndarray", call_args, temp_bytes
        )
    if not segmented and value_type == 0 and _prog_has(
        prog, "vulkan_grouped_reduce_i32_atomic_ndarray"
    ):
        call_args = (keys.arr, values.arr, output.arr, op_id)
        temp_bytes = _prog_method(
            prog, "vulkan_grouped_reduce_i32_atomic_ndarray"
        )(*call_args)
        return finish(
            "vulkan_grouped_reduce_i32_atomic_ndarray", call_args, temp_bytes
        )
    if segmented and _prog_has(prog, "vulkan_grouped_reduce_ndarray"):
        offsets, scratch, cursor = workspace._get_native_buffers_typed(
            n, num_groups, values.dtype
        )
        call_args = (
            keys.arr,
            values.arr,
            output.arr,
            offsets.arr,
            scratch.arr,
            cursor.arr,
            value_type,
            op_id,
        )
        temp_bytes = _prog_method(prog, "vulkan_grouped_reduce_ndarray")(
            *call_args
        )
        return finish("vulkan_grouped_reduce_ndarray", call_args, temp_bytes)
    if segmented and value_type != 0:
        return False
    if not _prog_has(prog, "vulkan_grouped_reduce_i32_ndarray"):
        return False
    offsets, scratch, cursor = workspace._get_native_buffers(n, num_groups)
    call_args = (
        keys.arr,
        values.arr,
        output.arr,
        offsets.arr,
        scratch.arr,
        cursor.arr,
        op_id,
    )
    temp_bytes = _prog_method(prog, "vulkan_grouped_reduce_i32_ndarray")(*call_args)
    return finish("vulkan_grouped_reduce_i32_ndarray", call_args, temp_bytes)


def _try_cpu_grouped_reduce(keys, values, output, workspace, op):
    if current_cfg().arch not in [x64, arm64]:
        return False
    views = tuple(_primitive_view(arr) for arr in (keys, values, output))
    dense_field_mode = all(view is not None and view.is_dense_field for view in views)
    keys_is_member = _is_struct_scalar_member_view(keys)
    values_is_member = _is_struct_scalar_member_view(values)
    output_is_member = _is_struct_scalar_member_view(output)
    if not dense_field_mode and not (
        (isinstance(keys, Ndarray) or keys_is_member)
        and (isinstance(values, Ndarray) or values_is_member)
        and (isinstance(output, Ndarray) or output_is_member)
    ):
        return False
    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    if not _prog_available(prog, "cpu_grouped_reduce_available"):
        return False
    value_type = _grouped_reduce_value_type(values.dtype)
    op_id = _SUPPORTED_GROUPED_REDUCE_OPS[op]
    n = keys.shape[0]
    num_groups = output.shape[0]
    backend = "cpu_native_two_level"
    if workspace._try_native_grouped_reduce_plan(
        backend, keys, values, output, value_type, op_id, n, num_groups
    ):
        return True

    definition = GroupedReduceDefinition(n, num_groups, values.dtype, op)
    value_type, op_id = definition.value_type, definition.op_id
    n, num_groups = definition.size, definition.num_groups

    def finish(method_name, call_args, temp_bytes):
        workspace._mark_native_grouped_reduce_backend_active(backend, temp_bytes)
        workspace._record_native_grouped_reduce_plan(
            backend,
            method_name,
            keys,
            values,
            output,
            value_type,
            op_id,
            call_args,
            n,
            num_groups,
            prog,
            definition,
        )
        return True

    if dense_field_mode:
        value_size = _dtype_nbytes(values.dtype)
        if not (
            views[0].stride == 4
            and views[1].stride == value_size
            and views[2].stride == value_size
            and _prog_has(prog, "cpu_grouped_reduce_dense_field")
        ):
            return False
        call_args = (
            views[0].snode,
            views[1].snode,
            views[2].snode,
            value_type,
            n,
            num_groups,
            op_id,
        )
        temp_bytes = _prog_method(prog, "cpu_grouped_reduce_dense_field")(*call_args)
        return finish("cpu_grouped_reduce_dense_field", call_args, temp_bytes)
    elif (keys_is_member or values_is_member or output_is_member) and _prog_has(
        prog, "cpu_grouped_reduce_strided_keys_ndarray"
    ):
        keys_arr, keys_offset, keys_stride = _scalar_ndarray_payload(keys)
        values_arr, values_offset, values_stride = _scalar_ndarray_payload(values)
        output_arr, output_offset, output_stride = _scalar_ndarray_payload(output)
        call_args = (
            keys_arr,
            values_arr,
            output_arr,
            value_type,
            keys_offset,
            keys_stride,
            values_offset,
            values_stride,
            output_offset,
            output_stride,
            op_id,
        )
        temp_bytes = _prog_method(
            prog, "cpu_grouped_reduce_strided_keys_ndarray"
        )(*call_args)
        return finish(
            "cpu_grouped_reduce_strided_keys_ndarray", call_args, temp_bytes
        )
    elif keys_is_member or values_is_member or output_is_member:
        return False
    elif _prog_has(prog, "cpu_grouped_reduce_ndarray"):
        call_args = (keys.arr, values.arr, output.arr, value_type, op_id)
        temp_bytes = _prog_method(prog, "cpu_grouped_reduce_ndarray")(*call_args)
        return finish("cpu_grouped_reduce_ndarray", call_args, temp_bytes)
    else:
        if value_type != 0:
            return False
        if not _prog_has(prog, "cpu_grouped_reduce_i32_ndarray"):
            return False
        call_args = (keys.arr, values.arr, output.arr, op_id)
        temp_bytes = _prog_method(prog, "cpu_grouped_reduce_i32_ndarray")(
            *call_args
        )
        return finish("cpu_grouped_reduce_i32_ndarray", call_args, temp_bytes)


def _try_native_dense_matrix_field_grouped_reduce(
    keys, values, output, method, workspace, op
):
    if op != "sum":
        return False
    if not (_is_matrix_field(values) and _is_matrix_field(output)):
        return False
    if method not in ("auto", "cpu_native", "cuda_device", "vulkan_native"):
        return False
    backend = workspace._native_grouped_reduce_backend_for_method(method)
    if backend is None:
        return False
    if not (_is_1d(keys) and _is_1d(values) and _is_1d(output)):
        return False
    if keys.dtype != i32 or keys.shape[0] != values.shape[0]:
        return False
    value_type = _grouped_reduce_value_type(values.dtype)
    op_id = _SUPPORTED_GROUPED_REDUCE_OPS[op]
    n = int(keys.shape[0])
    num_groups = int(output.shape[0])
    if workspace._try_packed_grouped_reduce_plan(
        keys, values, output, method, value_type, op_id, n, num_groups
    ):
        return True

    values_plan_fn = getattr(values, "_native_dense_packed_plan", None)
    output_plan_fn = getattr(output, "_native_dense_packed_plan", None)
    if values_plan_fn is None or output_plan_fn is None:
        return False
    values_plan = values_plan_fn()
    output_plan = output_plan_fn()
    if values_plan is None or output_plan is None:
        return False
    if (
        values_plan[1] != value_type
        or output_plan[1] != value_type
        or values_plan[2] != n
        or output_plan[2] != num_groups
        or values_plan[3] != output_plan[3]
    ):
        return False

    from taichi_forge.lang import impl  # pylint: disable=import-outside-toplevel

    impl.get_runtime().materialize()
    prog = impl.get_runtime().prog
    fill_method = _prog_method(prog, "fill_dense_field_packed")
    if fill_method is None:
        return False
    fill_args = (
        output_plan[0].snode.ptr,
        value_type,
        0,
        num_groups,
        output_plan[3],
    )
    fill_temp_bytes = fill_method(*fill_args)
    fill_plan = _NativePrimitivePlan(
        backend=backend,
        method_name="fill_dense_field_packed",
        objects=(output,),
        semantic_key=(
            "packed_grouped_reduce_zero_fill",
            int(value_type),
            int(num_groups),
            int(output_plan[3]),
        ),
        call_args=fill_args,
        prog=prog,
        value_type=value_type,
        n=num_groups,
    )

    if workspace._packed_scatter_add_workspace is None:
        workspace._packed_scatter_add_workspace = ScatterAddWorkspace(
            max_items=n, max_groups=num_groups
        )
    scatter_workspace = workspace._packed_scatter_add_workspace
    if not _try_native_dense_matrix_field_scatter_add(
        values, keys, output, method, scatter_workspace, value_type
    ):
        return False
    scatter_plan = scatter_workspace._native_scatter_add_plan
    if scatter_plan is None:
        return True
    temp_bytes = max(
        0 if fill_temp_bytes is None else fill_temp_bytes,
        scatter_workspace.workspace_bytes_peak,
    )
    workspace.workspace_bytes_peak = max(workspace.workspace_bytes_peak, temp_bytes)
    workspace._record_packed_grouped_reduce_plan(
        keys,
        values,
        output,
        method,
        value_type,
        op_id,
        n,
        num_groups,
        (fill_plan, scatter_plan),
        temp_bytes,
    )
    return True


def _grouped_reduce_kernel(keys, values, output):
    n = keys.shape[0]
    num_groups = output.shape[0]
    if isinstance(keys, Ndarray):
        grouped_reduce_sum_i32_ndarray(keys, values, output, n, num_groups)
    else:
        grouped_reduce_sum_i32_field(keys, values, output, n, num_groups)
